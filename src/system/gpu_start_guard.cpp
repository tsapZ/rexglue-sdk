#include <rex/system/gpu_start_guard.h>

#include <algorithm>
#include <fstream>
#include <mutex>
#include <system_error>
#include <utility>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/platform/dynlib.h>

// On by default: without it a PC whose Vulkan driver fails at every start could not play until the
// player finds the renderer setting. It only ever skips the Native renderer, never another one.
REXCVAR_DEFINE_BOOL(gpu_start_guard, true, "GPU",
                    "Start without the Native renderer once after it failed to start or lost the "
                    "graphics device");

namespace rex::system {
namespace {

constexpr std::string_view kGuardedPlugin = "native";
constexpr const char* kPhaseNames[] = {"idle", "starting", "running", "failed", "retry"};

}  // namespace

GpuStartGuard::GpuStartGuard(std::filesystem::path file, std::string_view build)
    : file_(std::move(file)), build_(build) {
  // One word in the file.
  std::replace(build_.begin(), build_.end(), ' ', '-');
  Load();
}

void GpuStartGuard::Load() {
  // "<phase> <failures> <build> <reason>"; anything else counts as no file.
  std::ifstream in(file_);
  std::string phase, build;
  uint32_t failures = 0;
  if (!in || !(in >> phase >> failures >> build) || build != build_) {
    return;
  }
  std::getline(in >> std::ws, reason_);
  failures_ = failures;
  if (phase == "starting") {
    // The last start ended without a word: a crash in the driver, or a hang the player ended.
    ++failures_;
    phase_ = Phase::kFailed;
    reason_ = "the last start with it ended before it showed a picture";
  } else if (phase == "failed") {
    phase_ = Phase::kFailed;
  }
  // "running" is a session that crashed or was ended from outside, "retry" one that did without.
}

void GpuStartGuard::Store(Phase phase) {
  phase_ = phase;
  std::error_code ec;
  if (phase == Phase::kIdle) {
    std::filesystem::remove(file_, ec);
    return;
  }
  std::filesystem::create_directories(file_.parent_path(), ec);
  std::ofstream out(file_, std::ios::trunc);
  out << kPhaseNames[size_t(phase)] << ' ' << failures_ << ' ' << build_ << ' ' << reason_ << '\n';
}

std::optional<std::string> GpuStartGuard::ReasonToSkip() const {
  if (phase_ != Phase::kFailed) {
    return std::nullopt;
  }
  return reason_;
}

void GpuStartGuard::Starting() { Store(Phase::kStarting); }

void GpuStartGuard::Skipped() {
  if (phase_ == Phase::kFailed) {
    Store(failures_ >= kMaxFailures ? Phase::kFailed : Phase::kRetry);
  }
}

void GpuStartGuard::Running() {
  if (phase_ == Phase::kStarting) {
    Store(Phase::kRunning);
  }
}

void GpuStartGuard::Failed(std::string_view reason) {
  if (phase_ == Phase::kStarting || phase_ == Phase::kRunning) {
    ++failures_;
    reason_ = reason;
    Store(Phase::kFailed);
  }
}

void GpuStartGuard::Closed() {
  if (phase_ == Phase::kRunning) {
    failures_ = 0;
    Store(Phase::kIdle);
  } else if (phase_ == Phase::kStarting) {
    // Closed before the first picture, by the player: says nothing about the renderer.
    Store(failures_ ? Phase::kRetry : Phase::kIdle);
  }
}

namespace {

std::mutex g_mutex;
std::optional<GpuStartGuard> g_guard;
// The plugin loaded last, which the host uses.
std::string g_plugin;
bool g_skipped = false;

bool IsChosenForThisStart() {
  for (const char* flag : {"gpu_backend", "gpu_plugin"}) {
    const rex::cvar::Source source = rex::cvar::GetFlagSource(flag);
    if ((source == rex::cvar::Source::kCommandLine || source == rex::cvar::Source::kEnvironment) &&
        rex::cvar::GetFlagByName(flag) == kGuardedPlugin) {
      return true;
    }
  }
  return false;
}

// With g_mutex held.
GpuStartGuard* ActiveGuard() {
  return g_guard && g_plugin == kGuardedPlugin && REXCVAR_GET(gpu_start_guard) &&
                 !IsChosenForThisStart()
             ? &*g_guard
             : nullptr;
}

}  // namespace

void SetGpuStartGuardFile(const std::filesystem::path& file, std::string_view build) {
  std::lock_guard lock(g_mutex);
  g_guard.emplace(file, build);
}

bool MayLoadGpuPlugin(std::string_view name) {
  if (name != kGuardedPlugin) {
    return true;
  }
  std::lock_guard lock(g_mutex);
  if (g_guard && REXCVAR_GET(gpu_start_guard) && !IsChosenForThisStart()) {
    if (const auto reason = g_guard->ReasonToSkip()) {
      g_skipped = true;
      REXSYS_WARN("The Native renderer is left out of this start: {}", *reason);
      return false;
    }
  }
  // No Vulkan on this PC at all: said before the plugin is loaded, since its settings would take
  // the values of the settings file with them when it is unloaded again.
  platform::DynamicLibrary vulkan;
  if (!vulkan.Load(platform::lib_names::kVulkanLoader)) {
    REXSYS_WARN("The Native renderer is left out of this start: this PC has no Vulkan ({})",
                platform::lib_names::kVulkanLoader);
    return false;
  }
  return true;
}

void NoteGpuPluginLoaded(std::string_view name) {
  std::lock_guard lock(g_mutex);
  g_plugin = name;
}

void NoteGpuStarting() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Starting();
  } else if (g_guard && g_skipped) {
    g_guard->Skipped();
  }
}

void NoteGpuRunning() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Running();
  }
}

bool NoteGpuFailed(std::string_view reason) {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Failed(reason);
    REXSYS_ERROR("The Native renderer failed: {}. The next start goes without it.", reason);
    return true;
  }
  return false;
}

void NoteGpuClosed() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Closed();
  }
}

}  // namespace rex::system
