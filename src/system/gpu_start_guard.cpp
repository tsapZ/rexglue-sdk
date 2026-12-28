#include <rex/system/gpu_start_guard.h>

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <mutex>
#include <system_error>
#include <utility>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/platform/dynlib.h>

// On by default: without it a PC whose Vulkan driver fails at every start could not play until the
// player finds the renderer setting. It only ever skips the Native renderer, never another one.
REXCVAR_DEFINE_BOOL(
    gpu_start_guard, true, "GPU",
    "Start without the Native renderer after it failed to start, crashed or lost the "
    "graphics device");

// Tests of the guard without harming the driver or the PC: each fault is only made up on our side.
REXCVAR_DEFINE_STRING(
    native_fail_test, "", "GPU/Native",
    "Only for tests: a fault the Native renderer makes up. device and presenter: "
    "at the start; window: the start hangs for 12 seconds while its window opens and "
    "ends without a word; lost:N, crash:N, hang:N and slow:N: at frame N the graphics "
    "device is lost, the renderer crashes, stops for good or stops for 15 seconds")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

namespace rex::system {
namespace {

constexpr std::string_view kGuardedPlugin = "native";
constexpr std::string_view kFileVersion = "v2";
// The first pictures come within seconds of the game's launch; someone who closes the window after
// this long without them had a black one.
constexpr std::chrono::seconds kPictureWait{30};

}  // namespace

GpuStartGuard::GpuStartGuard(std::filesystem::path file, std::string_view build)
    : file_(std::move(file)), build_(build) {
  // One word in the file.
  std::replace(build_.begin(), build_.end(), ' ', '-');
  Load();
}

void GpuStartGuard::Load() {
  // "v2 <phase> <failures> <failure> <at start> <told> <skipped> <build> <reason>"; anything else
  // counts as no file.
  std::ifstream in(file_);
  std::string version, phase, build, reason;
  uint32_t failures = 0, failure = 0;
  bool at_start = false, told = false, skipped = false;
  if (!in ||
      !(in >> version >> phase >> failures >> failure >> at_start >> told >> skipped >> build) ||
      version != kFileVersion || failure > uint32_t(GpuFailure::kCrash)) {
    return;
  }
  const auto name = std::find(std::begin(kPhaseNames), std::end(kPhaseNames), phase);
  if (name == std::end(kPhaseNames)) {
    return;
  }
  std::getline(in >> std::ws, reason_);
  phase_ = Phase(name - std::begin(kPhaseNames));
  failures_ = failures;
  failure_ = GpuFailure(failure);
  at_start_ = at_start;
  told_ = told;
  skipped_for_hand_ = skipped;
  switch (phase_) {
    case Phase::kStarting:
      // The last start ended without a word: a crash in the driver, or a hang the player ended.
      Count(GpuFailure::kNoPicture, "the last start with it ended before it showed a picture",
            true);
      break;
    case Phase::kWindow:
      // It stopped before the game or a pipeline of this renderer was there, in code that every
      // Vulkan renderer runs. Counted, the next start ran on the slower one although a new start
      // is all it takes (Adreno under Wine, Core of Light #275).
      forgiven_ = true;
      phase_ = Phase::kIdle;
      break;
    case Phase::kWindowAgain:
      Count(GpuFailure::kNoPicture, "the last two starts with it stopped while the window opened",
            true);
      break;
    case Phase::kNoAnswer:
      Count(GpuFailure::kNoAnswer, "the game ended while the graphics card did not answer",
            at_start_);
      break;
    case Phase::kRunning:
      // Ended from outside, switched off, or crashed elsewhere: says nothing about the renderer.
      phase_ = Phase::kIdle;
      break;
    default:
      break;
  }
  if (phase_ == Phase::kFailed && build != build_ && failures_ < kMaxFailures) {
    phase_ = Phase::kIdle;
  }
}

void GpuStartGuard::Count(GpuFailure failure, std::string_view reason, bool at_start) {
  ++failures_;
  failure_ = failure;
  reason_ = reason;
  at_start_ = at_start;
  told_ = false;
  skipped_for_hand_ = false;
  phase_ = Phase::kFailed;
}

void GpuStartGuard::Store(Phase phase) {
  phase_ = phase;
  std::error_code ec;
  if (phase == Phase::kIdle && failures_ == 0) {
    std::filesystem::remove(file_, ec);
    return;
  }
  std::filesystem::create_directories(file_.parent_path(), ec);
  std::ofstream out(file_, std::ios::trunc);
  out << kFileVersion << ' ' << kPhaseNames[size_t(phase)] << ' ' << failures_ << ' '
      << uint32_t(failure_) << ' ' << at_start_ << ' ' << told_ << ' ' << skipped_for_hand_ << ' '
      << build_ << ' ' << reason_ << '\n';
}

std::optional<std::string> GpuStartGuard::ReasonToSkip(bool by_hand) const {
  if (phase_ != Phase::kFailed || (by_hand && (!at_start_ || skipped_for_hand_))) {
    return std::nullopt;
  }
  return reason_;
}

void GpuStartGuard::Starting() {
  if (phase_ != Phase::kStarting) {
    phase_before_ = phase_;
  }
  Store(Phase::kStarting);
}

void GpuStartGuard::DeviceWorks() {
  if (phase_ == Phase::kStarting) {
    // A launcher that reads the settings gets here too, and no further: what was forgiven stays in
    // the file. "unable" is over with this.
    Store(forgiven_                         ? Phase::kWindow
          : phase_before_ == Phase::kUnable ? Phase::kIdle
                                            : phase_before_);
  }
}

void GpuStartGuard::WindowOpening() {
  if (phase_ == Phase::kStarting) {
    Store(forgiven_ ? Phase::kWindowAgain : Phase::kWindow);
  }
}

void GpuStartGuard::WindowReady() {
  if (phase_ == Phase::kWindow || phase_ == Phase::kWindowAgain) {
    forgiven_ = false;
    Store(Phase::kStarting);
  }
}

void GpuStartGuard::Skipped(bool by_hand) {
  if (phase_ == Phase::kFailed) {
    skipped_for_hand_ |= by_hand;
    Store(Phase::kFailed);
  }
}

void GpuStartGuard::Unable(GpuFailure failure, std::string_view reason) {
  const Phase before = phase_ == Phase::kStarting ? phase_before_ : phase_;
  if (before != Phase::kUnable || failure_ != failure) {
    told_ = false;
  }
  failure_ = failure;
  reason_ = reason;
  Store(Phase::kUnable);
}

void GpuStartGuard::Running() {
  if (phase_ == Phase::kStarting) {
    Store(Phase::kRunning);
  }
}

void GpuStartGuard::Answering(bool answers) {
  if (!answers && (phase_ == Phase::kStarting || phase_ == Phase::kRunning)) {
    at_start_ = phase_ == Phase::kStarting;
    phase_before_ = phase_;
    Store(Phase::kNoAnswer);
  } else if (answers && phase_ == Phase::kNoAnswer) {
    Store(phase_before_);
  }
}

void GpuStartGuard::Failed(GpuFailure failure, std::string_view reason) {
  const Phase phase = phase_ == Phase::kNoAnswer ? phase_before_ : phase_;
  if (IsStarting(phase) || phase == Phase::kRunning) {
    Count(failure, reason, IsStarting(phase));
    Store(Phase::kFailed);
  }
}

void GpuStartGuard::Crashed(CrashPlace place) {
  if (place == CrashPlace::kGraphics) {
    Failed(GpuFailure::kCrash, "the game crashed in the graphics code");
  } else if (place == CrashPlace::kProgram &&
             (IsStarting(phase_) || phase_ == Phase::kNoAnswer)) {
    // It would look like a start without a picture. An unknown place stays one.
    Store(Phase::kIdle);
  }
}

void GpuStartGuard::Closed(bool waited) {
  // Closed while the graphics card did not answer: the player gave up on it, that counts.
  if (phase_ == Phase::kRunning) {
    failures_ = 0;
    Store(Phase::kIdle);
  } else if (IsStarting(phase_) && waited) {
    Failed(GpuFailure::kNoPicture, "the window stayed without a picture until it was closed");
  } else if (IsStarting(phase_)) {
    // Closed right away, by the player: says nothing about the renderer.
    Store(Phase::kIdle);
  }
}

bool GpuStartGuard::TakeNote() {
  if (told_ || (phase_ != Phase::kFailed && phase_ != Phase::kUnable)) {
    return false;
  }
  told_ = true;
  Store(phase_);
  return true;
}

CrashPlace WhoseCrash(std::span<const std::string> modules) {
  // Vulkan drivers by the names their files begin with: AMD, Nvidia (and its shader compiler),
  // Intel (the same), Mesa and SwiftShader.
  constexpr std::string_view kGraphics[] = {
      "rexgpu-native", "librexgpu-native", "vulkan-1",  "libvulkan",
      "amdvlk",        "nvoglv",           "nvgpucomp", "igvk",
      "igc",           "libnvidia",        "libglx_nv", "vk_swiftshader"};
  // Called from everywhere: Windows' and Linux' own, the C and C++ runtimes, ours.
  constexpr std::string_view kNeutral[] = {
      "ntdll",     "kernel32", "kernelbase", "ucrtbase", "vcruntime", "msvcp",  "msvcrt",
      "user32",    "win32u",   "gdi32",      "combase",  "rpcrt4",    "sechost", "dxgi",
      "rexruntime", "librexruntime", "rexgpu", "librexgpu", "sdl", "libsdl", "libc.",
      "libm.",     "libstdc++", "libgcc",   "libpthread", "ld-linux", "linux-vdso"};
  bool foreign = false;
  for (const std::string& module : modules) {
    if (module == kProgramModule) {
      return foreign ? CrashPlace::kUnknown : CrashPlace::kProgram;
    }
    std::string name = module;
    std::transform(name.begin(), name.end(), name.begin(),
                   [](unsigned char c) { return char(std::tolower(c)); });
    for (std::string_view graphics : kGraphics) {
      if (name.starts_with(graphics)) {
        return CrashPlace::kGraphics;
      }
    }
    foreign |= std::none_of(std::begin(kNeutral), std::end(kNeutral), [&](std::string_view own) {
      return name.starts_with(own);
    });
  }
  return CrashPlace::kUnknown;
}

namespace {

std::mutex g_mutex;
std::optional<GpuStartGuard> g_guard;
std::function<bool()> g_device_check;
std::function<std::string()> g_start_failed_text;
// The plugin loaded last, which the host uses.
std::string g_plugin;
// Native was asked for and left out of this start.
std::optional<GpuFallback> g_fallback;
bool g_crashed = false;
std::optional<std::chrono::steady_clock::time_point> g_launched;

// With g_mutex held. The program's "Automatic" asks for the plugin without these settings saying
// so.
bool IsChosenByHand() {
  return rex::cvar::GetFlagByName("gpu_backend") == kGuardedPlugin ||
         rex::cvar::GetFlagByName("gpu_plugin") == kGuardedPlugin;
}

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

bool IsGuarding() {
  return g_guard && REXCVAR_GET(gpu_start_guard) && !IsChosenForThisStart();
}

GpuStartGuard* ActiveGuard() {
  return IsGuarding() && g_plugin == kGuardedPlugin ? &*g_guard : nullptr;
}

// With g_mutex held. Says so in the log; false for MayLoadGpuPlugin.
bool LeaveOut(GpuFailure failure, std::string reason) {
  REXSYS_WARN("The Native renderer is left out of this start: {}", reason);
  g_fallback = GpuFallback{failure, IsChosenByHand(), std::move(reason)};
  return false;
}

}  // namespace

void SetGpuStartGuardFile(const std::filesystem::path& file, std::string_view build) {
  std::lock_guard lock(g_mutex);
  g_guard.emplace(file, build);
}

void SetGpuDeviceCheck(std::function<bool()> check) {
  std::lock_guard lock(g_mutex);
  g_device_check = std::move(check);
}

bool MayLoadGpuPlugin(std::string_view name) {
  if (name != kGuardedPlugin) {
    return true;
  }
  std::lock_guard lock(g_mutex);
  g_fallback.reset();
  const bool guarding = IsGuarding();
  if (guarding) {
    if (const auto reason = g_guard->ReasonToSkip(IsChosenByHand())) {
      return LeaveOut(g_guard->failure(), *reason);
    }
  }
  // What this PC can't do at all is found before the plugin is loaded, since its settings would
  // take the values of the settings file with them when it is unloaded again. So the other renderer
  // can run in this very start.
  const auto unable = [&](GpuFailure failure, std::string_view reason) {
    if (guarding && g_device_check) {
      g_guard->Unable(failure, reason);
    }
    return LeaveOut(failure, std::string(reason));
  };
  platform::DynamicLibrary vulkan;
  if (!vulkan.Load(platform::lib_names::kVulkanLoader)) {
    return unable(GpuFailure::kNoVulkan, "this PC has no Vulkan");
  }
  if (guarding && g_device_check) {
    // Written down first: a driver that crashes here would do it at every start.
    g_guard->Starting();
    if (GpuFailTestFrame("device") || !g_device_check()) {
      return unable(GpuFailure::kNoDevice, "no Vulkan device for it could be made");
    }
    g_guard->DeviceWorks();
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
  } else if (g_fallback && IsGuarding()) {
    g_guard->Skipped(g_fallback->by_hand);
  }
}

void NoteGpuWindowOpening() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    if (guard->forgiven()) {
      REXSYS_WARN(
          "The last start stopped while its window was opened: the Native renderer gets one more "
          "try");
    }
    guard->WindowOpening();
  }
}

void NoteGpuWindowReady() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->WindowReady();
  }
}

void NoteGpuGameLaunched() {
  std::lock_guard lock(g_mutex);
  g_launched = std::chrono::steady_clock::now();
}

void NoteGpuRunning() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Running();
  }
}

void NoteGpuAnswering(bool answers) {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Answering(answers);
  }
}

bool NoteGpuFailed(GpuFailure failure, std::string_view reason) {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Failed(failure, reason);
    REXSYS_ERROR("The Native renderer failed: {}", reason);
    return true;
  }
  return false;
}

void NoteGpuCrash(std::span<const std::string> modules) {
  // The crashing thread may be the one that holds it.
  std::unique_lock lock(g_mutex, std::try_to_lock);
  if (!lock || std::exchange(g_crashed, true)) {
    return;
  }
  if (GpuStartGuard* const guard = ActiveGuard()) {
    const CrashPlace place = WhoseCrash(modules);
    guard->Crashed(place);
    REXSYS_ERROR("The crash was {} the Native renderer or its driver",
                 place == CrashPlace::kGraphics  ? "in"
                 : place == CrashPlace::kProgram ? "not in"
                                                 : "maybe in");
  }
}

void NoteGpuClosed() {
  std::lock_guard lock(g_mutex);
  if (GpuStartGuard* const guard = ActiveGuard()) {
    guard->Closed(g_launched && std::chrono::steady_clock::now() - *g_launched > kPictureWait);
  }
}

std::optional<GpuFallback> GetGpuFallback() {
  std::lock_guard lock(g_mutex);
  return g_fallback;
}

bool TakeGpuFallbackNote() {
  std::lock_guard lock(g_mutex);
  return g_fallback && IsGuarding() && g_guard->TakeNote();
}

void SetGpuStartFailedText(std::function<std::string()> text) {
  std::lock_guard lock(g_mutex);
  g_start_failed_text = std::move(text);
}

std::string GetGpuStartFailedText() {
  std::unique_lock lock(g_mutex);
  const auto text = g_start_failed_text;
  lock.unlock();
  if (text) {
    return text();
  }
  if (rex::cvar::GetFlagByName("user_language") == "3") {  // XLanguage::kGerman, set by the game
    return "Der Renderer \"Native\" (Vulkan) konnte auf diesem PC nicht starten. Starte das Spiel "
           "noch einmal: Dann nimmt es den normalen Renderer.";
  }
  return "The Native renderer (Vulkan) could not start on this PC. Start the game again: it uses "
         "the standard renderer then.";
}

std::optional<uint32_t> GpuFailTestFrame(std::string_view kind) {
  const std::string value = REXCVAR_GET(native_fail_test);
  const size_t colon = value.find(':');
  if (value.empty() || std::string_view(value).substr(0, colon) != kind) {
    return std::nullopt;
  }
  return colon == std::string::npos
             ? 0
             : uint32_t(std::strtoul(value.c_str() + colon + 1, nullptr, 10));
}

}  // namespace rex::system
