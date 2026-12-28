// The start guard of the Native and the Vulkan renderer: when a start goes without the renderer, when
// it is tried again, and which crashes count. Every guard below is one start of the program.

#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <rex/cvar.h>
#include <rex/system/gpu_start_guard.h>

// The games define it.
REXCVAR_DEFINE_STRING(gpu_backend, "any", "Test", "Which renderer the player chose");

using rex::system::GpuFailure;
using rex::system::GpuStartGuard;
using rex::system::CrashPlace;
using rex::system::WhoseCrash;
using rex::system::kProgramModule;

namespace {

struct TempFile {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() / "rex_gpu_start_guard_test" / "state.txt";
  TempFile() { std::filesystem::remove_all(path.parent_path()); }
  ~TempFile() { std::filesystem::remove_all(path.parent_path()); }
};

constexpr bool kAutomatic = false;
constexpr bool kByHand = true;

GpuStartGuard Start(const TempFile& file, const char* build = "build 1") {
  return GpuStartGuard(file.path, build);
}

void FailedStart(const TempFile& file, const char* build = "build 1") {
  GpuStartGuard guard = Start(file, build);
  guard.Starting();
  guard.Failed(GpuFailure::kStart, "no presenter");
}

// Played with it up to the first picture and further.
GpuStartGuard Playing(const TempFile& file, const char* build = "build 1") {
  GpuStartGuard guard = Start(file, build);
  guard.Starting();
  guard.Running();
  return guard;
}

bool Skips(const TempFile& file, bool by_hand = kAutomatic, const char* build = "build 1") {
  return Start(file, build).ReasonToSkip(by_hand).has_value();
}

}  // namespace

TEST_CASE("start guard: a normal session leaves nothing behind", "[gpu_start_guard]") {
  TempFile file;
  CHECK_FALSE(Skips(file));
  CHECK_FALSE(std::filesystem::exists(file.path));
  GpuStartGuard guard = Start(file);
  guard.Starting();
  CHECK(std::filesystem::exists(file.path));
  guard.Running();
  guard.Closed(true);
  CHECK_FALSE(std::filesystem::exists(file.path));
}

TEST_CASE("start guard: Automatic stays off in this build and says so once", "[gpu_start_guard]") {
  TempFile file;
  FailedStart(file);
  // Asking alone (a launcher reading the settings) changes nothing.
  CHECK(Start(file).ReasonToSkip(kAutomatic) == std::string("no presenter"));
  for (int start = 0; start < 5; ++start) {
    GpuStartGuard guard = Start(file);
    CHECK(guard.ReasonToSkip(kAutomatic));
    CHECK(guard.failure() == GpuFailure::kStart);
    guard.Skipped(kAutomatic);
    CHECK(guard.TakeNote() == (start == 0));
  }
  // The next build gets one try; the second failure without a good session between is for good.
  CHECK_FALSE(Skips(file, kAutomatic, "build 2"));
  FailedStart(file, "build 2");
  CHECK(Start(file, "build 2").TakeNote());
  CHECK(Skips(file, kAutomatic, "build 2"));
  CHECK(Skips(file, kAutomatic, "build 3"));
  CHECK_FALSE(Start(file, "build 3").TakeNote());
}

TEST_CASE("start guard: a good session forgets the failures", "[gpu_start_guard]") {
  TempFile file;
  FailedStart(file);
  Playing(file, "build 2").Closed(true);
  CHECK_FALSE(std::filesystem::exists(file.path));
  FailedStart(file, "build 2");
  CHECK_FALSE(Skips(file, kAutomatic, "build 3"));

  // Closed before the first picture, by the player: neither a failure nor a good session.
  {
    GpuStartGuard closed_early = Start(file, "build 3");
    closed_early.Starting();
    closed_early.Closed(false);
  }
  CHECK_FALSE(Skips(file, kAutomatic, "build 3"));
  // Closed after a while of a black window: the renderer's.
  {
    GpuStartGuard black = Start(file, "build 3");
    black.Starting();
    black.Closed(true);
  }
  CHECK(Start(file, "build 3").failure() == GpuFailure::kNoPicture);
  CHECK(Skips(file, kAutomatic, "build 4"));
}

TEST_CASE("start guard: chosen by hand it is left out of one start only", "[gpu_start_guard]") {
  TempFile file;
  FailedStart(file);
  {
    GpuStartGuard guard = Start(file);
    CHECK(guard.ReasonToSkip(kByHand));
    guard.Skipped(kByHand);
    CHECK(guard.TakeNote());
  }
  CHECK_FALSE(Skips(file, kByHand));
  // The program's own choice still knows.
  CHECK(Skips(file, kAutomatic));
  // It fails again: one more start without, so that the settings can be reached.
  FailedStart(file);
  CHECK(Skips(file, kByHand));

  // What happened while playing does not take a chosen renderer away.
  Playing(file).Failed(GpuFailure::kDeviceLost, "lost");
  CHECK_FALSE(Skips(file, kByHand));
  CHECK(Skips(file, kAutomatic));
}

TEST_CASE("start guard: ends without a word", "[gpu_start_guard]") {
  TempFile file;
  // Before the first picture: the renderer's.
  Start(file).Starting();
  CHECK(Start(file).failure() == GpuFailure::kNoPicture);
  CHECK(Skips(file));
  CHECK(Skips(file, kByHand));
  std::filesystem::remove(file.path);

  // While playing: ended from outside, or the PC was switched off.
  Playing(file);
  CHECK_FALSE(Skips(file));
}

TEST_CASE("start guard: one start that stops at its window is forgiven", "[gpu_start_guard]") {
  TempFile file;
  const auto stop_at_window = [&] {
    GpuStartGuard guard = Start(file);
    guard.Starting();
    guard.DeviceWorks();
    guard.Starting();
    guard.WindowOpening();
  };
  stop_at_window();
  // A launcher that reads the settings in between tries the device: that uses nothing up.
  for (int look = 0; look < 3; ++look) {
    CHECK_FALSE(Skips(file));
    CHECK_FALSE(Skips(file, kByHand));
    CHECK_FALSE(Start(file).TakeNote());
    GpuStartGuard guard = Start(file);
    CHECK(guard.forgiven());
    guard.Starting();
    guard.DeviceWorks();
  }
  // The second in a row counts; a renderer chosen by hand is left out once, as before.
  stop_at_window();
  CHECK(Start(file).failure() == GpuFailure::kNoPicture);
  CHECK_FALSE(Start(file).forgiven());
  CHECK(Skips(file));
  CHECK(Skips(file, kByHand));
  std::filesystem::remove(file.path);

  // With the window up it is the renderer's again, also right after a forgiven one.
  stop_at_window();
  {
    GpuStartGuard guard = Start(file);
    guard.Starting();
    guard.WindowOpening();
    guard.WindowReady();
    CHECK_FALSE(guard.forgiven());
  }
  CHECK(Skips(file));
  std::filesystem::remove(file.path);

  // After a good session the next one is the first again.
  stop_at_window();
  {
    GpuStartGuard good = Start(file);
    good.Starting();
    good.WindowOpening();
    good.WindowReady();
    good.Running();
    good.Closed(true);
  }
  CHECK_FALSE(std::filesystem::exists(file.path));
  stop_at_window();
  CHECK_FALSE(Skips(file));
  std::filesystem::remove(file.path);

  // A crash known to be the driver's counts at once, the program's own never.
  for (const CrashPlace place : {CrashPlace::kGraphics, CrashPlace::kProgram}) {
    {
      GpuStartGuard guard = Start(file);
      guard.Starting();
      guard.WindowOpening();
      guard.Crashed(place);
    }
    CHECK(Skips(file) == (place == CrashPlace::kGraphics));
    std::filesystem::remove(file.path);
  }
  // Closed by the player before the window was up.
  {
    GpuStartGuard guard = Start(file);
    guard.Starting();
    guard.WindowOpening();
    guard.Closed(false);
  }
  CHECK_FALSE(std::filesystem::exists(file.path));
}

TEST_CASE("start guard: the graphics card does not answer", "[gpu_start_guard]") {
  TempFile file;
  {
    GpuStartGuard slow = Playing(file);
    slow.Answering(false);
    slow.Answering(true);
  }
  CHECK_FALSE(Skips(file));
  // Ended meanwhile, from outside or with the window's X.
  Playing(file).Answering(false);
  CHECK(Start(file).failure() == GpuFailure::kNoAnswer);
  CHECK(Skips(file));
  CHECK_FALSE(Skips(file, kByHand));
  std::filesystem::remove(file.path);
  {
    GpuStartGuard closed = Playing(file);
    closed.Answering(false);
    closed.Closed(true);
  }
  CHECK(Skips(file));
  std::filesystem::remove(file.path);
  // The driver gives up after all.
  {
    GpuStartGuard lost = Playing(file);
    lost.Answering(false);
    lost.Failed(GpuFailure::kDeviceLost, "lost");
    lost.Answering(true);
  }
  CHECK(Start(file).failure() == GpuFailure::kDeviceLost);
}

TEST_CASE("start guard: a lost device and what follows it count once", "[gpu_start_guard]") {
  TempFile file;
  {
    GpuStartGuard lost = Playing(file);
    lost.Failed(GpuFailure::kDeviceLost, "lost");
    // The program ends with abort(), and the crash handler sees that too.
    lost.Crashed(CrashPlace::kGraphics);
    lost.Closed(true);
  }
  CHECK(Start(file).failure() == GpuFailure::kDeviceLost);
  CHECK(Skips(file));
  CHECK_FALSE(Skips(file, kAutomatic, "build 2"));
}

TEST_CASE("start guard: only crashes in the graphics code count", "[gpu_start_guard]") {
  TempFile file;
  Playing(file).Crashed(CrashPlace::kProgram);
  CHECK_FALSE(Skips(file));
  {
    GpuStartGuard loading = Start(file);
    loading.Starting();
    loading.Crashed(CrashPlace::kProgram);
  }
  CHECK_FALSE(Skips(file));
  // Nobody knows whose: while playing it says nothing, before the first picture it counts.
  Playing(file).Crashed(CrashPlace::kUnknown);
  CHECK_FALSE(Skips(file));
  {
    GpuStartGuard loading = Start(file);
    loading.Starting();
    loading.Crashed(CrashPlace::kUnknown);
  }
  CHECK(Start(file).failure() == GpuFailure::kNoPicture);
  CHECK(Skips(file));
  std::filesystem::remove(file.path);
  Playing(file).Crashed(CrashPlace::kGraphics);
  CHECK(Start(file).failure() == GpuFailure::kCrash);
  CHECK(Skips(file));
}

TEST_CASE("start guard: a PC that can't is looked at again every time", "[gpu_start_guard]") {
  TempFile file;
  for (int start = 0; start < 3; ++start) {
    GpuStartGuard guard = Start(file);
    CHECK_FALSE(guard.ReasonToSkip(kAutomatic));
    guard.Starting();
    guard.Unable(GpuFailure::kNoDevice, "no device");
    CHECK(guard.TakeNote() == (start == 0));
  }
  // A new driver: it works, and a later failure is told again.
  {
    GpuStartGuard guard = Start(file);
    guard.Starting();
    guard.DeviceWorks();
    CHECK_FALSE(std::filesystem::exists(file.path));
  }
  // The driver crashes when it is tried.
  Start(file).Starting();
  CHECK(Skips(file));
  CHECK(Start(file).TakeNote());
}

TEST_CASE("start guard: trying the device forgets no failure", "[gpu_start_guard]") {
  TempFile file;
  FailedStart(file);
  {
    GpuStartGuard guard = Start(file, "build 2");
    guard.Starting();
    guard.DeviceWorks();
  }
  FailedStart(file, "build 2");
  CHECK(Skips(file, kAutomatic, "build 3"));
}

TEST_CASE("start guard: a broken file and one of an older build", "[gpu_start_guard]") {
  TempFile file;
  std::filesystem::create_directories(file.path.parent_path());
  for (const char* text : {"something else", "", "v2 failed", "v2 failed 1 99 0 0 0 build-1 x",
                           "v2 nonsense 1 3 0 0 0 build-1 x", "failed 1 build-1 no device"}) {
    std::ofstream(file.path, std::ios::trunc) << text;
    CHECK_FALSE(Skips(file));
  }
}

namespace {

// Starts of a program with gpu_backend = vulkan in its settings file, through the functions the
// plugin loader and ReXApp call. A start nothing is done with ended without a word before a picture.
struct VulkanChosen {
  TempFile file;
  const std::filesystem::path folder = file.path.parent_path();
  const std::filesystem::path state = folder / "vulkan_renderer.txt";
  bool has_direct3d12 = true;
  int asked = 0;

  VulkanChosen() {
    rex::cvar::SetFlagByName("gpu_backend", "vulkan");
    Guarded(true);
  }
  ~VulkanChosen() {
    Guarded(false);
    rex::cvar::ResetToDefault("gpu_backend");
    rex::system::SetGpuStartGuardFolder(folder, "build 1");
  }
  void Guarded(bool on) {
    rex::system::SetGpuDirect3D12Check(on ? std::function<bool()>([this] {
      ++asked;
      return has_direct3d12;
    })
                                          : std::function<bool()>());
  }
  // The backend it runs on.
  std::string Load() {
    rex::system::SetGpuStartGuardFolder(folder, "build 1");
    const std::string backend(rex::system::GpuBackendForThisStart("xenos", "vulkan"));
    rex::system::NoteGpuPluginLoaded("xenos", backend);
    return backend;
  }
  std::string Start() {
    const std::string backend = Load();
    rex::system::NoteGpuStarting();
    rex::system::NoteGpuWindowOpening();
    rex::system::NoteGpuWindowReady();
    return backend;
  }
};

}  // namespace

TEST_CASE("start guard: Vulkan is left out of the one start after one without a picture",
          "[gpu_start_guard]") {
  VulkanChosen program;
  CHECK(program.Start() == "vulkan");
  CHECK(program.asked == 0);
  for (int round = 0; round < 2; ++round) {
    CHECK(program.Start() == "d3d12");
    CHECK(program.asked == round + 1);
    const auto fallback = rex::system::GetGpuFallback();
    CHECK(fallback.has_value());
    CHECK((fallback && fallback->renderer == rex::system::GuardedRenderer::kVulkan));
    CHECK((fallback && fallback->by_hand));
    CHECK(rex::system::TakeGpuFallbackNote());
    CHECK_FALSE(rex::system::TakeGpuFallbackNote());
    CHECK(rex::cvar::GetFlagByName("gpu_backend") == "vulkan");
    // Whatever happens to Direct3D 12 is not Vulkan's.
    CHECK_FALSE(rex::system::NoteGpuFailed(GpuFailure::kStart, "Direct3D 12 failed"));
    // The next one is Vulkan again, and it fails again.
    CHECK(program.Start() == "vulkan");
    CHECK_FALSE(rex::system::GetGpuFallback().has_value());
  }
  // A failure that says so counts like one without a word.
  CHECK(program.Start() == "d3d12");
  CHECK(program.Start() == "vulkan");
  CHECK(rex::system::NoteGpuFailed(GpuFailure::kStart, "no device"));
  CHECK(program.Start() == "d3d12");
  CHECK(rex::system::GetGpuFallback()->reason == "no device");
  // A good session forgets them.
  CHECK(program.Start() == "vulkan");
  rex::system::NoteGpuRunning();
  rex::system::NoteGpuClosed();
  CHECK_FALSE(std::filesystem::exists(program.state));
  CHECK(program.Start() == "vulkan");
}

TEST_CASE("start guard: Vulkan stays after a start that showed a picture", "[gpu_start_guard]") {
  VulkanChosen program;
  program.Start();
  rex::system::NoteGpuRunning();
  CHECK(program.Start() == "vulkan");
  rex::system::NoteGpuRunning();
  rex::system::NoteGpuFailed(GpuFailure::kDeviceLost, "lost");
  CHECK(program.Start() == "vulkan");
}

TEST_CASE("start guard: Vulkan stays where Direct3D 12 can't run", "[gpu_start_guard]") {
  VulkanChosen program;
  program.has_direct3d12 = false;
  for (int start = 0; start < 4; ++start) {
    CHECK(program.Start() == "vulkan");
    CHECK_FALSE(rex::system::GetGpuFallback().has_value());
    CHECK_FALSE(rex::system::TakeGpuFallbackNote());
  }
  CHECK(program.asked > 0);
}

TEST_CASE("start guard: a Direct3D 12 driver that crashes when tried gets one try",
          "[gpu_start_guard]") {
  VulkanChosen program;
  program.Start();
  // The program is gone inside Load, before NoteGpuStarting.
  CHECK(program.Load() == "d3d12");
  CHECK(program.Load() == "vulkan");
}

TEST_CASE("start guard: Vulkan is not guarded on Linux or when a test names it",
          "[gpu_start_guard]") {
  VulkanChosen program;
  program.Guarded(false);
  for (int start = 0; start < 3; ++start) {
    CHECK(program.Start() == "vulkan");
    CHECK_FALSE(rex::system::NoteGpuFailed(GpuFailure::kStart, "no device"));
    CHECK_FALSE(std::filesystem::exists(program.state));
  }
  program.Guarded(true);
  program.Start();
  // A launcher that reads the settings in between uses nothing up.
  program.Guarded(false);
  CHECK(program.Load() == "vulkan");
  program.Guarded(true);
  // On the command line it is used as it is, the failure stays known.
  rex::cvar::SetFlagFromCommandLine("gpu_backend", "vulkan");
  CHECK(program.Start() == "vulkan");
  CHECK(program.Start() == "vulkan");
  CHECK(program.asked == 0);
  rex::cvar::ResetToDefault("gpu_backend");
  rex::cvar::SetFlagByName("gpu_backend", "vulkan");
  CHECK(program.Start() == "d3d12");
}

TEST_CASE("start guard: Native and Vulkan each remember their own failures", "[gpu_start_guard]") {
  VulkanChosen program;
  const std::filesystem::path native = program.folder / "native_renderer.txt";
  // Vulkan's failure leaves no trace for Native.
  program.Start();
  CHECK(std::filesystem::exists(program.state));
  CHECK_FALSE(std::filesystem::exists(native));
  std::filesystem::remove(program.state);
  // A file an earlier version wrote for Native: read as before, and nothing to Vulkan.
  std::ofstream(native) << "v2 failed 1 3 1 0 0 build-1 no presenter";
  CHECK(program.Start() == "vulkan");
  rex::system::NoteGpuRunning();
  rex::system::NoteGpuClosed();
  CHECK(std::filesystem::exists(native));
  rex::cvar::SetFlagByName("gpu_backend", "native");
  rex::system::SetGpuStartGuardFolder(program.folder, "build 1");
  CHECK_FALSE(rex::system::MayLoadGpuPlugin("native"));
  const auto fallback = rex::system::GetGpuFallback();
  CHECK((fallback && fallback->renderer == rex::system::GuardedRenderer::kNative));
  CHECK((fallback && fallback->reason == "no presenter"));
}

TEST_CASE("start guard: whose crash it is", "[gpu_start_guard]") {
  const std::string program(kProgramModule);
  const auto graphics = [](std::vector<std::string> modules) {
    return WhoseCrash(modules) == CrashPlace::kGraphics;
  };
  const auto place = [](std::vector<std::string> modules) { return WhoseCrash(modules); };
  // In the plugin, in the driver called by it, on a thread of the driver's own, and in an overlay's
  // hook on the way to the driver.
  CHECK(graphics({"rexgpu-native.dll", "rexruntime.dll", "KERNEL32.DLL", "ntdll.dll"}));
  CHECK(
      graphics({"ntdll.dll", "ucrtbase.dll", "amdvlk64.dll", "vulkan-1.dll", "rexgpu-native.dll"}));
  CHECK(graphics({"nvoglv64.dll", "KERNEL32.DLL", "ntdll.dll"}));
  CHECK(graphics({"someoverlay.dll", "vulkan-1.dll", "rexruntime.dll", program}));
  CHECK(graphics({"libc.so.6", "libvulkan_radeon.so", "librexgpu-native.so"}));
  // An abort in the runtime that the plugin asked for.
  CHECK(graphics({"ucrtbase.dll", "rexruntime.dll", "rexgpu-native.dll"}));
  // The game's code, also when the renderer's thread called it (an interrupt), and the menus.
  CHECK(place({program, "rexruntime.dll", "KERNEL32.DLL"}) == CrashPlace::kProgram);
  CHECK(place({"ntdll.dll", "ucrtbase.dll", "rexruntime.dll", program}) == CrashPlace::kProgram);
  CHECK(place({program, "rexgpu-native.dll", "rexruntime.dll"}) == CrashPlace::kProgram);
  // An overlay at the first present, on the window's thread, and chains that say nothing.
  CHECK(place({"someoverlay.dll", "rexruntime.dll", program}) == CrashPlace::kUnknown);
  CHECK(place({"ntdll.dll", "KERNEL32.DLL"}) == CrashPlace::kUnknown);
  CHECK(place({}) == CrashPlace::kUnknown);
}
