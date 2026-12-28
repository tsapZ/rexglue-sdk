/**
 * @file        system/gpu_start_guard.h
 * @brief       Starts without the Native or the Vulkan renderer after it failed
 *
 * @remarks     The Native renderer needs a Vulkan driver that works. LoadGpuPlugin("native") gives
 *              nothing, and the host loads the renderer it falls back to:
 *              - in the same start, when the PC has no Vulkan or no device can be made
 *                (nothing is remembered but that the player was told; the next start looks again);
 *              - in the next start, when the renderer could not start, showed no picture, lost
 *                the graphics device, or the game ended while the graphics card did not answer or
 *                by a crash in the graphics code (WhoseCrash), or the player closed a window that
 *                stayed without a picture.
 *              A crash elsewhere, a game ended from outside or a PC that was switched off during
 *              play changes nothing. A start that stopped while its window was opened is
 *              forgiven once: that part is the window system's and the same for every Vulkan
 *              renderer, so the next start tries this one again. The second in a row counts.
 *
 *              Who chose the renderer decides how long that lasts. If the program did (its
 *              "Automatic"): until the next build, and after a second failure without a good
 *              session in between for good. If the player did (gpu_backend or gpu_plugin says
 *              native): Native stays, but for one start after one that showed no picture, so that
 *              the player can get at the settings. A session that ends in the normal way forgets
 *              the failures.
 *
 *              The Vulkan renderer (rexgpu-xenos on Vulkan) is guarded where Direct3D 12 can run
 *              in its place, so not on Linux: a driver that crashes at its first pipelines did so
 *              at every start (Core of Light #316, an Intel HD Graphics 520). It is always chosen
 *              by hand: LoadGpuPlugin takes Direct3D 12 for the one start after a start without a
 *              picture. Not when the PC can't do Direct3D 12: then nothing is better than before.
 *              Each of the two renderers has a file of its own, so neither pays for the other.
 *
 *              A renderer named on the command line (or in the environment) is used as it is, so a
 *              test never measures another one. gpu_start_guard = false turns all this off.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <string_view>

namespace rex::system {

enum class GpuFailure : uint8_t {
  kNone,
  kNoVulkan,    // no Vulkan loader on this PC
  kNoDevice,    // no Vulkan device that can do it
  kStart,       // the renderer's own setup failed
  kNoPicture,   // the start ended without a word before it showed a picture
  kDeviceLost,  // the driver restarted, was updated or gave up on a command
  kNoAnswer,    // ended while the graphics card had not answered for seconds
  kCrash,       // a crash in the renderer or the driver
};

enum class GuardedRenderer : uint8_t {
  kNative,  // rexgpu-native
  kVulkan,  // rexgpu-xenos on Vulkan, with Direct3D 12 to run in its place
};

// Where a crash came from, by WhoseCrash.
enum class CrashPlace : uint8_t { kProgram, kGraphics, kUnknown };

// What a small text file remembers from one start to the next. Not thread-safe.
class GpuStartGuard {
 public:
  // `build` names the program's build.
  GpuStartGuard(std::filesystem::path file, std::string_view build);

  // Why this start should do without the renderer; nothing if it may be used. `by_hand`: the
  // player chose the renderer, not the program.
  std::optional<std::string> ReasonToSkip(bool by_hand) const;

  // The renderer is about to start.
  void Starting();
  // After Starting: only the device was tried, and it works.
  void DeviceWorks();
  // After Starting: the window is opened and connected to the graphics card; and it is up.
  void WindowOpening();
  void WindowReady();
  // This start does without the renderer, as ReasonToSkip said.
  void Skipped(bool by_hand);
  // It can't run on this PC as it is now; this start goes on without it.
  void Unable(GpuFailure failure, std::string_view reason);
  // It shows frames.
  void Running();
  // The graphics card has not answered for seconds, or answers again.
  void Answering(bool answers);
  void Failed(GpuFailure failure, std::string_view reason);
  // The program crashed.
  void Crashed(CrashPlace place);
  // The program ends in the normal way. `waited`: the game itself ran long enough to show a
  // picture (NoteGpuGameLaunched).
  void Closed(bool waited);

  GpuFailure failure() const { return failure_; }
  const std::string& reason() const { return reason_; }
  // The last start stopped while its window was opened, and this one tries the renderer again.
  bool forgiven() const { return forgiven_; }
  // True once after a failure, for telling the player.
  bool TakeNote();

 private:
  // kWindowAgain: opening the window, after a start that stopped there.
  enum class Phase {
    kIdle,
    kStarting,
    kRunning,
    kNoAnswer,
    kFailed,
    kUnable,
    kWindow,
    kWindowAgain
  };
  static constexpr const char* kPhaseNames[] = {"idle",   "starting", "running", "waiting",
                                                "failed", "unable",   "window",  "window-again"};
  // Without a good session in between; then builds don't matter any more.
  static constexpr uint32_t kMaxFailures = 2;
  // Started, and no picture yet.
  static constexpr bool IsStarting(Phase phase) {
    return phase == Phase::kStarting || phase == Phase::kWindow || phase == Phase::kWindowAgain;
  }
  void Load();
  void Store(Phase phase);
  void Count(GpuFailure failure, std::string_view reason, bool at_start);

  std::filesystem::path file_;
  std::string build_;
  std::string reason_;
  Phase phase_ = Phase::kIdle;
  Phase phase_before_ = Phase::kIdle;  // before Starting or Answering(false)
  GpuFailure failure_ = GpuFailure::kNone;
  uint32_t failures_ = 0;
  bool at_start_ = false;          // the last failure came before the first picture
  bool told_ = false;              // the player knows about it
  bool forgiven_ = false;          // the last start stopped while its window was opened
  bool skipped_for_hand_ = false;  // the one start a renderer chosen by hand is left out of is over
};

// The program itself (with the recompiled code) in a call chain for WhoseCrash.
inline constexpr std::string_view kProgramModule = "<program>";

// Whether a crash belongs to the Native renderer or its driver, from the files its call chain goes
// through, innermost first (names without folders). The first one that says something decides:
// the program's own code, no; the renderer's plugin, the Vulkan loader or a Vulkan driver, yes. The
// system's libraries and the runtime in between say nothing: they are called from both. A file of
// someone else (an overlay) in front of the program's code, or a chain without either, is unknown:
// an overlay that hooks Vulkan may crash with this renderer only. Before the first picture that
// counts like a start that ended without a word.
CrashPlace WhoseCrash(std::span<const std::string> modules);

// The program's guards, one for each GuardedRenderer. Without SetGpuStartGuardFolder, or for any
// other renderer, the Note functions do nothing. They may be called from any thread.
// The files are native_renderer.txt and vulkan_renderer.txt.
void SetGpuStartGuardFolder(const std::filesystem::path& folder, std::string_view build);
// Tries whether a device for the Native renderer can be made, before its plugin is loaded. None:
// not tried (a start that only writes the settings for a launcher).
void SetGpuDeviceCheck(std::function<bool()> check);
// Tries whether Direct3D 12 can run in the Vulkan renderer's place, asked only when that one is to
// be left out. None: the Vulkan renderer is not guarded (Linux, or a start that only writes the
// settings for a launcher).
void SetGpuDirect3D12Check(std::function<bool()> check);
// Before the graphics system the host chose sets up its presentation.
void NoteGpuStarting();
// The window is opened and connected to the presenter; it is up.
void NoteGpuWindowOpening();
void NoteGpuWindowReady();
// The game itself begins (a setup window may have been open before).
void NoteGpuGameLaunched();
void NoteGpuRunning();
void NoteGpuAnswering(bool answers);
// True if this ends the start: the renderer's failure is remembered.
bool NoteGpuFailed(GpuFailure failure, std::string_view reason);
// From the program's crash handler, with the crashing thread's call chain (WhoseCrash). Only
// the first crash counts: others follow from it.
void NoteGpuCrash(std::span<const std::string> modules);
void NoteGpuClosed();

// When this start does without a guarded renderer although it was asked for.
struct GpuFallback {
  GuardedRenderer renderer = GuardedRenderer::kNative;
  GpuFailure failure = GpuFailure::kNone;
  bool by_hand = false;
  std::string reason;  // for the log and reports, English
};
std::optional<GpuFallback> GetGpuFallback();
// True once: this start has a fallback the player was not told about yet.
bool TakeGpuFallbackNote();

// What the message box says when the renderer could not start and the program has to end, in the
// player's language. Without it, German when user_language says so, else English.
void SetGpuStartFailedText(std::function<std::string()> text);
std::string GetGpuStartFailedText();

// For LoadGpuPlugin: whether this plugin may be loaded in this start (if not, the log says why), and
// which one was.
bool MayLoadGpuPlugin(std::string_view name);
// The backend the plugin gets in this start: `backend`, or "d3d12" when the Vulkan renderer is left
// out.
std::string_view GpuBackendForThisStart(std::string_view name, std::string_view backend);
void NoteGpuPluginLoaded(std::string_view name, std::string_view backend);

// native_fail_test: the fault a test asked for if it is `kind`, with the frame it comes at.
std::optional<uint32_t> GpuFailTestFrame(std::string_view kind);

}  // namespace rex::system
