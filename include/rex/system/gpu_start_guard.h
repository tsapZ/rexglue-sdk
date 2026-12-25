/**
 * @file        system/gpu_start_guard.h
 * @brief       Starts without the Native renderer after it failed
 *
 * @remarks     The Native renderer needs a Vulkan driver that works. When it couldn't start, lost
 *              the graphics device, or the game ended before it showed a picture, the next start
 *              does without it: LoadGpuPlugin("native") gives nothing, and the host loads the
 *              renderer it falls back to. After that one start Native gets another try; a second
 *              failure in a row keeps it off until the next build. A session that ends in the
 *              normal way forgets the failures.
 *
 *              A renderer named on the command line (or in the environment) is used as it is, so a
 *              test never measures another one. gpu_start_guard = false turns all this off.
 */

#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace rex::system {

// What a small text file remembers from one start to the next. Not thread-safe.
class GpuStartGuard {
 public:
  // `build` names the program's build: failures of another one don't count.
  GpuStartGuard(std::filesystem::path file, std::string_view build);

  // Why this start should do without the renderer; nothing if it may be used.
  std::optional<std::string> ReasonToSkip() const;

  // The renderer is about to start.
  void Starting();
  // This start does without the renderer, as ReasonToSkip said.
  void Skipped();
  // It shows frames.
  void Running();
  void Failed(std::string_view reason);
  // The program ends in the normal way.
  void Closed();

 private:
  enum class Phase { kIdle, kStarting, kRunning, kFailed, kRetry };
  static constexpr uint32_t kMaxFailures = 2;
  void Load();
  void Store(Phase phase);

  std::filesystem::path file_;
  std::string build_;
  std::string reason_;
  Phase phase_ = Phase::kIdle;
  uint32_t failures_ = 0;
};

// The program's guard. Without SetGpuStartGuardFile, or for any renderer but Native, these do
// nothing. They may be called from any thread.
void SetGpuStartGuardFile(const std::filesystem::path& file, std::string_view build);
// Before the graphics system the host chose sets up its presentation.
void NoteGpuStarting();
void NoteGpuRunning();
// True if the next start does without the renderer because of it.
bool NoteGpuFailed(std::string_view reason);
void NoteGpuClosed();
// For LoadGpuPlugin: whether this plugin may be loaded in this start (if not, the log says why), and
// which one was.
bool MayLoadGpuPlugin(std::string_view name);
void NoteGpuPluginLoaded(std::string_view name);

}  // namespace rex::system
