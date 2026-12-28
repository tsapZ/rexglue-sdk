#pragma once
/**
 * For reports about a wrong picture (Core of Light): in which step did the game's data get stuck on its way? Each renderer counts here how
 * often a step was done, how many bytes it moved, and how often it was left out and why. The sums of the last ten seconds stand in the
 * answer of the picture check (refresh_test.h): kinds and numbers, never addresses or contents.
 *
 * GPU command thread only, so nothing here is locked or atomic. A draw adds one to a few numbers; the clock is read once per frame.
 */

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

namespace rex::graphics {

enum class CopyStep : uint8_t {
  kMemoryToCard,     // vertices, indices and, but on the native renderer, texture data: the game's memory to the card's copy of it
  kMemoryToTexture,  // from there into a texture; the native renderer decodes straight from the game's memory
  kPictureToMemory,  // a resolve: what was drawn into the card's copy of the memory (the native renderer: into a picture kept for it)
  kPictureToGame,    // a resolve on to the game's own memory, for the processor to read
  kShaderToGame,     // the same for what shaders wrote (memexport)
  kCount,
};

enum class CopySkip : uint8_t {
  kFailed,    // the card or the driver refused something on the way
  kNoRoom,    // no memory or descriptor left for it
  kNoShader,  // no way to load this format
  kKind,      // a kind of copy the renderer can't do
  kNothing,   // nothing at the address: not mapped, or no copy the game asked for
  kLocked,    // the game's memory can't be written there
  kNotReady,  // the copies before it are still on their way
  kChanged,   // the game wrote to it again meanwhile, so it is loaded once more
  kPutOff,    // waits until something reads it (gpu_lazy_resolve_copies)
  kSettings,  // not wanted by the settings
  kCount,
};

class CopySteps {
 public:
  void Done(CopyStep step, uint64_t bytes) {
    Step& counts = now_.steps[size_t(step)];
    ++counts.done;
    counts.bytes += bytes;
  }
  // Asked for, and what is there is still current.
  void Current(CopyStep step) { ++now_.steps[size_t(step)].current; }
  void Skip(CopyStep step, CopySkip why) { ++now_.steps[size_t(step)].skipped[size_t(why)]; }

  // At every guest swap, with any clock that only goes forward.
  void Swap(uint64_t now_ms);
  // One line with all steps, then one for each step that was left out at times.
  std::string Text() const;

 private:
  static constexpr size_t kSlots = 10;
  static constexpr uint64_t kSlotMs = 1000;

  struct Step {
    uint32_t done = 0;
    uint32_t current = 0;
    uint64_t bytes = 0;
    std::array<uint32_t, size_t(CopySkip::kCount)> skipped{};
  };
  // A second, or longer when no frame came for a while.
  struct Slot {
    std::array<Step, size_t(CopyStep::kCount)> steps{};
    uint64_t ms = 0;
  };

  Slot now_;
  std::array<Slot, kSlots> ring_{};
  size_t next_ = 0;  // the oldest one of the ring
  uint64_t slot_start_ms_ = 0;
  bool started_ = false;
};

// For a step with many ways out: counts it as left out, with the last `why`, unless Done or Nothing was called.
class CopyAttempt {
 public:
  CopyAttempt(CopySteps& steps, CopyStep step, CopySkip first_why) : why(first_why), steps_(steps), step_(step) {}
  ~CopyAttempt() {
    if (open_) steps_.Skip(step_, why);
  }
  CopyAttempt(const CopyAttempt&) = delete;
  CopyAttempt& operator=(const CopyAttempt&) = delete;

  void Done(uint64_t bytes) {
    if (open_) steps_.Done(step_, bytes);
    open_ = false;
  }
  // There was nothing to do.
  void Nothing() { open_ = false; }

  CopySkip why;

 private:
  CopySteps& steps_;
  CopyStep step_;
  bool open_ = true;
};

}  // namespace rex::graphics
