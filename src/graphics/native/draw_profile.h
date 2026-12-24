#pragma once

#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>

namespace rex::graphics::native {

// The parts of IssueDraw the statistics tell apart, in the order a draw goes through them.
enum class DrawSection : uint8_t {
  // Early outs, shader analysis, memexport bookkeeping and the translations.
  kShaders,
  // DrawInput's clear and everything decoded from render state registers.
  kState,
  kTextures,
  kViewport,
  kIndices,
  kVertices,
  // Blend state, render targets and their EDRAM ownership.
  kTargets,
  kConstants,
  // DrawPass::Initialize: the pass itself, its layout, the sets of the vertex data and constants.
  kPass,
  // In it, the descriptor sets of the textures.
  kTextureSets,
  // In it, the pipeline's key and lookup.
  kPipeline,
  // Queueing, and what follows the draw (fast clears, memexport).
  kQueue,
  kCount,
};

inline constexpr size_t kDrawSectionCount = size_t(DrawSection::kCount);
using DrawSectionTicks = std::array<uint64_t, kDrawSectionCount>;

// A clock cheap enough to be read ten times per draw: the time stamp counter where there is one.
// Its unit is only known from comparing it with a real clock over a longer time.
inline uint64_t ProfileTicks() {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__clang__) || defined(__GNUC__))
  return __builtin_ia32_rdtsc();
#else
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
#endif
}

// Adds the time between two marks to the section that was running. Does nothing without sums.
class DrawSectionTimer {
 public:
  DrawSectionTimer(DrawSectionTicks* sums, DrawSection first) : sums_(sums), section_(first) {
    if (sums_) {
      start_ = ProfileTicks();
    }
  }
  ~DrawSectionTimer() { Next(section_); }
  DrawSectionTimer(const DrawSectionTimer&) = delete;
  DrawSectionTimer& operator=(const DrawSectionTimer&) = delete;

  void Next(DrawSection section) {
    if (!sums_) {
      return;
    }
    const uint64_t now = ProfileTicks();
    (*sums_)[size_t(section_)] += now - start_;
    start_ = now;
    section_ = section;
  }

 private:
  DrawSectionTicks* sums_;
  DrawSection section_;
  uint64_t start_ = 0;
};

}  // namespace rex::graphics::native
