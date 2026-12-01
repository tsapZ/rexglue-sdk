#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>

namespace rex::graphics::native {

// Radical inverse of `index` in `base`, the Halton sequence value in [0, 1).
// Index 1 gives the first value (0.5 for base 2, 1/3 for base 3), matching the
// convention used by FidelityFX's jitter phase.
inline double HaltonSequence(uint32_t index, uint32_t base) {
  if (base < 2) {
    return 0.0;
  }
  double result = 0.0;
  double fraction = 1.0 / double(base);
  while (index) {
    result += fraction * double(index % base);
    index /= base;
    fraction /= double(base);
  }
  return result;
}

// Sub-pixel jitter in render pixels for a temporal upscaler. The phase length
// follows the FidelityFX formula ceil(8 * (output_w / render_w)^2), clamped to
// [8, 64] so a frame window never repeats a sample position. The returned
// offset is in [-0.5, +0.5] render pixels.
inline std::array<float, 2> ComputeTemporalJitterPixels(uint32_t frame_index, uint32_t render_w,
                                                        uint32_t output_w) {
  if (!render_w || !output_w) {
    return {0.0f, 0.0f};
  }
  const double ratio = double(output_w) / double(render_w);
  const double phases = std::ceil(8.0 * ratio * ratio);
  const uint32_t phase_count = uint32_t(std::clamp(phases, 8.0, 64.0));
  const uint32_t index = frame_index % phase_count;
  return {float(HaltonSequence(index + 1, 2) - 0.5), float(HaltonSequence(index + 1, 3) - 0.5)};
}

// Composes the render-pixel jitter into the guest NDC offset the vertex shader
// applies to the position (the exact "up-jitter" Proposal A math).
inline void ApplyTemporalJitterToNdcOffset(float ndc_offset[2], float jitter_px_x,
                                           float jitter_px_y, uint32_t ref_width,
                                           uint32_t ref_height) {
  if (!ndc_offset || !ref_width || !ref_height) {
    return;
  }
  ndc_offset[0] += 2.0f * jitter_px_x / float(ref_width);
  ndc_offset[1] += 2.0f * jitter_px_y / float(ref_height);
}

// Conservative 3D-scene classifier: a draw is jittered only when it has a depth
// target, actually tests or writes depth/stencil, and covers the full reference
// target. This skips 2D, UI and overlay draws, and partial-viewport effects.
inline bool ShouldJitterDraw(bool has_depth_target, bool depth_test_or_write, uint32_t vp_width,
                             uint32_t vp_height, uint32_t ref_width, uint32_t ref_height) {
  if (!has_depth_target || !depth_test_or_write) {
    return false;
  }
  if (!vp_width || !vp_height || !ref_width || !ref_height) {
    return false;
  }
  return vp_width == ref_width && vp_height == ref_height;
}

// A temporal upscaler must drop its history on the first frame, when the render
// resolution changes, when the scene depth target changes, or after a long
// stall (more than 500 ms) where the previous frame is no longer a good
// reprojection source.
inline bool ShouldResetTemporalHistory(uint32_t prev_w, uint32_t prev_h, uint32_t w, uint32_t h,
                                       bool depth_changed, float frame_dt_ms) {
  if (!prev_w || !prev_h || !w || !h) {
    return true;
  }
  if (prev_w != w || prev_h != h) {
    return true;
  }
  if (depth_changed) {
    return true;
  }
  return frame_dt_ms > 500.0f;
}

}  // namespace rex::graphics::native
