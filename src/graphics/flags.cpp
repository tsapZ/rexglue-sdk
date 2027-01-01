/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/graphics/flags.h>
#include <rex/logging.h>
#include <rex/ui/renderdoc_api.h>

REXCVAR_DEFINE_BOOL(gpu_allow_invalid_fetch_constants, false, "Graphics",
                    "Allow invalid fetch constants");
REXCVAR_DEFINE_BOOL(native_2x_msaa, true, "GPU", "Enable native 2x MSAA");
REXCVAR_DEFINE_BOOL(log_pixel_shader_constants, false, "GPU",
                    "Debug: log each pixel shader's hash and the float constants it reads, the first "
                    "time it is drawn. For finding shaders to override.");
REXCVAR_DEFINE_BOOL(depth_float24_round, false, "GPU", "Round float24 depth values");
REXCVAR_DEFINE_BOOL(depth_float24_convert_in_pixel_shader, false, "GPU",
                    "Convert float24 depth in pixel shader");
REXCVAR_DEFINE_BOOL(depth_transfer_not_equal_test, true, "GPU",
                    "Use not-equal test for depth transfer");
REXCVAR_DEFINE_BOOL(gamma_render_target_as_unorm16, true, "GPU",
                    "Use R16G16B16A16_UNORM for gamma render targets (more accurate than sRGB)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DEFINE_STRING(dump_shaders, "", "GPU", "Path to dump shaders to");
// Off by default: a pass that reads a texture 1:1 at the pixel position itself, without the D3D9
// half texel, wants the corner (Xenia's way). A game whose passes add the half texel turns it on
// (SSARecomp does, in OnPostSetup). Both shader translators read it, so it lives here: defined in
// the DXBC translator, which only Windows builds, it was missing on Linux and the GPU plugin could
// not load there (undefined symbol).
REXCVAR_DEFINE_BOOL(draw_resolution_scaled_pixel_position_centered, false, "GPU/Shader",
                    "With resolution scaling, the pixel position a shader reads is each host "
                    "pixel's centre in guest pixels, for passes that add the D3D9 half texel "
                    "(false: its corner)");
// Read by both shader translators. The derivatives of the coordinates a texture is read with, scaled by 2^bias, are what an
// ordinary read with a mip bias does by itself. Handed over they cost an Iris Xe a quarter of the frame rate (Spyro's
// Adventure's hub, 27.8 -> 35.9 FPS, 2026-12-23): cards do reads with derivatives at a part of their speed.
// (With a mip bias an anisotropic read's line of samples keeps its length now, as a read with a bias does on every card.)
REXCVAR_DEFINE_BOOL(texture_implicit_gradients, true, "GPU/Shader",
                    "Read 2D textures with the graphics card's own derivatives and a mip bias instead of handing over "
                    "derivatives scaled by that bias: the same mip level, and faster on many cards")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(texture_plain_formats_first, true, "GPU/Shader",
                    "After a texture read ask once whether any component is biased or gamma encoded, and only then look at "
                    "each: most textures are neither. The picture is the same")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
// Shader Model 3 multiplies 0 by anything to 0, infinity and NaN included; the SPIR-V translator does that by looking at
// both factors of every multiplication. AMD's Windows driver (26.12.1, RX 6800 XT) does not recognise it as the one
// instruction its cards have for it: 12 multiplications with 11 additions became 79 vector instructions instead of 23
// (vkGetShaderInfoAMD, 2026-12-24). 0 * infinity is NaN on the host, so looking at the product alone gives the same
// result with 47; the only difference is NaN * a number other than 0, which is then 0 and not NaN. 2 leaves the rule out
// and only shows what it costs: normalising a zero vector then draws NaN.
REXCVAR_DEFINE_INT32(shader_cache_salt, 0, "GPU/Shader",
                     "For tests of a first start: a number not used before makes every shader new "
                     "to the graphics driver, whose own cache would have it otherwise (0 = off). "
                     "The picture stays the same")
    .range(0, 1000000)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(
    spirv_zero_multiply, 0, "GPU/Shader",
    "How Vulkan shaders keep the rule that 0 times anything is 0: 0 looks at both factors, 1 only "
    "at "
    "the product (faster), 2 not at all (for measurements only), 3 as 0, but only where a "
    "factor may be infinite or NaN (the fastest that is right)")
    .range(0, 3)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
// Read by both shader translators (until 2026-12-23 only the DXBC one had them, and Vulkan's pictures at a scale kept what
// they fix). Off with the guest texel's offsets: point reads of a magnified scaled texture then snap to its guest texels.
REXCVAR_DEFINE_BOOL(draw_resolution_scaled_texture_offsets, true, "GPU/Shader",
                    "Scale texture offsets with draw resolution");
REXCVAR_DEFINE_STRING(draw_resolution_guest_grid_shaders, "", "GPU/Shader",
                      "Pixel shaders (microcode hashes in hex, separated by commas) whose "
                      "point-sampled reads of resolution-scaled textures all snap to the guest "
                      "texels, as at the console's resolution: for passes that step a buffer from "
                      "its neighbours one guest texel away (water ripple simulations)");
// Pixel shaders that keep the corner, i / scale, while the centre is on: a shader that turns the
// position into a table index, floor(position / n), wants every host pixel inside its own guest
// pixel, as at scale 1. The centre, (i + 0.5) / scale - 0.5, puts the first host pixel of guest
// pixel m at m - 0.25 at scale 2, so floor() gave it the previous index. Imaginators draws its
// colour table that way (32 slices of 32 pixels by floor(x / 32), shader 8A0564B1CC8C8A9B): at
// scale 2 each slice's first host column held the previous slice's last value, and dark teal
// colours, graded through that column, came out red in the creation screen (Core of Light
// #205). The microcode hashes as the shader dumps name them (hex), separated by commas or spaces.
REXCVAR_DEFINE_STRING(draw_resolution_scaled_pixel_position_corner_shaders, "", "GPU/Shader",
                      "Pixel shaders (microcode hashes in hex) that read the pixel position as each "
                      "host pixel's corner even with draw_resolution_scaled_pixel_position_centered")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(use_fuzzy_alpha_epsilon, false, "GPU",
                    "Use approximate compare for alpha test values to prevent "
                    "flickering on NVIDIA graphics cards");
// Shared by rexgpu-xenos and rexgpu-native, so neither plugin needs the other's caches.
REXCVAR_DEFINE_INT32(resolution_scale, 1, "Graphics",
                     "Draw resolution scale for both X and Y axes (same as setting "
                     "draw_resolution_scale_x and draw_resolution_scale_y)")
    .range(1, 8)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_INT32(draw_resolution_scale_x, 1, "GPU", "Draw resolution scale X (1 = no scaling)")
    .range(1, 8)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_INT32(draw_resolution_scale_y, 1, "GPU", "Draw resolution scale Y (1 = no scaling)")
    .range(1, 8)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_INT32(draw_resolution_scale_threshold, 0, "GPU",
                     "Render targets with a pitch at or below this many pixels skip the resolution "
                     "scale (small post-processing chains: bloom, blur, depth of field). 0: off. The "
                     "pitch is compared after rounding up to 80-pixel EDRAM tiles. Host render "
                     "targets only (from Xenia Canary 74db632ab3)")
    .range(0, 8192)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

// Read by both plugins' texture caches (rexgpu-native doesn't have pipeline/texture/cache.cpp).
REXCVAR_DEFINE_INT32(texture_cache_memory_limit_soft, 384, "GPU",
                     "Soft texture cache memory limit (MB)")
    .range(64, 4096)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_INT32(texture_cache_memory_limit_hard, 768, "GPU",
                     "Hard texture cache memory limit (MB)")
    .range(128, 8192)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

REXCVAR_DEFINE_INT32(texture_cache_memory_limit_soft_lifetime, 30, "GPU",
                     "Soft texture cache memory limit lifetime (seconds)")
    .range(1, 3600);

REXCVAR_DEFINE_INT32(anisotropic_override, 3, "GPU",
                     "Forces anisotropic filtering for eligible textures.\n"
                     "Higher values keep textures sharper at oblique angles, but increase texture "
                     "sampling cost.\n"
                     " -1 = No override\n"
                     "  0 = Disable anisotropic filtering\n"
                     "  1 = Force 1x anisotropic filtering\n"
                     "  2 = Force 2x anisotropic filtering\n"
                     "  3 = Force 4x anisotropic filtering\n"
                     "  4 = Force 8x anisotropic filtering\n"
                     "  5 = Force 16x anisotropic filtering")
    .range(-1, 5)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(non_seamless_cube_map, false, "GPU", "Use non-seamless cube map sampling");

#if REX_HAS_VULKAN
REXCVAR_DEFINE_BOOL(vulkan_sparse_shared_memory, true, "GPU/Vulkan",
                    "Use sparse shared memory on Vulkan")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
#endif  // REX_HAS_VULKAN

REXCVAR_DEFINE_BOOL(gpu_debug_markers, false, "GPU",
                    "Insert debug markers into GPU command streams for tools "
                    "like PIX and RenderDoc. Automatically enabled when "
                    "RenderDoc is detected.");

bool IsGpuDebugMarkersEnabled() {
  static bool cached = false;
  static bool result = false;
  if (!cached) {
    cached = true;
    if (REXCVAR_GET(gpu_debug_markers)) {
      result = true;
      REXLOG_INFO("GPU debug markers enabled via CVar");
    } else {
      auto renderdoc_api = rex::ui::RenderDocAPI::CreateIfConnected();
      if (renderdoc_api) {
        result = true;
        REXLOG_INFO("GPU debug markers auto-enabled (RenderDoc detected)");
      }
    }
  }
  return result;
}

namespace rex::graphics {

bool GetConfigDrawResolutionScale(uint32_t& x_out, uint32_t& y_out) {
  uint32_t shared_scale = uint32_t(std::max(INT32_C(1), REXCVAR_GET(resolution_scale)));
  bool use_shared_scale = rex::cvar::HasNonDefaultValue("resolution_scale");
  uint32_t config_x = use_shared_scale && !rex::cvar::HasNonDefaultValue("draw_resolution_scale_x")
                          ? shared_scale
                          : uint32_t(std::max(INT32_C(1), REXCVAR_GET(draw_resolution_scale_x)));
  uint32_t config_y = use_shared_scale && !rex::cvar::HasNonDefaultValue("draw_resolution_scale_y")
                          ? shared_scale
                          : uint32_t(std::max(INT32_C(1), REXCVAR_GET(draw_resolution_scale_y)));
  uint32_t clamped_x = std::min(kMaxDrawResolutionScaleAlongAxis, config_x);
  uint32_t clamped_y = std::min(kMaxDrawResolutionScaleAlongAxis, config_y);
  x_out = clamped_x;
  y_out = clamped_y;
  return clamped_x == config_x && clamped_y == config_y;
}

}  // namespace rex::graphics
