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
