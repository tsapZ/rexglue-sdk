#pragma once
/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <cstdint>
#include <memory>

namespace rex {
namespace ui {

// Renderer-agnostic temporal upscaler seam. Providers are runtime-loaded,
// user-supplied binaries (or built-in AMD FidelityFX when the optional SDK is
// fetched); none of them are vendored in this repository. Handles are passed
// as void* so this header does not need Vulkan / D3D12 types, and providers
// cast them inside their own translation units.

enum class TemporalUpscalerKind {
  kNone,
  kFsr3,
  kFsr4,
  kDlss,
  kXess,
  kSgsr2,
};

const char* TemporalUpscalerKindName(TemporalUpscalerKind kind);

struct TemporalUpscalerCaps {
  bool supports_depth = false;
  bool supports_motion_vectors = false;
  bool supports_reactive_mask = false;
  bool supports_inverted_depth = false;
  bool supports_linear_depth = false;
  bool supports_jitter = false;
  bool supports_hdr = false;
  uint32_t max_render_width = 0;
  uint32_t max_render_height = 0;
  uint32_t max_output_width = 0;
  uint32_t max_output_height = 0;
};

// A backend image handle plus the description the provider needs to import it.
// format / usage are VkFormat / VkImageUsageFlags values on Vulkan.
struct TemporalUpscalerImage {
  void* image = nullptr;
  void* image_view = nullptr;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t format = 0;
  uint32_t usage = 0;
};

// The subset of device information the providers need for capability checks.
struct TemporalUpscalerDevice {
  void* instance = nullptr;
  void* device = nullptr;
  void* physical_device = nullptr;
  // PFN_vkGetDeviceProcAddr.
  void* get_device_proc_addr = nullptr;
  // PFN_vkGetInstanceProcAddr.
  void* get_instance_proc_addr = nullptr;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  bool cooperative_matrix = false;
  bool shader_float8 = false;
  bool shader_float8_cooperative_matrix = false;
  bool shader_int8 = false;
  bool shader_storage_image_write_without_format = false;
  bool mutable_descriptor_type = false;
  bool push_descriptor = false;
  bool nvx_binary_import = false;
  bool nvx_image_view_handle = false;
};

// One temporal dispatch. Missing depth / motion / reactive images mean the
// provider should substitute neutral inputs (or fail closed for providers that
// require them). jitter is in render pixels; motion_scale 0 means UV-space
// motion vectors.
struct TemporalUpscalerFrame {
  void* command_buffer = nullptr;
  TemporalUpscalerImage color;
  TemporalUpscalerImage depth;
  TemporalUpscalerImage motion;
  TemporalUpscalerImage reactive;
  TemporalUpscalerImage output;
  float jitter_x = 0.0f;
  float jitter_y = 0.0f;
  float motion_scale_x = 0.0f;
  float motion_scale_y = 0.0f;
  bool reset = true;
  bool inverted_depth = false;
  bool depth_is_linear = false;
  float frame_time_delta_ms = 16.666f;
  float pre_exposure = 1.0f;
  float camera_near = 0.1f;
  float camera_far = 1000.0f;
  float camera_fov_y = 1.0472f;
  float view_space_to_meters = 1.0f;
  // 0 = no additional sharpening, 1 = maximum.
  float sharpness = 0.0f;
};

class TemporalUpscaler {
 public:
  virtual ~TemporalUpscaler() = default;

  // Verifies capabilities and stores the device. Context creation may be
  // deferred until Record when the exact sizes are known.
  virtual bool Initialize(const TemporalUpscalerDevice& device,
                          const TemporalUpscalerImage& max_render_size,
                          const TemporalUpscalerImage& max_output_size) = 0;
  // Records one upscale into frame.command_buffer. Returns false on any
  // failure so the presenter can fall back to the spatial path.
  virtual bool Record(const TemporalUpscalerFrame& frame) = 0;
  virtual void Destroy() = 0;
  virtual const char* provider_version() const = 0;
  virtual TemporalUpscalerKind kind() const = 0;
  virtual const TemporalUpscalerCaps& caps() const = 0;
  // True when Record() executes on its own synchronous queue submission rather
  // than recording into frame.command_buffer (e.g. the Linux XeSS shim).
  virtual bool ExecutesSynchronously() const { return false; }
};

// Built-in FSR 2/3 provider. Returns nullptr unless the optional FidelityFX
// runtime is linked into this build (REX_HAS_FIDELITYFX_RUNTIME).
std::unique_ptr<TemporalUpscaler> CreateFfxTemporalUpscaler();
// Runtime FSR 4 provider: loads a user-supplied FidelityFX Upscaling 4.x
// library (libamd_fidelityfx_upscaler_vk.so / amd_fidelityfx_upscaler_vk.dll).
std::unique_ptr<TemporalUpscaler> CreateFsr4TemporalUpscaler();
// Runtime NVIDIA DLSS NGX provider: loads a user-supplied libnvidia-ngx-dlss.so*
// / nvngx_dlss.dll, and fails closed on non-NVIDIA hardware.
std::unique_ptr<TemporalUpscaler> CreateDlssTemporalUpscaler();
// Runtime Intel XeSS provider: loads librex_xess_shim.so on Linux (bridging to
// a user-supplied libxess.dll via Wine) or libxess.dll directly on Windows.
std::unique_ptr<TemporalUpscaler> CreateXessTemporalUpscaler();
// Built-in Qualcomm Snapdragon Game Super Resolution 2 (SGSR 2) provider. A two-
// pass Vulkan compute implementation with its own BSD-3-Clause shaders, so it
// needs neither the FidelityFX SDK nor any user-supplied runtime library.
std::unique_ptr<TemporalUpscaler> CreateSgsr2TemporalUpscaler();

}  // namespace ui
}  // namespace rex
