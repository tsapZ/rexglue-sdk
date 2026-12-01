/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Runtime FSR 4 provider. The FidelityFX Upscaling 4.x library is a user-
// supplied component (AMD ships it with the FidelityFX SDK and distributes it
// with games); it is never committed or linked into rexglue. A default build
// therefore still needs no FidelityFX SDK headers or binaries, and the spatial
// FSR / bilinear path continues to work when the library is absent.

#include <algorithm>
#include <atomic>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include <rex/logging.h>
#include <rex/platform.h>
#include <rex/ui/temporal_upscaler.h>

#include "temporal_upscaler_loader.h"

#if REX_PLATFORM_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <dlfcn.h>
#endif

#if defined(REX_HAS_VULKAN)

#include "ffx_abi.h"

namespace rex {
namespace ui {
namespace {

#if REX_PLATFORM_WIN32
using LibraryHandle = HMODULE;
LibraryHandle OpenLibrary(const std::string& path) { return LoadLibraryA(path.c_str()); }
void* LookupSymbol(LibraryHandle library, const char* name) {
  return reinterpret_cast<void*>(GetProcAddress(library, name));
}
void CloseLibrary(LibraryHandle library) {
  if (library) {
    FreeLibrary(library);
  }
}
#else
using LibraryHandle = void*;
LibraryHandle OpenLibrary(const std::string& path) {
  return dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
}
void* LookupSymbol(LibraryHandle library, const char* name) { return dlsym(library, name); }
void CloseLibrary(LibraryHandle library) {
  if (library) {
    dlclose(library);
  }
}
#endif

std::atomic<PFN_vkGetDeviceProcAddr> g_ffx_vk_get_device_proc_addr{nullptr};

VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL FfxVkGetDeviceProcAddrCompat(VkDevice device,
                                                                      const char* p_name) {
  if (!p_name) {
    return nullptr;
  }
  PFN_vkGetDeviceProcAddr get_device_proc_addr =
      g_ffx_vk_get_device_proc_addr.load(std::memory_order_relaxed);
  if (!get_device_proc_addr) {
    return nullptr;
  }
  PFN_vkVoidFunction proc = get_device_proc_addr(device, p_name);
  if (proc) {
    return proc;
  }
  // The FidelityFX backend may ask for the legacy KHR aliases.
  if (!std::strcmp(p_name, "vkGetBufferMemoryRequirements2KHR")) {
    return get_device_proc_addr(device, "vkGetBufferMemoryRequirements2");
  }
  if (!std::strcmp(p_name, "vkGetImageMemoryRequirements2KHR")) {
    return get_device_proc_addr(device, "vkGetImageMemoryRequirements2");
  }
  if (!std::strcmp(p_name, "vkBindBufferMemory2KHR")) {
    return get_device_proc_addr(device, "vkBindBufferMemory2");
  }
  if (!std::strcmp(p_name, "vkBindImageMemory2KHR")) {
    return get_device_proc_addr(device, "vkBindImageMemory2");
  }
  return nullptr;
}

VkImageCreateInfo MakeImageCreateInfo(const TemporalUpscalerImage& image) {
  VkImageCreateInfo info = {};
  info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  info.imageType = VK_IMAGE_TYPE_2D;
  info.format = static_cast<VkFormat>(image.format);
  info.extent.width = image.width;
  info.extent.height = image.height;
  info.extent.depth = 1;
  info.mipLevels = 1;
  info.arrayLayers = 1;
  info.samples = VK_SAMPLE_COUNT_1_BIT;
  info.tiling = VK_IMAGE_TILING_OPTIMAL;
  info.usage = static_cast<VkImageUsageFlags>(image.usage);
  info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  return info;
}

ffx::Resource MakeReadResource(const TemporalUpscalerImage& image, uint32_t additional_usage) {
  if (!image.image) {
    return {};
  }
  const VkImageCreateInfo create_info = MakeImageCreateInfo(image);
  return ffx::MakeResource(image.image, ffx::ImageDescription(create_info, additional_usage),
                           ffx::kResourceStatePixelComputeRead);
}

bool CheckSymbols(LibraryHandle library, const char* const* names, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!LookupSymbol(library, names[i])) {
      return false;
    }
  }
  return true;
}

class Fsr4TemporalUpscaler final : public TemporalUpscaler {
 public:
  explicit Fsr4TemporalUpscaler(LibraryHandle library, std::string library_path)
      : library_(library), library_path_(std::move(library_path)) {}
  ~Fsr4TemporalUpscaler() override { Destroy(); }

  bool Initialize(const TemporalUpscalerDevice& device,
                  const TemporalUpscalerImage& max_render_size,
                  const TemporalUpscalerImage& max_output_size) override {
    Destroy();
    device_ = device;
    max_render_size_ = max_render_size;
    max_output_size_ = max_output_size;
    if (!device_.device || !device_.physical_device || !device_.get_device_proc_addr) {
      REXLOG_WARN("TemporalUpscaler: FSR4 needs a Vulkan device");
      return false;
    }
    if (!device_.cooperative_matrix) {
      REXLOG_INFO("TemporalUpscaler: FSR4 unavailable (VK_KHR_cooperative_matrix not enabled)");
      return false;
    }
    if (!device_.shader_float8 && !device_.shader_int8) {
      REXLOG_INFO("TemporalUpscaler: FSR4 unavailable (neither FP8 nor INT8 shader support)");
      return false;
    }

    caps_.supports_depth = true;
    caps_.supports_motion_vectors = true;
    caps_.supports_reactive_mask = true;
    caps_.supports_inverted_depth = true;
    caps_.supports_linear_depth = true;
    caps_.supports_jitter = true;
    caps_.supports_hdr = true;
    caps_.max_render_width = max_render_size.width;
    caps_.max_render_height = max_render_size.height;
    caps_.max_output_width = max_output_size.width;
    caps_.max_output_height = max_output_size.height;

    if (temporal_upscaler_detail::EnvironmentValue("FSR4_ASSET_DIR").empty()) {
      REXLOG_INFO(
          "TemporalUpscaler: FSR4_ASSET_DIR is not set; the provider looks for its assets beside "
          "{}",
          library_path_);
    }
    return true;
  }

  bool Record(const TemporalUpscalerFrame& frame) override {
    if (!frame.command_buffer || !frame.color.image || !frame.output.image || !frame.color.width ||
        !frame.color.height || !frame.output.width || !frame.output.height) {
      return false;
    }
    if (!EnsureContext(frame.color.width, frame.color.height, frame.output.width,
                       frame.output.height)) {
      return false;
    }

    const ffx::Resource color = MakeReadResource(frame.color, 0);
    const ffx::Resource depth =
        frame.depth.image ? MakeReadResource(frame.depth, ffx::kResourceUsageDepthTarget)
                          : ffx::Resource();
    const ffx::Resource motion = MakeReadResource(frame.motion, 0);
    const ffx::Resource reactive = MakeReadResource(frame.reactive, 0);
    const VkImageCreateInfo output_create_info = MakeImageCreateInfo(frame.output);
    const ffx::Resource output =
        ffx::MakeResource(frame.output.image,
                          ffx::ImageDescription(output_create_info,
                                                ffx::kResourceUsageUav),
                          ffx::kResourceStateUnorderedAccess);

    ffx::DispatchDescUpscale dispatch = {};
    dispatch.header.type = ffx::kDispatchDescTypeUpscale;
    dispatch.command_list = frame.command_buffer;
    dispatch.color = color;
    dispatch.depth = depth;
    dispatch.motion_vectors = motion;
    dispatch.reactive = reactive;
    dispatch.output = output;
    dispatch.jitter_offset.x = frame.jitter_x;
    dispatch.jitter_offset.y = frame.jitter_y;
    dispatch.motion_vector_scale.x =
        frame.motion_scale_x > 0.0f ? frame.motion_scale_x : float(frame.color.width);
    dispatch.motion_vector_scale.y =
        frame.motion_scale_y > 0.0f ? frame.motion_scale_y : float(frame.color.height);
    dispatch.render_size.width = frame.color.width;
    dispatch.render_size.height = frame.color.height;
    dispatch.upscale_size.width = frame.output.width;
    dispatch.upscale_size.height = frame.output.height;
    dispatch.enable_sharpening = true;
    dispatch.sharpness = std::clamp(frame.sharpness, 0.0f, 1.0f);
    dispatch.reset = frame.reset;
    dispatch.frame_time_delta = frame.frame_time_delta_ms;
    dispatch.pre_exposure = frame.pre_exposure;
    dispatch.camera_near = frame.camera_near;
    dispatch.camera_far = frame.camera_far;
    dispatch.camera_fov_angle_vertical = frame.camera_fov_y;
    dispatch.view_space_to_meters_factor = frame.view_space_to_meters;
    dispatch.flags = ffx::kUpscaleFlagNonLinearColorSrgb;

    ffx::Context context = context_;
    if (dispatch_(&context, &dispatch.header) != ffx::kReturnOk) {
      return false;
    }
    ++dispatches_;
    return true;
  }

  void Destroy() override {
    if (context_ && destroy_context_) {
      ffx::Context context = context_;
      destroy_context_(&context, nullptr);
    }
    context_ = nullptr;
    render_width_ = render_height_ = output_width_ = output_height_ = 0;
  }

  const char* provider_version() const override { return provider_version_; }
  TemporalUpscalerKind kind() const override { return TemporalUpscalerKind::kFsr4; }
  const TemporalUpscalerCaps& caps() const override { return caps_; }

 private:
  bool ResolveSymbols() {
    if (create_context_ && destroy_context_ && dispatch_) {
      return true;
    }
    create_context_ = reinterpret_cast<ffx::PfnCreateContext>(
        LookupSymbol(library_, "ffxCreateContext"));
    destroy_context_ = reinterpret_cast<ffx::PfnDestroyContext>(
        LookupSymbol(library_, "ffxDestroyContext"));
    query_ = reinterpret_cast<ffx::PfnQuery>(LookupSymbol(library_, "ffxQuery"));
    dispatch_ = reinterpret_cast<ffx::PfnDispatch>(LookupSymbol(library_, "ffxDispatch"));
    if (!create_context_ || !destroy_context_ || !dispatch_) {
      REXLOG_WARN("TemporalUpscaler: FSR4 library {} lacks the FFX API exports", library_path_);
      return false;
    }
    return true;
  }

  bool EnsureContext(uint32_t render_width, uint32_t render_height, uint32_t output_width,
                     uint32_t output_height) {
    if (context_ && render_width_ == render_width && render_height_ == render_height &&
        output_width_ == output_width && output_height_ == output_height) {
      return true;
    }
    Destroy();
    if (!ResolveSymbols()) {
      return false;
    }

    PFN_vkGetDeviceProcAddr get_device_proc_addr =
        reinterpret_cast<PFN_vkGetDeviceProcAddr>(device_.get_device_proc_addr);
    g_ffx_vk_get_device_proc_addr.store(get_device_proc_addr, std::memory_order_relaxed);

    ffx::CreateBackendVkDesc backend = {};
    backend.header.type = ffx::kCreateContextDescTypeBackendVk;
    backend.device_context.vk_device = static_cast<VkDevice>(device_.device);
    backend.device_context.vk_physical_device =
        static_cast<VkPhysicalDevice>(device_.physical_device);
    backend.device_context.vk_device_proc_addr = FfxVkGetDeviceProcAddrCompat;

    ffx::CreateContextDescUpscaleVersion version = {};
    version.header.type = ffx::kCreateContextDescTypeUpscaleVersion;
    version.version = ffx::kUpscalerVersion;

    ffx::CreateContextDescUpscale create = {};
    create.header.type = ffx::kCreateContextDescTypeUpscale;
    create.flags = ffx::kUpscaleEnableHighDynamicRange | ffx::kUpscaleEnableAutoExposure;
    create.max_render_size.width = render_width;
    create.max_render_size.height = render_height;
    create.max_upscale_size.width = output_width;
    create.max_upscale_size.height = output_height;
    create.header.pNext = &version.header;
    version.header.pNext = &backend.header;

    ffx::Context context = nullptr;
    if (create_context_(&context, &create.header, nullptr) != ffx::kReturnOk || !context) {
      REXLOG_WARN("TemporalUpscaler: FSR4 ffxCreateContext failed");
      return false;
    }
    context_ = context;
    render_width_ = render_width;
    render_height_ = render_height;
    output_width_ = output_width;
    output_height_ = output_height;

    if (query_) {
      ffx::QueryGetProviderVersion provider_version = {};
      provider_version.header.type = ffx::kQueryDescTypeGetProviderVersion;
      ffx::Context context = context_;
      if (query_(&context, &provider_version.header) == ffx::kReturnOk &&
          provider_version.version_name) {
        std::strncpy(provider_version_, provider_version.version_name,
                     sizeof(provider_version_) - 1);
        provider_version_[sizeof(provider_version_) - 1] = '\0';
        REXLOG_INFO("TemporalUpscaler: FSR4 provider {}", provider_version_);
      }
    }
    return true;
  }

  LibraryHandle library_ = nullptr;
  std::string library_path_;
  ffx::PfnCreateContext create_context_ = nullptr;
  ffx::PfnDestroyContext destroy_context_ = nullptr;
  ffx::PfnQuery query_ = nullptr;
  ffx::PfnDispatch dispatch_ = nullptr;
  TemporalUpscalerDevice device_;
  TemporalUpscalerImage max_render_size_;
  TemporalUpscalerImage max_output_size_;
  TemporalUpscalerCaps caps_;
  ffx::Context context_ = nullptr;
  uint32_t render_width_ = 0;
  uint32_t render_height_ = 0;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  uint64_t dispatches_ = 0;
  char provider_version_[128] = {};
};

}  // namespace

std::unique_ptr<TemporalUpscaler> CreateFsr4TemporalUpscaler() {
#if REX_PLATFORM_WIN32
  const std::vector<std::string> names = {"amd_fidelityfx_upscaler_vk.dll"};
#else
  const std::vector<std::string> names = {"libamd_fidelityfx_upscaler_vk.so"};
#endif
  const std::string path = temporal_upscaler_detail::FindLibrary(names);
  if (path.empty()) {
    REXLOG_INFO("TemporalUpscaler: FSR4 library not found");
    return nullptr;
  }
  if (!temporal_upscaler_detail::ValidateBinaryFile(path)) {
    REXLOG_WARN("TemporalUpscaler: FSR4 library {} is truncated or not a 64-bit shared object",
                path);
    return nullptr;
  }
  LibraryHandle library = OpenLibrary(path);
  if (!library) {
    REXLOG_WARN("TemporalUpscaler: failed to load the FSR4 library {}", path);
    return nullptr;
  }
  static const char* const required[] = {"ffxCreateContext", "ffxDestroyContext", "ffxDispatch"};
  if (!CheckSymbols(library, required, 3)) {
    REXLOG_WARN("TemporalUpscaler: FSR4 library {} lacks the FFX API exports", path);
    CloseLibrary(library);
    return nullptr;
  }
  REXLOG_INFO("TemporalUpscaler: loaded FSR4 library {}", path);
  return std::make_unique<Fsr4TemporalUpscaler>(library, path);
}

}  // namespace ui
}  // namespace rex

#else  // !defined(REX_HAS_VULKAN)

namespace rex {
namespace ui {

std::unique_ptr<TemporalUpscaler> CreateFsr4TemporalUpscaler() { return nullptr; }

}  // namespace ui
}  // namespace rex

#endif  // defined(REX_HAS_VULKAN)
