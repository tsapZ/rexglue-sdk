/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Built-in FSR 2/3 temporal provider. This is only compiled with the optional
// FidelityFX runtime (REX_HAS_FIDELITYFX_RUNTIME), which is fetched separately;
// without it the factory returns nullptr and the presenter falls back to the
// spatial FSR shaders.

#include <algorithm>
#include <atomic>
#include <cstring>

#include <rex/logging.h>
#include <rex/platform.h>
#include <rex/ui/temporal_upscaler.h>

namespace rex {
namespace ui {

const char* TemporalUpscalerKindName(TemporalUpscalerKind kind) {
  switch (kind) {
    case TemporalUpscalerKind::kNone:
      return "none";
    case TemporalUpscalerKind::kFsr3:
      return "fsr3";
    case TemporalUpscalerKind::kFsr4:
      return "fsr4";
    case TemporalUpscalerKind::kDlss:
      return "dlss";
    case TemporalUpscalerKind::kXess:
      return "xess";
    case TemporalUpscalerKind::kSgsr2:
      return "sgsr2";
  }
  return "none";
}

}  // namespace ui
}  // namespace rex

#if defined(REX_HAS_FIDELITYFX_RUNTIME) && REX_HAS_FIDELITYFX_RUNTIME && REX_HAS_VULKAN
#include <vulkan/vulkan.h>

#include <ffx_api/ffx_api.h>
#include <ffx_api/ffx_upscale.h>
#include <ffx_api/vk/ffx_api_vk.h>

namespace rex {
namespace ui {
namespace {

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

FfxApiResource MakeReadResource(const TemporalUpscalerImage& image) {
  if (!image.image) {
    return {};
  }
  const VkImageCreateInfo create_info = MakeImageCreateInfo(image);
  const FfxApiResourceDescription description = ffxApiGetImageResourceDescriptionVK(
      static_cast<VkImage>(image.image), create_info, FFX_API_RESOURCE_USAGE_READ_ONLY);
  return ffxApiGetResourceVK(image.image, description, FFX_API_RESOURCE_STATE_PIXEL_COMPUTE_READ);
}

class FfxTemporalUpscaler final : public TemporalUpscaler {
 public:
  FfxTemporalUpscaler() = default;
  ~FfxTemporalUpscaler() override { Destroy(); }

  bool Initialize(const TemporalUpscalerDevice& device,
                  const TemporalUpscalerImage& max_render_size,
                  const TemporalUpscalerImage& max_output_size) override {
    device_ = device;
    max_render_size_ = max_render_size;
    max_output_size_ = max_output_size;
    caps_.supports_depth = true;
    caps_.supports_motion_vectors = true;
    caps_.supports_reactive_mask = true;
    caps_.supports_inverted_depth = true;
    caps_.supports_jitter = true;
    caps_.supports_hdr = true;
    caps_.max_render_width = max_render_size.width;
    caps_.max_render_height = max_render_size.height;
    caps_.max_output_width = max_output_size.width;
    caps_.max_output_height = max_output_size.height;
    return device_.device && device_.physical_device && device_.get_device_proc_addr;
  }

  bool Record(const TemporalUpscalerFrame& frame) override {
    if (!frame.command_buffer || !frame.color.image || !frame.output.image ||
        !frame.color.width || !frame.color.height || !frame.output.width || !frame.output.height) {
      return false;
    }
    if (!EnsureContext(frame.color.width, frame.color.height, frame.output.width,
                       frame.output.height)) {
      return false;
    }

    FfxApiResource color = MakeReadResource(frame.color);
    FfxApiResource depth = MakeReadResource(frame.depth);
    FfxApiResource motion = MakeReadResource(frame.motion);
    FfxApiResource reactive = MakeReadResource(frame.reactive);
    FfxApiResource output = {};
    if (frame.output.image) {
      const VkImageCreateInfo output_create_info = MakeImageCreateInfo(frame.output);
      const FfxApiResourceDescription output_description = ffxApiGetImageResourceDescriptionVK(
          static_cast<VkImage>(frame.output.image), output_create_info,
          FFX_API_RESOURCE_USAGE_UAV | FFX_API_RESOURCE_USAGE_READ_ONLY);
      output = ffxApiGetResourceVK(frame.output.image, output_description,
                                   FFX_API_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    ffxDispatchDescUpscale dispatch = {};
    dispatch.header.type = FFX_API_DISPATCH_DESC_TYPE_UPSCALE;
    dispatch.commandList = frame.command_buffer;
    dispatch.color = color;
    dispatch.depth = depth;
    dispatch.motionVectors = motion;
    dispatch.reactive = reactive;
    dispatch.output = output;
    dispatch.jitterOffset.x = frame.jitter_x;
    dispatch.jitterOffset.y = frame.jitter_y;
    dispatch.motionVectorScale.x =
        frame.motion_scale_x > 0.0f ? frame.motion_scale_x : float(frame.color.width);
    dispatch.motionVectorScale.y =
        frame.motion_scale_y > 0.0f ? frame.motion_scale_y : float(frame.color.height);
    dispatch.renderSize.width = frame.color.width;
    dispatch.renderSize.height = frame.color.height;
    dispatch.upscaleSize.width = frame.output.width;
    dispatch.upscaleSize.height = frame.output.height;
    dispatch.enableSharpening = true;
    dispatch.sharpness = std::clamp(frame.sharpness, 0.0f, 1.0f);
    dispatch.reset = frame.reset;
    dispatch.frameTimeDelta = frame.frame_time_delta_ms;
    dispatch.preExposure = frame.pre_exposure;
    dispatch.cameraNear = frame.camera_near;
    dispatch.cameraFar = frame.camera_far;
    dispatch.cameraFovAngleVertical = frame.camera_fov_y;
    dispatch.viewSpaceToMetersFactor = frame.view_space_to_meters;
    // The guest frontbuffer is display-referred (gamma ramp applied).
    dispatch.flags = FFX_UPSCALE_FLAG_NON_LINEAR_COLOR_SRGB;

    ffxContext context = context_;
    if (ffxDispatch(&context, &dispatch.header) != FFX_API_RETURN_OK) {
      return false;
    }
    ++dispatches_;
    return true;
  }

  void Destroy() override {
    if (context_) {
      ffxContext context = context_;
      ffxDestroyContext(&context, nullptr);
      context_ = nullptr;
    }
    render_width_ = render_height_ = output_width_ = output_height_ = 0;
  }

  const char* provider_version() const override { return provider_version_; }
  TemporalUpscalerKind kind() const override { return TemporalUpscalerKind::kFsr3; }
  const TemporalUpscalerCaps& caps() const override { return caps_; }

 private:
  bool EnsureContext(uint32_t render_width, uint32_t render_height, uint32_t output_width,
                     uint32_t output_height) {
    if (context_ && render_width_ == render_width && render_height_ == render_height &&
        output_width_ == output_width && output_height_ == output_height) {
      return true;
    }
    Destroy();

    PFN_vkGetDeviceProcAddr get_device_proc_addr =
        reinterpret_cast<PFN_vkGetDeviceProcAddr>(device_.get_device_proc_addr);
    g_ffx_vk_get_device_proc_addr.store(get_device_proc_addr, std::memory_order_relaxed);

    ffxCreateBackendVKDesc backend = {};
    backend.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_BACKEND_VK;
    backend.deviceContext.vkDevice = static_cast<VkDevice>(device_.device);
    backend.deviceContext.vkPhysicalDevice = static_cast<VkPhysicalDevice>(device_.physical_device);
    backend.deviceContext.vkDeviceProcAddr = FfxVkGetDeviceProcAddrCompat;

    ffxCreateContextDescUpscaleVersion version = {};
    version.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE_VERSION;
    version.version = FFX_UPSCALER_VERSION;

    ffxCreateContextDescUpscale create = {};
    create.header.type = FFX_API_CREATE_CONTEXT_DESC_TYPE_UPSCALE;
    create.flags = FFX_UPSCALE_ENABLE_HIGH_DYNAMIC_RANGE | FFX_UPSCALE_ENABLE_AUTO_EXPOSURE;
    create.maxRenderSize.width = render_width;
    create.maxRenderSize.height = render_height;
    create.maxUpscaleSize.width = output_width;
    create.maxUpscaleSize.height = output_height;
    create.fpMessage = nullptr;
    create.header.pNext = &version.header;
    version.header.pNext = &backend.header;

    ffxContext context = nullptr;
    if (ffxCreateContext(&context, &create.header, nullptr) != FFX_API_RETURN_OK || !context) {
      REXLOG_WARN("TemporalUpscaler: FidelityFX ffxCreateContext failed");
      return false;
    }
    context_ = context;
    render_width_ = render_width;
    render_height_ = render_height;
    output_width_ = output_width;
    output_height_ = output_height;

    ffxQueryGetProviderVersion query = {};
    query.header.type = FFX_API_QUERY_DESC_TYPE_GET_PROVIDER_VERSION;
    if (ffxQuery(&context, &query.header) == FFX_API_RETURN_OK && query.versionName) {
      std::strncpy(provider_version_, query.versionName, sizeof(provider_version_) - 1);
      provider_version_[sizeof(provider_version_) - 1] = '\0';
      REXLOG_INFO("TemporalUpscaler: FSR provider {}", provider_version_);
    }
    return true;
  }

  TemporalUpscalerDevice device_;
  TemporalUpscalerImage max_render_size_;
  TemporalUpscalerImage max_output_size_;
  TemporalUpscalerCaps caps_;
  ffxContext context_ = nullptr;
  uint32_t render_width_ = 0;
  uint32_t render_height_ = 0;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  uint64_t dispatches_ = 0;
  char provider_version_[128] = {};
};

}  // namespace

std::unique_ptr<TemporalUpscaler> CreateFfxTemporalUpscaler() {
  return std::make_unique<FfxTemporalUpscaler>();
}

}  // namespace ui
}  // namespace rex

#else  // !REX_HAS_FIDELITYFX_RUNTIME || !REX_HAS_VULKAN

namespace rex {
namespace ui {

std::unique_ptr<TemporalUpscaler> CreateFfxTemporalUpscaler() { return nullptr; }

}  // namespace ui
}  // namespace rex

#endif
