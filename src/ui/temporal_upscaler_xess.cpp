/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Runtime Intel XeSS provider. On Linux it loads C2's librex_xess_shim.so,
// which forwards to the user's Wine-hosted libxess.dll; on Windows it loads
// libxess.dll directly. Neither the shim nor Intel's library is committed or
// linked into rexglue, so the provider returns nullptr when neither is present
// and the presenter keeps the spatial path.

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <filesystem>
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

#include <vulkan/vulkan.h>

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

// ---------------------------------------------------------------------------
// C2's shim ABI (rex_xess_shim.h). Only the fields this provider fills are
// declared; the layout is the public contract of librex_xess_shim.so.
// ---------------------------------------------------------------------------

constexpr uint32_t kShimAbiVersion = 1;
constexpr size_t kShimPathMax = 1024;

struct RexXessShimContext;

struct RexXessShimProbe {
  uint32_t struct_size;
  int32_t ok;
  uint32_t pe_machine;
  uint32_t pe_image_size;
  char dll_path[kShimPathMax];
  char message[256];
};

struct RexXessShimInfo {
  uint32_t struct_size;
  uint32_t abi_version;
  uint32_t xess_major;
  uint32_t xess_minor;
  uint32_t xess_patch;
  uint32_t intel_major;
  uint32_t intel_minor;
  uint32_t intel_patch;
  uint32_t input_w;
  uint32_t input_h;
  uint32_t output_w;
  uint32_t output_h;
  char dll_path[kShimPathMax];
};

struct RexXessShimCreateDesc {
  uint32_t struct_size;
  VkInstance instance;
  VkPhysicalDevice physical_device;
  VkDevice device;
  PFN_vkGetInstanceProcAddr get_instance_proc_addr;
  PFN_vkGetDeviceProcAddr get_device_proc_addr;
  uint32_t in_w;
  uint32_t in_h;
  uint32_t out_w;
  uint32_t out_h;
  VkFormat color_format;
  VkFormat depth_format;
  VkFormat mv_format;
  uint32_t quality_mode;
  uint32_t init_flags;
  uint32_t inverted_depth;
  uint32_t host_pointers;
  const char* dll_path;
  const char* helper_path;
  const char* wine_path;
  const char* shm_prefix;
  uint32_t reserved[8];
};

struct RexXessShimExecuteDesc {
  uint32_t struct_size;
  VkImage color_image;
  VkImage depth_image;
  VkImage mv_image;
  VkImage output_image;
  VkImageLayout color_layout;
  VkImageLayout depth_layout;
  VkImageLayout mv_layout;
  VkImageLayout output_layout;
  const void* color_host;
  const void* depth_host;
  const void* mv_host;
  void* output_host;
  uint32_t in_w;
  uint32_t in_h;
  uint32_t out_w;
  uint32_t out_h;
  float jitter_x;
  float jitter_y;
  float frame_ms;
  float pre_exposure;
  uint32_t reset;
  uint32_t depth_valid;
  uint32_t mv_valid;
  uint32_t quality_mode;
  uint32_t inverted_depth;
  uint32_t reserved0;
  uint32_t* out_execute_us;
  uint32_t* out_upload_us;
  uint32_t* out_readback_us;
  uint32_t* out_total_us;
  uint32_t reserved[4];
};

using ShimAbiVersionFn = uint32_t (*)();
using ShimProbeFn = int (*)(const char*, RexXessShimProbe*);
using ShimCreateFn = RexXessShimContext* (*)(const RexXessShimCreateDesc*, RexXessShimInfo*);
using ShimExecuteFn = int (*)(RexXessShimContext*, const RexXessShimExecuteDesc*);
using ShimDestroyFn = void (*)(RexXessShimContext*);

// ---------------------------------------------------------------------------
// Native Intel XeSS Vulkan ABI used on Windows.
// ---------------------------------------------------------------------------

struct RexXessContext;
struct RexXess2D {
  uint32_t x;
  uint32_t y;
};
struct RexXessImageView {
  VkImageView imageView;
  VkImage image;
  VkImageSubresourceRange subresourceRange;
  VkFormat format;
  unsigned int width;
  unsigned int height;
};
struct RexXessExecuteParams {
  RexXessImageView colorTexture;
  RexXessImageView velocityTexture;
  RexXessImageView depthTexture;
  RexXessImageView exposureScaleTexture;
  RexXessImageView responsivePixelMaskTexture;
  RexXessImageView outputTexture;
  float jitterOffsetX;
  float jitterOffsetY;
  float exposureScale;
  uint32_t resetHistory;
  uint32_t inputWidth;
  uint32_t inputHeight;
  RexXess2D inputColorBase;
  RexXess2D inputMotionVectorBase;
  RexXess2D inputDepthBase;
  RexXess2D inputResponsiveMaskBase;
  RexXess2D reserved0;
  RexXess2D outputColorBase;
};
struct RexXessInitParams {
  RexXess2D outputResolution;
  int qualitySetting;
  uint32_t initFlags;
  uint32_t creationNodeMask;
  uint32_t visibleNodeMask;
  VkDeviceMemory tempBufferHeap;
  uint64_t bufferHeapOffset;
  VkDeviceMemory tempTextureHeap;
  uint64_t textureHeapOffset;
  VkPipelineCache pipelineCache;
};

enum {
  kXessQualityUltraPerformance = 100,
  kXessQualityPerformance = 101,
  kXessQualityBalanced = 102,
  kXessQualityQuality = 103,
  kXessQualityUltraQuality = 104,
  kXessQualityUltraQualityPlus = 105,
  kXessQualityAa = 106,
};
enum {
  kXessInitNone = 0,
  kXessInitInvertedDepth = 1 << 1,
  kXessInitResponsiveMask = 1 << 3,
};

using NativeCreateContextFn = int (*)(VkInstance, VkPhysicalDevice, VkDevice, RexXessContext**);
using NativeInitFn = int (*)(RexXessContext*, const RexXessInitParams*);
using NativeExecuteFn = int (*)(RexXessContext*, VkCommandBuffer, const RexXessExecuteParams*);
using NativeDestroyContextFn = int (*)(RexXessContext*);
using NativeGetVersionFn = int (*)(uint32_t*, uint32_t*, uint32_t*);

int QualityFor(uint32_t render_width, uint32_t render_height, uint32_t output_width,
               uint32_t output_height) {
  if (render_width + 1 >= output_width && render_height + 1 >= output_height) {
    return kXessQualityAa;
  }
  // Intel XeSS 2.x/3.x scale factors: UltraPerf 3.0x (0.33), Perf 2.3x (0.43),
  // Balanced 2.0x (0.50), Quality 1.7x (0.59), UltraQuality 1.5x (0.67),
  // UltraQualityPlus 1.3x (0.77), AA 1.0x.
  const double ratio = output_width ? double(render_width) / double(output_width) : 1.0;
  if (ratio <= 0.38) {
    return kXessQualityUltraPerformance;
  }
  if (ratio <= 0.46) {
    return kXessQualityPerformance;
  }
  if (ratio <= 0.54) {
    return kXessQualityBalanced;
  }
  if (ratio <= 0.63) {
    return kXessQualityQuality;
  }
  if (ratio <= 0.72) {
    return kXessQualityUltraQuality;
  }
  if (ratio <= 0.85) {
    return kXessQualityUltraQualityPlus;
  }
  return kXessQualityAa;
}

class XessTemporalUpscaler final : public TemporalUpscaler {
 public:
  enum class Mode { kShim, kNative };

  XessTemporalUpscaler(LibraryHandle library, std::string library_path, Mode mode)
      : library_(library), library_path_(std::move(library_path)), mode_(mode) {}
  ~XessTemporalUpscaler() override { Destroy(); }

  bool Initialize(const TemporalUpscalerDevice& device,
                  const TemporalUpscalerImage& max_render_size,
                  const TemporalUpscalerImage& max_output_size) override {
    Destroy();
    device_ = device;
    max_render_size_ = max_render_size;
    max_output_size_ = max_output_size;
    if (!device_.device || !device_.physical_device) {
      REXLOG_WARN("TemporalUpscaler: XeSS needs a Vulkan device");
      return false;
    }
    if (mode_ == Mode::kShim) {
      create_shim_ = reinterpret_cast<ShimCreateFn>(LookupSymbol(library_, "rex_xess_shim_create"));
      execute_shim_ = reinterpret_cast<ShimExecuteFn>(LookupSymbol(library_, "rex_xess_shim_execute"));
      destroy_shim_ = reinterpret_cast<ShimDestroyFn>(LookupSymbol(library_, "rex_xess_shim_destroy"));
      if (!create_shim_ || !execute_shim_ || !destroy_shim_) {
        REXLOG_WARN("TemporalUpscaler: XeSS shim {} lacks the shim ABI exports", library_path_);
        return false;
      }
    } else {
      create_native_ = reinterpret_cast<NativeCreateContextFn>(
          LookupSymbol(library_, "xessVKCreateContext"));
      init_native_ = reinterpret_cast<NativeInitFn>(LookupSymbol(library_, "xessVKInit"));
      execute_native_ = reinterpret_cast<NativeExecuteFn>(LookupSymbol(library_, "xessVKExecute"));
      destroy_native_ = reinterpret_cast<NativeDestroyContextFn>(
          LookupSymbol(library_, "xessDestroyContext"));
      if (!create_native_ || !init_native_ || !execute_native_ || !destroy_native_) {
        REXLOG_WARN("TemporalUpscaler: libxess {} lacks the Vulkan exports", library_path_);
        return false;
      }
    }
    caps_.supports_depth = true;
    caps_.supports_motion_vectors = true;
    caps_.supports_reactive_mask = true;
    caps_.supports_inverted_depth = true;
    caps_.supports_linear_depth = false;
    caps_.supports_jitter = true;
    caps_.supports_hdr = true;
    caps_.max_render_width = max_render_size.width;
    caps_.max_render_height = max_render_size.height;
    caps_.max_output_width = max_output_size.width;
    caps_.max_output_height = max_output_size.height;
    return true;
  }

  bool Record(const TemporalUpscalerFrame& frame) override {
    if (!frame.command_buffer || !frame.color.image || !frame.output.image || !frame.color.width ||
        !frame.color.height || !frame.output.width || !frame.output.height) {
      return false;
    }
    if (mode_ == Mode::kShim) {
      return RecordShim(frame);
    }
    return RecordNative(frame);
  }

  void Destroy() override {
    if (mode_ == Mode::kShim) {
      if (context_shim_ && destroy_shim_) {
        destroy_shim_(context_shim_);
      }
      context_shim_ = nullptr;
    } else {
      if (context_native_ && destroy_native_) {
        destroy_native_(context_native_);
      }
      context_native_ = nullptr;
    }
    render_width_ = render_height_ = output_width_ = output_height_ = 0;
  }

  const char* provider_version() const override { return provider_version_; }
  TemporalUpscalerKind kind() const override { return TemporalUpscalerKind::kXess; }
  const TemporalUpscalerCaps& caps() const override { return caps_; }
  bool ExecutesSynchronously() const override { return mode_ == Mode::kShim; }

 private:
  bool EnsureShimContext(uint32_t render_width, uint32_t render_height, uint32_t output_width,
                         uint32_t output_height, VkFormat color_format, VkFormat depth_format,
                         VkFormat mv_format) {
    if (context_shim_ && render_width_ == render_width && render_height_ == render_height &&
        output_width_ == output_width && output_height_ == output_height &&
        color_format_ == color_format) {
      return true;
    }
    if (shim_create_failed_ && failed_render_width_ == render_width &&
        failed_render_height_ == render_height && failed_output_width_ == output_width &&
        failed_output_height_ == output_height) {
      return false;
    }
    Destroy();
    if (!create_shim_) {
      return false;
    }
    const std::string dll_path = temporal_upscaler_detail::EnvironmentValue("REX_XESS_LIB");
    const std::string helper_path = temporal_upscaler_detail::EnvironmentValue("REX_XESS_HELPER");
    const std::string wine_path = temporal_upscaler_detail::EnvironmentValue("REX_XESS_WINE");
    const std::string shm_prefix = temporal_upscaler_detail::EnvironmentValue("REX_XESS_SHM_PREFIX");
    RexXessShimCreateDesc desc = {};
    desc.struct_size = sizeof(desc);
    desc.instance = static_cast<VkInstance>(device_.instance);
    desc.physical_device = static_cast<VkPhysicalDevice>(device_.physical_device);
    desc.device = static_cast<VkDevice>(device_.device);
    desc.get_instance_proc_addr = reinterpret_cast<PFN_vkGetInstanceProcAddr>(
        device_.get_instance_proc_addr);
    desc.get_device_proc_addr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(
        device_.get_device_proc_addr);
    desc.in_w = render_width;
    desc.in_h = render_height;
    desc.out_w = output_width;
    desc.out_h = output_height;
    desc.color_format = color_format != VK_FORMAT_UNDEFINED ? color_format
                                                            : VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    desc.depth_format = depth_format != VK_FORMAT_UNDEFINED ? depth_format : VK_FORMAT_R32_SFLOAT;
    desc.mv_format = mv_format != VK_FORMAT_UNDEFINED ? mv_format : VK_FORMAT_R16G16_SFLOAT;
    desc.quality_mode = uint32_t(QualityFor(render_width, render_height, output_width, output_height));
    desc.init_flags = 0;
    desc.inverted_depth = 0;
    desc.host_pointers = 0;
    desc.dll_path = dll_path.empty() ? nullptr : dll_path.c_str();
    desc.helper_path = helper_path.empty() ? nullptr : helper_path.c_str();
    desc.wine_path = wine_path.empty() ? nullptr : wine_path.c_str();
    desc.shm_prefix = shm_prefix.empty() ? nullptr : shm_prefix.c_str();
    RexXessShimInfo info = {};
    info.struct_size = sizeof(info);
    context_shim_ = create_shim_(&desc, &info);
    if (!context_shim_) {
      REXLOG_WARN("TemporalUpscaler: XeSS shim create failed ({}x{} -> {}x{})", render_width,
                  render_height, output_width, output_height);
      shim_create_failed_ = true;
      failed_render_width_ = render_width;
      failed_render_height_ = render_height;
      failed_output_width_ = output_width;
      failed_output_height_ = output_height;
      return false;
    }
    shim_create_failed_ = false;
    if (info.abi_version != kShimAbiVersion) {
      REXLOG_WARN("TemporalUpscaler: XeSS shim ABI {} is not supported", info.abi_version);
      Destroy();
      return false;
    }
    std::snprintf(provider_version_, sizeof(provider_version_), "XeSS %u.%u.%u (shim)",
                  info.xess_major, info.xess_minor, info.xess_patch);
    render_width_ = render_width;
    render_height_ = render_height;
    output_width_ = output_width;
    output_height_ = output_height;
    color_format_ = desc.color_format;
    REXLOG_INFO("TemporalUpscaler: {} {}x{} -> {}x{}", provider_version_, render_width,
                render_height, output_width, output_height);
    return true;
  }

  bool RecordShim(const TemporalUpscalerFrame& frame) {
    if (!EnsureShimContext(frame.color.width, frame.color.height, frame.output.width,
                           frame.output.height, static_cast<VkFormat>(frame.color.format),
                           static_cast<VkFormat>(frame.depth.format),
                           static_cast<VkFormat>(frame.motion.format))) {
      return false;
    }
    RexXessShimExecuteDesc desc = {};
    desc.struct_size = sizeof(desc);
    desc.color_image = static_cast<VkImage>(frame.color.image);
    desc.depth_image = static_cast<VkImage>(frame.depth.image);
    desc.mv_image = static_cast<VkImage>(frame.motion.image);
    desc.output_image = static_cast<VkImage>(frame.output.image);
    desc.color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    desc.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    desc.mv_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    // The presenter skips barrier_to_uav for synchronous providers so this
    // upload transitions UNDEFINED -> TRANSFER_DST_OPTIMAL -> GENERAL directly.
    desc.output_layout = VK_IMAGE_LAYOUT_UNDEFINED;
    desc.in_w = frame.color.width;
    desc.in_h = frame.color.height;
    desc.out_w = frame.output.width;
    desc.out_h = frame.output.height;
    desc.jitter_x = frame.jitter_x;
    desc.jitter_y = frame.jitter_y;
    desc.frame_ms = frame.frame_time_delta_ms;
    desc.pre_exposure = frame.pre_exposure;
    desc.reset = frame.reset ? 1u : 0u;
    desc.depth_valid = frame.depth.image ? 1u : 0u;
    desc.mv_valid = frame.motion.image ? 1u : 0u;
    desc.quality_mode = uint32_t(QualityFor(frame.color.width, frame.color.height,
                                             frame.output.width, frame.output.height));
    desc.inverted_depth = frame.inverted_depth ? 1u : 0u;
    if (execute_shim_(context_shim_, &desc) != 0) {
      static bool logged = false;
      if (!logged) {
        REXLOG_WARN("TemporalUpscaler: XeSS shim execute failed");
        logged = true;
      }
      Destroy();
      shim_create_failed_ = true;
      failed_render_width_ = frame.color.width;
      failed_render_height_ = frame.color.height;
      failed_output_width_ = frame.output.width;
      failed_output_height_ = frame.output.height;
      return false;
    }
    ++dispatches_;
    return true;
  }

  static RexXessImageView MakeNativeImage(const TemporalUpscalerImage& image) {
    RexXessImageView view = {};
    if (!image.image) {
      return view;
    }
    view.imageView = static_cast<VkImageView>(image.image_view);
    view.image = static_cast<VkImage>(image.image);
    view.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view.subresourceRange.baseMipLevel = 0;
    view.subresourceRange.levelCount = 1;
    view.subresourceRange.baseArrayLayer = 0;
    view.subresourceRange.layerCount = 1;
    view.format = static_cast<VkFormat>(image.format);
    view.width = image.width;
    view.height = image.height;
    return view;
  }

  bool EnsureNativeContext(uint32_t render_width, uint32_t render_height, uint32_t output_width,
                           uint32_t output_height) {
    if (context_native_ && render_width_ == render_width && render_height_ == render_height &&
        output_width_ == output_width && output_height_ == output_height) {
      return true;
    }
    Destroy();
    if (!create_native_ || !init_native_) {
      return false;
    }
    if (!create_native_(static_cast<VkInstance>(device_.instance),
                        static_cast<VkPhysicalDevice>(device_.physical_device),
                        static_cast<VkDevice>(device_.device), &context_native_) ||
        !context_native_) {
      REXLOG_WARN("TemporalUpscaler: xessVKCreateContext failed");
      return false;
    }
    RexXessInitParams params = {};
    params.outputResolution.x = output_width;
    params.outputResolution.y = output_height;
    params.qualitySetting =
        QualityFor(render_width, render_height, output_width, output_height);
    params.creationNodeMask = 1;
    params.visibleNodeMask = 1;
    if (init_native_(context_native_, &params) != 0) {
      REXLOG_WARN("TemporalUpscaler: xessVKInit failed");
      Destroy();
      return false;
    }
    std::snprintf(provider_version_, sizeof(provider_version_), "XeSS (native)");
    render_width_ = render_width;
    render_height_ = render_height;
    output_width_ = output_width;
    output_height_ = output_height;
    REXLOG_INFO("TemporalUpscaler: {} {}x{} -> {}x{}", provider_version_, render_width,
                render_height, output_width, output_height);
    return true;
  }

  bool RecordNative(const TemporalUpscalerFrame& frame) {
    if (!EnsureNativeContext(frame.color.width, frame.color.height, frame.output.width,
                             frame.output.height)) {
      return false;
    }
    RexXessExecuteParams params = {};
    params.colorTexture = MakeNativeImage(frame.color);
    params.velocityTexture = MakeNativeImage(frame.motion);
    params.depthTexture = MakeNativeImage(frame.depth);
    params.responsivePixelMaskTexture = MakeNativeImage(frame.reactive);
    params.outputTexture = MakeNativeImage(frame.output);
    params.jitterOffsetX = frame.jitter_x;
    params.jitterOffsetY = frame.jitter_y;
    params.exposureScale = frame.pre_exposure;
    params.resetHistory = frame.reset ? 1u : 0u;
    params.inputWidth = frame.color.width;
    params.inputHeight = frame.color.height;
    if (execute_native_(context_native_, static_cast<VkCommandBuffer>(frame.command_buffer),
                        &params) != 0) {
      REXLOG_WARN("TemporalUpscaler: xessVKExecute failed");
      return false;
    }
    ++dispatches_;
    return true;
  }

  LibraryHandle library_ = nullptr;
  std::string library_path_;
  Mode mode_ = Mode::kShim;
  ShimCreateFn create_shim_ = nullptr;
  ShimExecuteFn execute_shim_ = nullptr;
  ShimDestroyFn destroy_shim_ = nullptr;
  RexXessShimContext* context_shim_ = nullptr;
  NativeCreateContextFn create_native_ = nullptr;
  NativeInitFn init_native_ = nullptr;
  NativeExecuteFn execute_native_ = nullptr;
  NativeDestroyContextFn destroy_native_ = nullptr;
  RexXessContext* context_native_ = nullptr;
  TemporalUpscalerDevice device_;
  TemporalUpscalerImage max_render_size_;
  TemporalUpscalerImage max_output_size_;
  TemporalUpscalerCaps caps_;
  uint32_t render_width_ = 0;
  uint32_t render_height_ = 0;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  VkFormat color_format_ = VK_FORMAT_UNDEFINED;
  bool shim_create_failed_ = false;
  uint32_t failed_render_width_ = 0;
  uint32_t failed_render_height_ = 0;
  uint32_t failed_output_width_ = 0;
  uint32_t failed_output_height_ = 0;
  uint64_t dispatches_ = 0;
  char provider_version_[128] = {};
};

}  // namespace

std::unique_ptr<TemporalUpscaler> CreateXessTemporalUpscaler() {
#if REX_PLATFORM_WIN32
  const std::vector<std::string> names = {"libxess.dll"};
#else
  const std::vector<std::string> names = {"librex_xess_shim.so"};
#endif
  const std::string path = temporal_upscaler_detail::FindLibrary(names);
  if (path.empty()) {
    REXLOG_INFO("TemporalUpscaler: XeSS library not found");
    return nullptr;
  }
  if (!temporal_upscaler_detail::ValidateBinaryFile(path)) {
    REXLOG_WARN("TemporalUpscaler: XeSS library {} is truncated or not a 64-bit shared object",
                path);
    return nullptr;
  }
  LibraryHandle library = OpenLibrary(path);
  if (!library) {
    REXLOG_WARN("TemporalUpscaler: failed to load the XeSS library {}", path);
    return nullptr;
  }

  if (LookupSymbol(library, "rex_xess_shim_create")) {
    REXLOG_INFO("TemporalUpscaler: loaded XeSS shim {}", path);
    return std::make_unique<XessTemporalUpscaler>(library, path,
                                                  XessTemporalUpscaler::Mode::kShim);
  }
  if (LookupSymbol(library, "xessVKCreateContext")) {
    REXLOG_INFO("TemporalUpscaler: loaded native XeSS {}", path);
    return std::make_unique<XessTemporalUpscaler>(library, path,
                                                  XessTemporalUpscaler::Mode::kNative);
  }
  REXLOG_WARN("TemporalUpscaler: XeSS library {} lacks a supported ABI", path);
  CloseLibrary(library);
  return nullptr;
}

}  // namespace ui
}  // namespace rex

#else  // !defined(REX_HAS_VULKAN)

namespace rex {
namespace ui {

std::unique_ptr<TemporalUpscaler> CreateXessTemporalUpscaler() { return nullptr; }

}  // namespace ui
}  // namespace rex

#endif  // defined(REX_HAS_VULKAN)
