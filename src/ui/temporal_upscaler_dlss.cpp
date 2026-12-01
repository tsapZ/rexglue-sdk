/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Runtime NVIDIA DLSS NGX provider. The driver-provided NGX core and the
// user-supplied DLSS feature plugin are loaded at runtime; nothing NVIDIA is
// committed or linked into rexglue. On non-NVIDIA hardware (and when either
// library is missing or malformed) this provider returns nullptr or fails
// initialization, and the presenter falls back to the spatial path.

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

#include "ngx_abi.h"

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

bool HasAllSymbols(LibraryHandle library, const char* const* names, size_t count) {
  for (size_t i = 0; i < count; ++i) {
    if (!LookupSymbol(library, names[i])) {
      return false;
    }
  }
  return true;
}

std::wstring WidenPath(const std::string& path) {
  try {
    return std::filesystem::path(path).wstring();
  } catch (...) {
    return std::wstring(path.begin(), path.end());
  }
}

std::string NgxDataDirectory() {
  namespace fs = std::filesystem;
  std::string base;
#if REX_PLATFORM_WIN32
  base = temporal_upscaler_detail::EnvironmentValue("LOCALAPPDATA");
#else
  base = temporal_upscaler_detail::EnvironmentValue("XDG_DATA_HOME");
  if (base.empty()) {
    const std::string home = temporal_upscaler_detail::EnvironmentValue("HOME");
    if (!home.empty()) {
      base = (fs::path(home) / ".local" / "share").string();
    }
  }
#endif
  if (base.empty()) {
    return std::string();
  }
  return (fs::path(base) / "rexglue" / "ngx").string();
}

int QualityFor(uint32_t render_width, uint32_t render_height, uint32_t output_width,
               uint32_t output_height) {
  if (render_width + 1 >= output_width && render_height + 1 >= output_height) {
    return kNgxPerfQualityDlaa;
  }
  const double ratio =
      output_width ? double(render_width) / double(output_width) : 1.0;
  if (ratio <= 0.40) {
    return kNgxPerfQualityUltraPerformance;
  }
  if (ratio <= 0.55) {
    return kNgxPerfQualityMaxPerf;
  }
  if (ratio <= 0.65) {
    return kNgxPerfQualityBalanced;
  }
  if (ratio <= 0.80) {
    return kNgxPerfQualityMaxQuality;
  }
  return kNgxPerfQualityUltraQuality;
}

class DlssTemporalUpscaler final : public TemporalUpscaler {
 public:
  DlssTemporalUpscaler(LibraryHandle plugin, std::string plugin_path, LibraryHandle core,
                       std::string core_path)
      : plugin_(plugin),
        plugin_path_(std::move(plugin_path)),
        core_(core),
        core_path_(std::move(core_path)) {}
  ~DlssTemporalUpscaler() override { Destroy(); }

  bool Initialize(const TemporalUpscalerDevice& device,
                  const TemporalUpscalerImage& max_render_size,
                  const TemporalUpscalerImage& max_output_size) override {
    Destroy();
    device_ = device;
    max_render_size_ = max_render_size;
    max_output_size_ = max_output_size;
    if (!device_.device || !device_.physical_device) {
      REXLOG_WARN("TemporalUpscaler: DLSS needs a Vulkan device");
      return false;
    }
    // Fail closed on anything that is not an NVIDIA adapter. The NGX libraries
    // may exist on a multi-vendor machine even when the active device is not
    // NVIDIA, and initializing NGX there would be a driver error.
    if (device_.vendor_id != 0x10DEu) {
      REXLOG_INFO("TemporalUpscaler: DLSS unavailable on vendor 0x{:04X} (NVIDIA only)",
                  device_.vendor_id);
      return false;
    }
    if (!ResolveSymbols()) {
      return false;
    }
    caps_.supports_depth = true;
    caps_.supports_motion_vectors = true;
    caps_.supports_reactive_mask = false;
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
    if (!EnsureFeature(frame.color.width, frame.color.height, frame.output.width,
                       frame.output.height)) {
      return false;
    }
    if (!parameters_ || !evaluate_feature_) {
      return false;
    }

    NgxResourceVk color = MakeResource(frame.color, false);
    NgxResourceVk output = MakeResource(frame.output, true);
    NgxResourceVk depth = MakeResource(frame.depth, false);
    NgxResourceVk motion = MakeResource(frame.motion, false);

    set_pointer_(parameters_, NGX_PARAM_COLOR, &color);
    set_pointer_(parameters_, NGX_PARAM_OUTPUT, &output);
    if (frame.depth.image) {
      set_pointer_(parameters_, NGX_PARAM_DEPTH, &depth);
    }
    if (frame.motion.image) {
      set_pointer_(parameters_, NGX_PARAM_MOTION_VECTORS, &motion);
    }
    set_f_(parameters_, NGX_PARAM_JITTER_X, frame.jitter_x);
    set_f_(parameters_, NGX_PARAM_JITTER_Y, frame.jitter_y);
    set_f_(parameters_, NGX_PARAM_MV_SCALE_X,
           frame.motion_scale_x > 0.0f ? frame.motion_scale_x : float(frame.color.width));
    set_f_(parameters_, NGX_PARAM_MV_SCALE_Y,
           frame.motion_scale_y > 0.0f ? frame.motion_scale_y : float(frame.color.height));
    set_i_(parameters_, NGX_PARAM_RESET, frame.reset ? 1 : 0);
    set_f_(parameters_, NGX_PARAM_SHARPNESS, std::clamp(frame.sharpness, 0.0f, 1.0f));
    set_f_(parameters_, NGX_PARAM_PRE_EXPOSURE, frame.pre_exposure);
    set_f_(parameters_, NGX_PARAM_FRAME_TIME_DELTA_MS, frame.frame_time_delta_ms);

    if (NGX_FAILED(evaluate_feature_(static_cast<VkCommandBuffer>(frame.command_buffer), handle_,
                                     parameters_, &output))) {
      REXLOG_WARN("TemporalUpscaler: DLSS EvaluateFeature failed");
      return false;
    }
    ++dispatches_;
    return true;
  }

  void Destroy() override {
    if (handle_ && release_feature_) {
      release_feature_(handle_);
    }
    handle_ = nullptr;
    parameters_ = nullptr;
    if (ngx_initialized_ && shutdown_) {
      shutdown_(static_cast<VkDevice>(device_.device));
    }
    ngx_initialized_ = false;
    render_width_ = render_height_ = output_width_ = output_height_ = 0;
  }

  const char* provider_version() const override { return provider_version_; }
  TemporalUpscalerKind kind() const override { return TemporalUpscalerKind::kDlss; }
  const TemporalUpscalerCaps& caps() const override { return caps_; }

 private:
  static NgxResourceVk MakeResource(const TemporalUpscalerImage& image, bool read_write) {
    NgxResourceVk resource = {};
    if (!image.image) {
      return resource;
    }
    resource.Resource.ImageViewInfo.ImageView = static_cast<VkImageView>(image.image_view);
    resource.Resource.ImageViewInfo.Image = static_cast<VkImage>(image.image);
    resource.Resource.ImageViewInfo.SubresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    resource.Resource.ImageViewInfo.SubresourceRange.baseMipLevel = 0;
    resource.Resource.ImageViewInfo.SubresourceRange.levelCount = 1;
    resource.Resource.ImageViewInfo.SubresourceRange.baseArrayLayer = 0;
    resource.Resource.ImageViewInfo.SubresourceRange.layerCount = 1;
    resource.Resource.ImageViewInfo.Format = static_cast<VkFormat>(image.format);
    resource.Resource.ImageViewInfo.Width = image.width;
    resource.Resource.ImageViewInfo.Height = image.height;
    resource.Type = 0;
    resource.ReadWrite = read_write;
    return resource;
  }

  bool ResolveSymbols() {
    if (evaluate_feature_ && release_feature_) {
      return true;
    }
    // The plugin owns the feature entry points; the driver core owns Init and
    // the parameter helpers.
    create_feature1_ = reinterpret_cast<NgxCreateFeature1Fn>(
        LookupSymbol(plugin_, "NVSDK_NGX_VULKAN_CreateFeature1"));
    if (!create_feature1_) {
      create_feature1_ = reinterpret_cast<NgxCreateFeature1Fn>(
          LookupSymbol(core_, "NVSDK_NGX_VULKAN_CreateFeature1"));
    }
    create_feature_ = reinterpret_cast<NgxCreateFeatureFn>(
        LookupSymbol(plugin_, "NVSDK_NGX_VULKAN_CreateFeature"));
    evaluate_feature_ = reinterpret_cast<NgxEvaluateFeatureFn>(
        LookupSymbol(plugin_, "NVSDK_NGX_VULKAN_EvaluateFeature"));
    release_feature_ = reinterpret_cast<NgxReleaseFeatureFn>(
        LookupSymbol(plugin_, "NVSDK_NGX_VULKAN_ReleaseFeature"));
    init_ = reinterpret_cast<NgxInitWithProjectIdFn>(
        LookupSymbol(core_, "NVSDK_NGX_VULKAN_Init_with_ProjectID"));
    init9_ = reinterpret_cast<NgxInitProjectIdFn>(
        LookupSymbol(core_, "NVSDK_NGX_VULKAN_Init_ProjectID"));
    get_capability_parameters_ = reinterpret_cast<NgxGetCapabilityParametersFn>(
        LookupSymbol(core_, "NVSDK_NGX_VULKAN_GetCapabilityParameters"));
    set_ui_ = reinterpret_cast<NgxParameterSetUiFn>(
        LookupSymbol(core_, "NVSDK_NGX_Parameter_SetUI"));
    set_i_ = reinterpret_cast<NgxParameterSetIFn>(
        LookupSymbol(core_, "NVSDK_NGX_Parameter_SetI"));
    set_f_ = reinterpret_cast<NgxParameterSetFFn>(
        LookupSymbol(core_, "NVSDK_NGX_Parameter_SetF"));
    set_pointer_ = reinterpret_cast<NgxParameterSetVoidPointerFn>(
        LookupSymbol(core_, "NVSDK_NGX_Parameter_SetVoidPointer"));
    get_ui_ = reinterpret_cast<NgxParameterGetUiFn>(
        LookupSymbol(core_, "NVSDK_NGX_Parameter_GetUI"));
    shutdown_ = reinterpret_cast<NgxShutdown1Fn>(
        LookupSymbol(core_, "NVSDK_NGX_VULKAN_Shutdown1"));
    if ((!init_ && !init9_) || !get_capability_parameters_ || !set_ui_ || !set_i_ || !set_f_ ||
        !set_pointer_ || !evaluate_feature_ || !release_feature_ ||
        (!create_feature1_ && !create_feature_)) {
      REXLOG_WARN(
          "TemporalUpscaler: DLSS libraries lack the expected NGX Vulkan exports ({} / {})",
          plugin_path_, core_path_);
      return false;
    }
    return true;
  }

  bool EnsureFeature(uint32_t render_width, uint32_t render_height, uint32_t output_width,
                     uint32_t output_height) {
    if (handle_ && render_width_ == render_width && render_height_ == render_height &&
        output_width_ == output_width && output_height_ == output_height) {
      return true;
    }
    Destroy();
    if (!ResolveSymbols()) {
      return false;
    }

    const std::string data_directory = NgxDataDirectory();
    if (data_directory.empty()) {
      REXLOG_WARN("TemporalUpscaler: DLSS has no writable NGX data directory");
      return false;
    }
    std::error_code error;
    std::filesystem::create_directories(data_directory, error);
    if (error) {
      REXLOG_WARN("TemporalUpscaler: cannot create NGX data directory {}", data_directory);
      return false;
    }

    const std::wstring wide_data = WidenPath(data_directory);
    const std::wstring wide_plugin_directory =
        WidenPath(std::filesystem::path(plugin_path_).parent_path().string());
    const wchar_t* search_paths[1] = {wide_plugin_directory.c_str()};
    NgxFeatureCommonInfo feature_info = {};
    feature_info.PathListInfo.Path = search_paths;
    feature_info.PathListInfo.Length = 1;

    static const char kProjectId[] = "6f1d2c3a-8b4e-4d7a-9c15-3e0a5b7c9d21";
    const std::string configured_project_id =
        temporal_upscaler_detail::EnvironmentValue("REX_DLSS_PROJECT_ID");
    const char* project_id =
        configured_project_id.empty() ? kProjectId : configured_project_id.c_str();

    int result = kNgxResultFail;
    if (init_) {
      result = init_(project_id, kNgxEngineTypeCustom, "rexglue",
                     wide_data.c_str(), static_cast<VkInstance>(device_.instance),
                     static_cast<VkPhysicalDevice>(device_.physical_device),
                     static_cast<VkDevice>(device_.device),
                     reinterpret_cast<PFN_vkGetInstanceProcAddr>(device_.get_instance_proc_addr),
                     reinterpret_cast<PFN_vkGetDeviceProcAddr>(device_.get_device_proc_addr),
                     &feature_info, NGX_API_VERSION);
    } else {
      result = init9_(project_id, kNgxEngineTypeCustom, "rexglue", wide_data.c_str(),
                      static_cast<VkInstance>(device_.instance),
                      static_cast<VkPhysicalDevice>(device_.physical_device),
                      static_cast<VkDevice>(device_.device), NGX_API_VERSION, &feature_info);
    }
    if (NGX_FAILED(result)) {
      REXLOG_WARN("TemporalUpscaler: NGX Init failed (0x{:08X})", unsigned(result));
      return false;
    }
    ngx_initialized_ = true;

    result = get_capability_parameters_(&parameters_);
    if (NGX_FAILED(result) || !parameters_) {
      REXLOG_WARN("TemporalUpscaler: NGX GetCapabilityParameters failed (0x{:08X})",
                  unsigned(result));
      Destroy();
      return false;
    }
    unsigned available = 0;
    if (get_ui_) {
      get_ui_(parameters_, NGX_PARAM_SUPER_SAMPLING_AVAILABLE, &available);
    }
    if (available != 1) {
      REXLOG_INFO("TemporalUpscaler: DLSS Super Resolution is not available on this GPU/driver");
      Destroy();
      return false;
    }

    set_ui_(parameters_, NGX_PARAM_CREATION_NODE_MASK, 1);
    set_ui_(parameters_, NGX_PARAM_VISIBILITY_NODE_MASK, 1);
    set_ui_(parameters_, NGX_PARAM_WIDTH, render_width);
    set_ui_(parameters_, NGX_PARAM_HEIGHT, render_height);
    set_ui_(parameters_, NGX_PARAM_OUT_WIDTH, output_width);
    set_ui_(parameters_, NGX_PARAM_OUT_HEIGHT, output_height);
    set_i_(parameters_, NGX_PARAM_PERF_QUALITY,
           QualityFor(render_width, render_height, output_width, output_height));
    int create_flags = NGX_DLSS_FLAG_NONE;
    set_i_(parameters_, NGX_PARAM_DLSS_CREATE_FLAGS, create_flags);
    set_i_(parameters_, NGX_PARAM_DLSS_ENABLE_OUTPUT_SUBRECTS, 0);

    if (create_feature1_) {
      result = create_feature1_(static_cast<VkDevice>(device_.device),
                                VK_NULL_HANDLE, kNgxFeatureSuperSampling, parameters_, &handle_);
    } else {
      result = create_feature_(VK_NULL_HANDLE, kNgxFeatureSuperSampling, parameters_, &handle_);
    }
    if (NGX_FAILED(result) || !handle_) {
      REXLOG_WARN("TemporalUpscaler: NGX CreateFeature failed (0x{:08X})", unsigned(result));
      Destroy();
      return false;
    }

    render_width_ = render_width;
    render_height_ = render_height;
    output_width_ = output_width;
    output_height_ = output_height;
    std::snprintf(provider_version_, sizeof(provider_version_), "NGX DLSS API 0x%X",
                  NGX_API_VERSION);
    REXLOG_INFO("TemporalUpscaler: DLSS {}x{} -> {}x{} using {}", render_width, render_height,
                output_width, output_height, plugin_path_);
    return true;
  }

  LibraryHandle plugin_ = nullptr;
  std::string plugin_path_;
  LibraryHandle core_ = nullptr;
  std::string core_path_;
  NgxInitWithProjectIdFn init_ = nullptr;
  NgxInitProjectIdFn init9_ = nullptr;
  NgxGetCapabilityParametersFn get_capability_parameters_ = nullptr;
  NgxParameterSetUiFn set_ui_ = nullptr;
  NgxParameterSetIFn set_i_ = nullptr;
  NgxParameterSetFFn set_f_ = nullptr;
  NgxParameterSetVoidPointerFn set_pointer_ = nullptr;
  NgxParameterGetUiFn get_ui_ = nullptr;
  NgxCreateFeature1Fn create_feature1_ = nullptr;
  NgxCreateFeatureFn create_feature_ = nullptr;
  NgxEvaluateFeatureFn evaluate_feature_ = nullptr;
  NgxReleaseFeatureFn release_feature_ = nullptr;
  NgxShutdown1Fn shutdown_ = nullptr;
  NgxParameter* parameters_ = nullptr;
  NgxHandle* handle_ = nullptr;
  bool ngx_initialized_ = false;
  TemporalUpscalerDevice device_;
  TemporalUpscalerImage max_render_size_;
  TemporalUpscalerImage max_output_size_;
  TemporalUpscalerCaps caps_;
  uint32_t render_width_ = 0;
  uint32_t render_height_ = 0;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  uint64_t dispatches_ = 0;
  char provider_version_[128] = {};
};

bool OpenNgxCore(LibraryHandle& library_out, std::string& path_out) {
  // Linux driver core: libnvidia-ngx.so.1, plus a copy beside a user-supplied
  // plugin. Windows: the driver installs _nvngx.dll / nvngx.dll.
#if REX_PLATFORM_WIN32
  const std::vector<std::string> names = {"_nvngx.dll", "nvngx.dll"};
#else
  const std::vector<std::string> names = {"libnvidia-ngx.so.1", "libnvidia-ngx.so"};
#endif
  for (const std::string& directory : temporal_upscaler_detail::SearchDirectories()) {
    for (const std::string& name : names) {
      const std::string candidate = (std::filesystem::path(directory) / name).string();
      std::error_code error;
      if (!std::filesystem::is_regular_file(candidate, error)) {
        continue;
      }
      if (!temporal_upscaler_detail::ValidateBinaryFile(candidate)) {
        REXLOG_WARN("TemporalUpscaler: NGX core {} is truncated or not a 64-bit shared object",
                    candidate);
        continue;
      }
      LibraryHandle library = OpenLibrary(candidate);
      if (library) {
        library_out = library;
        path_out = candidate;
        return true;
      }
    }
  }
  // Fall back to the loader's system search path (the driver directory).
  for (const std::string& name : names) {
    LibraryHandle library = OpenLibrary(name);
    if (library) {
      library_out = library;
      path_out = name;
      return true;
    }
  }
  return false;
}

}  // namespace

std::unique_ptr<TemporalUpscaler> CreateDlssTemporalUpscaler() {
  namespace fs = std::filesystem;
#if REX_PLATFORM_WIN32
  const std::vector<std::string> names = {"nvngx_dlss.dll"};
#else
  const std::vector<std::string> names = {"libnvidia-ngx-dlss.so"};
#endif
  const std::string plugin_path = temporal_upscaler_detail::FindLibrary(names);
  if (plugin_path.empty()) {
    REXLOG_INFO("TemporalUpscaler: DLSS plugin not found");
    return nullptr;
  }
  if (!temporal_upscaler_detail::ValidateBinaryFile(plugin_path)) {
    REXLOG_WARN("TemporalUpscaler: DLSS plugin {} is truncated or not a 64-bit shared object",
                plugin_path);
    return nullptr;
  }
  LibraryHandle plugin = OpenLibrary(plugin_path);
  if (!plugin) {
    REXLOG_WARN("TemporalUpscaler: failed to load the DLSS plugin {}", plugin_path);
    return nullptr;
  }
  static const char* const required[] = {"NVSDK_NGX_VULKAN_EvaluateFeature",
                                          "NVSDK_NGX_VULKAN_ReleaseFeature"};
  if (!HasAllSymbols(plugin, required, 2)) {
    REXLOG_WARN("TemporalUpscaler: DLSS plugin {} lacks the NGX exports", plugin_path);
    CloseLibrary(plugin);
    return nullptr;
  }

  LibraryHandle core = nullptr;
  std::string core_path;
  if (!OpenNgxCore(core, core_path)) {
    REXLOG_INFO("TemporalUpscaler: NVIDIA NGX core is not installed; DLSS unavailable");
    CloseLibrary(plugin);
    return nullptr;
  }
  static const char* const core_required[] = {
      "NVSDK_NGX_VULKAN_GetCapabilityParameters", "NVSDK_NGX_VULKAN_Shutdown1",
      "NVSDK_NGX_Parameter_SetUI", "NVSDK_NGX_Parameter_SetI", "NVSDK_NGX_Parameter_SetF",
      "NVSDK_NGX_Parameter_SetVoidPointer", "NVSDK_NGX_Parameter_GetUI"};
  if (!HasAllSymbols(core, core_required, 7)) {
    REXLOG_INFO("TemporalUpscaler: NGX core {} lacks the Vulkan parameter exports", core_path);
    CloseLibrary(plugin);
    CloseLibrary(core);
    return nullptr;
  }
  REXLOG_INFO("TemporalUpscaler: loaded DLSS plugin {} and NGX core {}", plugin_path, core_path);
  return std::make_unique<DlssTemporalUpscaler>(plugin, plugin_path, core, core_path);
}

}  // namespace ui
}  // namespace rex

#else  // !defined(REX_HAS_VULKAN)

namespace rex {
namespace ui {

std::unique_ptr<TemporalUpscaler> CreateDlssTemporalUpscaler() { return nullptr; }

}  // namespace ui
}  // namespace rex

#endif  // defined(REX_HAS_VULKAN)
