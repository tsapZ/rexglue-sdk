#pragma once
/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Minimal clean-room NGX (NVIDIA DLSS) Vulkan ABI.
//
// This is not a copy of NVIDIA's headers: the DLSS SDK headers are published
// under LicenseRef-NvidiaProprietary, so this repository does not commit them.
// Only the entry-point names, enum values, parameter names and field order that
// cross the unmodified NVIDIA driver/plugin boundary are declared here. The
// user-supplied libnvidia-ngx-dlss.so / nvngx_dlss.dll and the driver-provided
// NGX core remain the normative implementation.

#include <stdbool.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#if defined(_WIN32)
#define NGX_CONV __cdecl
#else
#define NGX_CONV
#endif

// NVSDK_NGX_VERSION_API_MACRO (v310.9.16).
#define NGX_API_VERSION 0x0000015u

struct NgxParameter;
struct NgxHandle;

// NVSDK_NGX_Result.
enum NgxResult : int {
  kNgxResultSuccess = 0x1,
  kNgxResultFail = (int)0xBAD00000u,
  kNgxResultFailNotInitialized = (int)0xBAD00007u,
  kNgxResultFailFeatureNotSupported = (int)0xBAD00001u,
  kNgxResultFailPlatformError = (int)0xBAD00002u,
  kNgxResultFailInvalidParameter = (int)0xBAD00005u,
  kNgxResultFailMissingInput = (int)0xBAD0000Au,
  kNgxResultFailUnableToInitializeFeature = (int)0xBAD0000Bu,
  kNgxResultFailUnableToWriteToAppDataPath = (int)0xBAD0000Fu,
};
#define NGX_FAILED(result) (((result) & 0xFFF00000) == (int)0xBAD00000u)
#define NGX_SUCCEEDED(result) (!NGX_FAILED(result))

// NVSDK_NGX_Feature / NVSDK_NGX_EngineType / NVSDK_NGX_Application_Identifier_Type.
enum { kNgxFeatureSuperSampling = 1 };
enum { kNgxEngineTypeCustom = 0 };
enum { kNgxIdentifierProjectId = 1 };

// NVSDK_NGX_PerfQuality_Value.
enum {
  kNgxPerfQualityMaxPerf = 0,
  kNgxPerfQualityBalanced = 1,
  kNgxPerfQualityMaxQuality = 2,
  kNgxPerfQualityUltraPerformance = 3,
  kNgxPerfQualityUltraQuality = 4,
  kNgxPerfQualityDlaa = 5,
};

// NVSDK_NGX_DLSS_Feature_Flags.
#define NGX_DLSS_FLAG_NONE 0
#define NGX_DLSS_FLAG_IS_HDR (1 << 0)
#define NGX_DLSS_FLAG_MV_LOW_RES (1 << 1)
#define NGX_DLSS_FLAG_MV_JITTERED (1 << 2)
#define NGX_DLSS_FLAG_DEPTH_INVERTED (1 << 3)
#define NGX_DLSS_FLAG_ALPHA_UPSCALING (1 << 7)

// NVSDK_NGX_Parameter_* names.
#define NGX_PARAM_WIDTH "Width"
#define NGX_PARAM_HEIGHT "Height"
#define NGX_PARAM_OUT_WIDTH "OutWidth"
#define NGX_PARAM_OUT_HEIGHT "OutHeight"
#define NGX_PARAM_PERF_QUALITY "PerfQualityValue"
#define NGX_PARAM_CREATION_NODE_MASK "CreationNodeMask"
#define NGX_PARAM_VISIBILITY_NODE_MASK "VisibilityNodeMask"
#define NGX_PARAM_DLSS_CREATE_FLAGS "DLSS.Feature.Create.Flags"
#define NGX_PARAM_DLSS_ENABLE_OUTPUT_SUBRECTS "DLSS.Enable.Output.Subrects"
#define NGX_PARAM_SUPER_SAMPLING_AVAILABLE "SuperSampling.Available"
#define NGX_PARAM_COLOR "Color"
#define NGX_PARAM_OUTPUT "Output"
#define NGX_PARAM_DEPTH "Depth"
#define NGX_PARAM_MOTION_VECTORS "MotionVectors"
#define NGX_PARAM_JITTER_X "Jitter.Offset.X"
#define NGX_PARAM_JITTER_Y "Jitter.Offset.Y"
#define NGX_PARAM_MV_SCALE_X "MV.Scale.X"
#define NGX_PARAM_MV_SCALE_Y "MV.Scale.Y"
#define NGX_PARAM_RESET "Reset"
#define NGX_PARAM_SHARPNESS "Sharpness"
#define NGX_PARAM_PRE_EXPOSURE "DLSS.Pre.Exposure"
#define NGX_PARAM_FRAME_TIME_DELTA_MS "FrameTimeDeltaInMsec"

// NVSDK_NGX_PathListInfo / NVSDK_NGX_LoggingInfo / NVSDK_NGX_FeatureCommonInfo.
typedef struct NgxPathListInfo {
  const wchar_t* const* Path;
  unsigned Length;
} NgxPathListInfo;

typedef struct NgxLoggingInfo {
  void(NGX_CONV* LoggingCallback)(const char*, int, int);
  int MinimumLoggingLevel;
  bool DisableOtherLoggingSinks;
} NgxLoggingInfo;

typedef struct NgxFeatureCommonInfo {
  NgxPathListInfo PathListInfo;
  void* InternalData;
  NgxLoggingInfo LoggingInfo;
} NgxFeatureCommonInfo;

// NVSDK_NGX_ProjectIdDescription / NVSDK_NGX_Application_Identifier.
typedef struct NgxProjectIdDescription {
  const char* ProjectId;
  int EngineType;
  const char* EngineVersion;
} NgxProjectIdDescription;

typedef struct NgxApplicationIdentifier {
  int IdentifierType;
  union {
    NgxProjectIdDescription ProjectDesc;
    unsigned long long ApplicationId;
  } v;
} NgxApplicationIdentifier;

// NVSDK_NGX_FeatureDiscoveryInfo / NVSDK_NGX_FeatureRequirement.
typedef struct NgxFeatureDiscoveryInfo {
  int SDKVersion;
  int FeatureID;
  NgxApplicationIdentifier Identifier;
  const wchar_t* ApplicationDataPath;
  const NgxFeatureCommonInfo* FeatureInfo;
} NgxFeatureDiscoveryInfo;

typedef struct NgxFeatureRequirement {
  int FeatureSupported;
  unsigned MinHWArchitecture;
  char MinOSVersion[255];
} NgxFeatureRequirement;

// NVSDK_NGX_ImageViewInfo_VK / NVSDK_NGX_BufferInfo_VK / NVSDK_NGX_Resource_VK.
typedef struct NgxImageViewInfoVk {
  VkImageView ImageView;
  VkImage Image;
  VkImageSubresourceRange SubresourceRange;
  VkFormat Format;
  unsigned Width;
  unsigned Height;
} NgxImageViewInfoVk;

typedef struct NgxBufferInfoVk {
  VkBuffer Buffer;
  unsigned SizeInBytes;
} NgxBufferInfoVk;

typedef struct NgxResourceVk {
  union {
    NgxImageViewInfoVk ImageViewInfo;
    NgxBufferInfoVk BufferInfo;
  } Resource;
  // NVSDK_NGX_RESOURCE_VK_TYPE_VK_IMAGEVIEW = 0, _VK_BUFFER = 1.
  int Type;
  bool ReadWrite;
} NgxResourceVk;

// Entry points.
typedef int(NGX_CONV* NgxInitWithProjectIdFn)(
    const char* project_id, int engine_type, const char* engine_version,
    const wchar_t* application_data_path, VkInstance instance, VkPhysicalDevice physical_device,
    VkDevice device, PFN_vkGetInstanceProcAddr get_instance_proc_addr,
    PFN_vkGetDeviceProcAddr get_device_proc_addr, const NgxFeatureCommonInfo* feature_info,
    int sdk_version);
typedef int(NGX_CONV* NgxInitProjectIdFn)(
    const char* project_id, int engine_type, const char* engine_version,
    const wchar_t* application_data_path, VkInstance instance, VkPhysicalDevice physical_device,
    VkDevice device, int sdk_version, const NgxFeatureCommonInfo* feature_info);
typedef int(NGX_CONV* NgxGetCapabilityParametersFn)(NgxParameter** out_parameters);
typedef void(NGX_CONV* NgxParameterSetUiFn)(NgxParameter*, const char*, unsigned);
typedef void(NGX_CONV* NgxParameterSetIFn)(NgxParameter*, const char*, int);
typedef void(NGX_CONV* NgxParameterSetFFn)(NgxParameter*, const char*, float);
typedef void(NGX_CONV* NgxParameterSetVoidPointerFn)(NgxParameter*, const char*, void*);
typedef int(NGX_CONV* NgxParameterGetUiFn)(NgxParameter*, const char*, unsigned*);
typedef int(NGX_CONV* NgxParameterGetUllFn)(NgxParameter*, const char*, unsigned long long*);
typedef int(NGX_CONV* NgxCreateFeature1Fn)(VkDevice, VkCommandBuffer, int feature,
                                           NgxParameter*, NgxHandle**);
typedef int(NGX_CONV* NgxCreateFeatureFn)(VkCommandBuffer, int feature, NgxParameter*,
                                          NgxHandle**);
typedef int(NGX_CONV* NgxEvaluateFeatureFn)(VkCommandBuffer, const NgxHandle*, NgxParameter*,
                                            void*);
typedef int(NGX_CONV* NgxReleaseFeatureFn)(NgxHandle*);
typedef int(NGX_CONV* NgxShutdown1Fn)(VkDevice);
typedef int(NGX_CONV* NgxGetFeatureRequirementsFn)(VkInstance, VkPhysicalDevice,
                                                   const NgxFeatureDiscoveryInfo*,
                                                   NgxFeatureRequirement*);
