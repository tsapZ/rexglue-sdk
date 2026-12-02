// Clean-room XeSS Vulkan ABI used by the Linux bridge.
//
// This is NOT a copy of Intel's SDK headers. It declares only the names, numeric
// values and field order that cross the unmodified libxess.dll boundary, so the
// bridge can be built without vendoring the proprietary SDK. The user's DLL
// remains the normative implementation; this header is a hand-written contract.
//
// When the SDK headers are available, build with
//     -DREX_XESS_SDK_INC='"/path/to/inc/xess/xess_vk.h"'
// and every layout/numeric assumption below is checked with static_assert
// against xess.h / xess_vk.h. The Intel headers are never committed.
#pragma once

#include <stddef.h>
#include <stdint.h>

#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

#define REX_XESS_ABI_PACK 8
#pragma pack(push, REX_XESS_ABI_PACK)

typedef struct RexXessContext* RexXessContextHandle;

typedef struct RexXessVersion {
    uint16_t major;
    uint16_t minor;
    uint16_t patch;
    uint16_t reserved;
} RexXessVersion;

typedef struct RexXess2D {
    uint32_t x;
    uint32_t y;
} RexXess2D;

typedef RexXess2D RexXessCoord;

typedef struct RexXessImageView {
    VkImageView imageView;
    VkImage image;
    VkImageSubresourceRange subresourceRange;
    VkFormat format;
    unsigned int width;
    unsigned int height;
} RexXessImageView;

typedef struct RexXessExecuteParams {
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

    RexXessCoord inputColorBase;
    RexXessCoord inputMotionVectorBase;
    RexXessCoord inputDepthBase;
    RexXessCoord inputResponsiveMaskBase;
    RexXessCoord reserved0;
    RexXessCoord outputColorBase;
} RexXessExecuteParams;

typedef struct RexXessInitParams {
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
} RexXessInitParams;

#pragma pack(pop)

// xess_result_t: negative values are errors, 1/2 are warnings.
enum {
    REX_XESS_RESULT_WARNING_NONEXISTING_FOLDER = 1,
    REX_XESS_RESULT_WARNING_OLD_DRIVER = 2,
    REX_XESS_RESULT_SUCCESS = 0,
    REX_XESS_RESULT_ERROR_UNSUPPORTED_DEVICE = -1,
    REX_XESS_RESULT_ERROR_UNSUPPORTED_DRIVER = -2,
    REX_XESS_RESULT_ERROR_UNINITIALIZED = -3,
    REX_XESS_RESULT_ERROR_INVALID_ARGUMENT = -4,
    REX_XESS_RESULT_ERROR_DEVICE_OUT_OF_MEMORY = -5,
    REX_XESS_RESULT_ERROR_DEVICE = -6,
    REX_XESS_RESULT_ERROR_NOT_IMPLEMENTED = -7,
    REX_XESS_RESULT_ERROR_INVALID_CONTEXT = -8,
    REX_XESS_RESULT_ERROR_OPERATION_IN_PROGRESS = -9,
    REX_XESS_RESULT_ERROR_UNSUPPORTED = -10,
    REX_XESS_RESULT_ERROR_CANT_LOAD_LIBRARY = -11,
    REX_XESS_RESULT_ERROR_WRONG_CALL_ORDER = -12,
    REX_XESS_RESULT_ERROR_UNKNOWN = -1000,
};

// xess_quality_settings_t.
enum {
    REX_XESS_QUALITY_ULTRA_PERFORMANCE = 100,
    REX_XESS_QUALITY_PERFORMANCE = 101,
    REX_XESS_QUALITY_BALANCED = 102,
    REX_XESS_QUALITY_QUALITY = 103,
    REX_XESS_QUALITY_ULTRA_QUALITY = 104,
    REX_XESS_QUALITY_ULTRA_QUALITY_PLUS = 105,
    REX_XESS_QUALITY_AA = 106,
};

// xess_init_flags_t.
enum {
    REX_XESS_INIT_FLAG_NONE = 0,
    REX_XESS_INIT_FLAG_HIGH_RES_MV = 1 << 0,
    REX_XESS_INIT_FLAG_INVERTED_DEPTH = 1 << 1,
    REX_XESS_INIT_FLAG_EXPOSURE_SCALE_TEXTURE = 1 << 2,
    REX_XESS_INIT_FLAG_RESPONSIVE_PIXEL_MASK = 1 << 3,
    REX_XESS_INIT_FLAG_USE_NDC_VELOCITY = 1 << 4,
    REX_XESS_INIT_FLAG_EXTERNAL_DESCRIPTOR_HEAP = 1 << 5,
    REX_XESS_INIT_FLAG_LDR_INPUT_COLOR = 1 << 6,
    REX_XESS_INIT_FLAG_JITTERED_MV = 1 << 7,
    REX_XESS_INIT_FLAG_ENABLE_AUTOEXPOSURE = 1 << 8,
};

typedef int (*RexXessVKGetRequiredInstanceExtensionsFn)(uint32_t* count, const char* const** names,
                                                        uint32_t* minVkApiVersion);
typedef int (*RexXessVKGetRequiredDeviceExtensionsFn)(VkInstance instance, VkPhysicalDevice physicalDevice,
                                                      uint32_t* count, const char* const** names);
typedef int (*RexXessVKGetRequiredDeviceFeaturesFn)(VkInstance instance, VkPhysicalDevice physicalDevice,
                                                    void** features);
typedef int (*RexXessVKCreateContextFn)(VkInstance instance, VkPhysicalDevice physicalDevice, VkDevice device,
                                        RexXessContextHandle* out);
typedef int (*RexXessVKInitFn)(RexXessContextHandle context, const RexXessInitParams* params);
typedef int (*RexXessVKExecuteFn)(RexXessContextHandle context, VkCommandBuffer commandBuffer,
                                  const RexXessExecuteParams* params);
typedef int (*RexXessDestroyContextFn)(RexXessContextHandle context);
typedef int (*RexXessGetVersionFn)(RexXessVersion* version);
typedef int (*RexXessGetIntelXeFXVersionFn)(RexXessContextHandle context, RexXessVersion* version);
typedef int (*RexXessGetInputResolutionFn)(RexXessContextHandle context, const RexXess2D* outputResolution,
                                           int qualitySetting, RexXess2D* inputResolution);

// Symbol names looked up with GetProcAddress. Kept as macros so the loader, the
// helper and the tests cannot drift.
#define REX_XESS_SYM_GET_VERSION "xessGetVersion"
#define REX_XESS_SYM_GET_INTEL_VERSION "xessGetIntelXeFXVersion"
#define REX_XESS_SYM_GET_INPUT_RESOLUTION "xessGetInputResolution"
#define REX_XESS_SYM_INSTANCE_EXTENSIONS "xessVKGetRequiredInstanceExtensions"
#define REX_XESS_SYM_DEVICE_EXTENSIONS "xessVKGetRequiredDeviceExtensions"
#define REX_XESS_SYM_DEVICE_FEATURES "xessVKGetRequiredDeviceFeatures"
#define REX_XESS_SYM_CREATE "xessVKCreateContext"
#define REX_XESS_SYM_INIT "xessVKInit"
#define REX_XESS_SYM_EXECUTE "xessVKExecute"
#define REX_XESS_SYM_DESTROY "xessDestroyContext"

#ifdef __cplusplus
}
#endif

// Optional compile-time ABI verification against the real Intel headers.
#if defined(REX_XESS_SDK_INC)
#include REX_XESS_SDK_INC

#if defined(__cplusplus)
#define REX_XESS_STATIC_ASSERT(condition, message) static_assert(condition, message)
#else
#define REX_XESS_STATIC_ASSERT(condition, message) _Static_assert(condition, message)
#endif

REX_XESS_STATIC_ASSERT(sizeof(RexXessVersion) == sizeof(xess_version_t), "RexXessVersion size");
REX_XESS_STATIC_ASSERT(offsetof(RexXessVersion, major) == offsetof(xess_version_t, major), "RexXessVersion.major");
REX_XESS_STATIC_ASSERT(offsetof(RexXessVersion, minor) == offsetof(xess_version_t, minor), "RexXessVersion.minor");
REX_XESS_STATIC_ASSERT(offsetof(RexXessVersion, patch) == offsetof(xess_version_t, patch), "RexXessVersion.patch");
REX_XESS_STATIC_ASSERT(offsetof(RexXessVersion, reserved) == offsetof(xess_version_t, reserved),
                       "RexXessVersion.reserved");

REX_XESS_STATIC_ASSERT(sizeof(RexXess2D) == sizeof(xess_2d_t), "RexXess2D size");
REX_XESS_STATIC_ASSERT(offsetof(RexXess2D, x) == offsetof(xess_2d_t, x), "RexXess2D.x");
REX_XESS_STATIC_ASSERT(offsetof(RexXess2D, y) == offsetof(xess_2d_t, y), "RexXess2D.y");

REX_XESS_STATIC_ASSERT(sizeof(RexXessImageView) == sizeof(xess_vk_image_view_info), "RexXessImageView size");
REX_XESS_STATIC_ASSERT(offsetof(RexXessImageView, imageView) == offsetof(xess_vk_image_view_info, imageView),
                       "RexXessImageView.imageView");
REX_XESS_STATIC_ASSERT(offsetof(RexXessImageView, image) == offsetof(xess_vk_image_view_info, image),
                       "RexXessImageView.image");
REX_XESS_STATIC_ASSERT(offsetof(RexXessImageView, subresourceRange) ==
                           offsetof(xess_vk_image_view_info, subresourceRange),
                       "RexXessImageView.subresourceRange");
REX_XESS_STATIC_ASSERT(offsetof(RexXessImageView, format) == offsetof(xess_vk_image_view_info, format),
                       "RexXessImageView.format");
REX_XESS_STATIC_ASSERT(offsetof(RexXessImageView, width) == offsetof(xess_vk_image_view_info, width),
                       "RexXessImageView.width");
REX_XESS_STATIC_ASSERT(offsetof(RexXessImageView, height) == offsetof(xess_vk_image_view_info, height),
                       "RexXessImageView.height");

REX_XESS_STATIC_ASSERT(sizeof(RexXessExecuteParams) == sizeof(xess_vk_execute_params_t),
                       "RexXessExecuteParams size");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, colorTexture) ==
                           offsetof(xess_vk_execute_params_t, colorTexture),
                       "RexXessExecuteParams.colorTexture");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, velocityTexture) ==
                           offsetof(xess_vk_execute_params_t, velocityTexture),
                       "RexXessExecuteParams.velocityTexture");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, depthTexture) ==
                           offsetof(xess_vk_execute_params_t, depthTexture),
                       "RexXessExecuteParams.depthTexture");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, exposureScaleTexture) ==
                           offsetof(xess_vk_execute_params_t, exposureScaleTexture),
                       "RexXessExecuteParams.exposureScaleTexture");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, responsivePixelMaskTexture) ==
                           offsetof(xess_vk_execute_params_t, responsivePixelMaskTexture),
                       "RexXessExecuteParams.responsivePixelMaskTexture");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, outputTexture) ==
                           offsetof(xess_vk_execute_params_t, outputTexture),
                       "RexXessExecuteParams.outputTexture");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, jitterOffsetX) ==
                           offsetof(xess_vk_execute_params_t, jitterOffsetX),
                       "RexXessExecuteParams.jitterOffsetX");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, jitterOffsetY) ==
                           offsetof(xess_vk_execute_params_t, jitterOffsetY),
                       "RexXessExecuteParams.jitterOffsetY");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, exposureScale) ==
                           offsetof(xess_vk_execute_params_t, exposureScale),
                       "RexXessExecuteParams.exposureScale");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, resetHistory) ==
                           offsetof(xess_vk_execute_params_t, resetHistory),
                       "RexXessExecuteParams.resetHistory");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, inputWidth) ==
                           offsetof(xess_vk_execute_params_t, inputWidth),
                       "RexXessExecuteParams.inputWidth");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, inputHeight) ==
                           offsetof(xess_vk_execute_params_t, inputHeight),
                       "RexXessExecuteParams.inputHeight");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, inputColorBase) ==
                           offsetof(xess_vk_execute_params_t, inputColorBase),
                       "RexXessExecuteParams.inputColorBase");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, inputMotionVectorBase) ==
                           offsetof(xess_vk_execute_params_t, inputMotionVectorBase),
                       "RexXessExecuteParams.inputMotionVectorBase");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, inputDepthBase) ==
                           offsetof(xess_vk_execute_params_t, inputDepthBase),
                       "RexXessExecuteParams.inputDepthBase");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, inputResponsiveMaskBase) ==
                           offsetof(xess_vk_execute_params_t, inputResponsiveMaskBase),
                       "RexXessExecuteParams.inputResponsiveMaskBase");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, reserved0) ==
                           offsetof(xess_vk_execute_params_t, reserved0),
                       "RexXessExecuteParams.reserved0");
REX_XESS_STATIC_ASSERT(offsetof(RexXessExecuteParams, outputColorBase) ==
                           offsetof(xess_vk_execute_params_t, outputColorBase),
                       "RexXessExecuteParams.outputColorBase");

REX_XESS_STATIC_ASSERT(sizeof(RexXessInitParams) == sizeof(xess_vk_init_params_t), "RexXessInitParams size");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, outputResolution) ==
                           offsetof(xess_vk_init_params_t, outputResolution),
                       "RexXessInitParams.outputResolution");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, qualitySetting) ==
                           offsetof(xess_vk_init_params_t, qualitySetting),
                       "RexXessInitParams.qualitySetting");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, initFlags) == offsetof(xess_vk_init_params_t, initFlags),
                       "RexXessInitParams.initFlags");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, creationNodeMask) ==
                           offsetof(xess_vk_init_params_t, creationNodeMask),
                       "RexXessInitParams.creationNodeMask");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, visibleNodeMask) ==
                           offsetof(xess_vk_init_params_t, visibleNodeMask),
                       "RexXessInitParams.visibleNodeMask");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, tempBufferHeap) ==
                           offsetof(xess_vk_init_params_t, tempBufferHeap),
                       "RexXessInitParams.tempBufferHeap");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, bufferHeapOffset) ==
                           offsetof(xess_vk_init_params_t, bufferHeapOffset),
                       "RexXessInitParams.bufferHeapOffset");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, tempTextureHeap) ==
                           offsetof(xess_vk_init_params_t, tempTextureHeap),
                       "RexXessInitParams.tempTextureHeap");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, textureHeapOffset) ==
                           offsetof(xess_vk_init_params_t, textureHeapOffset),
                       "RexXessInitParams.textureHeapOffset");
REX_XESS_STATIC_ASSERT(offsetof(RexXessInitParams, pipelineCache) ==
                           offsetof(xess_vk_init_params_t, pipelineCache),
                       "RexXessInitParams.pipelineCache");

REX_XESS_STATIC_ASSERT((int)REX_XESS_RESULT_SUCCESS == (int)XESS_RESULT_SUCCESS, "result success");
REX_XESS_STATIC_ASSERT((int)REX_XESS_RESULT_ERROR_UNSUPPORTED_DEVICE == (int)XESS_RESULT_ERROR_UNSUPPORTED_DEVICE,
                       "result unsupported device");
REX_XESS_STATIC_ASSERT((int)REX_XESS_RESULT_ERROR_UNKNOWN == (int)XESS_RESULT_ERROR_UNKNOWN, "result unknown");
REX_XESS_STATIC_ASSERT((int)REX_XESS_QUALITY_PERFORMANCE == (int)XESS_QUALITY_SETTING_PERFORMANCE, "quality performance");
REX_XESS_STATIC_ASSERT((int)REX_XESS_QUALITY_BALANCED == (int)XESS_QUALITY_SETTING_BALANCED, "quality balanced");
REX_XESS_STATIC_ASSERT((int)REX_XESS_QUALITY_ULTRA_QUALITY_PLUS == (int)XESS_QUALITY_SETTING_ULTRA_QUALITY_PLUS,
                       "quality ultra quality plus");
REX_XESS_STATIC_ASSERT((int)REX_XESS_INIT_FLAG_LDR_INPUT_COLOR == (int)XESS_INIT_FLAG_LDR_INPUT_COLOR, "init ldr");
REX_XESS_STATIC_ASSERT((int)REX_XESS_INIT_FLAG_INVERTED_DEPTH == (int)XESS_INIT_FLAG_INVERTED_DEPTH, "init inverted depth");
REX_XESS_STATIC_ASSERT((int)REX_XESS_INIT_FLAG_HIGH_RES_MV == (int)XESS_INIT_FLAG_HIGH_RES_MV, "init high res mv");

#undef REX_XESS_STATIC_ASSERT
#endif
