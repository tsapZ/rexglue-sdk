#pragma once
/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Minimal FFX (FidelityFX) C API declarations used by the runtime FSR 4
// provider. These are interface facts (entry point names, enum values and field
// order) of AMD's publicly documented, MIT-licensed FFX API, restated here so
// rexglue-sdk does not need the FidelityFX SDK headers in a default build and
// does not vendor any AMD binary. The normative reference is the FidelityFX
// SDK 2.4 api/include/ffx_api.h, ffx_api_types.h, vk/ffx_api_vk.h and
// upscalers/include/ffx_upscale.h.

#include <cstdint>

#include <vulkan/vulkan.h>

namespace rex {
namespace ui {
namespace ffx {

using Context = void*;
using ReturnCode = uint32_t;

constexpr ReturnCode kReturnOk = 0;
constexpr ReturnCode kReturnError = 1;

using StructType = uint64_t;

struct ApiHeader {
  StructType type;
  ApiHeader* pNext;
};

struct Dimensions2D {
  uint32_t width;
  uint32_t height;
};

struct FloatCoords2D {
  float x;
  float y;
};

enum SurfaceFormat : uint32_t {
  kSurfaceFormatUnknown = 0,
  kSurfaceFormatR10G10B10A2Unorm = 17,
  kSurfaceFormatR16G16Float = 18,
  kSurfaceFormatR8Unorm = 25,
  kSurfaceFormatR32Float = 28,
};

enum ResourceUsage : uint32_t {
  kResourceUsageReadOnly = 0,
  kResourceUsageUav = (1u << 1),
  kResourceUsageDepthTarget = (1u << 2),
};

enum ResourceState : uint32_t {
  kResourceStateUnorderedAccess = (1u << 1),
  kResourceStateComputeRead = (1u << 2),
  kResourceStatePixelRead = (1u << 3),
  kResourceStatePixelComputeRead = (1u << 3) | (1u << 2),
};

enum ResourceType : uint32_t {
  kResourceTypeBuffer = 0,
  kResourceTypeTexture1D = 1,
  kResourceTypeTexture2D = 2,
  kResourceTypeTextureCube = 3,
  kResourceTypeTexture3D = 4,
};

struct ResourceDescription {
  uint32_t type;
  uint32_t format;
  union {
    uint32_t width;
    uint32_t size;
  };
  union {
    uint32_t height;
    uint32_t stride;
  };
  union {
    uint32_t depth;
    uint32_t alignment;
  };
  uint32_t mip_count;
  uint32_t flags;
  uint32_t usage;
};

struct Resource {
  void* resource;
  ResourceDescription description;
  uint32_t state;
};

using ApiMessage = void (*)(uint32_t type, const wchar_t* message);
using Alloc = void* (*)(void* user_data, uint64_t size);
using Dealloc = void (*)(void* user_data, void* memory);

struct AllocationCallbacks {
  void* user_data;
  Alloc alloc;
  Dealloc dealloc;
};

constexpr StructType kCreateContextDescTypeUpscale = 0x00010000u;
constexpr StructType kCreateContextDescTypeUpscaleVersion = 0x0001000Bu;
constexpr StructType kDispatchDescTypeUpscale = 0x00010001u;
constexpr StructType kQueryDescTypeGetProviderVersion = 6u;
constexpr StructType kCreateContextDescTypeBackendVk = 0x01000003u;

constexpr uint32_t kUpscalerVersion = (4u << 22) | (1u << 12) | 2u;

enum CreateContextUpscaleFlags : uint32_t {
  kUpscaleEnableHighDynamicRange = (1u << 0),
  kUpscaleEnableDisplayResolutionMotionVectors = (1u << 1),
  kUpscaleEnableMotionVectorsJitterCancellation = (1u << 2),
  kUpscaleEnableDepthInverted = (1u << 3),
  kUpscaleEnableDepthInfinite = (1u << 4),
  kUpscaleEnableAutoExposure = (1u << 5),
  kUpscaleEnableDynamicResolution = (1u << 6),
  kUpscaleEnableNonLinearColorSpace = (1u << 8),
};

enum DispatchUpscaleFlags : uint32_t {
  kUpscaleFlagNonLinearColorSrgb = (1u << 1),
};

struct CreateContextDescUpscale {
  ApiHeader header;
  uint32_t flags;
  Dimensions2D max_render_size;
  Dimensions2D max_upscale_size;
  ApiMessage fp_message;
};

struct CreateContextDescUpscaleVersion {
  ApiHeader header;
  uint32_t version;
};

struct VkDeviceContext {
  VkDevice vk_device;
  VkPhysicalDevice vk_physical_device;
  PFN_vkGetDeviceProcAddr vk_device_proc_addr;
};

struct CreateBackendVkDesc {
  ApiHeader header;
  VkDeviceContext device_context;
};

struct DispatchDescUpscale {
  ApiHeader header;
  void* command_list;
  Resource color;
  Resource depth;
  Resource motion_vectors;
  Resource exposure;
  Resource reactive;
  Resource transparency_and_composition;
  Resource output;
  FloatCoords2D jitter_offset;
  FloatCoords2D motion_vector_scale;
  Dimensions2D render_size;
  Dimensions2D upscale_size;
  bool enable_sharpening;
  float sharpness;
  float frame_time_delta;
  float pre_exposure;
  bool reset;
  float camera_near;
  float camera_far;
  float camera_fov_angle_vertical;
  float view_space_to_meters_factor;
  uint32_t flags;
};

struct QueryGetProviderVersion {
  ApiHeader header;
  uint64_t version_id;
  const char* version_name;
};

using PfnCreateContext = ReturnCode (*)(Context* context, ApiHeader* desc,
                                        const AllocationCallbacks* memory_callbacks);
using PfnDestroyContext = ReturnCode (*)(Context* context,
                                         const AllocationCallbacks* memory_callbacks);
using PfnQuery = ReturnCode (*)(Context* context, ApiHeader* desc);
using PfnDispatch = ReturnCode (*)(Context* context, const ApiHeader* desc);

inline uint32_t SurfaceFormatFromVk(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return 3;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 4;
    case VK_FORMAT_R32G32_SFLOAT:
      return 6;
    case VK_FORMAT_R8G8B8A8_UNORM:
      return 10;
    case VK_FORMAT_R8G8B8A8_SNORM:
      return 11;
    case VK_FORMAT_R8G8B8A8_SRGB:
      return 12;
    case VK_FORMAT_B8G8R8A8_UNORM:
      return 14;
    case VK_FORMAT_B8G8R8A8_SRGB:
      return 15;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
      return 16;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return kSurfaceFormatR10G10B10A2Unorm;
    case VK_FORMAT_R16G16_SFLOAT:
      return kSurfaceFormatR16G16Float;
    case VK_FORMAT_R16_SFLOAT:
      return 21;
    case VK_FORMAT_R8_UNORM:
      return kSurfaceFormatR8Unorm;
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_D32_SFLOAT:
      return kSurfaceFormatR32Float;
    default:
      return kSurfaceFormatUnknown;
  }
}

inline bool IsDepthFormat(VkFormat format) {
  switch (format) {
    case VK_FORMAT_D16_UNORM:
    case VK_FORMAT_D32_SFLOAT:
    case VK_FORMAT_D16_UNORM_S8_UINT:
    case VK_FORMAT_D24_UNORM_S8_UINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
      return true;
    default:
      return false;
  }
}

inline ResourceDescription ImageDescription(const VkImageCreateInfo& create_info,
                                            uint32_t additional_usage) {
  ResourceDescription description = {};
  description.flags = 0;
  description.usage = kResourceUsageReadOnly | additional_usage;
  if (IsDepthFormat(create_info.format)) {
    description.usage |= kResourceUsageDepthTarget;
  }
  if (create_info.usage & VK_IMAGE_USAGE_STORAGE_BIT) {
    description.usage |= kResourceUsageUav;
  }
  description.width = create_info.extent.width;
  description.height = create_info.extent.height;
  description.mip_count = create_info.mipLevels;
  description.format = SurfaceFormatFromVk(create_info.format);
  switch (create_info.imageType) {
    case VK_IMAGE_TYPE_1D:
      description.type = kResourceTypeTexture1D;
      break;
    case VK_IMAGE_TYPE_2D:
      description.depth = create_info.arrayLayers;
      description.type = (create_info.flags & VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT)
                             ? kResourceTypeTextureCube
                             : kResourceTypeTexture2D;
      break;
    case VK_IMAGE_TYPE_3D:
      description.depth = create_info.extent.depth;
      description.type = kResourceTypeTexture3D;
      break;
    default:
      break;
  }
  return description;
}

inline Resource MakeResource(void* image, const ResourceDescription& description, uint32_t state) {
  Resource resource = {};
  resource.resource = image;
  resource.description = description;
  resource.state = state;
  return resource;
}

}  // namespace ffx
}  // namespace ui
}  // namespace rex
