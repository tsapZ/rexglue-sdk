#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <compare>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <vulkan/vulkan_core.h>
#include <xxhash.h>

#include <rex/graphics/edram_layout.h>
#include <rex/math.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/register_file.h>
#include <rex/graphics/registers.h>
#include <rex/graphics/util/draw.h>
#include <rex/graphics/xenos.h>

#include "host_helpers.h"

namespace rex::ui::vulkan {
class VulkanDevice;
}  // namespace rex::ui::vulkan

namespace rex::graphics::native {

inline constexpr VkPipelineStageFlags kAllShaderReadStages =
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;

constexpr bool RectCoversRect(VkRect2D outer, VkRect2D inner) {
  if (outer.offset.x > inner.offset.x || outer.offset.y > inner.offset.y) {
    return false;
  }
  const int64_t outer_right = int64_t(outer.offset.x) + int64_t(outer.extent.width);
  const int64_t outer_bottom = int64_t(outer.offset.y) + int64_t(outer.extent.height);
  const int64_t inner_right = int64_t(inner.offset.x) + int64_t(inner.extent.width);
  const int64_t inner_bottom = int64_t(inner.offset.y) + int64_t(inner.extent.height);
  return outer_right >= inner_right && outer_bottom >= inner_bottom;
}

constexpr bool IsAverageResolveFormat(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_B5G6R5_UNORM_PACK16:
    case VK_FORMAT_R5G5B5A1_UNORM_PACK16:
    case VK_FORMAT_R4G4B4A4_UNORM_PACK16:
    case VK_FORMAT_R8_UNORM:
    case VK_FORMAT_R8G8_UNORM:
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_UNORM:
    case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R16G16B16A16_UNORM:
    case VK_FORMAT_R16G16B16A16_SNORM:
    case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT:
    case VK_FORMAT_R32G32B32A32_SFLOAT:
      return true;
    default:
      return false;
  }
}

constexpr bool CanFoldInlineMsaaResolve(
    bool is_depth_resolve, bool is_compute_resolve, bool format_convert, bool source_equals_dest,
    VkSampleCountFlagBits source_samples, VkSampleCountFlagBits dest_samples,
    VkFormat source_format, VkFormat dest_format, VkImageAspectFlags source_aspects,
    VkImageAspectFlags dest_aspects, uint32_t source_layers, uint32_t dest_layers,
    uint32_t dest_layer, VkOffset2D source_offset, VkOffset2D dest_offset, VkExtent2D source_extent,
    VkExtent2D dest_extent, VkExtent2D resolve_extent, VkExtent2D attachment_extent,
    VkExtent2D covered, bool needs_full_clear, bool fold_deferred, VkExtent2D fold_clear_extent) {
  if (is_depth_resolve || is_compute_resolve || format_convert || source_equals_dest ||
      needs_full_clear || !resolve_extent.width || !resolve_extent.height) {
    return false;
  }
  if (source_samples == VK_SAMPLE_COUNT_1_BIT || dest_samples != VK_SAMPLE_COUNT_1_BIT) {
    return false;
  }
  if (source_format != dest_format || !IsAverageResolveFormat(source_format)) {
    return false;
  }
  if (source_aspects != VK_IMAGE_ASPECT_COLOR_BIT || dest_aspects != VK_IMAGE_ASPECT_COLOR_BIT) {
    return false;
  }
  if (source_layers != 1 || dest_layers != 1 || dest_layer != 0) {
    return false;
  }
  if (source_offset.x != 0 || source_offset.y != 0 || dest_offset.x != 0 || dest_offset.y != 0) {
    return false;
  }
  if (source_extent.width < resolve_extent.width ||
      source_extent.height < resolve_extent.height ||
      dest_extent.width < resolve_extent.width || dest_extent.height < resolve_extent.height ||
      attachment_extent.width < resolve_extent.width ||
      attachment_extent.height < resolve_extent.height ||
      covered.width > resolve_extent.width || covered.height > resolve_extent.height) {
    return false;
  }
  if (fold_deferred && (fold_clear_extent.width != resolve_extent.width ||
                        fold_clear_extent.height != resolve_extent.height)) {
    return false;
  }
  return true;
}

// Host sampler state derived from a guest sampler binding. Also the device-lifetime
// cache key, so it must order identically to how it compares.
struct DrawSampler {
  VkFilter min_filter = VK_FILTER_NEAREST;
  VkFilter mag_filter = VK_FILTER_NEAREST;
  VkSamplerMipmapMode mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
  float max_lod = 0.0f;
  VkSamplerAddressMode address_u = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VkSamplerAddressMode address_v = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  VkSamplerAddressMode address_w = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  // Guest border color, only meaningful with a border address mode.
  xenos::BorderColor border_color = xenos::BorderColor::k_ABGR_Black;
  float min_lod = 0.0f;
  // 0 when anisotropic filtering is disabled.
  float max_anisotropy = 0.0f;
  // non_seamless_cube_map is hot-reloadable, so it is part of the sampler's identity.
  bool non_seamless_cube = false;
  auto operator<=>(const DrawSampler&) const = default;
};

// Hashes only the initialized fields so equal sampler states always map to the
// same bucket regardless of any padding in the struct.
struct DrawSamplerHash {
  size_t operator()(const DrawSampler& key) const noexcept {
    uint64_t h = uint64_t(key.min_filter) | (uint64_t(key.mag_filter) << 4) |
                 (uint64_t(key.mip_mode) << 8) | (uint64_t(key.address_u) << 12) |
                 (uint64_t(key.address_v) << 16) | (uint64_t(key.address_w) << 20) |
                 (uint64_t(key.border_color) << 24) | (uint64_t(key.non_seamless_cube) << 28);
    h = (h ^ uint64_t(std::bit_cast<uint32_t>(key.max_lod)) * 0x9E3779B97F4A7C15ull) *
        0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t(std::bit_cast<uint32_t>(key.min_lod)) |
          (uint64_t(std::bit_cast<uint32_t>(key.max_anisotropy)) << 32)) *
         0x94D049BB133111EBull;
    return size_t(h ^ (h >> 32));
  }
};

// Everything that determines the uploaded host texel data of a guest texture.
// The view swizzle is deliberately excluded because a single image is sampled
// with several component mappings.
struct GuestTextureKey {
  uint32_t base_page = 0;
  uint32_t mip_page = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t array_layers = 1;
  xenos::TextureFormat format = xenos::TextureFormat::k_8_8_8_8;
  xenos::DataDimension dimension = xenos::DataDimension::k2DOrStacked;
  bool tiled = false;
  bool packed_mips = false;
  xenos::Endian endianness = xenos::Endian::kNone;
  uint32_t pitch = 0;
  uint32_t mip_max = 0;
  // 3D texture depth (1 otherwise).
  uint32_t depth = 1;
  // Only set for formats whose CPU unpacking depends on the sign.
  bool is_signed = false;
  // Created with VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT for an SNORM view, only
  // when signed components are fetched, so other images keep compression.
  bool signed_view = false;
  auto operator<=>(const GuestTextureKey&) const = default;
};

// Hashes only the initialized fields, so the padding between the bool flags and
// the following enum can never make two identical keys hash differently.
struct GuestTextureKeyHash {
  size_t operator()(const GuestTextureKey& key) const noexcept {
    uint64_t h = (uint64_t(key.base_page) | (uint64_t(key.mip_page) << 32)) * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t(key.width) | (uint64_t(key.height) << 16) |
          (uint64_t(key.array_layers) << 32) | (uint64_t(key.depth) << 48)) *
         0xBF58476D1CE4E5B9ull;
    const uint64_t flags = uint64_t(key.format) | (uint64_t(key.dimension) << 8) |
                           (uint64_t(key.tiled) << 12) | (uint64_t(key.packed_mips) << 13) |
                           (uint64_t(key.endianness) << 14) | (uint64_t(key.mip_max) << 18) |
                           (uint64_t(key.is_signed) << 24) | (uint64_t(key.signed_view) << 25) |
                           (uint64_t(key.pitch) << 32);
    h ^= flags * 0x94D049BB133111EBull;
    return size_t(h ^ (h >> 32));
  }
};

// Number of components a guest texture format actually samples. Single-channel
// formats replicate R into all channels, two-channel ones replicate G into B
// and A, matching the host format swizzle of the Xenos Vulkan backend.
constexpr uint32_t TextureChannelCount(xenos::TextureFormat format) {
  switch (format) {
    case xenos::TextureFormat::k_8:
    case xenos::TextureFormat::k_8_A:
    case xenos::TextureFormat::k_8_B:
    case xenos::TextureFormat::k_32_FLOAT:
    case xenos::TextureFormat::k_24_8:
    case xenos::TextureFormat::k_24_8_FLOAT:
    case xenos::TextureFormat::k_16:
    case xenos::TextureFormat::k_16_EXPAND:
    case xenos::TextureFormat::k_16_FLOAT:
    case xenos::TextureFormat::k_DXT3A:
    case xenos::TextureFormat::k_DXT5A:
      return 1;
    case xenos::TextureFormat::k_8_8:
    case xenos::TextureFormat::k_16_16:
    case xenos::TextureFormat::k_16_16_EXPAND:
    case xenos::TextureFormat::k_16_16_FLOAT:
    case xenos::TextureFormat::k_32_32_FLOAT:
    case xenos::TextureFormat::k_DXN:
    case xenos::TextureFormat::k_CTX1:
      return 2;
    case xenos::TextureFormat::k_5_6_5:
    case xenos::TextureFormat::k_10_11_11:
    case xenos::TextureFormat::k_10_11_11_AS_16_16_16_16:
    case xenos::TextureFormat::k_11_11_10:
    case xenos::TextureFormat::k_11_11_10_AS_16_16_16_16:
      return 3;
    default:
      return 4;
  }
}

// Host 12-bit texture swizzle word matching SpirvShaderTranslator's
// SystemConstants::texture_swizzles encoding. One- and two-channel formats
// replicate the stored components into the unused ones, matching the Xenos
// Vulkan host format swizzle. 32bpp 3/4-channel resolves copied with
// copy_dest_swap store red and blue swapped, which the guest fetch swizzle
// (0x60A BGRA or 0xA0A BGR1) normally undoes - swap_red_blue applies that swap
// here for cached resolves that keep the EDRAM RGBA order.
constexpr uint32_t MakeHostTextureSwizzle(uint32_t fetch_swizzle, uint32_t channel_count,
                                          bool swap_red_blue) {
  const uint32_t first = channel_count >= 3 && swap_red_blue ? 2u : 0u;
  const uint32_t third = channel_count >= 3 && swap_red_blue ? 0u : 2u;
  const std::array<uint32_t, 8> swizzles{
      first,
      channel_count == 1 ? 0u : 1u,
      channel_count == 1 ? 0u : channel_count == 2 ? 1u : third,
      channel_count == 1 ? 0u : channel_count == 2 ? 1u : channel_count == 3 ? third : 3u,
      uint32_t(xenos::XE_GPU_TEXTURE_SWIZZLE_0),
      uint32_t(xenos::XE_GPU_TEXTURE_SWIZZLE_1),
      uint32_t(xenos::XE_GPU_TEXTURE_SWIZZLE_0),
      uint32_t(xenos::XE_GPU_TEXTURE_SWIZZLE_0)};
  return swizzles[fetch_swizzle & 7] | (swizzles[(fetch_swizzle >> 3) & 7] << 3) |
         (swizzles[(fetch_swizzle >> 6) & 7] << 6) |
         (swizzles[(fetch_swizzle >> 9) & 7] << 9);
}

// Component mapping for sampling a guest texture. When imageViewFormatSwizzle
// is unavailable, returns all-IDENTITY because SpirvShaderTranslator performs
// the swizzle in the shader from SystemConstants::texture_swizzles.
constexpr VkComponentMapping MakeTextureComponentMappingFromHostSwizzle(
    uint32_t host_swizzle, bool image_view_format_swizzle = true) {
  if (!image_view_format_swizzle) {
    return {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
            VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY};
  }
  constexpr std::array<VkComponentSwizzle, 8> map{
      VK_COMPONENT_SWIZZLE_R,    VK_COMPONENT_SWIZZLE_G,    VK_COMPONENT_SWIZZLE_B,
      VK_COMPONENT_SWIZZLE_A,    VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ONE,
      VK_COMPONENT_SWIZZLE_ZERO, VK_COMPONENT_SWIZZLE_ZERO};
  return {map[host_swizzle & 7], map[(host_swizzle >> 3) & 7], map[(host_swizzle >> 6) & 7],
          map[(host_swizzle >> 9) & 7]};
}

constexpr VkComponentMapping MakeTextureComponentMapping(uint32_t fetch_swizzle,
                                                        uint32_t channel_count,
                                                        bool swap_red_blue,
                                                        bool image_view_format_swizzle = true) {
  return MakeTextureComponentMappingFromHostSwizzle(
      MakeHostTextureSwizzle(fetch_swizzle, channel_count, swap_red_blue),
      image_view_format_swizzle);
}

// Packs a 12-bit host swizzle into SpirvShaderTranslator::SystemConstants::texture_swizzles.
constexpr void PackSystemTextureSwizzle(uint32_t (&texture_swizzles)[16], uint32_t slot,
                                        uint32_t host_swizzle) {
  if (slot >= 32) {
    return;
  }
  uint32_t& word = texture_swizzles[slot >> 1];
  const uint32_t shift = 12 * (slot & 1);
  const uint32_t mask = uint32_t(0xFFF) << shift;
  word = (word & ~mask) | ((host_swizzle & 0xFFF) << shift);
}

// Packs a component mapping into one 32-bit cache key. Every swizzle value the
// translator produces fits in a byte, so distinct mappings never collide.
constexpr uint32_t PackTextureComponentMapping(VkComponentMapping mapping) {
  return (uint32_t(mapping.r) & 0xFF) | ((uint32_t(mapping.g) & 0xFF) << 8) |
         ((uint32_t(mapping.b) & 0xFF) << 16) | ((uint32_t(mapping.a) & 0xFF) << 24);
}

// Everything else VkImageViewCreateInfo takes from a CachedTexture view request: the format,
// component mapping, view type and layer count all change the created view.
struct CachedTextureViewKey {
  VkImageViewType view_type;
  VkFormat format;
  uint32_t swizzle;
  uint32_t array_layers;
  bool operator==(const CachedTextureViewKey&) const = default;
  auto operator<=>(const CachedTextureViewKey&) const = default;
};

constexpr CachedTextureViewKey MakeCachedTextureViewKey(VkImageViewType view_type, VkFormat format,
                                                        VkComponentMapping swizzle,
                                                        uint32_t array_layers) {
  return {view_type, format, PackTextureComponentMapping(swizzle), array_layers};
}

// How guest texels become host texels on the CPU before the upload.
enum class TextureUnpack : uint8_t {
  // The host format stores the guest blocks as they are.
  kCopy,
  // 24-bit depth in the high bits of each texel, to R32_SFLOAT.
  kDepthUnorm24,
  kDepthFloat24,
  kRgba4ToRgba8,
  kRgb5a1ToRgba8,
  // Unsigned or signed (by the sign variant) normalized 16-bit RGBA, alpha 1.
  kR11G11B10ToRgba16,
  kR10G11B11ToRgba16,
  // 4x4 blocks decoded to texels.
  kDxt3aToR8,
  kCtx1ToRg8,
};

struct TextureFormatInfo {
  // Host format sampled for unsigned components; VK_FORMAT_UNDEFINED when the
  // guest format is unsupported.
  VkFormat format = VK_FORMAT_UNDEFINED;
  // Host format sampled for signed components: the same image viewed with a
  // compatible format (VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT), or a separately
  // unpacked image when the unpacking depends on the sign. VK_FORMAT_UNDEFINED
  // when signed fetches can't be represented.
  VkFormat signed_format = VK_FORMAT_UNDEFINED;
  // Texels along each side of a guest block, and its size in bytes.
  uint32_t block_width = 1;
  uint32_t block_size = 0;
  TextureUnpack unpack = TextureUnpack::kCopy;

  // Whether signed components need a differently unpacked image.
  constexpr bool unpack_depends_on_sign() const {
    return unpack == TextureUnpack::kR11G11B10ToRgba16 ||
           unpack == TextureUnpack::kR10G11B11ToRgba16;
  }
  // Whether signed components need an image view with another format.
  constexpr bool needs_signed_view() const {
    return signed_format != VK_FORMAT_UNDEFINED && signed_format != format &&
           !unpack_depends_on_sign();
  }
  // Host bytes per texel, or per block for block-compressed host formats.
  constexpr uint32_t host_block_size() const {
    switch (unpack) {
      case TextureUnpack::kDepthUnorm24:
      case TextureUnpack::kDepthFloat24:
      case TextureUnpack::kRgba4ToRgba8:
      case TextureUnpack::kRgb5a1ToRgba8:
        return 4;
      case TextureUnpack::kR11G11B10ToRgba16:
      case TextureUnpack::kR10G11B11ToRgba16:
        return 8;
      case TextureUnpack::kDxt3aToR8:
        return 1;
      case TextureUnpack::kCtx1ToRg8:
        return 2;
      default:
        return block_size;
    }
  }
  // Whether the host image is uncompressed although the guest blocks are 4x4.
  constexpr bool decompresses_blocks() const {
    return unpack == TextureUnpack::kDxt3aToR8 || unpack == TextureUnpack::kCtx1ToRg8;
  }
};

// Host format and CPU conversion of a guest texture format, matching the host
// formats of the Xenos Vulkan backend.
constexpr TextureFormatInfo GetTextureFormatInfo(xenos::TextureFormat format) {
  using F = xenos::TextureFormat;
  using U = TextureUnpack;
  switch (format) {
    case F::k_8:
    case F::k_8_A:
    case F::k_8_B:
      return {VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, 1, 1};
    case F::k_1_5_5_5:
      return {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, 1, 2, U::kRgb5a1ToRgba8};
    case F::k_5_6_5:
      return {VK_FORMAT_R5G6B5_UNORM_PACK16, VK_FORMAT_UNDEFINED, 1, 2};
    case F::k_8_8_8_8:
    case F::k_8_8_8_8_A:
    case F::k_8_8_8_8_AS_16_16_16_16:
      return {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, 1, 4};
    case F::k_2_10_10_10:
    case F::k_2_10_10_10_AS_16_16_16_16:
      return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_UNDEFINED, 1, 4};
    case F::k_8_8:
      return {VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM, 1, 2};
    case F::k_4_4_4_4:
      return {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_UNDEFINED, 1, 2, U::kRgba4ToRgba8};
    case F::k_10_11_11:
    case F::k_10_11_11_AS_16_16_16_16:
      return {VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, 1, 4,
              U::kR11G11B10ToRgba16};
    case F::k_11_11_10:
    case F::k_11_11_10_AS_16_16_16_16:
      return {VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, 1, 4,
              U::kR10G11B11ToRgba16};
    case F::k_DXT1:
    case F::k_DXT1_AS_16_16_16_16:
      return {VK_FORMAT_BC1_RGBA_UNORM_BLOCK, VK_FORMAT_UNDEFINED, 4, 8};
    case F::k_DXT2_3:
    case F::k_DXT2_3_AS_16_16_16_16:
      return {VK_FORMAT_BC2_UNORM_BLOCK, VK_FORMAT_UNDEFINED, 4, 16};
    case F::k_DXT4_5:
    case F::k_DXT4_5_AS_16_16_16_16:
      return {VK_FORMAT_BC3_UNORM_BLOCK, VK_FORMAT_UNDEFINED, 4, 16};
    case F::k_24_8:
      return {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, 1, 4, U::kDepthUnorm24};
    case F::k_24_8_FLOAT:
      return {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, 1, 4, U::kDepthFloat24};
    case F::k_16:
      return {VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, 1, 2};
    case F::k_16_16:
      return {VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM, 1, 4};
    case F::k_16_16_16_16:
      return {VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, 1, 8};
    case F::k_16_EXPAND:
    case F::k_16_FLOAT:
      return {VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_SFLOAT, 1, 2};
    case F::k_16_16_EXPAND:
    case F::k_16_16_FLOAT:
      return {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_SFLOAT, 1, 4};
    case F::k_16_16_16_16_EXPAND:
    case F::k_16_16_16_16_FLOAT:
      return {VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_SFLOAT, 1, 8};
    case F::k_32_FLOAT:
      return {VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_SFLOAT, 1, 4};
    case F::k_32_32_FLOAT:
      return {VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_SFLOAT, 1, 8};
    case F::k_32_32_32_32_FLOAT:
      return {VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_SFLOAT, 1, 16};
    case F::k_DXN:
      return {VK_FORMAT_BC5_UNORM_BLOCK, VK_FORMAT_BC5_SNORM_BLOCK, 4, 16};
    case F::k_DXT5A:
      return {VK_FORMAT_BC4_UNORM_BLOCK, VK_FORMAT_BC4_SNORM_BLOCK, 4, 8};
    case F::k_DXT3A:
      return {VK_FORMAT_R8_UNORM, VK_FORMAT_UNDEFINED, 4, 8, U::kDxt3aToR8};
    case F::k_CTX1:
      return {VK_FORMAT_R8G8_UNORM, VK_FORMAT_UNDEFINED, 4, 8, U::kCtx1ToRg8};
    default:
      return {};
  }
}

// Replicates the high bits of an n-bit unsigned normalized value into 16 bits.
constexpr uint16_t ExpandUnorm16(uint32_t value, uint32_t bits) {
  value &= (1u << bits) - 1;
  uint32_t result = value << (16 - bits);
  for (uint32_t shift = bits; shift < 16; shift += bits) {
    result |= value << (16 - bits) >> shift;
  }
  return uint16_t(result);
}

// An n-bit two's complement normalized value as 16-bit SNORM, with both of
// the most negative values -1.0 (Xenos XeSNorm10To16/XeSNorm11To16).
constexpr uint16_t ExpandSnorm16(uint32_t value, uint32_t bits) {
  value &= (1u << bits) - 1;
  const uint32_t sign = value >> (bits - 1);
  if (value == 1u << (bits - 1)) {
    ++value;
  }
  uint32_t magnitude = ((value ^ (sign ? (1u << bits) - 1 : 0u)) + sign) & ((1u << bits) - 1);
  // The (bits - 1)-bit magnitude replicated into 15 bits like UNORM.
  magnitude = ExpandUnorm16(magnitude, bits - 1) >> 1;
  return uint16_t(((magnitude ^ (sign ? 0xFFFFu : 0u)) + sign) & 0xFFFF);
}

// k_4_4_4_4 (R in the low bits) to R8G8B8A8.
constexpr uint32_t UnpackRgba4ToRgba8(uint16_t texel) {
  uint32_t result = 0;
  for (uint32_t i = 0; i < 4; ++i) {
    result |= ((uint32_t(texel) >> (i * 4)) & 0xF) * 0x11 << (i * 8);
  }
  return result;
}

// k_1_5_5_5 (R in the low bits, A in the top bit) to R8G8B8A8.
constexpr uint32_t UnpackRgb5a1ToRgba8(uint16_t texel) {
  uint32_t result = (texel >> 15) ? 0xFF000000u : 0u;
  for (uint32_t i = 0; i < 3; ++i) {
    result |= uint32_t(ExpandUnorm16(texel >> (i * 5), 5) >> 8) << (i * 8);
  }
  return result;
}

// k_10_11_11 (R11 G11 B10 from the low bits) or k_11_11_10 (R10 G11 B11) to
// four 16-bit normalized components with alpha 1, as the Xenos load shaders.
constexpr std::array<uint16_t, 4> UnpackR11G11B10ToRgba16(uint32_t texel, bool r10g11b11,
                                                         bool is_signed) {
  const std::array<uint32_t, 3> bits =
      r10g11b11 ? std::array<uint32_t, 3>{10, 11, 11} : std::array<uint32_t, 3>{11, 11, 10};
  std::array<uint16_t, 4> result{0, 0, 0, uint16_t(is_signed ? 0x7FFF : 0xFFFF)};
  uint32_t shift = 0;
  for (uint32_t i = 0; i < 3; ++i) {
    const uint32_t value = texel >> shift;
    result[i] = is_signed ? ExpandSnorm16(value, bits[i]) : ExpandUnorm16(value, bits[i]);
    shift += bits[i];
  }
  return result;
}

// Decodes a k_DXT3A block (4 bits per texel, row by row) to 16 R8 texels.
constexpr std::array<uint8_t, 16> DecodeDxt3aBlock(uint64_t block) {
  std::array<uint8_t, 16> texels{};
  for (uint32_t i = 0; i < 16; ++i) {
    texels[i] = uint8_t(((block >> (i * 4)) & 0xF) * 0x11);
  }
  return texels;
}

// Decodes a k_CTX1 block (bytes X0 Y0 X1 Y1, then 2 bits per texel selecting
// endpoint 0, endpoint 1 or the 2:1 and 1:2 blends) to 16 R8G8 texels.
constexpr std::array<uint16_t, 16> DecodeCtx1Block(uint64_t block) {
  const std::array<uint32_t, 2> end0{uint32_t(block & 0xFF), uint32_t((block >> 8) & 0xFF)};
  const std::array<uint32_t, 2> end1{uint32_t((block >> 16) & 0xFF),
                                     uint32_t((block >> 24) & 0xFF)};
  // Weight of endpoint 1 (in thirds) for each index.
  constexpr std::array<uint32_t, 4> weights{0, 3, 1, 2};
  std::array<uint16_t, 16> texels{};
  for (uint32_t i = 0; i < 16; ++i) {
    const uint32_t weight = weights[(block >> (32 + i * 2)) & 3];
    uint32_t texel = 0;
    for (uint32_t c = 0; c < 2; ++c) {
      texel |= ((end0[c] * (3 - weight) + end1[c] * weight) / 3) << (c * 8);
    }
    texels[i] = uint16_t(texel);
  }
  return texels;
}

// A fetch constant that cannot produce texels - not a texture fetch, no base
// or mip level, or a resource dimension the binding doesn't sample - reads as
// zero on the guest, so bind a zero-cleared fallback view rather than rejecting
// the draw. Valid textures that merely use unsupported formats or unreadable
// memory are still rejected so real errors stay visible.
constexpr bool ShouldUseFallbackTexture(bool fetch_is_texture, bool has_levels,
                                        bool dimension_matches) {
  return !fetch_is_texture || !has_levels || !dimension_matches;
}

// Whether a binding of the shader's fetch dimension samples a texture of the
// guest data dimension: 1D and stacked 2D textures are bound as 2D arrays,
// and a k3DOrStacked fetch has separate 2D array and 3D bindings.
constexpr bool TextureBindingMatchesDimension(xenos::FetchOpDimension binding,
                                              xenos::DataDimension data) {
  switch (binding) {
    case xenos::FetchOpDimension::kCube:
      return data == xenos::DataDimension::kCube;
    case xenos::FetchOpDimension::k3DOrStacked:
      return data == xenos::DataDimension::k3D;
    default:
      return data == xenos::DataDimension::k1D || data == xenos::DataDimension::k2DOrStacked;
  }
}

// Host address mode for a guest clamp mode: no Vulkan equivalent of the
// halfway modes, and mirrored clamps only to the edge (if supported).
constexpr VkSamplerAddressMode GetSamplerAddressMode(xenos::ClampMode mode,
                                                     bool mirror_clamp_to_edge) {
  switch (mode) {
    case xenos::ClampMode::kRepeat:
      return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case xenos::ClampMode::kMirroredRepeat:
      return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case xenos::ClampMode::kMirrorClampToEdge:
    case xenos::ClampMode::kMirrorClampToHalfway:
    case xenos::ClampMode::kMirrorClampToBorder:
      return mirror_clamp_to_edge ? VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE
                                  : VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case xenos::ClampMode::kClampToBorder:
      return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    default:
      return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  }
}

// Host anisotropy for a guest filter (0 for disabled): anisotropic_override
// forces it on trilinear/bilinear mipmapped textures, as the Xenos backend
// does, and the device limit caps it.
constexpr float GetSamplerAnisotropy(xenos::AnisoFilter filter, int32_t anisotropic_override,
                                     bool override_eligible, float device_max_anisotropy) {
  if (anisotropic_override > -1 && anisotropic_override < 6 && override_eligible) {
    filter = xenos::AnisoFilter(anisotropic_override);
  }
  if (filter == xenos::AnisoFilter::kDisabled || filter > xenos::AnisoFilter::kMax_16_1 ||
      device_max_anisotropy < 1.0f) {
    return 0.0f;
  }
  return std::min(float(1u << (uint32_t(filter) - 1)), std::min(device_max_anisotropy, 16.0f));
}

// Linear filtering and anisotropy forced off for a host format that can't be
// linearly filtered, and anisotropy forcing linear filtering otherwise.
constexpr DrawSampler NormalizeDrawSampler(DrawSampler sampler, bool linear_filterable) {
  if (!linear_filterable) {
    sampler.min_filter = sampler.mag_filter = VK_FILTER_NEAREST;
    sampler.mip_mode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler.max_anisotropy = 0.0f;
  } else if (sampler.max_anisotropy != 0.0f) {
    sampler.min_filter = sampler.mag_filter = VK_FILTER_LINEAR;
    sampler.mip_mode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
  }
  const bool border = sampler.address_u == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                      sampler.address_v == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                      sampler.address_w == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
  if (!border) {
    // The color is unused, so samplers differing only in it are the same.
    sampler.border_color = xenos::BorderColor::k_ABGR_Black;
  }
  return sampler;
}

// Resolve offsets and sizes are 8x8-aligned, so a cached resolve can be up to
// one alignment unit wider and taller than the texture that samples it. Such a
// resolve can be cropped from its top-left corner instead of being rejected.
constexpr bool CanCropAlignedResolve(uint32_t cached_width, uint32_t cached_height,
                                     uint32_t requested_width, uint32_t requested_height,
                                     uint32_t scale_x = 1, uint32_t scale_y = 1,
                                     uint32_t alignment = xenos::kResolveAlignmentPixels) {
  return cached_width >= requested_width && cached_height >= requested_height &&
         cached_width - requested_width < alignment * scale_x &&
         cached_height - requested_height < alignment * scale_y;
}

// Cube textures are hosted as a cube-compatible image with all six faces as
// array layers of a single level; everything else is a single layer.
constexpr uint32_t kTextureCubeArrayLayers = 6;

// Cache key for a cube texture assembled from six GPU-resolved face images.
// The view swizzle is excluded because one cached cube image can be sampled
// with different component mappings.
struct ResolvedCubeKey {
  uint32_t address = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  auto operator<=>(const ResolvedCubeKey&) const = default;
};

struct ResolvedCubeKeyHash {
  size_t operator()(const ResolvedCubeKey& key) const noexcept {
    const std::array<uint32_t, 4> fields{key.address, key.width, key.height,
                                         uint32_t(key.format)};
    return size_t(XXH3_64bits(fields.data(), sizeof(fields)));
  }
};

// Each cube face is stored like its own 2D texture, `array_slice_stride_bytes`
// apart within the level. A face rendered on the GPU keeps its resolve at that
// same address, so a cube fetch has to look for the face images there.
constexpr uint32_t GetResolvedCubeFaceAddress(uint32_t base, uint32_t array_slice_stride_bytes,
                                              uint32_t face) {
  return base + array_slice_stride_bytes * face;
}

// A resolved cube face can stand in for guest memory only when its host image
// matches the texture format and covers the face within the resolve alignment,
// exactly like a 2D resolve crop.
constexpr bool CanUseResolvedCubeFace(bool format_matches, uint32_t face_width,
                                      uint32_t face_height, uint32_t texture_width,
                                      uint32_t texture_height, uint32_t scale_x = 1,
                                      uint32_t scale_y = 1) {
  return format_matches && CanCropAlignedResolve(face_width, face_height, texture_width,
                                                 texture_height, scale_x, scale_y);
}

// A 3D texture rendered on the GPU: the guest resolves each Z slice with copy_dest_array, pointing
// RB_COPY_DEST_BASE at the group of 8 slices holding it and selecting the slice in the group with
// copy_dest_slice. Each group is one 8-layer resolve image; a fetch of the whole volume copies
// the groups' layers into the depth slices of a cached 3D image.
constexpr uint32_t kResolvedVolumeGroupDepth = 8;
constexpr uint32_t kMaxResolvedVolumeGroups = 8;

struct ResolvedVolumeKey {
  uint32_t address = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  uint32_t depth = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  auto operator<=>(const ResolvedVolumeKey&) const = default;
};

struct ResolvedVolumeKeyHash {
  size_t operator()(const ResolvedVolumeKey& key) const noexcept {
    const std::array<uint32_t, 5> fields{key.address, key.width, key.height, key.depth,
                                         uint32_t(key.format)};
    return size_t(XXH3_64bits(fields.data(), sizeof(fields)));
  }
};

// Guest address of the group of 8 Z slices starting at slice 8 * `group` of a tiled 3D texture:
// where an array resolve of those slices is keyed. Pitch and height in blocks, as the texture
// layout (and the resolve's copy_dest_pitch / copy_dest_height) give them.
inline uint32_t GetResolvedVolumeGroupAddress(uint32_t base, uint32_t group, uint32_t pitch_blocks,
                                              uint32_t height_blocks, uint32_t bpb_log2) {
  return base + uint32_t(texture_util::GetTiledOffset3D(
                    0, 0, int32_t(group * kResolvedVolumeGroupDepth), pitch_blocks, height_blocks,
                    bpb_log2));
}

// Whether the first `count` layers of an 8-layer array resolve have all been written.
constexpr bool AreResolvedLayersWritten(uint8_t written_layers, uint32_t count) {
  const uint32_t needed = count >= 8 ? 0xFFu : ((1u << count) - 1u);
  return (written_layers & needed) == needed;
}

// A cached GPU-resolved cube only needs to re-copy its six faces when it has
// never been uploaded or at least one face resolve version changed.
constexpr bool ShouldUploadResolvedCube(
    bool uploaded, const std::array<uint64_t, kTextureCubeArrayLayers>& cached_versions,
    const std::array<uint64_t, kTextureCubeArrayLayers>& current_versions) {
  return !uploaded || cached_versions != current_versions;
}

// Cache key for a cropped GPU-resolved 2D texture. The view swizzle is excluded
// because one cached crop image can be sampled with different component mappings.
struct ResolvedCropKey {
  uint32_t address = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  uint32_t pack_flags = 0;
  auto operator<=>(const ResolvedCropKey&) const = default;
};

struct ResolvedCropKeyHash {
  size_t operator()(const ResolvedCropKey& key) const noexcept {
    const std::array<uint32_t, 5> fields{key.address, key.width, key.height,
                                         uint32_t(key.format), key.pack_flags};
    return size_t(XXH3_64bits(fields.data(), sizeof(fields)));
  }
};

// A cached cropped GPU resolve only needs to re-copy when it has never been
// uploaded or the source resolve version changed.
constexpr bool ShouldUploadResolvedCrop(bool uploaded, uint64_t cached_version,
                                        uint64_t current_version) {
  return !uploaded || cached_version != current_version;
}

constexpr uint32_t GetTextureArrayLayers(xenos::DataDimension dimension) {
  return dimension == xenos::DataDimension::kCube ? kTextureCubeArrayLayers : 1;
}

// Array slices of a level are stored in guest memory `array_slice_stride_bytes`
// apart within the level, so the last slice's data has to be readable as well.
constexpr size_t GetTextureLevelReadSize(uint32_t array_slice_stride_bytes,
                                         uint32_t array_slice_data_extent_bytes,
                                         uint32_t array_layers) {
  return size_t(array_slice_stride_bytes) * (array_layers - 1) + array_slice_data_extent_bytes;
}

struct IndexBinding {
  bool indexed = false;
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceSize offset = 0;
  VkIndexType type = VK_INDEX_TYPE_UINT32;
  uint32_t count = 0;
};

// The translator expands each guest rectangle or point to four host vertices.
inline void FillQuadStripIndices(uint32_t primitive_count, std::vector<uint32_t>& indices) {
  indices.clear();
  indices.reserve(5 * primitive_count);
  for (uint32_t primitive = 0; primitive < primitive_count; ++primitive) {
    if (primitive) {
      indices.push_back(UINT32_MAX);
    }
    for (uint32_t corner = 0; corner < 4; ++corner) {
      indices.push_back(primitive * 4 + corner);
    }
  }
}

inline std::vector<uint32_t> QuadStripIndices(uint32_t primitive_count) {
  std::vector<uint32_t> indices;
  FillQuadStripIndices(primitive_count, indices);
  return indices;
}

// Converts the sanitized guest copy sample selection (the copy_sample_select of
// GetResolveInfo's destination coordinate info) to the sample index of the host
// multisampled image. 4x guest samples match the standard Vulkan sample
// locations; 2x guest samples are stored top/bottom, which the reference Vulkan
// resolve path converts through GetD3D10SampleIndexForGuest2xMSAA.
inline uint32_t GetResolveSampleIndex(xenos::MsaaSamples samples,
                                      xenos::CopySampleSelect selection) {
  if (samples == xenos::MsaaSamples::k2X) {
    return draw_util::GetD3D10SampleIndexForGuest2xMSAA(
        selection == xenos::CopySampleSelect::k1 ? 1 : 0, true);
  }
  return uint32_t(selection);
}

// shortcut: blit unbiased, unswapped 1x UNORM copies until native packing supports other modes.
inline bool IsResolveFormatConvertSupported(const draw_util::ResolveInfo& copy,
                                            xenos::MsaaSamples samples,
                                            xenos::ColorRenderTargetFormat source_format,
                                            xenos::ColorFormat destination_format) {
  return samples == xenos::MsaaSamples::k1X &&
         source_format == xenos::ColorRenderTargetFormat::k_8_8_8_8 &&
         (destination_format == xenos::ColorFormat::k_8 ||
          destination_format == xenos::ColorFormat::k_8_8) &&
         copy.copy_dest_info.copy_dest_number ==
             xenos::SurfaceNumberFormat::kUnsignedRepeatingFraction &&
         !copy.copy_dest_info.copy_dest_swap && !copy.copy_dest_info.copy_dest_exp_bias &&
         !copy.copy_dest_info.copy_dest_array;
}

// shortcut: cap attachments to full tile rows until native EDRAM supports split images.
constexpr uint32_t GetTargetHeight(uint32_t pitch, xenos::MsaaSamples samples,
                                   uint32_t tile_count, uint32_t max_height,
                                   bool is_64bpp = false) {
  const uint32_t tiles_per_row = xenos::GetSurfacePitchTiles(pitch, samples, is_64bpp);
  if (!tiles_per_row) {
    return 0;
  }
  const uint32_t tile_height =
      xenos::kEdramTileHeightSamples >> (samples >= xenos::MsaaSamples::k2X);
  const uint32_t height = tile_count / tiles_per_row * tile_height;
  const uint32_t aligned_max = max_height / tile_height * tile_height;
  return height < aligned_max ? height : aligned_max;
}

// Xbox 360 D3D9 clears 1x- and 2x-MSAA EDRAM targets by issuing a 4x-MSAA
// depth-only draw at the same tile with half the horizontal pitch, so one host
// pixel of the alias covers scale_x by scale_y guest pixels.
struct FastClearScale {
  uint32_t x;
  uint32_t y;
};

constexpr FastClearScale GetMsaa4xAliasScale(xenos::MsaaSamples target_samples) {
  switch (target_samples) {
    case xenos::MsaaSamples::k1X:
      return {2, 2};
    case xenos::MsaaSamples::k2X:
      return {2, 1};
    default:
      return {1, 1};
  }
}

// Rescales a guest-space viewport, scissor and NDC scale/offset to cover the
// aliased target. When the scaled viewport would exceed the host limits, the
// extent is clamped and the NDC scale/offset are adjusted so the covered
// framebuffer coordinates stay identical.
inline void ScaleViewportAndScissor(draw_util::ViewportInfo& viewport, draw_util::Scissor& scissor,
                                    std::array<float, 3>& ndc_scale,
                                    std::array<float, 3>& ndc_offset, uint32_t scale_x,
                                    uint32_t scale_y, uint32_t max_viewport_w,
                                    uint32_t max_viewport_h) {
  scissor.offset[0] *= scale_x;
  scissor.offset[1] *= scale_y;
  scissor.extent[0] *= scale_x;
  scissor.extent[1] *= scale_y;
  viewport.xy_offset[0] *= scale_x;
  viewport.xy_offset[1] *= scale_y;
  for (uint32_t axis = 0; axis < 2; ++axis) {
    const uint32_t scale = axis ? scale_y : scale_x;
    const uint32_t max_viewport = axis ? max_viewport_h : max_viewport_w;
    const uint32_t orig_extent = viewport.xy_extent[axis];
    if (uint64_t(orig_extent) * scale <= max_viewport) {
      viewport.xy_extent[axis] = orig_extent * scale;
      continue;
    }
    viewport.xy_extent[axis] = max_viewport;
    const double k = (double(orig_extent) * double(scale)) / double(max_viewport);
    ndc_scale[axis] *= float(k);
    ndc_offset[axis] = float((double(ndc_offset[axis]) + 1.0) * k - 1.0);
  }
}

// Whether a 4x-MSAA depth-only draw is actually a D3D9 fast clear of an aliased
// 32bpp color target: it writes the whole depth range and stencil without a
// depth test and replaces or zeros the stencil, which is how the "color" is
// packed into the depth-stencil words.
constexpr bool IsEdramDepthClearToColor(xenos::DepthRenderTargetFormat depth_format,
                                        reg::RB_DEPTHCONTROL depth_control,
                                        uint8_t stencil_write_mask) {
  return depth_format == xenos::DepthRenderTargetFormat::kD24S8 && depth_control.z_enable &&
         depth_control.z_write_enable &&
         depth_control.zfunc == xenos::CompareFunction::kAlways && depth_control.stencil_enable &&
         depth_control.stencilfunc == xenos::CompareFunction::kAlways &&
         (depth_control.stencilzpass == xenos::StencilOp::kReplace ||
          depth_control.stencilzpass == xenos::StencilOp::kZero) &&
         stencil_write_mask == 0xFF;
}

// D3D9 also clears 1x/2x color (including 64bpp) and depth/stencil targets
// with a 4x-MSAA kColorDepth rectangle-list draw using a constant-color
// pixel shader, clip disabled, blending off, and ALWAYS depth/stencil tests.
constexpr bool IsAliased4xColorDepthClear(bool use_color, bool has_pixel_shader,
                                          bool has_textures, xenos::PrimitiveType prim_type,
                                          xenos::MsaaSamples samples, bool clip_disable,
                                          bool any_blend_enabled, bool use_depth,
                                          reg::RB_DEPTHCONTROL depth_control) {
  return use_color && has_pixel_shader && !has_textures &&
         prim_type == xenos::PrimitiveType::kRectangleList &&
         samples == xenos::MsaaSamples::k4X && clip_disable && !any_blend_enabled &&
         (!use_depth ||
          ((!depth_control.z_enable || depth_control.zfunc == xenos::CompareFunction::kAlways) &&
           (!depth_control.stencil_enable ||
            depth_control.stencilfunc == xenos::CompareFunction::kAlways)));
}

// The host clear value for a resolve's RB_DEPTH_CLEAR word (depth in the upper 24 bits,
// stencil in the lower 8). D24FS8 depth is stored halved in the host depth image (the
// render target keeps float24 depth in [0, 2) scaled to [0, 1)).
inline VkClearDepthStencilValue GetEdramDepthClearValue(xenos::DepthRenderTargetFormat format,
                                                        uint32_t rb_depth_clear) {
  const uint32_t packed_depth = rb_depth_clear >> 8;
  const float depth = format == xenos::DepthRenderTargetFormat::kD24FS8
                          ? xenos::Float20e4To32(packed_depth) * 0.5f
                          : float(packed_depth) / 16777215.0f;
  return {depth, rb_depth_clear & 255};
}

// The host clear color for a resolve's RB_COLOR_CLEAR (and RB_COLOR_CLEAR_LO for 64bpp)
// in the host format of the render target.
inline VkClearColorValue UnpackEdramClearColor(VkFormat format, uint32_t packed,
                                               uint32_t packed_hi = 0) {
  switch (format) {
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return {{float(packed & 1023) / 1023.0f, float((packed >> 10) & 1023) / 1023.0f,
               float((packed >> 20) & 1023) / 1023.0f, float(packed >> 30) / 3.0f}};
    case VK_FORMAT_R16G16_SFLOAT:
      return {{rex::xenos_half_to_float(uint16_t(packed)),
               rex::xenos_half_to_float(uint16_t(packed >> 16)), 0, 0}};
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return {{rex::xenos_half_to_float(uint16_t(packed)),
               rex::xenos_half_to_float(uint16_t(packed >> 16)),
               rex::xenos_half_to_float(uint16_t(packed_hi)),
               rex::xenos_half_to_float(uint16_t(packed_hi >> 16))}};
    case VK_FORMAT_R32_SFLOAT:
      return {{std::bit_cast<float>(packed), 0, 0, 0}};
    default:
      return {{float(packed & 255) / 255.0f, float((packed >> 8) & 255) / 255.0f,
               float((packed >> 16) & 255) / 255.0f, float(packed >> 24) / 255.0f}};
  }
}

// Index of the shader packing mode that unpacks a 32-bit EDRAM clear color into
// an aliased color target of this host format, matching the format indices used
// by ColorResolve.
constexpr std::optional<uint32_t> GetEdramClearColorFormatMode(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
      return 0;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return 1;
    case VK_FORMAT_R16G16_SFLOAT:
      return 2;
    case VK_FORMAT_R32_SFLOAT:
      return 3;
    default:
      return std::nullopt;
  }
}

// The packed depth-stencil word an aliased EDRAM depth clear writes into a color
// target is usually a NaN pattern in the 16- and 32-bit float formats, and
// drivers may canonicalize NaNs written through a float attachment. Such a
// target is rendered through an integer view of the same image instead, so the
// word keeps its bits. The unorm formats (RGBA8, RGB10A2) are exact through
// floats and keep the float path.
//
// The integer format whose texels share the layout of `image_format`. Both
// formats are in one Vulkan format compatibility class (same texel size), so
// an image of `image_format` can be viewed as it after being created with
// VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT. Nullopt for the other formats.
constexpr std::optional<VkFormat> GetEdramClearColorUintViewFormat(VkFormat image_format) {
  switch (image_format) {
    case VK_FORMAT_R16G16_SFLOAT:
      return VK_FORMAT_R16G16_UINT;
    case VK_FORMAT_R32_SFLOAT:
      return VK_FORMAT_R32_UINT;
    default:
      return std::nullopt;
  }
}

// Which edram_depth_clear fragment shader variant writes a clear attachment:
// the integer variants pack the word into the two halves of the R16G16_UINT
// texel or into the R32_UINT texel.
enum class EdramClearColorUintShader : uint8_t {
  kNone,
  kRg16f,
  kR32f,
};
constexpr EdramClearColorUintShader GetEdramClearColorUintShader(VkFormat attachment_format) {
  switch (attachment_format) {
    case VK_FORMAT_R16G16_UINT:
      return EdramClearColorUintShader::kRg16f;
    case VK_FORMAT_R32_UINT:
      return EdramClearColorUintShader::kR32f;
    default:
      return EdramClearColorUintShader::kNone;
  }
}

// Whether an image of `format` can be viewed as its integer format: the view's
// format must support the features of all of the image's usages, which are
// sampling (EDRAM targets are sampled as textures) and color attachment, per
// VUID-VkImageViewCreateInfo-usage-02274 and VUID-VkImageViewCreateInfo-usage-08931.
bool IsEdramClearColorUintViewSupported(const ui::vulkan::VulkanDevice& device, VkFormat format);

// Picks the host depth-stencil format for a guest depth render target. D24S8
// maps to D24_UNORM_S8_UINT only when the device supports it as both a sampled
// image and a depth/stencil attachment for optimal-tiling images; some drivers
// (notably AMD RADV) expose no such support, so it falls back to
// D32_SFLOAT_S8_UINT. D24FS8 always uses D32_SFLOAT_S8_UINT.
constexpr VkFormat SelectDepthFormat(xenos::DepthRenderTargetFormat format,
                                     bool depth_unorm24_supported) {
  return format == xenos::DepthRenderTargetFormat::kD24S8 && depth_unorm24_supported
             ? VK_FORMAT_D24_UNORM_S8_UINT
             : VK_FORMAT_D32_SFLOAT_S8_UINT;
}

// Rasterizer face culling for a host pipeline. Guest rectangle, point and line
// primitives are non-polygonal, so they have no front or back face and must not
// inherit the cull state left behind by the last polygonal draw.
struct CullFaces {
  bool front;
  bool back;
};
constexpr CullFaces GetCullFaces(bool primitive_polygonal, bool cull_front, bool cull_back) {
  return primitive_polygonal ? CullFaces{cull_front, cull_back} : CullFaces{false, false};
}

// The guest turns off clipping with PA_CL_CLIP_CNTL.CLIP_DISABLE and expects
// vertices outside the depth range to be clamped rather than discarded. Vulkan
// has no "no clipping" mode, so it is mapped to depth clamping where the device
// supports it. Without this, geometry such as the 4x-MSAA fast-clear quads,
// which clear with a near-zero Z, is clipped away entirely.
constexpr bool GetDepthClampEnable(bool device_depth_clamp, bool clip_disable) {
  return device_depth_clamp && clip_disable;
}

// Returns the least recently used cache entry whose GPU work has retired, so it
// can be dropped when the cache reaches its limit. Entries last used in the
// protected submissions (the one being recorded and the one still in flight) may
// still be referenced by queued or submitted commands, so they are skipped -
// pass first_protected_submission = last_retired_submission + 1 to keep only
// fences that have already been waited for. The caller's may_evict predicate
// can preserve the presented image. Nullopt if nothing can be evicted safely.
template <typename EntryMap, typename Predicate>
std::optional<typename EntryMap::key_type> SelectRetiredEviction(
    const EntryMap& entries, uint64_t first_protected_submission, Predicate may_evict) {
  std::optional<typename EntryMap::key_type> victim;
  uint64_t victim_use = UINT64_MAX;
  for (const auto& [key, entry] : entries) {
    if (entry.last_use_submission >= first_protected_submission || !may_evict(key, entry)) {
      continue;
    }
    if (!victim || entry.last_use_submission < victim_use) {
      victim = key;
      victim_use = entry.last_use_submission;
    }
  }
  return victim;
}

// How many evictions one scan for SelectRetiredEvictions provides for: each creation evicts one
// entry, so the creations after the scan repay it.
constexpr size_t kRetiredEvictionBatch = 16;

// The same choice as SelectRetiredEviction, made for a batch of evictions: fills `victims_out`
// with up to `count` of the least recently used entries whose GPU work has retired and that
// may_evict accepts, least recently used first, so the next insertions evict them without
// scanning the map again. A max-heap keeps the peak at one candidate per eviction. The ordinal
// breaks ties by the map's iteration order, matching SelectRetiredEviction's first minimum.
template <typename EntryMap, typename Predicate>
void SelectRetiredEvictions(const EntryMap& entries, uint64_t first_protected_submission,
                            Predicate may_evict, size_t count,
                            std::vector<typename EntryMap::key_type>& victims_out) {
  victims_out.clear();
  if (!count) {
    return;
  }
  using Key = typename EntryMap::key_type;
  struct Candidate {
    uint64_t last_use_submission;
    size_t ordinal;
    Key key;
  };
  const auto older_first = [](const Candidate& a, const Candidate& b) {
    return a.last_use_submission < b.last_use_submission ||
           (a.last_use_submission == b.last_use_submission && a.ordinal < b.ordinal);
  };
  std::vector<Candidate> oldest;
  oldest.reserve(count);
  size_t ordinal = 0;
  for (const auto& [key, entry] : entries) {
    if (entry.last_use_submission >= first_protected_submission || !may_evict(key, entry)) {
      continue;
    }
    Candidate candidate{entry.last_use_submission, ordinal++, key};
    if (oldest.size() < count) {
      oldest.push_back(candidate);
      std::push_heap(oldest.begin(), oldest.end(), older_first);
    } else if (candidate.last_use_submission < oldest.front().last_use_submission) {
      std::pop_heap(oldest.begin(), oldest.end(), older_first);
      oldest.back() = candidate;
      std::push_heap(oldest.begin(), oldest.end(), older_first);
    }
  }
  std::sort_heap(oldest.begin(), oldest.end(), older_first);
  for (const Candidate& candidate : oldest) {
    victims_out.push_back(candidate.key);
  }
}

// Place a resolve in the cached image at its absolute guest texture coordinates.
inline std::optional<ResolveRectangle> GetCachedResolveRectangle(const draw_util::ResolveInfo& copy,
                                                                 uint32_t image_width,
                                                                 uint32_t image_height,
                                                                 uint32_t scale_x = 1,
                                                                 uint32_t scale_y = 1) {
  const uint32_t width = (uint32_t(copy.coordinate_info.width_div_8)
                          << xenos::kResolveAlignmentPixelsLog2) *
                         scale_x;
  const uint32_t height = (copy.height_div_8 << xenos::kResolveAlignmentPixelsLog2) * scale_y;
  const uint32_t x = copy.copy_dest_x * scale_x;
  const uint32_t y = copy.copy_dest_y * scale_y;
  if (!width || !height || x > image_width || y > image_height || width > image_width - x ||
      height > image_height - y) {
    return std::nullopt;
  }
  return ResolveRectangle{x, y, width, height};
}

inline std::optional<ResolveRectangle> GetResolveRectangle(const draw_util::ResolveInfo& copy,
                                                           EdramLayout layout, uint32_t width,
                                                           uint32_t height, bool depth = false,
                                                           uint32_t scale_x = 1,
                                                           uint32_t scale_y = 1) {
  const auto& target = depth ? copy.depth_edram_info : copy.color_edram_info;
  const uint32_t pitch = target.pitch_tiles;
  if (!pitch) {
    return std::nullopt;
  }
  const uint32_t base = depth ? copy.depth_original_base : copy.color_original_base;
  const uint32_t tiles = layout.Wrap(target.base_tiles - base);
  const bool is_64bpp =
      !depth && xenos::IsColorRenderTargetFormat64bpp(
                    xenos::ColorRenderTargetFormat(copy.color_edram_info.format));
  const uint32_t tile_width =
      xenos::kEdramTileWidthSamples >> ((target.msaa_samples >= xenos::MsaaSamples::k4X) + is_64bpp);
  const uint32_t tile_height =
      xenos::kEdramTileHeightSamples >> (target.msaa_samples >= xenos::MsaaSamples::k2X);
  const ResolveRectangle rect{
      (tiles % pitch * tile_width + copy.coordinate_info.edram_offset_x_div_8 * 8) * scale_x,
      (tiles / pitch * tile_height + copy.coordinate_info.edram_offset_y_div_8 * 8) * scale_y,
      uint32_t(copy.coordinate_info.width_div_8) * 8 * scale_x,
      copy.height_div_8 * 8 * scale_y};
  if (rect.x > width || rect.y > height || !rect.width || !rect.height ||
      rect.width > width - rect.x || rect.height > height - rect.y) {
    return std::nullopt;
  }
  return rect;
}

// Destination image extent for a resolve: a single-pass resolve uses the
// resolve rectangle directly (preserving 8px alignment for crop checks),
// while a predicated-tiling pass whose destination surface is at least one
// 32px texture tile wider or taller than the first strip allocates the full
// destination surface so subsequent strips land inside the same image.
constexpr VkExtent2D GetResolveDestinationExtent(uint32_t guest_width, uint32_t guest_height,
                                                 uint32_t copy_dest_pitch,
                                                 uint32_t copy_dest_height, uint32_t scale_x = 1,
                                                 uint32_t scale_y = 1) {
  const uint32_t width = copy_dest_pitch >= guest_width + xenos::kTextureTileWidthHeight
                             ? copy_dest_pitch
                             : guest_width;
  const uint32_t height = copy_dest_height >= guest_height + xenos::kTextureTileWidthHeight
                              ? copy_dest_height
                              : guest_height;
  return {width * scale_x, height * scale_y};
}

constexpr uint32_t GetResolveBytesPerBlockLog2(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R8_UNORM:
      return 0;
    case VK_FORMAT_R8G8_UNORM:
      return 1;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return 3;
    default:
      return 2;
  }
}

// Exact inverse of texture_util::GetTiledOffset2D for 32x32 macro-tile origins
// (x and y multiples of 32). Returns false when delta_bytes is not a valid
// 32x32 macro-tile byte offset for pitch and bytes_per_block_log2.
constexpr bool TryGetTiledResolveOffset2D(uint32_t delta_bytes, uint32_t pitch,
                                          uint32_t bytes_per_block_log2, uint32_t& x_out,
                                          uint32_t& y_out) {
  if (!pitch || bytes_per_block_log2 > 4 || (delta_bytes & 0x8FFu) != 0) {
    return false;
  }
  const uint32_t aligned_pitch =
      (pitch + (xenos::kTextureTileWidthHeight - 1)) & ~(xenos::kTextureTileWidthHeight - 1);
  const uint32_t tiles_per_row = aligned_pitch >> xenos::kTextureTileWidthHeightLog2;
  if (!tiles_per_row) {
    return false;
  }
  const uint32_t macro = ((delta_bytes >> 3) & ~0x1FFu) | ((delta_bytes >> 2) & 0x1C0u);
  const uint32_t shift = bytes_per_block_log2 + 7;
  if ((macro & ((1u << shift) - 1)) != 0) {
    return false;
  }
  const uint32_t tile_index = macro >> shift;
  x_out = (tile_index % tiles_per_row) << xenos::kTextureTileWidthHeightLog2;
  y_out = (tile_index / tiles_per_row) << xenos::kTextureTileWidthHeightLog2;
  return true;
}

// Active swap output extent: clamp the scaled swap packet extent to the
// resolved frontbuffer image so 8px-padded resolves (e.g. 900p -> 904,
// 1080p -> 1088) crop cleanly and smaller guest frontbuffers still present.
constexpr VkExtent2D GetSwapOutputExtent(VkExtent2D requested,
                                         std::optional<VkExtent2D> resolved) {
  if (!requested.width || !requested.height) {
    return {};
  }
  if (!resolved || !resolved->width || !resolved->height) {
    return requested;
  }
  return {std::min(requested.width, resolved->width),
          std::min(requested.height, resolved->height)};
}

// Host Vulkan depth bias factors converted from Xenos absolute polygon offset
// registers, matching the Xenos Vulkan backend.
struct DepthBias {
  float constant_factor = 0.0f;
  float slope_factor = 0.0f;
};

constexpr DepthBias ScaleHostDepthBias(float slope, float offset,
                                       xenos::DepthRenderTargetFormat depth_format,
                                       uint32_t scale_x = 1, uint32_t scale_y = 1) {
  return {offset * (depth_format == xenos::DepthRenderTargetFormat::kD24S8
                        ? draw_util::kD3D10PolygonOffsetFactorUnorm24
                        : draw_util::kD3D10PolygonOffsetFactorFloat24),
          slope * xenos::kPolygonOffsetScaleSubpixelUnit *
              float(scale_x > scale_y ? scale_x : scale_y)};
}

inline DepthBias ComputeHostDepthBias(const RegisterFile& regs, bool primitive_polygonal,
                                      xenos::DepthRenderTargetFormat depth_format,
                                      uint32_t scale_x = 1, uint32_t scale_y = 1) {
  float slope = 0.0f;
  float offset = 0.0f;
  draw_util::GetPreferredFacePolygonOffset(regs, primitive_polygonal, slope, offset);
  return ScaleHostDepthBias(slope, offset, depth_format, scale_x, scale_y);
}

// User clip plane configuration for vertex shader translation, matching
// VulkanPipelineCache.
struct UserClipPlaneConfig {
  uint32_t enabled_mask = 0;
  uint32_t count = 0;
  bool cull_only = false;
};

constexpr UserClipPlaneConfig GetUserClipPlaneConfig(reg::PA_CL_CLIP_CNTL clip_cntl,
                                                     bool shader_clip_distance,
                                                     bool shader_cull_distance) {
  UserClipPlaneConfig config{};
  if (clip_cntl.clip_disable || !clip_cntl.ucp_ena) {
    return config;
  }
  if ((clip_cntl.ucp_cull_only_ena && shader_cull_distance) ||
      (!shader_clip_distance && shader_cull_distance)) {
    config.cull_only = true;
  } else if (!shader_clip_distance) {
    return config;
  }
  config.enabled_mask = clip_cntl.ucp_ena;
  config.count = uint32_t(std::popcount(config.enabled_mask));
  return config;
}

// Whether a render area covers the entire image extent from (0, 0).
constexpr bool CoversFullExtent(VkRect2D area, VkExtent2D extent) {
  return area.offset.x == 0 && area.offset.y == 0 && area.extent.width == extent.width &&
         area.extent.height == extent.height;
}

// Clamps one axis of draw resolution scaling so guest_extent * scale fits
// within the device's host attachment/viewport limits.
constexpr uint32_t ClampResolutionScaleAxis(uint32_t scale, uint32_t guest_extent,
                                            uint32_t max_host_extent) {
  if (!guest_extent) {
    return scale;
  }
  while (scale > 1 && uint64_t(guest_extent) * scale > max_host_extent) {
    --scale;
  }
  return scale;
}

// Size a draw's upload allocation needs so every uniform buffer bound with
// VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC stays in bounds: the descriptor
// range is fixed, and Vulkan requires dynamic offset + range <= buffer size.
constexpr uint64_t ComputeDynamicUboRequiredSize(std::span<const uint64_t> offsets,
                                                 std::span<const uint64_t> ranges,
                                                 uint64_t size) {
  for (size_t i = 0; i < offsets.size() && i < ranges.size(); ++i) {
    size = std::max(size, offsets[i] + ranges[i]);
  }
  return size;
}

// Graphics state bound in the current render pass, so a draw only records the
// binds and dynamic state that differ from the previous draw.
struct DrawRenderState {
  static constexpr uint32_t kSetCount = 4;
  static constexpr uint32_t kDynamicOffsetCount = 5;
  // Set that holds the dynamic uniform buffers.
  static constexpr uint32_t kDynamicSet = 1;

  VkPipeline pipeline = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  std::array<VkDescriptorSetLayout, kSetCount> set_layouts{};
  std::array<VkDescriptorSet, kSetCount> sets{};
  std::array<uint32_t, kDynamicOffsetCount> dynamic_offsets{};
  bool viewport_valid = false;
  VkViewport viewport{};
  bool scissor_valid = false;
  VkRect2D scissor{};
  bool depth_bias_valid = false;
  std::array<float, 2> depth_bias{};
  bool blend_constants_valid = false;
  std::array<float, 4> blend_constants{};
  // Front and back face values, with validity bits 1 (front) and 2 (back).
  std::array<uint32_t, 2> stencil_compare_mask{};
  std::array<uint32_t, 2> stencil_write_mask{};
  std::array<uint32_t, 2> stencil_reference{};
  uint32_t stencil_compare_mask_valid = 0;
  uint32_t stencil_write_mask_valid = 0;
  uint32_t stencil_reference_valid = 0;
  VkBuffer index_buffer = VK_NULL_HANDLE;
  uint64_t index_offset = 0;
  VkIndexType index_type = VK_INDEX_TYPE_UINT32;

  // Returns whether `current` must be rebound to `wanted`, updating it.
  template <typename T>
  static bool Update(bool& valid, T& current, const T& wanted) {
    if (valid && std::memcmp(&current, &wanted, sizeof(T)) == 0) {
      return false;
    }
    valid = true;
    current = wanted;
    return true;
  }
  bool SetPipeline(VkPipeline wanted) {
    if (pipeline == wanted) {
      return false;
    }
    pipeline = wanted;
    return true;
  }
  // First descriptor set to rebind (kSetCount when none). A different pipeline
  // layout may disturb every bound set, so it rebinds all of them; the dynamic
  // set also rebinds when its offsets change.
  struct ChangedSetRange {
    uint32_t first = kSetCount;
    uint32_t last = 0;
    bool empty() const { return first > last; }
  };
  // Returns the inclusive [first, last] range of descriptor sets to rebind.
  // When `layout != wanted_layout`, sets in [0, d) whose descriptor set layouts
  // match (with identical push constant ranges) remain Vulkan-compatible.
  ChangedSetRange GetChangedSets(
      VkPipelineLayout wanted_layout,
      const std::array<VkDescriptorSetLayout, kSetCount>& wanted_set_layouts,
      const std::array<VkDescriptorSet, kSetCount>& wanted_sets,
      const std::array<uint32_t, kDynamicOffsetCount>& wanted_offsets) {
    uint32_t invalidate_from = kSetCount;
    if (layout != wanted_layout) {
      invalidate_from = 0;
      while (invalidate_from < kSetCount && set_layouts[invalidate_from] != VK_NULL_HANDLE &&
             set_layouts[invalidate_from] == wanted_set_layouts[invalidate_from]) {
        ++invalidate_from;
      }
    }
    ChangedSetRange range{};
    for (uint32_t i = 0; i < kSetCount; ++i) {
      const bool changed = i >= invalidate_from || sets[i] != wanted_sets[i] ||
                           (i == kDynamicSet && dynamic_offsets != wanted_offsets);
      if (changed) {
        if (range.empty()) {
          range.first = i;
        }
        range.last = i;
      }
    }
    layout = wanted_layout;
    set_layouts = wanted_set_layouts;
    sets = wanted_sets;
    dynamic_offsets = wanted_offsets;
    return range;
  }
  uint32_t FirstChangedSet(VkPipelineLayout wanted_layout,
                           const std::array<VkDescriptorSet, kSetCount>& wanted_sets,
                           const std::array<uint32_t, kDynamicOffsetCount>& wanted_offsets) {
    const auto range = GetChangedSets(wanted_layout, {}, wanted_sets, wanted_offsets);
    return range.empty() ? kSetCount : range.first;
  }
  // Faces (bit 1 front, bit 2 back) whose value must be set to `wanted`.
  static uint32_t UpdateStencil(std::array<uint32_t, 2>& current, uint32_t& valid,
                                const std::array<uint32_t, 2>& wanted) {
    uint32_t faces = 0;
    for (uint32_t face = 0; face < 2; ++face) {
      if (!(valid & (1u << face)) || current[face] != wanted[face]) {
        faces |= 1u << face;
        current[face] = wanted[face];
      }
    }
    valid = 3;
    return faces;
  }
  bool SetIndexBuffer(VkBuffer buffer, uint64_t offset, VkIndexType type) {
    if (index_buffer == buffer && index_offset == offset && index_type == type) {
      return false;
    }
    index_buffer = buffer;
    index_offset = offset;
    index_type = type;
    return true;
  }
};

// Header of a VkPipelineCache blob stored on disk: the data is merged only on
// the device that wrote it and only when it is intact.
struct PipelineCacheFileHeader {
  static constexpr uint32_t kMagic = 0x4350564E;  // "NVPC"
  static constexpr uint32_t kVersion = 1;
  uint32_t magic = kMagic;
  uint32_t version = kVersion;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  std::array<uint8_t, VK_UUID_SIZE> cache_uuid{};
  uint64_t data_size = 0;
  uint64_t data_hash = 0;
};
static_assert(sizeof(PipelineCacheFileHeader) == 48);

inline PipelineCacheFileHeader MakePipelineCacheFileHeader(
    uint32_t vendor_id, uint32_t device_id, const std::array<uint8_t, VK_UUID_SIZE>& cache_uuid,
    std::span<const uint8_t> data) {
  PipelineCacheFileHeader header;
  header.vendor_id = vendor_id;
  header.device_id = device_id;
  header.cache_uuid = cache_uuid;
  header.data_size = data.size();
  header.data_hash = XXH3_64bits(data.data(), data.size());
  return header;
}

// The pipeline cache data in a stored file, or empty when the file is
// truncated, corrupt, from another version or from another device.
inline std::span<const uint8_t> GetPipelineCacheFileData(
    std::span<const uint8_t> file, uint32_t vendor_id, uint32_t device_id,
    const std::array<uint8_t, VK_UUID_SIZE>& cache_uuid) {
  PipelineCacheFileHeader header;
  if (file.size() < sizeof(header)) {
    return {};
  }
  std::memcpy(&header, file.data(), sizeof(header));
  const auto data = file.subspan(sizeof(header));
  if (header.magic != PipelineCacheFileHeader::kMagic ||
      header.version != PipelineCacheFileHeader::kVersion || header.vendor_id != vendor_id ||
      header.device_id != device_id || header.cache_uuid != cache_uuid ||
      header.data_size != data.size() ||
      header.data_hash != XXH3_64bits(data.data(), data.size())) {
    return {};
  }
  return data;
}

// Sparse binding granule of the shared vertex buffer: 4 MiB commits at most
// 128 allocations for the 512 MiB buffer, rounded up to the sparse alignment.
constexpr uint64_t kSparseVertexGranuleSize = 4 * 1024 * 1024;
constexpr uint64_t ComputeSparseGranuleSize(uint64_t alignment,
                                            uint64_t preferred = kSparseVertexGranuleSize) {
  alignment = std::max<uint64_t>(alignment, 1);
  return (std::max(preferred, alignment) + alignment - 1) / alignment * alignment;
}

// First granule and granule count covering [address, address + size).
constexpr std::pair<uint32_t, uint32_t> GetSparseGranuleRange(uint64_t address, uint64_t size,
                                                              uint64_t granule_size) {
  if (!size || !granule_size) {
    return {0, 0};
  }
  const uint64_t first = address / granule_size;
  const uint64_t last = (address + size - 1) / granule_size;
  return {uint32_t(first), uint32_t(last - first + 1)};
}

// A rectangle of EDRAM tiles (in tile units) to copy between two host images
// of targets with the same pitch, sample count and format that alias the same
// guest tiles.
struct EdramTileCopy {
  uint32_t src_x;
  uint32_t src_y;
  uint32_t dst_x;
  uint32_t dst_y;
  uint32_t width;
  uint32_t height;
  auto operator<=>(const EdramTileCopy&) const = default;
};

// Rectangles covering the guest tiles [overlap_start, overlap_end) shared by a
// target at src_base and one at dst_base, both pitch_tiles wide. Runs of tiles
// map to rows that may wrap at different columns in the two targets, and
// consecutive rows with the same columns merge.
inline std::vector<EdramTileCopy> ComputeOverlappingEdramTileCopies(uint32_t src_base,
                                                                   uint32_t dst_base,
                                                                   uint32_t pitch_tiles,
                                                                   uint32_t overlap_start,
                                                                   uint32_t overlap_end) {
  std::vector<EdramTileCopy> copies;
  if (!pitch_tiles || overlap_start >= overlap_end || overlap_start < src_base ||
      overlap_start < dst_base) {
    return copies;
  }
  for (uint32_t tile = overlap_start; tile < overlap_end;) {
    const uint32_t src = tile - src_base;
    const uint32_t dst = tile - dst_base;
    const uint32_t run = std::min({overlap_end - tile, pitch_tiles - src % pitch_tiles,
                                   pitch_tiles - dst % pitch_tiles});
    const EdramTileCopy row{src % pitch_tiles, src / pitch_tiles, dst % pitch_tiles,
                            dst / pitch_tiles, run, 1};
    auto* last = copies.empty() ? nullptr : &copies.back();
    if (last && last->src_x == row.src_x && last->dst_x == row.dst_x && last->width == row.width &&
        last->src_y + last->height == row.src_y && last->dst_y + last->height == row.dst_y) {
      ++last->height;
    } else {
      copies.push_back(row);
    }
    tile += run;
  }
  return copies;
}

// Host image usage flags for an EDRAM attachment or resolved texture. Both
// color and depth/stencil images need TRANSFER_SRC_BIT for aliased tile copies.
constexpr VkImageUsageFlags GetColorImageUsage(VkImageAspectFlags aspects, bool storage_supported) {
  VkImageUsageFlags usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                            VK_IMAGE_USAGE_SAMPLED_BIT;
  if (aspects & VK_IMAGE_ASPECT_COLOR_BIT) {
    usage |= VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (storage_supported) {
      usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }
  } else {
    usage |= VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT;
  }
  return usage;
}

// Non-overlapping EDRAM tile ownership interval used by NativeTargetCache.
struct TileRun {
  uint32_t start = 0;
  uint32_t end = 0;
  uint64_t owner_id = 0;
  uint32_t base = 0;
  uint32_t pitch_tiles = 0;
  xenos::MsaaSamples samples = xenos::MsaaSamples::k1X;
  VkFormat format = VK_FORMAT_UNDEFINED;
  bool is_64bpp = false;
  bool resolution_scaled = false;
  // Guest depth format of a depth owner (both may be D32_SFLOAT_S8_UINT on the host).
  uint8_t depth_format = 0;
  // When the owner claimed these tiles, in NativeTargetCache claim order: a clear made before
  // that is older than the contents, one made after is newer. Not an attribute: merged runs keep
  // the newest.
  uint64_t claim_seq = 0;

  bool SameAttributes(const TileRun& o) const {
    return owner_id == o.owner_id && base == o.base && pitch_tiles == o.pitch_tiles &&
           samples == o.samples && format == o.format && is_64bpp == o.is_64bpp &&
           resolution_scaled == o.resolution_scaled && depth_format == o.depth_format;
  }
};

// Splices `claim` ([claim.start, claim.end)) into sorted non-overlapping `runs`,
// invoking `on_overwritten(previous_run, overlap_start, overlap_end)` for every
// covered sub-interval owned by a different `owner_id`. Returns true if
// `runs` changed.
template <typename OnOverwritten>
bool SpliceTileRun(std::vector<TileRun>& runs, const TileRun& claim,
                   OnOverwritten&& on_overwritten) {
  if (claim.start >= claim.end) {
    return false;
  }
  auto it = std::lower_bound(runs.begin(), runs.end(), claim.start,
                             [](const TileRun& r, uint32_t s) { return r.end <= s; });
  if (it != runs.end() && it->start <= claim.start && it->end >= claim.end &&
      it->SameAttributes(claim)) {
    // Same owner again: its contents there are now as new as this claim.
    it->claim_seq = std::max(it->claim_seq, claim.claim_seq);
    return false;
  }
  bool changed = false;
  std::vector<TileRun> replacements;
  auto erase_begin = it;
  auto erase_end = it;
  if (it != runs.end() && it->start < claim.start) {
    TileRun left = *it;
    left.end = claim.start;
    replacements.push_back(left);
  }
  for (; erase_end != runs.end() && erase_end->start < claim.end; ++erase_end) {
    const uint32_t ov_start = std::max(erase_end->start, claim.start);
    const uint32_t ov_end = std::min(erase_end->end, claim.end);
    if (erase_end->owner_id != claim.owner_id) {
      on_overwritten(*erase_end, ov_start, ov_end);
      changed = true;
    } else if (!erase_end->SameAttributes(claim)) {
      changed = true;
    }
  }
  TileRun right{};
  bool has_right = false;
  if (erase_end != erase_begin) {
    const TileRun& last = *(erase_end - 1);
    if (last.end > claim.end) {
      right = last;
      right.start = claim.end;
      has_right = true;
    }
  } else {
    changed = true;
  }
  replacements.push_back(claim);
  if (has_right) {
    replacements.push_back(right);
  }
  // Merge adjacent runs with identical attributes inside replacements and neighbors.
  const size_t insert_pos = size_t(erase_begin - runs.begin());
  runs.erase(erase_begin, erase_end);
  runs.insert(runs.begin() + ptrdiff_t(insert_pos), replacements.begin(), replacements.end());
  size_t check_start = insert_pos > 0 ? insert_pos - 1 : 0;
  size_t check_end = std::min(runs.size(), insert_pos + replacements.size() + 1);
  for (size_t i = check_start; i + 1 < check_end && i + 1 < runs.size();) {
    if (runs[i].end == runs[i + 1].start && runs[i].SameAttributes(runs[i + 1])) {
      runs[i].end = runs[i + 1].end;
      runs[i].claim_seq = std::max(runs[i].claim_seq, runs[i + 1].claim_seq);
      runs.erase(runs.begin() + ptrdiff_t(i + 1));
      if (check_end > 0) --check_end;
    } else {
      ++i;
    }
  }
  return changed;
}

// Whether a surface pitch qualifies for 1x rendering under draw_resolution_scale_threshold.
constexpr bool IsDrawScaleNativeForPitch(uint32_t surface_pitch, xenos::MsaaSamples samples,
                                         int32_t threshold, uint32_t scale_x, uint32_t scale_y) {
  if (threshold <= 0 || (scale_x <= 1 && scale_y <= 1) || !surface_pitch) {
    return false;
  }
  const uint32_t msaa_x_log2 = uint32_t(samples >= xenos::MsaaSamples::k4X);
  const uint32_t pitch_tiles_32bpp =
      ((surface_pitch << msaa_x_log2) + (xenos::kEdramTileWidthSamples - 1)) /
      xenos::kEdramTileWidthSamples;
  const uint32_t pitch_pixels_aligned =
      pitch_tiles_32bpp * (xenos::kEdramTileWidthSamples >> msaa_x_log2);
  return pitch_pixels_aligned <= uint32_t(threshold);
}

// Host pixels of one EDRAM tile of a target: 80x16 samples, half as wide for
// 64bpp formats and 4x MSAA, half as tall for 2x and 4x MSAA.
constexpr VkExtent2D GetEdramTileHostExtent(xenos::MsaaSamples samples, bool is_64bpp,
                                            uint32_t scale_x, uint32_t scale_y) {
  const uint32_t width = xenos::kEdramTileWidthSamples >>
                         ((samples >= xenos::MsaaSamples::k4X ? 1 : 0) + (is_64bpp ? 1 : 0));
  const uint32_t height =
      xenos::kEdramTileHeightSamples >> (samples >= xenos::MsaaSamples::k2X ? 1 : 0);
  return {width * scale_x, height * scale_y};
}

// EDRAM ownership transfers between targets of different formats, sample counts or pitches
// (edram_transfer.frag). Format codes of the native host formats, shared with the shader.
enum EdramTransferFormat : uint32_t {
  kEdramTransferRgba8 = 0,
  kEdramTransferRgb10A2 = 1,
  kEdramTransferRg16f = 2,
  kEdramTransferRgba16f = 3,
  kEdramTransferR32f = 4,
  kEdramTransferD24S8 = 8,
  kEdramTransferD24FS8 = 9,
};

// The transfer format of a native target: its host format, and for depth the guest format
// (both depth formats may be D32_SFLOAT_S8_UINT on the host, holding different values).
inline std::optional<uint32_t> GetEdramTransferFormat(VkFormat format, bool depth,
                                                      xenos::DepthRenderTargetFormat depth_format) {
  if (depth) {
    return depth_format == xenos::DepthRenderTargetFormat::kD24FS8 ? kEdramTransferD24FS8
                                                                     : kEdramTransferD24S8;
  }
  switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
      return kEdramTransferRgba8;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return kEdramTransferRgb10A2;
    case VK_FORMAT_R16G16_SFLOAT:
      return kEdramTransferRg16f;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return kEdramTransferRgba16f;
    case VK_FORMAT_R32_SFLOAT:
      return kEdramTransferR32f;
    default:
      return std::nullopt;
  }
}
constexpr bool IsEdramTransferFormatDepth(uint32_t format) { return format >= kEdramTransferD24S8; }
constexpr bool IsEdramTransferFormat64bpp(uint32_t format) {
  return format == kEdramTransferRgba16f;
}
constexpr uint32_t GetMsaaSamplesLog2(xenos::MsaaSamples samples) {
  return samples >= xenos::MsaaSamples::k4X ? 2 : samples >= xenos::MsaaSamples::k2X ? 1 : 0;
}

// Push constant words of a transfer: pitches in tiles (as the target's EDRAM rows use them, twice
// the 32bpp count for 64bpp) and destination base - source base in tiles.
constexpr uint32_t PackEdramTransferAddress(uint32_t dest_pitch_tiles, uint32_t source_pitch_tiles,
                                            int32_t source_to_dest_tiles) {
  return (dest_pitch_tiles & 0x3FFu) | ((source_pitch_tiles & 0x3FFu) << 10) |
         (uint32_t(source_to_dest_tiles) << 20);
}
constexpr uint32_t PackEdramTransferFormats(uint32_t source_format, uint32_t dest_format,
                                            uint32_t source_msaa_log2, uint32_t dest_msaa_log2,
                                            uint32_t scale_x, uint32_t scale_y) {
  return (source_format & 15u) | ((dest_format & 15u) << 4) | ((source_msaa_log2 & 3u) << 8) |
         ((dest_msaa_log2 & 3u) << 10) | ((scale_x & 15u) << 12) | ((scale_y & 15u) << 16);
}

// A side of a transfer: the target's EDRAM placement and layout.
struct EdramTransferTarget {
  uint32_t base_tile = 0;
  uint32_t pitch_tiles = 0;  // Tiles per row of the target (64bpp counts twice).
  uint32_t msaa_log2 = 0;
  uint32_t format = kEdramTransferRgba8;
};

// What the transfer shader reads for destination host pixel (x, y), host sample `sample`: source
// host pixel and sample, the second 32bpp texel making a 64bpp destination sample (if any), and
// which half of a 64bpp source texel a 32bpp destination takes. Mirrors edram_transfer.frag.
struct EdramTransferRead {
  uint32_t x = 0;
  uint32_t y = 0;
  uint32_t sample = 0;
  uint32_t second_x = 0;
  uint32_t second_sample = 0;
  bool has_second = false;
  uint32_t half = 0;
};
constexpr EdramTransferRead MapEdramTransferRead(const EdramTransferTarget& src,
                                                 const EdramTransferTarget& dst, uint32_t x,
                                                 uint32_t y, uint32_t ds, uint32_t scale_x,
                                                 uint32_t scale_y, uint32_t tile_mask) {
  const uint32_t tile_w = xenos::kEdramTileWidthSamples * scale_x;
  const uint32_t tile_h = xenos::kEdramTileHeightSamples * scale_y;
  const bool src64 = IsEdramTransferFormat64bpp(src.format);
  const bool dst_color = !IsEdramTransferFormatDepth(dst.format);
  const bool dst64 = dst_color && IsEdramTransferFormat64bpp(dst.format);
  const bool src_color = !IsEdramTransferFormatDepth(src.format);
  const uint32_t sm = src.msaa_log2, dm = dst.msaa_log2;
  const uint32_t dst_tile_w = tile_w >> ((dst64 ? 1 : 0) + (dm >= 2 ? 1 : 0));
  const uint32_t dst_tile_h = tile_h >> (dm >= 1 ? 1 : 0);
  const uint32_t dx = x % dst_tile_w, dy = y % dst_tile_h;
  const uint32_t dst_tile = dst.pitch_tiles * (y / dst_tile_h) + x / dst_tile_w;
  uint32_t ss = ds, sx = dx, sy = dy, half = 0;
  if (!src64 && dst64) {
    if (sm == 2) {
      if (dm == 2) {
        ss = ds & 2u;
        sx = (dx << 1) | (ds & 1u);
      } else if (dm == 1) {
        ss = (ds ^ 1u) << 1;
      } else {
        ss = (dy & 1u) << 1;
        sy = dy >> 1;
      }
    } else {
      sx = dm == 2 ? ((dx << 2) | ((ds & 1u) << 1)) : (dx << 1);
    }
  } else if (src64 && !dst64) {
    if (dm == 2) {
      if (sm == 2) {
        ss = (ds & ~1u) | (dx & 1u);
        sx = dx >> 1;
      }
      half = ds & 1u;
    } else {
      if (sm == 2) {
        ss = (dx >> 1) & 1u;
        if (dm == 1) {
          ss |= ((ds ^ 1u) & 1u) << 1;
        } else {
          ss |= (dy & 1u) << 1;
          sy = dy >> 1;
        }
        sx = dx >> 2;
      } else {
        sx = dx >> 1;
      }
      half = dx & 1u;
    }
  } else if (sm != dm) {
    if (sm == 2) {
      if (dm == 1) {
        ss = (dx & 1u) | ((ds ^ 1u) << 1);
        sx = dx >> 1;
      } else {
        ss = (dx & 1u) | ((dy & 1u) << 1);
        sx = dx >> 1;
        sy = dy >> 1;
      }
    } else if (dm == 2) {
      sx = (dx << 1) | (ds & 1u);
    }
  }
  if (sm < 2 && sm != dm) {
    if (dm == 2) {
      if (sm == 1) {
        ss = (ds >> 1) ^ 1u;
      } else {
        sy = (dy << 1) | ((ds >> 1) & 1u);
      }
    } else if (sm == 1) {
      ss = (dy & 1u) ^ 1u;
      sy = dy >> 1;
    } else {
      sy = (dy << 1) | ((ds ^ 1u) & 1u);
    }
  }
  const uint32_t src_dwords_log2 = (sm >= 2 ? 1u : 0u) + (src64 ? 1u : 0u);
  if (src_color != dst_color) {
    const uint32_t half_row = tile_w >> (1u + src_dwords_log2);
    sx = sx < half_row ? sx + half_row : sx - half_row;
  }
  const int32_t src_to_dst = int32_t(dst.base_tile) - int32_t(src.base_tile);
  const uint32_t src_tile = uint32_t(int32_t(dst_tile) + src_to_dst) & tile_mask;
  const uint32_t src_tile_w = tile_w >> src_dwords_log2;
  const uint32_t src_tile_h = tile_h >> (sm >= 1 ? 1u : 0u);
  EdramTransferRead read;
  read.x = src_tile_w * (src_tile % src.pitch_tiles) + sx;
  read.y = src_tile_h * (src_tile / src.pitch_tiles) + sy;
  read.sample = sm ? ss : 0;
  read.half = half;
  if (!src64 && dst64) {
    read.has_second = true;
    read.second_x = sm == 2 ? read.x : (read.x | 1u);
    read.second_sample = sm == 2 ? (ss | 1u) : read.sample;
  }
  return read;
}

// Destination host-pixel rectangles covering absolute EDRAM tiles [start, end) of a target at
// `base` (at most 3: the partial first row, whole rows, the partial last row).
inline void GetEdramTransferRectangles(uint32_t start, uint32_t end, uint32_t base,
                                       uint32_t pitch_tiles, xenos::MsaaSamples samples,
                                       bool is_64bpp, uint32_t scale_x, uint32_t scale_y,
                                       uint32_t tile_count, std::vector<VkRect2D>& out) {
  out.clear();
  if (end <= start || !pitch_tiles) {
    return;
  }
  const VkExtent2D tile = GetEdramTileHostExtent(samples, is_64bpp, scale_x, scale_y);
  const uint32_t local_offset = start < base ? tile_count : 0;
  const uint32_t local_start = local_offset + start - base;
  const uint32_t local_end = local_offset + end - base;
  const uint32_t rows_start = local_start / pitch_tiles;
  const uint32_t rows_end = (local_end + pitch_tiles - 1) / pitch_tiles;
  const uint32_t rows = rows_end - rows_start;
  const uint32_t first_start = local_start - rows_start * pitch_tiles;
  const uint32_t last_end = pitch_tiles - (rows_end * pitch_tiles - local_end);
  auto add = [&](uint32_t x_tiles, uint32_t y_tiles, uint32_t w_tiles, uint32_t h_tiles) {
    if (w_tiles && h_tiles) {
      out.push_back({{int32_t(x_tiles * tile.width), int32_t(y_tiles * tile.height)},
                     {w_tiles * tile.width, h_tiles * tile.height}});
    }
  };
  if (rows == 1) {
    add(first_start, rows_start, last_end - first_start, 1);
    return;
  }
  uint32_t mid_start = rows_start + 1;
  uint32_t mid = rows - 2;
  if (first_start != 0) {
    add(first_start, rows_start, pitch_tiles - first_start, 1);
  } else {
    --mid_start;
    ++mid;
  }
  if (last_end == pitch_tiles) {
    ++mid;
  }
  add(0, mid_start, pitch_tiles, mid);
  if (last_end != pitch_tiles) {
    add(0, rows_end - 1, last_end, 1);
  }
}

// A queued transfer between targets of different formats, sample counts or pitches, drawn with
// edram_transfer.frag over `rectangles` of the destination.
struct EdramTransferDraw {
  uint32_t address = 0;
  uint32_t formats = 0;
  uint32_t tile_mask = 0;
  std::vector<VkRect2D> rectangles;
};

// Callback table allowing image/texture/sampler destructors to purge stale
// handles from persistent descriptor set caches without circular dependencies.
struct DrawBindingsViewPurger {
  void* context = nullptr;
  void (*purge_views)(void* context, std::span<const VkImageView> views) = nullptr;
  void (*purge_sampler)(void* context, VkSampler sampler) = nullptr;
  void PurgeImageViews(std::span<const VkImageView> views) const {
    if (context && purge_views && !views.empty()) {
      purge_views(context, views);
    }
  }
  void PurgeSampler(VkSampler sampler) const {
    if (context && purge_sampler && sampler != VK_NULL_HANDLE) {
      purge_sampler(context, sampler);
    }
  }
};

struct TextureSetKeyView {
  std::span<const VkImageView> views;
  std::span<const VkSampler> samplers;
};

struct TextureSetKey {
  std::vector<VkImageView> views;
  std::vector<VkSampler> samplers;
  bool operator==(const TextureSetKey& o) const = default;
};

struct TextureSetKeyHash {
  using is_transparent = void;
  static size_t HashParts(std::span<const VkImageView> views,
                          std::span<const VkSampler> samplers) noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (VkImageView v : views) {
      h = (h ^ uint64_t(uintptr_t(v))) * 0xBF58476D1CE4E5B9ull;
    }
    for (VkSampler s : samplers) {
      h = (h ^ uint64_t(uintptr_t(s))) * 0x94D049BB133111EBull;
    }
    return size_t(h ^ (h >> 32));
  }
  size_t operator()(const TextureSetKey& k) const noexcept {
    return HashParts(k.views, k.samplers);
  }
  size_t operator()(const TextureSetKeyView& k) const noexcept {
    return HashParts(k.views, k.samplers);
  }
};

struct TextureSetKeyEqual {
  using is_transparent = void;
  static bool EqualParts(std::span<const VkImageView> a_views,
                         std::span<const VkSampler> a_samplers,
                         std::span<const VkImageView> b_views,
                         std::span<const VkSampler> b_samplers) noexcept {
    return std::ranges::equal(a_views, b_views) && std::ranges::equal(a_samplers, b_samplers);
  }
  bool operator()(const TextureSetKey& a, const TextureSetKey& b) const noexcept { return a == b; }
  bool operator()(const TextureSetKey& a, const TextureSetKeyView& b) const noexcept {
    return EqualParts(a.views, a.samplers, b.views, b.samplers);
  }
  bool operator()(const TextureSetKeyView& a, const TextureSetKey& b) const noexcept {
    return EqualParts(a.views, a.samplers, b.views, b.samplers);
  }
};

// 64-byte bit-packed graphics pipeline key (all unused/padding bits are 0).
struct DrawPipelineKey {
  const void* vertex = nullptr;
  const void* pixel = nullptr;
  uint64_t state0 = 0;
  uint64_t state1 = 0;
  std::array<uint64_t, xenos::kMaxColorRenderTargets> colors{};
  bool operator==(const DrawPipelineKey&) const = default;
};
static_assert(sizeof(DrawPipelineKey) == 64);

struct DrawPipelineKeyHash {
  size_t operator()(const DrawPipelineKey& key) const noexcept {
    uint64_t h = (uintptr_t(key.vertex) * 0x9E3779B97F4A7C15ull) ^
                 (uintptr_t(key.pixel) * 0xBF58476D1CE4E5B9ull) ^
                 (key.state0 * 0x94D049BB133111EBull) ^
                 (key.state1 * 0xD6E8FEB86659FD93ull);
    const uint32_t cc = std::min<uint32_t>(uint32_t((key.state0 >> 8) & 0x7u),
                                           xenos::kMaxColorRenderTargets);
    for (uint32_t c = 0; c < cc; ++c) {
      h = (h ^ key.colors[c]) * 0x94D049BB133111EBull;
    }
    return size_t(h ^ (h >> 32));
  }
};

// Copies active float4 constants according to a 256-bit bitmap in contiguous runs.
inline void CopyFloatConstantBitmap(uint8_t* __restrict dst, const uint32_t* __restrict src_base,
                                    std::span<const uint64_t, 4> bitmap) {
  for (uint32_t w = 0; w < 4; ++w) {
    uint64_t bits = bitmap[w];
    while (bits) {
      const uint32_t start = uint32_t(std::countr_zero(bits));
      const uint64_t shifted = bits >> start;
      const uint32_t run = uint32_t(std::countr_one(shifted));
      const size_t bytes = size_t(run) * 16;
      std::memcpy(dst, src_base + ((w * 64 + start) << 2), bytes);
      dst += bytes;
      if (start + run >= 64) {
        break;
      }
      bits &= ~(((uint64_t(1) << run) - 1) << start);
    }
  }
}

// Checks whether deferred clears on a render-pass run's attachments can fold into
// LOAD_OP_CLEAR: all deferred clears must start at (0, 0), share an identical
// clear extent within `attachment_extent`, cover `covered`, and match
// `attachment_extent` if any sibling attachment is uninitialized.
constexpr bool CanFoldDeferredClears(std::span<const VkRect2D> clear_areas, VkExtent2D covered,
                                     VkExtent2D attachment_extent,
                                     bool has_uninitialized_sibling) {
  if (clear_areas.empty()) {
    return false;
  }
  const VkRect2D first = clear_areas[0];
  if (first.offset.x != 0 || first.offset.y != 0 ||
      covered.width > first.extent.width || covered.height > first.extent.height ||
      first.extent.width > attachment_extent.width ||
      first.extent.height > attachment_extent.height) {
    return false;
  }
  if (has_uninitialized_sibling &&
      (first.extent.width != attachment_extent.width ||
       first.extent.height != attachment_extent.height)) {
    return false;
  }
  for (size_t i = 1; i < clear_areas.size(); ++i) {
    if (clear_areas[i].offset.x != 0 || clear_areas[i].offset.y != 0 ||
        clear_areas[i].extent.width != first.extent.width ||
        clear_areas[i].extent.height != first.extent.height) {
      return false;
    }
  }
  return true;
}

constexpr VkExtent2D ComputeClippedDrawBounds(const draw_util::Scissor& scissor,
                                              const draw_util::ViewportInfo& viewport,
                                              bool clip_disable, bool is_point) {
  uint32_t right = scissor.offset[0] + scissor.extent[0];
  uint32_t bottom = scissor.offset[1] + scissor.extent[1];
  if (!clip_disable && !is_point) {
    right = std::min(right, viewport.xy_offset[0] + viewport.xy_extent[0]);
    bottom = std::min(bottom, viewport.xy_offset[1] + viewport.xy_extent[1]);
  }
  return {right, bottom};
}

// Whether a newer depth fast clear with the same geometry writes every depth and stencil value
// the older one wrote, so the older one can be dropped. Both faces count: the clear geometry
// can be drawn back-facing.
constexpr bool DoesDepthFastClearCover(const VkPipelineDepthStencilStateCreateInfo& newer,
                                       const VkPipelineDepthStencilStateCreateInfo& older) {
  // Fragments failing the newer stencil test write neither depth nor stencil.
  const bool newer_stencil_passes =
      !newer.stencilTestEnable || (newer.front.compareOp == VK_COMPARE_OP_ALWAYS &&
                                   newer.back.compareOp == VK_COMPARE_OP_ALWAYS);
  // Fragments failing the newer depth test do not get the stencil pass operation.
  const bool newer_depth_passes =
      !newer.depthTestEnable || newer.depthCompareOp == VK_COMPARE_OP_ALWAYS;
  if (older.depthWriteEnable) {
    if (!newer.depthWriteEnable || !newer.depthTestEnable ||
        newer.depthCompareOp != VK_COMPARE_OP_ALWAYS || !newer_stencil_passes) {
      return false;
    }
  }
  const auto stencil_face_covers = [&](const VkStencilOpState& newer_face,
                                       const VkStencilOpState& older_face) {
    return older_face.writeMask == 0 ||
           ((newer_face.writeMask & older_face.writeMask) == older_face.writeMask &&
            (newer_face.passOp == VK_STENCIL_OP_REPLACE ||
             newer_face.passOp == VK_STENCIL_OP_ZERO));
  };
  if (older.stencilTestEnable && (older.front.writeMask != 0 || older.back.writeMask != 0)) {
    if (!newer.stencilTestEnable || !newer_stencil_passes || !newer_depth_passes ||
        !stencil_face_covers(newer.front, older.front) ||
        !stencil_face_covers(newer.back, older.back)) {
      return false;
    }
  }
  return true;
}

constexpr bool DoesColorFastClearCover(bool newer_blend_enable, uint32_t newer_write_mask,
                                       uint32_t older_write_mask) {
  return !newer_blend_enable && (newer_write_mask & older_write_mask) == older_write_mask;
}

constexpr bool DoesFastClearGeometryCover(const draw_util::ViewportInfo& newer_vp,
                                          const draw_util::Scissor& newer_sc,
                                          const draw_util::ViewportInfo& older_vp,
                                          const draw_util::Scissor& older_sc) {
  if (newer_vp.xy_offset[0] != older_vp.xy_offset[0] ||
      newer_vp.xy_offset[1] != older_vp.xy_offset[1] ||
      newer_vp.xy_extent[0] != older_vp.xy_extent[0] ||
      newer_vp.xy_extent[1] != older_vp.xy_extent[1]) {
    return false;
  }
  return RectCoversRect(
      {{int32_t(newer_sc.offset[0]), int32_t(newer_sc.offset[1])},
       {newer_sc.extent[0], newer_sc.extent[1]}},
      {{int32_t(older_sc.offset[0]), int32_t(older_sc.offset[1])},
       {older_sc.extent[0], older_sc.extent[1]}});
}

// Resolves recorded since the last draw, tile transfer, clear or memexport copy. A resolve equal
// to one of them copies the same unchanged pixels again and can be skipped. Resolve is
// NativeCommandProcessor::QueuedResolve (a template so the rule can be unit tested).
template <typename Resolve>
class RecentResolves {
 public:
  static bool Same(const Resolve& a, const Resolve& b) {
    return a.source.get() == b.source.get() && a.destination.get() == b.destination.get() &&
           a.source_offset.x == b.source_offset.x && a.source_offset.y == b.source_offset.y &&
           a.destination_offset.x == b.destination_offset.x &&
           a.destination_offset.y == b.destination_offset.y &&
           a.extent.width == b.extent.width && a.extent.height == b.extent.height &&
           (a.depth_descriptor != SIZE_MAX) == (b.depth_descriptor != SIZE_MAX) &&
           a.depth_sample == b.depth_sample && a.depth_scale == b.depth_scale &&
           (a.color_descriptor != SIZE_MAX) == (b.color_descriptor != SIZE_MAX) &&
           a.color_sample == b.color_sample && a.format_convert == b.format_convert &&
           a.exp_bias_scale == b.exp_bias_scale && a.destination_layer == b.destination_layer;
  }
  // A resolve that also clears the source changes what a repeat would copy.
  bool IsDuplicate(const Resolve& resolve) const {
    return !resolve.clear_color &&
           std::ranges::any_of(recent_, [&](const Resolve* prev) { return Same(*prev, resolve); });
  }
  void Recorded(const Resolve& resolve) {
    if (resolve.clear_color) {
      recent_.clear();
      return;
    }
    // Its destination changed: earlier resolves reading or writing it are no longer repeats.
    const auto* destination = resolve.destination.get();
    std::erase_if(recent_, [destination](const Resolve* prev) {
      return prev->source.get() == destination || prev->destination.get() == destination;
    });
    recent_.push_back(&resolve);
  }
  void Reset() { recent_.clear(); }
  size_t size() const { return recent_.size(); }

 private:
  std::vector<const Resolve*> recent_;
};

}  // namespace rex::graphics::native
