#pragma once

#include <array>
#include <list>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/graphics/pipeline/shader/spirv_translator.h>
#include <rex/graphics/util/draw.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/single_layout_descriptor_set_pool.h>
#include <rex/ui/vulkan/upload_buffer_pool.h>

#include "color_image.h"
#include "draw_input.h"
#include "draw_profile.h"
#include "pipeline_creation.h"

namespace rex::graphics::native {

class DepthResolve;
struct PatchedLevels;

// Decoded guest texture uploaded to a device-local image that survives across
// draws and frames. Owned through shared_ptr so draws keep it alive while their
// GPU work is still queued after the cache evicts or invalidates the entry.
struct CachedTexture {
  const ui::vulkan::VulkanDevice* device = nullptr;
  VmaAllocator allocator = VK_NULL_HANDLE;
  const DrawBindingsViewPurger* view_purger = nullptr;
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VmaAllocation allocation = VK_NULL_HANDLE;
  // What the image takes of the device's memory.
  uint64_t memory_size = 0;
  // Guest physical byte ranges covered by the decoded texels.
  uint32_t base_start = 0;
  uint32_t base_length = 0;
  uint32_t mip_start = 0;
  uint32_t mip_length = 0;
  // Number of mip levels stored in the image, needed to create a view for a new
  // component mapping without recomputing the guest texture layout.
  uint32_t level_count = 1;
  // Created with VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, so SNORM views of the texels are valid.
  bool mutable_format = false;
  // Set once a draw carrying this entry is accepted, so later draws in the same
  // batch can sample it without uploading again.
  bool uploaded = false;
  // Per-face resolve addresses and versions last copied into a cached GPU-resolved cube.
  std::array<uint32_t, kTextureCubeArrayLayers> resolved_face_addresses{};
  std::array<uint64_t, kTextureCubeArrayLayers> resolved_face_versions{};
  // Resolve version last copied into a cached cropped 2D GPU resolve.
  uint64_t resolved_crop_version = 0;
  // Texture patches: the hash of the guest's top level (0 when it wasn't looked at), and for an
  // image made from a patch its texels until they are uploaded.
  uint64_t patch_hash = 0;
  bool patched = false;
  std::shared_ptr<const PatchedLevels> patched_levels;
  uint64_t last_use_submission = 0;
  uint64_t last_keepalive_submission = 0;
  // Keyed by format (UNORM and SNORM views share MUTABLE_FORMAT images),
  // PackTextureComponentMapping, view type and layer count.
  std::map<CachedTextureViewKey, VkImageView> views;
  std::optional<CachedTextureViewKey> last_view_key;
  VkImageView last_view = VK_NULL_HANDLE;
  VkImageView storage_view = VK_NULL_HANDLE;
  CachedTexture() = default;
  ~CachedTexture();
  CachedTexture(const CachedTexture&) = delete;
  CachedTexture& operator=(const CachedTexture&) = delete;

  VkImageView GetOrCreateView(VkImageViewType view_type, VkFormat format,
                              VkComponentMapping swizzle, uint32_t array_layers);
  VkImageView GetOrCreateStorageView(VkFormat format);
};

struct DrawTexture {
  uint32_t width = 0;
  uint32_t height = 0;
  // Slices of a 3D texture (1 otherwise).
  uint32_t depth = 1;
  // Array layers per level (6 for cubes, the stack depth for stacked textures,
  // 1 otherwise). Each level in `levels` stores all layers (or 3D slices)
  // tightly packed.
  uint32_t array_layers = 1;
  // Mip levels of the image; `levels` starts at first_level, which is 1 when
  // the fetch has no base level.
  uint32_t level_count = 1;
  uint32_t first_level = 0;
  VkFormat format = VK_FORMAT_UNDEFINED;
  // The image is also sampled through an SNORM view.
  bool mutable_format = false;
  // VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_IMAGE_VIEW_TYPE_CUBE or VK_IMAGE_VIEW_TYPE_3D.
  VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  uint32_t host_swizzle = xenos::XE_GPU_TEXTURE_SWIZZLE_0000;
  VkComponentMapping swizzle{};
  std::vector<std::vector<uint8_t>> levels;
  ColorImage* resolved_image = nullptr;
  // Cached resolve of the same format but up to 8x8 larger than this texture;
  // its top-left corner is copied into a host image during the upload.
  ColorImage* crop_source = nullptr;
  ColorImage* depth_pack_source = nullptr;
  bool depth_pack_float = false;
  uint32_t depth_pack_swap = 0;
  uint64_t resolved_crop_version = 0;
  // Resolved host image of each cube face, in face order, when the whole cube
  // was rendered on the GPU instead of being stored in guest memory. Each face
  // is copied into its array layer of the uploaded cube during the upload.
  std::array<ColorImage*, kTextureCubeArrayLayers> resolved_cube_faces{};
  std::array<uint64_t, kTextureCubeArrayLayers> resolved_cube_face_versions{};
  // Device-lifetime zero-cleared view bound when the fetch constant cannot
  // produce texels. Non-owning; the host image is allocated once.
  VkImageView fallback_view = VK_NULL_HANDLE;
  // Device-lifetime texture from the command processor cache.
  CachedTexture* cached_texture = nullptr;
  VkImageView cached_view = VK_NULL_HANDLE;
  // Whether this draw must copy `levels` into the cached image. False when the
  // image was already uploaded by an earlier draw in the same batch.
  bool upload_cached = false;
  bool resolution_scaled = false;
  // When decoded directly into the frame upload pool, DrawPass skips levels memcpy.
  VkBuffer direct_upload_buffer = VK_NULL_HANDLE;
  std::vector<VkBufferImageCopy> direct_uploads;
};

struct DrawInput {
  SpirvShaderTranslator::SystemConstants system{};
  std::array<std::vector<uint32_t>, 2> float_constants;
  std::array<uint32_t, 40> bool_loop{};
  std::array<uint32_t, 192> fetch{};
  draw_util::ViewportInfo viewport{};
  draw_util::Scissor scissor{};
  bool primitive_restart = false;
  VkPrimitiveTopology topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  std::array<VkPipelineColorBlendAttachmentState, xenos::kMaxColorRenderTargets> blend{};
  std::array<VkFormat, xenos::kMaxColorRenderTargets> color_formats{};
  uint32_t color_count = 0;
  VkPipelineDepthStencilStateCreateInfo depth_stencil{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  VkFormat depth_format = VK_FORMAT_UNDEFINED;
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  std::array<float, 4> blend_constants{};
  VkCullModeFlags cull = VK_CULL_MODE_NONE;
  VkFrontFace front_face = VK_FRONT_FACE_CLOCKWISE;
  // PA_CL_CLIP_CNTL.CLIP_DISABLE, mapped to depth clamping since Vulkan cannot
  // disable clipping entirely.
  bool depth_clamp_enable = false;
  DepthBias depth_bias{};
  std::vector<uint8_t> vertices;
  std::vector<DrawTexture> textures;
  // Indices into `textures` for the pixel (set 3) and vertex (set 2) shader
  // texture bindings.
  std::vector<uint32_t> texture_bindings;
  std::vector<uint32_t> vertex_texture_bindings;
  // Device-lifetime samplers resolved by the command processor's sampler cache.
  std::vector<VkSampler> samplers;
  std::vector<VkSampler> vertex_samplers;
  // `textures` index of each fetch constant's unsigned and signed texture, so
  // both stages share one decode.
  std::array<int, 64> texture_indices = MakeTextureIndices();
  uint64_t texture_indices_used_ = 0;
  void MarkTextureIndexUsed(uint32_t idx) { texture_indices_used_ |= UINT64_C(1) << idx; }
  // The draw writes guest memory through the shared vertex buffer.
  bool memexport = false;
  // No attachments: the draw only memexports from the vertex shader.
  bool rasterizer_discard = false;
  // When set, the draw has no pixel shader and instead a fragment shader that
  // packs the EDRAM depth-stencil word of a fast clear into an aliased color
  // target; the stencil is written and `edram_clear_format` selects the
  // unpacking. color_formats[0] and the attachment are the integer view of a
  // float target when one was created for it, otherwise the target's own format.
  bool edram_depth_clear_color = false;
  uint32_t edram_clear_stencil = 0;
  uint32_t edram_clear_format = 0;
  bool clip_disable = false;
  bool is_point = false;

  // Resets all fields for reuse across draws while keeping vector capacities.
  void Clear() {
    system = {};
    float_constants[0].clear();
    float_constants[1].clear();
    bool_loop.fill(0);
    viewport = {};
    scissor = {};
    primitive_restart = false;
    topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    color_count = 0;
    // Slots below color_count that a draw leaves unbound must stay UNDEFINED in its pipeline.
    color_formats.fill(VK_FORMAT_UNDEFINED);
    blend = {};
    depth_stencil = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    depth_format = VK_FORMAT_UNDEFINED;
    samples = VK_SAMPLE_COUNT_1_BIT;
    blend_constants.fill(0.0f);
    cull = VK_CULL_MODE_NONE;
    front_face = VK_FRONT_FACE_CLOCKWISE;
    depth_clamp_enable = false;
    depth_bias = {};
    vertices.clear();
    textures.clear();
    texture_bindings.clear();
    vertex_texture_bindings.clear();
    samplers.clear();
    vertex_samplers.clear();
    uint64_t bits = texture_indices_used_;
    while (bits) {
      texture_indices[uint32_t(std::countr_zero(bits))] = -1;
      bits &= bits - 1;
    }
    texture_indices_used_ = 0;
    memexport = false;
    rasterizer_discard = false;
    edram_depth_clear_color = false;
    edram_clear_stencil = 0;
    edram_clear_format = 0;
    clip_disable = false;
    is_point = false;
  }

 private:
  static constexpr std::array<int, 64> MakeTextureIndices() {
    std::array<int, 64> indices{};
    indices.fill(-1);
    return indices;
  }
};

// DrawPipelineKey and DrawPipelineKeyHash are defined in draw_input.h; DrawPipelines (the
// pipeline cache keyed by them) is in pipeline_creation.h.

constexpr size_t kDrawUploadPageSize = 16 * 1024 * 1024;
constexpr VkBufferUsageFlags kDrawUploadUsage =
    VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
    VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;

inline SpirvShaderTranslator::Modification::DepthStencilMode SelectPixelDepthStencilMode(
    bool implicit_early_z_write_allowed, bool writes_color_target0,
    bool coverage_depends_on_alpha) {
  using DepthStencilMode = SpirvShaderTranslator::Modification::DepthStencilMode;
  return ShouldUseEarlyDepthHint(implicit_early_z_write_allowed, writes_color_target0,
                                 coverage_depends_on_alpha)
             ? DepthStencilMode::kEarlyHint
             : DepthStencilMode::kNoModifiers;
}

// Descriptor range of each constant buffer, bound as
// VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC: the largest data a draw can have.
constexpr std::array<uint64_t, SpirvShaderTranslator::kConstantBufferCount>
    kDynamicConstantBufferRanges{sizeof(SpirvShaderTranslator::SystemConstants),
                                 256 * 4 * sizeof(uint32_t), 256 * 4 * sizeof(uint32_t),
                                 40 * sizeof(uint32_t), 192 * sizeof(uint32_t)};

struct DrawBindings {
  explicit DrawBindings(const ui::vulkan::VulkanDevice& device) : device(device) {}
  ~DrawBindings();
  bool Initialize(uint32_t shared_count, uint32_t vertex_image_count,
                  uint32_t vertex_sampler_count, uint32_t pixel_image_count,
                  uint32_t pixel_sampler_count,
                  VkDescriptorSetLayout shared_set0_layout = VK_NULL_HANDLE,
                  VkDescriptorSetLayout shared_set1_layout = VK_NULL_HANDLE);
  VkDescriptorSet GetOrCreateSharedVertexSet(VkBuffer buffer, uint32_t shared_count);
  // Dynamic constant buffer set of an upload pool page. Pool pages live until
  // the pool is destroyed, so the set is kept as long as these bindings.
  VkDescriptorSet GetOrCreateConstantSet(VkBuffer buffer);
  // Writes the dynamic constant buffers of `buffer` to a set of the constant layout, which is
  // shared, so it needs only the device.
  static void WriteConstantSet(const ui::vulkan::VulkanDevice& device, VkDescriptorSet set,
                               VkBuffer buffer);
  // The single set shared by every draw for a layout without bindings, or
  // VK_NULL_HANDLE when the layout has bindings (or allocation failed).
  VkDescriptorSet GetEmptySet(size_t index);
  // Per-frame-slot cached texture descriptor set (set 2 or 3) to elide
  // repeated vkUpdateDescriptorSets and vkCmdBindDescriptorSets within a frame.
  // Slot 3 holds the sets for the currently-accumulating pending_ batch until
  // SubmitCommands commits them to the submitted FrameSlot (0..2).
  static constexpr uint32_t kPendingTextureSetSlot = 3;
  static constexpr size_t kMaxPersistentTextureSets = 2048;
  VkDescriptorSet GetOrCreateTextureSet(size_t set_slot, uint32_t frame_slot, uint64_t submission,
                                        uint64_t retired_submission,
                                        std::span<const VkImageView> views,
                                        std::span<const VkSampler> samplers,
                                        bool cacheable = true);
  void CommitPendingTextureSets(uint32_t frame_slot);
  void ReleaseFrameTextureSets(uint32_t frame_slot);
  void ReclaimTextureSets(uint64_t retired_submission);
  void PurgeImageViews(std::span<const VkImageView> views);
  void PurgeSampler(VkSampler sampler);

  using TextureSetKeyView = rex::graphics::native::TextureSetKeyView;
  using TextureSetKey = rex::graphics::native::TextureSetKey;
  using TextureSetKeyHash = rex::graphics::native::TextureSetKeyHash;
  using TextureSetKeyEqual = rex::graphics::native::TextureSetKeyEqual;
  using TextureSetLru = std::list<const TextureSetKey*>;
  using TextureSetLruIterator = TextureSetLru::iterator;
  struct PersistentTextureSet {
    size_t pool_index = SIZE_MAX;
    uint64_t last_use_submission = 0;
    TextureSetLruIterator lru_it{};
  };

  const ui::vulkan::VulkanDevice& device;
  std::array<VkDescriptorSetLayout, 4> layouts{};
  std::array<bool, 2> owns_prefix_layouts{true, true};
  std::array<std::unique_ptr<ui::vulkan::SingleLayoutDescriptorSetPool>, 4> pools;
  std::array<bool, 4> empty_layouts{};
  std::array<size_t, 4> empty_set_indices{SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  VkDescriptorSet shared_vertex_set = VK_NULL_HANDLE;
  size_t shared_vertex_set_index = SIZE_MAX;
  VkBuffer shared_vertex_buffer = VK_NULL_HANDLE;
  std::unordered_map<VkBuffer, size_t> constant_sets;
  VkBuffer last_constant_buffer = VK_NULL_HANDLE;
  VkDescriptorSet last_constant_set = VK_NULL_HANDLE;
  // Persistent cross-frame sets for sets 2 and 3, plus retired/ephemeral fallbacks.
  using TextureSetMap = std::unordered_map<TextureSetKey, PersistentTextureSet, TextureSetKeyHash,
                                           TextureSetKeyEqual>;
  void RemoveTextureSetFromViewIndex(size_t stage, const TextureSetKey* key_ptr,
                                     VkImageView skip_view = VK_NULL_HANDLE);
  static constexpr size_t kFastTextureSetCacheSize = 64;
  // For the statistics: texture sets that had to be looked up in the map.
  uint64_t texture_set_map_lookups = 0;
  struct FastTextureSetSlot {
    uint64_t epoch = 0;
    size_t hash = 0;
    const TextureSetKey* key = nullptr;
    PersistentTextureSet* entry = nullptr;
    VkDescriptorSet set = VK_NULL_HANDLE;
  };
  std::array<TextureSetMap, 2> persistent_texture_sets_;
  // persistent_texture_sets_ keys in least-recently-used order, so eviction touches only the
  // front instead of scanning the whole map.
  std::array<TextureSetLru, 2> texture_set_lru_;
  std::array<std::unordered_map<VkImageView, std::vector<const TextureSetKey*>>, 2>
      view_to_texture_keys_;
  std::array<uint64_t, 2> fast_texture_set_epoch_{1, 1};
  std::array<std::array<FastTextureSetSlot, kFastTextureSetCacheSize>, 2> fast_texture_sets_{};
  std::array<std::vector<std::pair<size_t, uint64_t>>, 2> retired_texture_sets_;
  std::array<std::array<std::vector<size_t>, 2>, kPendingTextureSetSlot + 1> ephemeral_texture_sets_;
};

// Everything that makes a distinct pipeline. PendingPipeline::SetStateFromKey reads the state back,
// and PipelineStorage keeps the state words on disk (change its kVersion with the bits here).
inline DrawPipelineKey MakeDrawPipelineKey(const DrawInput& input,
                                           const Shader::Translation& vertex,
                                           const Shader::Translation* pixel,
                                           uint32_t shared_buffer_count,
                                           EdramClearColorUintShader edram_clear_uint_shader) {
  const auto& depth = input.depth_stencil;
  const auto& front = depth.front;
  const auto& back = depth.back;
  DrawPipelineKey key{};
  key.vertex = &vertex;
  key.pixel = pixel;
  key.state0 = (uint64_t(input.topology) & 0xFu) |
               (uint64_t(input.primitive_restart != 0) << 4) |
               ((uint64_t(input.cull) & 0x3u) << 5) |
               ((uint64_t(input.front_face) & 0x1u) << 7) |
               ((uint64_t(input.color_count) & 0x7u) << 8) |
               ((uint64_t(input.samples) & 0xFu) << 11) |
               (uint64_t(depth.depthTestEnable != 0) << 15) |
               (uint64_t(depth.depthWriteEnable != 0) << 16) |
               ((uint64_t(depth.depthCompareOp) & 0x7u) << 17) |
               (uint64_t(depth.stencilTestEnable != 0) << 20) |
               ((uint64_t(front.failOp) & 0x7u) << 21) |
               ((uint64_t(front.passOp) & 0x7u) << 24) |
               ((uint64_t(front.depthFailOp) & 0x7u) << 27) |
               ((uint64_t(front.compareOp) & 0x7u) << 30) |
               ((uint64_t(back.failOp) & 0x7u) << 33) |
               ((uint64_t(back.passOp) & 0x7u) << 36) |
               ((uint64_t(back.depthFailOp) & 0x7u) << 39) |
               ((uint64_t(back.compareOp) & 0x7u) << 42) |
               ((uint64_t(shared_buffer_count) & 0x3Fu) << 45) |
               (uint64_t(input.edram_depth_clear_color != 0) << 51) |
               (uint64_t(input.depth_clamp_enable != 0) << 52) |
               (uint64_t(input.rasterizer_discard != 0) << 53) |
               (uint64_t(edram_clear_uint_shader != EdramClearColorUintShader::kNone) << 54);
  key.state1 = uint64_t(uint32_t(input.depth_format));
  for (uint32_t i = 0; i < input.color_count; ++i) {
    const auto& color = input.blend[i];
    key.colors[i] = (uint64_t(uint32_t(input.color_formats[i])) & 0xFFFFu) |
                    (uint64_t(color.blendEnable != 0) << 16) |
                    ((uint64_t(color.srcColorBlendFactor) & 0x1Fu) << 17) |
                    ((uint64_t(color.dstColorBlendFactor) & 0x1Fu) << 22) |
                    ((uint64_t(color.colorBlendOp) & 0x7u) << 27) |
                    ((uint64_t(color.srcAlphaBlendFactor) & 0x1Fu) << 30) |
                    ((uint64_t(color.dstAlphaBlendFactor) & 0x1Fu) << 35) |
                    ((uint64_t(color.alphaBlendOp) & 0x7u) << 40) |
                    ((uint64_t(color.colorWriteMask) & 0xFu) << 43);
  }
  return key;
}

// Copies SPIR-V for a pipeline creation job, which must not read the translator's storage; false
// if it is not a whole number of instructions (no shader module can be made from it).
bool CopyShaderBinary(std::span<const uint8_t> binary, std::vector<uint8_t>& out);
bool CopyShaderBinary(const Shader::Translation& translation, std::vector<uint8_t>& out);

// Keyed by {shared buffer count, vertex images, vertex samplers, pixel images,
// pixel samplers}.
struct DrawBindingKeyHash {
  size_t operator()(const std::array<uint32_t, 5>& key) const noexcept {
    uint64_t h = 0x9E3779B97F4A7C15ull;
    for (uint32_t v : key) {
      h = (h ^ v) * 0xBF58476D1CE4E5B9ull;
    }
    return size_t(h ^ (h >> 32));
  }
};

struct DrawBindingCache {
  std::unordered_map<std::array<uint32_t, 5>, std::unique_ptr<DrawBindings>, DrawBindingKeyHash> map;
  std::array<uint32_t, 5> last_key{};
  DrawBindings* last_bindings = nullptr;
  bool has_last = false;
  VkDescriptorSetLayout shared_set0_layout = VK_NULL_HANDLE;
  uint32_t shared_set0_count = 0;
  std::unique_ptr<ui::vulkan::SingleLayoutDescriptorSetPool> shared_set0_pool;
  VkDescriptorSet shared_vertex_set = VK_NULL_HANDLE;
  size_t shared_vertex_set_index = SIZE_MAX;
  VkBuffer shared_vertex_buffer = VK_NULL_HANDLE;
  VkDescriptorSetLayout shared_set1_layout = VK_NULL_HANDLE;
  std::unique_ptr<ui::vulkan::SingleLayoutDescriptorSetPool> shared_set1_pool;
  std::unordered_map<VkBuffer, size_t> constant_sets;
  VkBuffer last_constant_buffer = VK_NULL_HANDLE;
  VkDescriptorSet last_constant_set = VK_NULL_HANDLE;
  const ui::vulkan::VulkanDevice* layout_device = nullptr;

  DrawBindingCache() = default;
  DrawBindingCache(const DrawBindingCache&) = delete;
  DrawBindingCache& operator=(const DrawBindingCache&) = delete;
  ~DrawBindingCache() { clear(); }

  VkDescriptorSet GetOrCreateSharedVertexSet(VkBuffer buffer, uint32_t shared_count);
  VkDescriptorSet GetOrCreateConstantSet(VkBuffer buffer);

  DrawBindings* FindOrNull(const std::array<uint32_t, 5>& key) {
    if (has_last && last_key == key) {
      return last_bindings;
    }
    if (auto it = map.find(key); it != map.end()) {
      last_key = key;
      last_bindings = it->second.get();
      has_last = true;
      return last_bindings;
    }
    return nullptr;
  }
  DrawBindings* Insert(const std::array<uint32_t, 5>& key, std::unique_ptr<DrawBindings> value) {
    auto [it, _] = map.emplace(key, std::move(value));
    last_key = key;
    last_bindings = it->second.get();
    has_last = true;
    return last_bindings;
  }
  void clear() {
    if (shared_vertex_set_index != SIZE_MAX && shared_set0_pool) {
      shared_set0_pool->Free(shared_vertex_set_index);
    }
    shared_vertex_set_index = SIZE_MAX;
    shared_vertex_set = VK_NULL_HANDLE;
    shared_vertex_buffer = VK_NULL_HANDLE;
    if (shared_set1_pool) {
      for (const auto& entry : constant_sets) {
        shared_set1_pool->Free(entry.second);
      }
    }
    constant_sets.clear();
    last_constant_buffer = VK_NULL_HANDLE;
    last_constant_set = VK_NULL_HANDLE;
    shared_set0_pool.reset();
    shared_set1_pool.reset();
    map.clear();
    last_bindings = nullptr;
    has_last = false;
    if (layout_device) {
      const auto& vk = layout_device->functions();
      const VkDevice handle = layout_device->device();
      if (shared_set0_layout != VK_NULL_HANDLE) {
        vk.vkDestroyDescriptorSetLayout(handle, shared_set0_layout, nullptr);
        shared_set0_layout = VK_NULL_HANDLE;
      }
      if (shared_set1_layout != VK_NULL_HANDLE) {
        vk.vkDestroyDescriptorSetLayout(handle, shared_set1_layout, nullptr);
        shared_set1_layout = VK_NULL_HANDLE;
      }
      shared_set0_count = 0;
      layout_device = nullptr;
    }
  }
  auto begin() { return map.begin(); }
  auto end() { return map.end(); }
  auto begin() const { return map.begin(); }
  auto end() const { return map.end(); }
};

struct PreuploadedConstants {
  VkBuffer buffer = VK_NULL_HANDLE;
  std::array<uint32_t, SpirvShaderTranslator::kConstantBufferCount> dynamic_offsets{};
};

struct DrawTextureOp {
  ColorImage* resolved = nullptr;
  ColorImage* crop_source = nullptr;
  ColorImage* depth_pack_source = nullptr;
  std::array<ColorImage*, kTextureCubeArrayLayers> resolved_cube_faces{};
  // Any entry of `resolved_cube_faces` is set, so the face walk can be skipped.
  bool has_resolved_faces = false;
  CachedTexture* cached = nullptr;
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VmaAllocation allocation = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
  VkImageView cached_storage_view = VK_NULL_HANDLE;
  VkBuffer direct_upload_buffer = VK_NULL_HANDLE;
  VkBuffer copy_buffer = VK_NULL_HANDLE;
  VkExtent2D extent{};
  uint32_t array_layers = 1;
  uint32_t level_count = 1;
  size_t depth_pack_descriptor = SIZE_MAX;
  bool depth_pack_float = false;
  uint32_t depth_pack_swap = 0;
  bool upload_cached = false;
  std::vector<VkBufferImageCopy> uploads;
};

// Everything a draw takes from its texture and sampler fetch constants, kept for the other draws of
// the submission with the same shaders and the same constants (native_keep_draw_textures): most
// draws of a frame repeat a material another one had.
struct KeptDrawTextures {
  static constexpr uint32_t kMaxFetchConstants = 16;

  // What it was made from. A zero version is an empty entry.
  uint64_t binding_version = 0;
  uint64_t submission = 0;
  const Shader* vertex = nullptr;
  const Shader* pixel = nullptr;
  uint32_t sampler_settings = 0;
  // The fetch constants the shaders use, one bit each, and their contents in that order.
  uint32_t fetch_mask = 0;
  std::array<uint32_t, kMaxFetchConstants * 6> fetch{};

  // What it gives: the counts of the vertex and pixel shader's textures and samplers, the texture
  // fields of the system constants, descriptor sets 2 and 3...
  std::array<uint32_t, 4> binding_counts{};
  uint32_t textures_resolution_scaled = 0;
  std::array<uint32_t, 8> texture_swizzled_signs{};
  std::array<uint32_t, 16> texture_swizzles{};
  std::array<VkDescriptorSet, 2> sets{};
  // ...and the images of resolves it samples, which each render pass moves to the layout for that.
  std::vector<DrawTextureOp> ops;
};

// Whether an operation only names an image to sample: nothing to upload, and nothing it owns.
inline bool IsSampledResolveOp(const DrawTextureOp& op) {
  return op.resolved && !op.crop_source && !op.depth_pack_source && !op.has_resolved_faces &&
         !op.cached && op.image == VK_NULL_HANDLE && op.view == VK_NULL_HANDLE &&
         op.depth_pack_descriptor == SIZE_MAX && op.uploads.empty();
}

// The bindings with the key's counts, made if there are none yet; null if that fails.
DrawBindings* GetOrCreateDrawBindings(const ui::vulkan::VulkanDevice& device,
                                      DrawBindingCache& cache,
                                      const std::array<uint32_t, 5>& key);

void ReleaseDrawTextureOp(const ui::vulkan::VulkanDevice& device, VmaAllocator allocator,
                          DepthResolve* depth_resolve, DrawTextureOp& op);
void RecordDrawTextureOp(const ui::vulkan::VulkanDevice& device, DepthResolve* depth_resolve,
                         VkCommandBuffer commands, const DrawTextureOp& op);

class DrawPass {
 public:
  DrawPass(const ui::vulkan::VulkanDevice& device, VmaAllocator allocator)
      : device_(&device), allocator_(allocator) {}
  ~DrawPass();
  // Movable so frames store passes flat; a moved-from pass owns nothing.
  DrawPass(DrawPass&& other) noexcept;
  DrawPass& operator=(DrawPass&& other) noexcept;
  DrawPass(const DrawPass&) = delete;
  DrawPass& operator=(const DrawPass&) = delete;

  bool Initialize(const DrawInput& input, const IndexBinding& index_binding,
                  std::span<const uint32_t> inline_indices,
                  const Shader::Translation& vertex, const Shader::Translation* pixel,
                  uint32_t shared_buffer_count, VkPipelineCache pipeline_cache,
                  DrawPipelines& pipelines, DrawBindingCache& binding_cache,
                  ui::vulkan::VulkanUploadBufferPool& uploads, uint64_t submission,
                  uint64_t retired_submission, uint64_t frame_serial, uint32_t frame_slot = 0,
                  VkBuffer shared_vertex_buffer = VK_NULL_HANDLE,
                  PipelineCreationQueue* pipeline_creation = nullptr,
                  std::shared_timed_mutex* pipeline_cache_mutex = nullptr,
                  const PreuploadedConstants* preuploaded_constants = nullptr,
                  DepthResolve* depth_resolve = nullptr,
                  std::vector<DrawTextureOp>* texture_ops = nullptr,
                  // Instead of input.textures. input's binding lists only need their sizes then.
                  const KeptDrawTextures* kept_textures = nullptr,
                  // Told when the texture sets and the pipeline are looked up.
                  DrawSectionTimer* section = nullptr);
  VkDescriptorSet descriptor_set(size_t index) const { return sets_[index]; }
  // Records only the binds and dynamic state that differ from `state`. Waits for the pipeline if
  // a creation thread is still making it. kDropped if it could not be created, kDeferred if it is
  // still being created at the `max_wait_us` deadline; no command is added for either.
  enum class RecordResult : uint8_t { kRecorded, kDeferred, kDropped };
  RecordResult Record(VkCommandBuffer commands, VkExtent2D extent, DrawRenderState& state,
                      std::optional<uint64_t> max_wait_us = std::nullopt);
  // The time this pass blocked on its pipeline since the previous call; the command processor
  // adds it to the pipeline statistics.
  uint64_t TakePipelineWaitNs() { return std::exchange(pipeline_wait_ns_, 0); }
  // The cached entry of the pass's pipeline.
  const PendingPipeline* pending_pipeline() const { return pending_pipeline_; }
  const draw_util::ViewportInfo& viewport() const { return viewport_; }
  const draw_util::Scissor& scissor() const { return scissor_; }
  bool clip_disable() const { return clip_disable_; }
  bool is_point() const { return is_point_; }
  bool rasterizer_discard() const { return rasterizer_discard_; }
  // Holds a descriptor set or a buffer of its own, which has to outlive the commands using it.
  bool has_owned_resources() const { return has_owned_resources_; }
  uint32_t first_texture_op() const { return first_texture_op_; }
  uint32_t texture_op_count() const { return texture_op_count_; }
  bool has_texture_work() const { return texture_op_count_ != 0; }
  // Any texture op references a ColorImage (resolved, crop, depth-pack or cube face), so the
  // per-op image-event and deferred-clear walks must run.
  bool has_texture_image_ops() const { return has_texture_image_ops_; }
  // Any texture op still uploads/copies into an image, so RecordDraws must walk the ops.
  bool has_texture_record_ops() const {
    return has_texture_image_ops_ || has_texture_upload_ops_;
  }
  // Memexport and EDRAM depth-clear draws must wait for their pipeline without a deadline: the
  // draw cannot be deferred without dropping its state side effects, so its wait is not charged
  // to the per-frame pipeline_wait_budget_ms.
  bool HasUnboundedPipelineWait() const { return memexport_ || edram_depth_clear_color_; }

 private:
  void Release();
  // Resolves pipeline_ if it is pending, leaving it null when the pipeline failed or is still
  // being created after max_wait_us. Memexport and EDRAM depth-clear draws always wait unboundedly.
  VkPipeline ResolvePipeline(std::optional<uint64_t> max_wait_us = std::nullopt);

  const ui::vulkan::VulkanDevice* device_;
  VmaAllocator allocator_;
  DrawBindings* bindings_ = nullptr;
  DrawBindingCache* binding_cache_ = nullptr;
  bool set0_from_cache_ = false;
  bool set1_from_cache_ = false;
  // Sets this pass allocated and frees; shared and cached sets stay SIZE_MAX.
  std::array<size_t, 4> set_indices_{SIZE_MAX, SIZE_MAX, SIZE_MAX, SIZE_MAX};
  std::array<VkDescriptorSet, 4> sets_{};
  std::array<uint32_t, SpirvShaderTranslator::kConstantBufferCount> dynamic_offsets_{};
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  // The cache entry pipeline_ comes from. It points into DrawPipelines, which outlives every
  // pass of a frame; the map is only cleared after all passes have been destroyed.
  PendingPipeline* pending_pipeline_ = nullptr;
  // Time Initialize or Record blocked on the pipeline.
  uint64_t pipeline_wait_ns_ = 0;
  std::array<float, 4> blend_constants_{};
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory buffer_memory_ = VK_NULL_HANDLE;
  uint32_t first_texture_op_ = 0;
  uint32_t texture_op_count_ = 0;
  bool has_texture_image_ops_ = false;
  bool has_texture_upload_ops_ = false;
  bool indexed_ = true;
  VkBuffer index_buffer_ = VK_NULL_HANDLE;
  VkDeviceSize index_offset_ = 0;
  VkIndexType index_type_ = VK_INDEX_TYPE_UINT32;
  uint32_t index_count_ = 0;
  draw_util::ViewportInfo viewport_{};
  draw_util::Scissor scissor_{};
  bool depth_bias_enable_ = false;
  DepthBias depth_bias_{};
  bool stencil_enable_ = false;
  std::array<uint32_t, 2> stencil_compare_mask_{};
  std::array<uint32_t, 2> stencil_write_mask_{};
  std::array<uint32_t, 2> stencil_reference_{};
  bool edram_depth_clear_color_ = false;
  // The clear renders into an integer view of a float color target.
  EdramClearColorUintShader edram_clear_uint_shader_ = EdramClearColorUintShader::kNone;
  std::array<uint32_t, 2> edram_clear_constants_{};
  bool rasterizer_discard_ = false;
  // The vertex or pixel shader memexports: the draw runs even when nothing is rasterized.
  bool memexport_ = false;
  bool clip_disable_ = false;
  bool is_point_ = false;
  bool has_owned_resources_ = false;
};

}  // namespace rex::graphics::native
