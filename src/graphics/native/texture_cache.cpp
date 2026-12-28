#include "texture_cache.h"
#include "fetch_constants.h"

#include <algorithm>
#include <bit>
#include <cstring>

#include <rex/graphics/flags.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/texture_patch.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/util.h>

namespace rex::graphics::native {
namespace {

VkFilter ToFilter(xenos::TextureFilter filter) {
  return filter == xenos::TextureFilter::kLinear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
}

// Converts one endian-swapped guest texel (or block) to host bytes.
void UnpackTexel(const TextureFormatInfo& info, bool is_signed, const uint8_t* guest,
                 uint8_t* host) {
  uint32_t texel = 0;
  std::memcpy(&texel, guest, std::min(info.block_size, uint32_t(sizeof(texel))));
  switch (info.unpack) {
    case TextureUnpack::kDepthUnorm24:
    case TextureUnpack::kDepthFloat24: {
      const float depth = info.unpack == TextureUnpack::kDepthFloat24
                              ? xenos::Float20e4To32(texel >> 8)
                              : float(texel >> 8) * (1.0f / 16777215.0f);
      std::memcpy(host, &depth, sizeof(depth));
      return;
    }
    case TextureUnpack::kRgba4ToRgba8:
    case TextureUnpack::kRgb5a1ToRgba8: {
      const uint32_t rgba8 = info.unpack == TextureUnpack::kRgba4ToRgba8
                                 ? UnpackRgba4ToRgba8(uint16_t(texel))
                                 : UnpackRgb5a1ToRgba8(uint16_t(texel));
      std::memcpy(host, &rgba8, sizeof(rgba8));
      return;
    }
    case TextureUnpack::kR11G11B10ToRgba16:
    case TextureUnpack::kR10G11B11ToRgba16: {
      const auto rgba16 = UnpackR11G11B10ToRgba16(
          texel, info.unpack == TextureUnpack::kR10G11B11ToRgba16, is_signed);
      std::memcpy(host, rgba16.data(), sizeof(rgba16));
      return;
    }
    default:
      std::memcpy(host, guest, info.block_size);
      return;
  }
}

}  // namespace

NativeTextureCache::~NativeTextureCache() {
  // Draws still referencing cached textures hold their own shared pointers.
  cached_textures_.clear();
  patched_textures_.clear();
  resolved_cubes_.clear();
  resolved_crops_.clear();
  resolved_images_.clear();
  resolve_image_pool_.clear();
  ClearSamplers();
  DestroyNullTextures();
}

bool NativeTextureCache::Initialize(bool watch_pages) {
  if (watch_pages) {
    const size_t words = (kSharedVertexPageCount + 63) / 64;
    cached_only_pages_.assign(words, 0);
    resolved_pages_.assign(words, 0);
    scratch_resolved_pages_.assign(words, 0);
  }
  return InitializeNullTextures();
}

void NativeTextureCache::InvalidateAll() {
  // The GPU is idle here: NativeCommandProcessor::InvalidateGpuMemory waits for the submissions
  // that could still read the dropped textures, so the next commands may clear the fallback
  // textures again from an undefined layout. That re-clear is needed because the recording that
  // cleared them may have been abandoned before it was submitted.
  null_textures_initialized_ = false;
  cached_textures_.clear();
  patched_textures_.clear();
  texture_evictions_.clear();
  for (auto& bucket : texture_buckets_) {
    bucket.clear();
  }
  resolved_images_.clear();
  resolve_image_pool_.clear();
  resolved_cubes_.clear();
  resolved_crops_.clear();
  presented_resolve_address_.reset();
  for (auto& w : cached_only_pages_) {
    std::atomic_ref<uint64_t>(w).store(0, std::memory_order_relaxed);
  }
  for (auto& w : resolved_pages_) {
    std::atomic_ref<uint64_t>(w).store(0, std::memory_order_relaxed);
  }
  ++binding_version_;
  ++cache_epoch_;
  ClearDependentFastSlots(dependent_fast_slots_, raw_fetch_cache_);
}

void NativeTextureCache::ClearSamplers() {
  ++binding_version_;
  ++sampler_epoch_;
  for (const auto& entry : samplers_) {
    if (view_purger_) {
      view_purger_->PurgeSampler(entry.second.sampler);
    }
    device_.functions().vkDestroySampler(device_.device(), entry.second.sampler, nullptr);
  }
  samplers_.clear();
  custom_border_color_samplers_ = 0;
}

void NativeTextureCache::MarkCachedPages(uint32_t start, uint32_t length) {
  if (resolved_pages_.empty()) {
    return;
  }
  const auto [first_page, page_count] = GetPhysicalPageRange(start, length);
  AtomicSetPageRangeBits(resolved_pages_, first_page, page_count);
}

bool NativeTextureCache::InitializeNullTextures() {
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
  image.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
  image.imageType = VK_IMAGE_TYPE_2D;
  image.format = ColorImage::kFormat;
  image.extent = {1, 1, 1};
  image.mipLevels = 1;
  image.arrayLayers = 6;
  image.samples = VK_SAMPLE_COUNT_1_BIT;
  image.tiling = VK_IMAGE_TILING_OPTIMAL;
  image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          &device_, image, ui::vulkan::util::MemoryPurpose::kDeviceLocal, null_texture_image_,
          null_texture_memory_)) {
    return false;
  }
  VkImageViewCreateInfo view{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
  view.image = null_texture_image_;
  view.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  view.format = ColorImage::kFormat;
  view.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  if (vk.vkCreateImageView(device, &view, nullptr, &null_texture_2d_view_) != VK_SUCCESS) {
    return false;
  }
  view.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
  view.subresourceRange.layerCount = 6;
  if (vk.vkCreateImageView(device, &view, nullptr, &null_texture_cube_view_) != VK_SUCCESS) {
    return false;
  }
  image.flags = 0;
  image.imageType = VK_IMAGE_TYPE_3D;
  image.arrayLayers = 1;
  if (!ui::vulkan::util::CreateDedicatedAllocationImage(
          &device_, image, ui::vulkan::util::MemoryPurpose::kDeviceLocal, null_texture_3d_image_,
          null_texture_3d_memory_)) {
    return false;
  }
  view.image = null_texture_3d_image_;
  view.viewType = VK_IMAGE_VIEW_TYPE_3D;
  view.subresourceRange.layerCount = 1;
  return vk.vkCreateImageView(device, &view, nullptr, &null_texture_3d_view_) == VK_SUCCESS;
}

void NativeTextureCache::DestroyNullTextures() {
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  vk.vkDestroyImageView(device, null_texture_cube_view_, nullptr);
  vk.vkDestroyImageView(device, null_texture_2d_view_, nullptr);
  vk.vkDestroyImage(device, null_texture_image_, nullptr);
  vk.vkFreeMemory(device, null_texture_memory_, nullptr);
  vk.vkDestroyImageView(device, null_texture_3d_view_, nullptr);
  vk.vkDestroyImage(device, null_texture_3d_image_, nullptr);
  vk.vkFreeMemory(device, null_texture_3d_memory_, nullptr);
  null_texture_3d_view_ = VK_NULL_HANDLE;
  null_texture_3d_image_ = VK_NULL_HANDLE;
  null_texture_3d_memory_ = VK_NULL_HANDLE;
  null_texture_cube_view_ = null_texture_2d_view_ = VK_NULL_HANDLE;
  null_texture_image_ = VK_NULL_HANDLE;
  null_texture_memory_ = VK_NULL_HANDLE;
  null_textures_initialized_ = false;
}

void NativeTextureCache::RecordNullTextureInitialization(VkCommandBuffer commands) {
  if (null_textures_initialized_ || null_texture_image_ == VK_NULL_HANDLE ||
      null_texture_3d_image_ == VK_NULL_HANDLE) {
    return;
  }
  const auto& vk = device_.functions();
  const std::array<VkImage, 2> images{null_texture_image_, null_texture_3d_image_};
  const std::array<uint32_t, 2> layers{6, 1};
  std::array<VkImageMemoryBarrier, 2> barriers{};
  for (size_t i = 0; i < images.size(); ++i) {
    auto& barrier = barriers[i];
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = images[i];
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, layers[i]};
    barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  }
  vk.vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr,
                          uint32_t(barriers.size()), barriers.data());
  const VkClearColorValue zero{};
  for (auto& barrier : barriers) {
    vk.vkCmdClearColorImage(commands, barrier.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zero,
                            1, &barrier.subresourceRange);
    barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  }
  vk.vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                              VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                          0, 0, nullptr, 0, nullptr, uint32_t(barriers.size()), barriers.data());
  null_textures_initialized_ = true;
}

void NativeTextureCache::InvalidateRawFetchEntries(
    std::span<const CachedTextureEntry* const> erased) {
  if (erased.empty()) {
    return;
  }
  ++binding_version_;
  InvalidateRawFetchSlotsForEntries(raw_fetch_cache_, cache_epoch_, erased);
}

bool NativeTextureCache::ReadTextures(const SpirvShader& shader, bool vertex, DrawInput& input,
                                      ui::vulkan::VulkanUploadBufferPool* uploads,
                                      uint64_t submission) {
  const auto& textures = shader.GetTextureBindingsAfterTranslation();
  const auto& samplers = shader.GetSamplerBindingsAfterTranslation();
  const auto& properties = device_.properties();
  if (textures.size() > properties.maxPerStageDescriptorSampledImages ||
      samplers.size() > properties.maxPerStageDescriptorSamplers) {
    return false;
  }
  auto& texture_bindings = vertex ? input.vertex_texture_bindings : input.texture_bindings;
  auto& sampler_handles = vertex ? input.vertex_samplers : input.samplers;
  const auto read = [&](const SlotSubresourceCache& slot_info, uint32_t slot, bool signed_variant,
                        CachedTextureEntry** cached_entry_out,
                        CachedResolve** resolved_entry_out, ResolvedDependentInfo* dependent_out) {
    auto& texture = input.textures.emplace_back();
    if (!ReadTexture(slot_info, texture, signed_variant, uploads, submission, cached_entry_out,
                     resolved_entry_out, dependent_out)) {
      REXGPU_DEBUG(
          "Native Vulkan texture {} unsupported: format={} dimension={} base={:05X} "
          "flags={:08X}/{:08X}",
          slot, uint32_t(slot_info.fetch.format), uint32_t(slot_info.fetch.dimension),
          uint32_t(slot_info.fetch.base_address), slot_info.fetch.dword_4, slot_info.fetch.dword_5);
      return false;
    }
    input.system.texture_swizzled_signs[slot / 4] |= slot_info.swizzle_signs << ((slot % 4) * 8);
    if (texture.resolution_scaled) {
      input.system.textures_resolution_scaled |= uint32_t(1) << slot;
    }
    if (!properties.imageViewFormatSwizzle) {
      PackSystemTextureSwizzle(input.system.texture_swizzles, slot, texture.host_swizzle);
    }
    return true;
  };

  // Per-call scratch kept in the cache: zeroing 32 entries for every call (twice per draw) cost
  // more than the few slots a draw reads. An entry is read only after this call filled it.
  auto& slot_cache = slot_cache_scratch_;
  uint32_t cached_slot_mask = 0;
  const auto get_slot_info = [&](uint32_t slot) -> const SlotSubresourceCache& {
    const uint32_t bit = UINT32_C(1) << slot;
    if (!(cached_slot_mask & bit)) {
      cached_slot_mask |= bit;
      auto& entry = slot_cache[slot];
      entry.fetch = regs_.GetTextureFetch(slot);
      entry.info = GetTextureFormatInfo(entry.fetch.format);
      entry.swizzle_signs = texture_util::SwizzleSigns(entry.fetch);
      texture_util::GetSubresourcesFromFetchConstant(entry.fetch, &entry.width_minus_1,
                                                     &entry.height_minus_1, &entry.depth_minus_1,
                                                     &entry.base_page, &entry.mip_page,
                                                     &entry.mip_min, &entry.mip_max);
    }
    return slot_cache[slot];
  };

  for (const auto& binding : textures) {
    const uint32_t slot = binding.fetch_constant;
    std::array<uint32_t, 6> raw_dwords{};
    std::memcpy(raw_dwords.data(), &regs_.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + slot * 6],
                sizeof(raw_dwords));
    uint64_t h = (uint64_t(raw_dwords[0]) | (uint64_t(raw_dwords[1]) << 32)) * 0x9E3779B97F4A7C15ull;
    h ^= (uint64_t(raw_dwords[2]) | (uint64_t(raw_dwords[3]) << 32)) * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t(raw_dwords[4]) | (uint64_t(raw_dwords[5]) << 32)) * 0x94D049BB133111EBull;
    h ^= (uint64_t(binding.dimension) << 1) | uint64_t(binding.is_signed);
    const size_t raw_idx = size_t((h ^ (h >> 32)) & (kRawFetchCacheSize - 1));
    auto& fast = raw_fetch_cache_[raw_idx];
    if (fast.epoch == cache_epoch_ &&
        fast.binding_dimension == uint8_t(binding.dimension) &&
        fast.binding_signed == binding.is_signed && fast.dwords == raw_dwords) {
      if (fast.kind == RawFetchKind::kFallback) {
        input.textures.emplace_back().fallback_view = fast.fallback_view;
        texture_bindings.push_back(uint32_t(input.textures.size() - 1));
        continue;
      }
      const uint32_t ti_idx = slot * 2 + (fast.signed_variant ? 1u : 0u);
      int& index = input.texture_indices[ti_idx];
      if (index < 0) {
        auto& texture = input.textures.emplace_back();
        texture.width = fast.width;
        texture.height = fast.height;
        texture.depth = fast.depth;
        texture.array_layers = fast.array_layers;
        texture.level_count = fast.level_count;
        texture.format = fast.format;
        texture.mutable_format = fast.mutable_format;
        texture.view_type = fast.view_type;
        texture.host_swizzle = fast.host_swizzle;
        texture.swizzle = fast.swizzle;
        texture.upload_cached = false;
        texture.resolution_scaled = fast.resolution_scaled;
        if (fast.kind == RawFetchKind::kCached) {
          fast.cached_entry->last_use_submission = clock_.next;
          fast.cached_entry->texture->last_use_submission = clock_.next;
          texture.cached_texture = KeepTextureAlive(fast.cached_entry->texture);
          texture.cached_view = fast.cached_view;
        } else if (fast.kind == RawFetchKind::kResolvedDependent) {
          fast.cached_entry->last_use_submission = clock_.next;
          fast.cached_entry->texture->last_use_submission = clock_.next;
          if (fast.dependent_slot < dependent_fast_slots_.size()) {
            const auto& dependent = dependent_fast_slots_[fast.dependent_slot];
            for (uint8_t i = 0; i < dependent.resolve_count; ++i) {
              dependent.resolves[i]->last_use_submission = clock_.next;
            }
          }
          texture.cached_texture = KeepTextureAlive(fast.cached_entry->texture);
          texture.cached_view = fast.cached_view;
        } else {
          fast.resolved_entry->last_use_submission = clock_.next;
          texture.resolved_image = KeepImageAlive(fast.resolved_entry->image);
        }
        input.system.texture_swizzled_signs[slot / 4] |= fast.swizzle_signs << ((slot % 4) * 8);
        if (texture.resolution_scaled) {
          input.system.textures_resolution_scaled |= uint32_t(1) << slot;
        }
        if (!properties.imageViewFormatSwizzle) {
          PackSystemTextureSwizzle(input.system.texture_swizzles, slot, texture.host_swizzle);
        }
        index = int(input.textures.size() - 1);
        input.MarkTextureIndexUsed(ti_idx);
      }
      texture_bindings.push_back(uint32_t(index));
      continue;
    }

    // About to rewrite this slot: detach its dependent side entry first, in O(1),
    // before any of the branches below changes kind or backing pointer.
    DetachDependentFastSlot(dependent_fast_slots_, raw_fetch_cache_, fast, cache_epoch_);

    const auto& slot_info = get_slot_info(slot);
    const auto& fetch = slot_info.fetch;
    const uint32_t base_page = slot_info.base_page;
    const uint32_t mip_page = slot_info.mip_page;
    // A fetch constant that isn't a usable texture of the binding's dimension
    // reads as zero on the guest - bind a zero-cleared fallback of the same
    // dimension rather than dropping the draw. Its signs stay unsigned.
    if (ShouldUseFallbackTexture(UsableTextureFetch(fetch.type),
                                 base_page || mip_page,
                                 TextureBindingMatchesDimension(binding.dimension,
                                                                fetch.dimension))) {
      const VkImageView view =
          binding.dimension == xenos::FetchOpDimension::kCube           ? null_texture_cube_view_
          : binding.dimension == xenos::FetchOpDimension::k3DOrStacked ? null_texture_3d_view_
                                                                        : null_texture_2d_view_;
      fast.epoch = cache_epoch_;
      fast.dwords = raw_dwords;
      fast.binding_dimension = uint8_t(binding.dimension);
      fast.binding_signed = binding.is_signed;
      fast.kind = RawFetchKind::kFallback;
      fast.guest_ranges = {};
      fast.cached_entry = nullptr;
      fast.resolved_entry = nullptr;
      fast.cached_view = VK_NULL_HANDLE;
      fast.fallback_view = view;
      input.textures.emplace_back().fallback_view = view;
      texture_bindings.push_back(uint32_t(input.textures.size() - 1));
      continue;
    }
    // A signed binding is only sampled for the signed components, and float
    // formats are signed in their unsigned view already.
    const TextureFormatInfo& info = slot_info.info;
    const bool sampled_signed =
        binding.is_signed && texture_util::IsAnySignSigned(slot_info.swizzle_signs);
    if (sampled_signed && info.signed_format == VK_FORMAT_UNDEFINED) {
      REXGPU_DEBUG("Native Vulkan texture {} format {} has no signed host format", slot,
                   uint32_t(fetch.format));
      return false;
    }
    const bool signed_variant = sampled_signed && info.signed_format != info.format;
    const uint32_t ti_idx = slot * 2 + (signed_variant ? 1u : 0u);
    int& index = input.texture_indices[ti_idx];
    if (index < 0) {
      CachedTextureEntry* cached_entry = nullptr;
      CachedResolve* resolved_entry = nullptr;
      ResolvedDependentInfo dependent{};
      if (signed_variant && !info.unpack_depends_on_sign()) {
        // The unsigned texels, viewed through the SNORM format.
        const uint32_t unsigned_ti_idx = slot * 2;
        int& unsigned_index = input.texture_indices[unsigned_ti_idx];
        if (unsigned_index < 0) {
          if (!read(slot_info, slot, false, &cached_entry, &resolved_entry, &dependent)) {
            return false;
          }
          unsigned_index = int(input.textures.size() - 1);
          input.MarkTextureIndexUsed(unsigned_ti_idx);
        }
        DrawTexture texture = input.textures[unsigned_index];
        if (!MakeSignedView(texture, info.signed_format)) {
          return false;
        }
        input.textures.push_back(std::move(texture));
      } else if (!read(slot_info, slot, signed_variant, &cached_entry, &resolved_entry,
                       &dependent)) {
        return false;
      }
      index = int(input.textures.size() - 1);
      input.MarkTextureIndexUsed(ti_idx);
      const auto& populated = input.textures[index];
      if (!populated.upload_cached && cached_entry != nullptr &&
          cached_entry->texture->uploaded && populated.cached_view != VK_NULL_HANDLE) {
        fast.epoch = cache_epoch_;
        fast.dwords = raw_dwords;
        fast.binding_dimension = uint8_t(binding.dimension);
        fast.binding_signed = binding.is_signed;
        fast.signed_variant = signed_variant;
        fast.kind = RawFetchKind::kCached;
        fast.guest_ranges.base_start = cached_entry->texture->base_start;
        fast.guest_ranges.base_length = cached_entry->texture->base_length;
        fast.guest_ranges.mip_start = cached_entry->texture->mip_start;
        fast.guest_ranges.mip_length = cached_entry->texture->mip_length;
        fast.swizzle_signs = slot_info.swizzle_signs;
        fast.width = populated.width;
        fast.height = populated.height;
        fast.depth = populated.depth;
        fast.array_layers = populated.array_layers;
        fast.level_count = populated.level_count;
        fast.format = populated.format;
        fast.mutable_format = populated.mutable_format;
        fast.view_type = populated.view_type;
        fast.host_swizzle = populated.host_swizzle;
        fast.swizzle = populated.swizzle;
        fast.cached_entry = cached_entry;
        fast.resolved_entry = nullptr;
        fast.cached_view = populated.cached_view;
        fast.fallback_view = VK_NULL_HANDLE;
        fast.resolution_scaled = populated.resolution_scaled;
      } else if (dependent.cached_entry != nullptr && !populated.upload_cached &&
                 dependent.cached_entry->texture->uploaded &&
                 populated.cached_view != VK_NULL_HANDLE) {
        fast.epoch = cache_epoch_;
        fast.dwords = raw_dwords;
        fast.binding_dimension = uint8_t(binding.dimension);
        fast.binding_signed = binding.is_signed;
        fast.signed_variant = signed_variant;
        fast.kind = RawFetchKind::kResolvedDependent;
        fast.guest_ranges.base_start = dependent.guest_start;
        fast.guest_ranges.base_length = dependent.guest_length;
        fast.guest_ranges.mip_start = 0;
        fast.guest_ranges.mip_length = 0;
        fast.swizzle_signs = slot_info.swizzle_signs;
        fast.width = populated.width;
        fast.height = populated.height;
        fast.depth = populated.depth;
        fast.array_layers = populated.array_layers;
        fast.level_count = populated.level_count;
        fast.format = populated.format;
        fast.mutable_format = populated.mutable_format;
        fast.view_type = populated.view_type;
        fast.host_swizzle = populated.host_swizzle;
        fast.swizzle = populated.swizzle;
        fast.cached_entry = dependent.cached_entry;
        fast.resolved_entry = nullptr;
        fast.cached_view = populated.cached_view;
        fast.fallback_view = VK_NULL_HANDLE;
        fast.resolution_scaled = populated.resolution_scaled;
        DependentFastSlot dep{};
        dep.cached_entry = dependent.cached_entry;
        dep.resolves = dependent.resolves;
        dep.resolve_count = dependent.resolve_count;
        dep.guest_ranges = fast.guest_ranges;
        AttachDependentFastSlot(dependent_fast_slots_, raw_fetch_cache_, raw_idx, dep);
      } else if (!populated.upload_cached && resolved_entry != nullptr &&
                 populated.resolved_image != nullptr) {
        fast.epoch = cache_epoch_;
        fast.dwords = raw_dwords;
        fast.binding_dimension = uint8_t(binding.dimension);
        fast.binding_signed = binding.is_signed;
        fast.signed_variant = signed_variant;
        fast.kind = RawFetchKind::kResolved;
        fast.guest_ranges.base_start = resolved_entry->guest_start;
        fast.guest_ranges.base_length = resolved_entry->guest_length;
        fast.guest_ranges.mip_start = 0;
        fast.guest_ranges.mip_length = 0;
        fast.swizzle_signs = slot_info.swizzle_signs;
        fast.width = populated.width;
        fast.height = populated.height;
        fast.depth = populated.depth;
        fast.array_layers = populated.array_layers;
        fast.level_count = populated.level_count;
        fast.format = populated.format;
        fast.mutable_format = populated.mutable_format;
        fast.view_type = populated.view_type;
        fast.host_swizzle = populated.host_swizzle;
        fast.swizzle = populated.swizzle;
        fast.cached_entry = nullptr;
        fast.resolved_entry = resolved_entry;
        fast.cached_view = VK_NULL_HANDLE;
        fast.fallback_view = VK_NULL_HANDLE;
        fast.resolution_scaled = populated.resolution_scaled;
      }
    }
    texture_bindings.push_back(uint32_t(index));
  }

  const int32_t aniso_override = REXCVAR_GET(anisotropic_override);
  const uint32_t non_seamless_cube_map = REXCVAR_GET(non_seamless_cube_map) ? 1u : 0u;
  for (const auto& sampler : samplers) {
    const uint32_t slot = sampler.fetch_constant;
    std::array<uint32_t, 6> raw_dwords{};
    std::memcpy(raw_dwords.data(), &regs_.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + slot * 6],
                sizeof(raw_dwords));
    // The non_seamless_cube_map setting goes into the sampler too, so toggling it at run time
    // must not hit samplers made with the old setting.
    // A patched texture has mips of its own, more than the guest's fetch constant knows.
    bool patched = false;
    if (!patched_textures_.empty()) {
      for (const uint32_t ti_idx : {slot * 2, slot * 2 + 1}) {
        const int index = input.texture_indices[ti_idx];
        patched |= index >= 0 && input.textures[index].cached_texture &&
                   input.textures[index].cached_texture->patched;
      }
    }
    const uint32_t overrides = uint32_t(sampler.min_filter) |
                               (uint32_t(sampler.mag_filter) << 4) |
                               (uint32_t(sampler.mip_filter) << 8) |
                               (uint32_t(sampler.aniso_filter) << 12) |
                               (non_seamless_cube_map << 16) | (uint32_t(patched) << 17);
    uint64_t sh = (uint64_t(raw_dwords[0]) | (uint64_t(raw_dwords[1]) << 32)) * 0x9E3779B97F4A7C15ull;
    sh ^= (uint64_t(raw_dwords[2]) | (uint64_t(raw_dwords[3]) << 32)) * 0xBF58476D1CE4E5B9ull;
    sh ^= (uint64_t(raw_dwords[4]) | (uint64_t(raw_dwords[5]) << 32)) * 0x94D049BB133111EBull;
    sh ^= (uint64_t(overrides) | (uint64_t(uint32_t(aniso_override)) << 32)) * 0x517CC1B727220A95ull;
    const size_t s_idx = size_t((sh ^ (sh >> 32)) & (kRawSamplerCacheSize - 1));
    auto& fast_s = raw_sampler_cache_[s_idx];
    if (fast_s.epoch == sampler_epoch_ && fast_s.overrides == overrides &&
        fast_s.aniso_override == aniso_override && fast_s.dwords == raw_dwords) {
      *fast_s.last_use = clock_.next;
      sampler_handles.push_back(fast_s.sampler);
      continue;
    }

    const auto& slot_info = get_slot_info(slot);
    const auto& fetch = slot_info.fetch;
    DrawSampler out;
    out.min_filter =
        ToFilter(sampler.min_filter == xenos::TextureFilter::kUseFetchConst ? fetch.min_filter
                                                                            : sampler.min_filter);
    out.mag_filter =
        ToFilter(sampler.mag_filter == xenos::TextureFilter::kUseFetchConst ? fetch.mag_filter
                                                                            : sampler.mag_filter);
    const auto mip_filter = sampler.mip_filter == xenos::TextureFilter::kUseFetchConst
                                ? fetch.mip_filter
                                : sampler.mip_filter;
    out.mip_mode = mip_filter == xenos::TextureFilter::kLinear ? VK_SAMPLER_MIPMAP_MODE_LINEAR
                                                               : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    xenos::ClampMode clamp_x, clamp_y, clamp_z;
    texture_util::GetClampModesForDimension(fetch, clamp_x, clamp_y, clamp_z);
    out.address_u = GetSamplerAddressMode(clamp_x, properties.samplerMirrorClampToEdge);
    out.address_v = GetSamplerAddressMode(clamp_y, properties.samplerMirrorClampToEdge);
    out.address_w = GetSamplerAddressMode(clamp_z, properties.samplerMirrorClampToEdge);
    out.border_color = fetch.border_color;
    const uint32_t mip_min = slot_info.mip_min;
    const uint32_t mip_max = slot_info.mip_max;
    // LOD bias is applied by the translated shader, so mipLodBias stays 0.
    const bool base_map = mip_filter == xenos::TextureFilter::kBaseMap;
    out.min_lod = float(mip_min);
    out.max_lod = base_map  ? out.min_lod + 0.25f
                  : patched ? VK_LOD_CLAMP_NONE
                            : float(mip_max);
    const auto aniso = sampler.aniso_filter == xenos::AnisoFilter::kUseFetchConst
                           ? fetch.aniso_filter
                           : sampler.aniso_filter;
    const bool override_eligible =
        mip_max > mip_min && !base_map && out.min_filter == VK_FILTER_LINEAR &&
        out.mag_filter == VK_FILTER_LINEAR &&
        (mip_filter == xenos::TextureFilter::kPoint || mip_filter == xenos::TextureFilter::kLinear);
    out.max_anisotropy = GetSamplerAnisotropy(
        aniso, aniso_override, override_eligible,
        properties.samplerAnisotropy ? properties.maxSamplerAnisotropy : 0.0f);
    const TextureFormatInfo& info = slot_info.info;
    const bool any_signed = texture_util::IsAnySignSigned(slot_info.swizzle_signs);
    const bool linear_filterable =
        info.format != VK_FORMAT_UNDEFINED && IsLinearFilterable(fetch.format, false, info.format) &&
        (!any_signed || info.signed_format == VK_FORMAT_UNDEFINED ||
         IsLinearFilterable(fetch.format, true, info.signed_format));
    uint64_t* last_use_ptr = nullptr;
    const VkSampler handle =
        GetSampler(NormalizeDrawSampler(out, linear_filterable), &last_use_ptr);
    if (handle == VK_NULL_HANDLE) {
      return false;
    }
    if (last_use_ptr) {
      fast_s.epoch = sampler_epoch_;
      fast_s.dwords = raw_dwords;
      fast_s.overrides = overrides;
      fast_s.aniso_override = aniso_override;
      fast_s.sampler = handle;
      fast_s.last_use = last_use_ptr;
    }
    sampler_handles.push_back(handle);
  }
  return true;
}

bool NativeTextureCache::MakeSignedView(DrawTexture& texture, VkFormat signed_format) {
  // GPU resolves are kept in their unsigned render target format only. Images copied from them
  // (crops, cubes, packed depth) are created without MUTABLE_FORMAT, even once uploaded.
  if (texture.resolved_image || texture.crop_source || texture.resolved_cube_faces[0] ||
      texture.depth_pack_source ||
      (texture.cached_texture && !texture.cached_texture->mutable_format)) {
    return false;
  }
  texture.format = signed_format;
  if (!texture.cached_texture) {
    // Uploads its own copy of the texels in the signed format.
    return true;
  }
  texture.cached_view = texture.cached_texture->GetOrCreateView(
      texture.view_type, signed_format, texture.swizzle,
      texture.view_type == VK_IMAGE_VIEW_TYPE_3D ? 1 : texture.array_layers);
  // The unsigned texture bound earlier in the draw uploads the shared image.
  texture.upload_cached = false;
  return texture.cached_view != VK_NULL_HANDLE;
}

bool NativeTextureCache::IsLinearFilterable(xenos::TextureFormat guest_format, bool is_signed,
                                            VkFormat format) {
  const size_t idx = size_t(guest_format) * 2 + size_t(is_signed);
  if (idx < linear_filterable_.size() && linear_filterable_[idx] >= 0) {
    return linear_filterable_[idx] != 0;
  }
  VkFormatProperties format_properties{};
  device_.vulkan_instance()->functions().vkGetPhysicalDeviceFormatProperties(
      device_.physical_device(), format, &format_properties);
  const bool supported = (format_properties.optimalTilingFeatures &
                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
  if (idx < linear_filterable_.size()) {
    linear_filterable_[idx] = supported ? 1 : 0;
  }
  return supported;
}

VkSampler NativeTextureCache::GetSampler(const DrawSampler& guest_key, uint64_t** last_use_out) {
  const auto& properties = device_.properties();
  DrawSampler key = guest_key;
  key.non_seamless_cube = properties.nonSeamlessCubeMap && REXCVAR_GET(non_seamless_cube_map);
  const size_t fast_idx = DrawSamplerHash{}(key) & (kSamplerFastCacheSize - 1);
  auto& fast_slot = sampler_fast_cache_[fast_idx];
  if (fast_slot.epoch == sampler_epoch_ && fast_slot.key == key) {
    *fast_slot.last_use = clock_.next;
    if (last_use_out) {
      *last_use_out = fast_slot.last_use;
    }
    return fast_slot.sampler;
  }
  auto existing = samplers_.find(key);
  if (existing != samplers_.end()) {
    existing->second.last_use_submission = clock_.next;
    fast_slot = {sampler_epoch_, key, existing->second.sampler, &existing->second.last_use_submission};
    if (last_use_out) {
      *last_use_out = fast_slot.last_use;
    }
    return existing->second.sampler;
  }
  // kMaxSamplers is the size retired samplers are evicted down to. When every sampler is still
  // in flight the cache grows instead of dropping the draw, up to half the device's sampler
  // allocations (the presenter and UI own others).
  const size_t sampler_limit =
      std::max<size_t>(kMaxSamplers, properties.maxSamplerAllocationCount / 2);
  std::optional<DrawSampler> victim;
  if (samplers_.size() >= kMaxSamplers) {
    victim = SelectRetiredEviction(samplers_, clock_.retired + 1,
                                   [](const DrawSampler&, const CachedSampler&) { return true; });
    if (!victim && samplers_.size() >= sampler_limit) {
      return VK_NULL_HANDLE;
    }
  }
  if (victim) {
    auto victim_it = samplers_.find(*victim);
    ++binding_version_;
    ++sampler_epoch_;
    custom_border_color_samplers_ -= victim_it->second.custom_border_color ? 1 : 0;
    if (view_purger_) {
      view_purger_->PurgeSampler(victim_it->second.sampler);
    }
    device_.functions().vkDestroySampler(device_.device(), victim_it->second.sampler, nullptr);
    samplers_.erase(victim_it);
  }
  VkSamplerCreateInfo info{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  if (key.non_seamless_cube) {
    info.flags |= VK_SAMPLER_CREATE_NON_SEAMLESS_CUBE_MAP_BIT_EXT;
  }
  info.minFilter = key.min_filter;
  info.magFilter = key.mag_filter;
  info.mipmapMode = key.mip_mode;
  info.minLod = key.min_lod;
  info.maxLod = key.max_lod;
  info.addressModeU = key.address_u;
  info.addressModeV = key.address_v;
  info.addressModeW = key.address_w;
  if (key.max_anisotropy != 0.0f) {
    info.anisotropyEnable = VK_TRUE;
    info.maxAnisotropy = key.max_anisotropy;
  }
  // YCbCr black borders are 0.5 in the chroma components, which only a custom
  // border color can express; out of custom samplers, they're transparent black.
  VkSamplerCustomBorderColorCreateInfoEXT custom{
      VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT};
  bool custom_border_color = false;
  switch (key.border_color) {
    case xenos::BorderColor::k_ABGR_White:
      info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
      break;
    case xenos::BorderColor::k_ACBYCR_Black:
    case xenos::BorderColor::k_ACBCRY_Black:
      if (properties.customBorderColors &&
          custom_border_color_samplers_ < properties.maxCustomBorderColorSamplers) {
        const bool cbycr = key.border_color == xenos::BorderColor::k_ACBYCR_Black;
        custom.customBorderColor.float32[0] = cbycr ? 0.5f : 0.0f;
        custom.customBorderColor.float32[1] = cbycr ? 0.0f : 0.5f;
        custom.customBorderColor.float32[2] = 0.5f;
        custom.customBorderColor.float32[3] = 0.0f;
        custom.format = properties.customBorderColorWithoutFormat
                            ? VK_FORMAT_UNDEFINED
                            : VK_FORMAT_R32G32B32A32_SFLOAT;
        info.pNext = &custom;
        info.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
        custom_border_color = true;
        break;
      }
      [[fallthrough]];
    default:
      info.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
      break;
  }
  VkSampler sampler = VK_NULL_HANDLE;
  if (device_.functions().vkCreateSampler(device_.device(), &info, nullptr, &sampler) !=
      VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  custom_border_color_samplers_ += custom_border_color ? 1 : 0;
  auto [inserted, _] = samplers_.emplace(key, CachedSampler{sampler, clock_.next, custom_border_color});
  sampler_fast_cache_[fast_idx] = {sampler_epoch_, key, sampler,
                                    &inserted->second.last_use_submission};
  if (last_use_out) {
    *last_use_out = &inserted->second.last_use_submission;
  }
  return sampler;
}

void NativeTextureCache::InvalidateTextures(uint32_t start, uint32_t length) {
  const PhysicalRange range{start, length};
  InvalidateRanges({&range, 1}, InvalidationTarget::kTextures);
}

void NativeTextureCache::InvalidateResolvedTextures(uint32_t start, uint32_t length) {
  const PhysicalRange range{start, length};
  InvalidateRanges({&range, 1}, InvalidationTarget::kResolves);
}

void NativeTextureCache::InvalidateResolvedFetchEntries(uint32_t start, uint32_t length) {
  ++binding_version_;
  InvalidateDependentFastSlotsForRange(dependent_fast_slots_, raw_fetch_cache_, start, length);
  InvalidateRawFetchSlots(std::span(raw_fetch_cache_), start, length);
}

void NativeTextureCache::InvalidateResolvedFetchEntry(const CachedResolve* entry) {
  if (!entry) {
    return;
  }
  ++binding_version_;
  // Dependents live in the side table, so only they are walked for the resolve
  // list; the raw cache is then scanned once for the direct kResolved slot.
  InvalidateDependentFastSlotsForResolve(dependent_fast_slots_, raw_fetch_cache_, entry);
  InvalidateRawFetchSlotsForResolve(raw_fetch_cache_, cache_epoch_, entry);
}

void NativeTextureCache::InvalidateDependentFastSlotsForEntry(const CachedTextureEntry* entry) {
  ++binding_version_;
  if (dependent_fast_slots_.empty()) {
    return;
  }
  InvalidateDependentFastSlotsForCachedEntry(dependent_fast_slots_, raw_fetch_cache_, entry);
}

void NativeTextureCache::NotifyResolveUpdated(const CachedResolve* entry, uint32_t guest_start,
                                              uint32_t guest_length) {
  ++binding_version_;
  if (dependent_fast_slots_.empty()) {
    return;
  }
  InvalidateDependentFastSlotsForResolveUpdate(dependent_fast_slots_, raw_fetch_cache_, entry,
                                               guest_start, guest_length);
}

void NativeTextureCache::InvalidateWrittenRanges(std::span<const PhysicalRange> ranges,
                                                 std::span<const SequencedRange> writes) {
  InvalidateRanges(ranges, InvalidationTarget::kTextures);
  if (writes.empty()) {
    return;
  }
  const bool check_resolves =
      resolved_pages_.empty() ||
      std::any_of(ranges.begin(), ranges.end(), [&](const PhysicalRange& range) {
        const auto [first, count] = GetPhysicalPageRange(range.first, range.second);
        return AtomicHasAnyPageBitSet(resolved_pages_, first, count);
      });
  if (!check_resolves) {
    return;
  }
  const bool resolves_erased =
      std::erase_if(resolved_images_, [&](const auto& entry) {
        if (!OverlapsRangeWrittenAfter(writes, entry.second.guest_start,
                                       entry.second.guest_length, entry.second.arm_seq)) {
          return false;
        }
        InvalidateResolvedFetchEntry(&entry.second);
        if (presented_resolve_address_ == entry.first) {
          presented_resolve_address_.reset();
        }
        return true;
      }) != 0;
  if (resolves_erased) {
    PruneResolvedDependents();
    RecomputeResolvedPages();
  }
}

void NativeTextureCache::AddTextureToBuckets(const GuestTextureKey& key,
                                             const CachedTexture& texture) {
  auto add_range = [&](uint32_t start, uint32_t length, int32_t skip_first, int32_t skip_last) {
    if (!length || start >= kPhysicalMemorySize) {
      return std::pair<int32_t, int32_t>{-1, -2};
    }
    const uint32_t clamped = std::min(length, kPhysicalMemorySize - start);
    const uint32_t b_first = start >> kBucketShift;
    const uint32_t b_last = (start + clamped - 1) >> kBucketShift;
    for (uint32_t b = b_first; b <= b_last; ++b) {
      if (int32_t(b) >= skip_first && int32_t(b) <= skip_last) {
        continue;
      }
      texture_buckets_[b].push_back(&key);
    }
    return std::pair<int32_t, int32_t>{int32_t(b_first), int32_t(b_last)};
  };
  const auto [bf, bl] = add_range(texture.base_start, texture.base_length, -1, -2);
  add_range(texture.mip_start, texture.mip_length, bf, bl);
}

void NativeTextureCache::RemoveTextureFromBuckets(const GuestTextureKey& key,
                                                  const CachedTexture& texture,
                                                  std::vector<uint32_t>* dirty_buckets) {
  auto remove_range = [&](uint32_t start, uint32_t length) {
    if (!length || start >= kPhysicalMemorySize) {
      return;
    }
    const uint32_t clamped = std::min(length, kPhysicalMemorySize - start);
    const uint32_t b_first = start >> kBucketShift;
    const uint32_t b_last = (start + clamped - 1) >> kBucketShift;
    for (uint32_t b = b_first; b <= b_last; ++b) {
      auto& bucket = texture_buckets_[b];
      for (size_t i = 0; i < bucket.size(); ++i) {
        if (bucket[i] == &key) {
          bucket[i] = bucket.back();
          bucket.pop_back();
          if (dirty_buckets) {
            dirty_buckets->push_back(b);
          }
          break;
        }
      }
    }
  };
  remove_range(texture.base_start, texture.base_length);
  remove_range(texture.mip_start, texture.mip_length);
}

void NativeTextureCache::SelectTextureEvictions() {
  // A queued victim used again since the scan is no longer among the least recently used, even
  // once that use has retired; when every queued victim was used, the map is scanned again.
  std::erase_if(texture_evictions_, [this](const GuestTextureKey& victim) {
    const auto it = cached_textures_.find(victim);
    return it == cached_textures_.end() ||
           it->second.last_use_submission > texture_evictions_retired_;
  });
  if (!texture_evictions_.empty()) {
    return;
  }
  texture_evictions_retired_ = clock_.retired;
  std::vector<GuestTextureKey> victims;
  SelectRetiredEvictions(cached_textures_, clock_.retired + 1,
                         [](const GuestTextureKey&, const CachedTextureEntry&) { return true; },
                         kRetiredEvictionBatch, victims);
  texture_evictions_.assign(victims.rbegin(), victims.rend());
}

void NativeTextureCache::EvictTextures(size_t count) {
  std::vector<GuestTextureKey> victims;
  std::vector<const CachedTextureEntry*> erased_entries;
  while (count && !texture_evictions_.empty()) {
    const GuestTextureKey victim = texture_evictions_.back();
    texture_evictions_.pop_back();
    const auto it = cached_textures_.find(victim);
    if (it == cached_textures_.end() ||
        it->second.last_use_submission > texture_evictions_retired_) {
      continue;
    }
    victims.push_back(victim);
    erased_entries.push_back(&it->second);
    --count;
  }
  EraseTextures(victims, erased_entries);
}

void NativeTextureCache::EraseTextures(std::span<const GuestTextureKey> victims,
                                       std::span<const CachedTextureEntry* const> entries) {
  if (victims.empty()) {
    return;
  }
  // Raw fetch slots still point into these entries, so clear them before the map nodes go.
  InvalidateRawFetchEntries(entries);
  std::vector<uint32_t> dirty_buckets;
  for (const GuestTextureKey& victim : victims) {
    const auto it = cached_textures_.find(victim);
    if (it == cached_textures_.end()) {
      continue;
    }
    RemoveTextureFromBuckets(it->first, *it->second.texture, &dirty_buckets);
    cached_textures_.erase(it);
  }
  if (!cached_only_pages_.empty()) {
    std::sort(dirty_buckets.begin(), dirty_buckets.end());
    dirty_buckets.erase(std::unique(dirty_buckets.begin(), dirty_buckets.end()),
                        dirty_buckets.end());
    for (uint32_t b : dirty_buckets) {
      RecomputeTexturePageWord(b);
    }
  }
}

// The map holds up to kMaxCachedTextures, whatever they take: every level's textures stayed beside
// the ones before. A card with its own memory has room for that; a GPU in the processor takes it
// from the PC's, and an Iris Xe lost 0.3 to 0.7 GB of RAM a minute in three games (2026-12-17).
// The limits are the other renderers' (texture_cache_memory_limit_*): over the soft one, textures
// go that nobody used for its lifetime, over the hard one also ones used a second ago. A card with
// its own memory gets four times as much, so that little is read again.
void NativeTextureCache::LimitMemory() {
  const auto now = std::chrono::steady_clock::now();
  if (!memory_checks_.empty() && now - memory_checks_.back().time < std::chrono::seconds(1)) {
    return;
  }
  // Before this one a texture's last use is at least a second ago.
  const uint64_t second_ago = memory_checks_.empty() ? 0 : memory_checks_.back().next_submission;
  memory_checks_.push_back({now, clock_.next});
  const auto lifetime =
      std::chrono::seconds(std::max(1, REXCVAR_GET(texture_cache_memory_limit_soft_lifetime)));
  while (memory_checks_.size() > 1 && now - memory_checks_[1].time >= lifetime) {
    memory_checks_.pop_front();
  }
  const uint64_t lifetime_ago =
      now - memory_checks_.front().time >= lifetime ? memory_checks_.front().next_submission : 0;

  uint64_t bytes = 0;
  for (const auto& [key, entry] : cached_textures_) {
    bytes += entry.texture->memory_size;
  }
  const VkPhysicalDeviceProperties* properties = nullptr;
  if (allocator_ != VK_NULL_HANDLE) {
    vmaGetPhysicalDeviceProperties(allocator_, &properties);
  }
  const uint64_t scale =
      properties && properties->deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU ? 4 : 1;
  const uint64_t soft =
      scale * (uint64_t(std::max(0, REXCVAR_GET(texture_cache_memory_limit_soft))) << 20);
  const uint64_t hard = std::max(
      soft, scale * (uint64_t(std::max(0, REXCVAR_GET(texture_cache_memory_limit_hard))) << 20));
  if (bytes > soft) {
    struct Victim {
      uint64_t last_use;
      const GuestTextureKey* key;
      const CachedTextureEntry* entry;
    };
    std::vector<Victim> unused;
    const uint64_t oldest_kept = bytes > hard ? std::max(second_ago, lifetime_ago) : lifetime_ago;
    for (const auto& [key, entry] : cached_textures_) {
      if (entry.last_use_submission < oldest_kept && entry.last_use_submission <= clock_.retired) {
        unused.push_back({entry.last_use_submission, &key, &entry});
      }
    }
    std::sort(unused.begin(), unused.end(),
              [](const Victim& a, const Victim& b) { return a.last_use < b.last_use; });
    std::vector<GuestTextureKey> victims;
    std::vector<const CachedTextureEntry*> entries;
    for (const Victim& victim : unused) {
      if (bytes <= (victim.last_use < lifetime_ago ? soft : hard)) {
        break;
      }
      const uint64_t size = victim.entry->texture->memory_size;
      bytes -= std::min(bytes, size);
      memory_freed_ += size;
      ++memory_freed_textures_;
      victims.push_back(*victim.key);
      entries.push_back(victim.entry);
    }
    EraseTextures(victims, entries);
  }

  // How it goes, at most once a minute and only when it changed by a lot.
  const uint64_t change = bytes > memory_logged_ ? bytes - memory_logged_ : memory_logged_ - bytes;
  if ((change >= (uint64_t(128) << 20) || memory_freed_ >= (uint64_t(256) << 20)) &&
      now - memory_logged_at_ >= std::chrono::minutes(1)) {
    uint64_t used = 0, reserved = 0;
    if (allocator_ != VK_NULL_HANDLE) {
      const VkPhysicalDeviceMemoryProperties* memory = nullptr;
      vmaGetMemoryProperties(allocator_, &memory);
      std::array<VmaBudget, VK_MAX_MEMORY_HEAPS> budgets{};
      vmaGetHeapBudgets(allocator_, budgets.data());
      for (uint32_t i = 0; memory && i < memory->memoryHeapCount; ++i) {
        used += budgets[i].statistics.allocationBytes;
        reserved += budgets[i].statistics.blockBytes;
      }
    }
    REXGPU_INFO(
        "Native Vulkan: {} textures take {} MB (limits {} and {} MB), {} with {} MB freed since the last line; images "
        "and buffers in all {} MB of {} MB",
        cached_textures_.size(), bytes >> 20, soft >> 20, hard >> 20, memory_freed_textures_,
        memory_freed_ >> 20, used >> 20, reserved >> 20);
    memory_logged_at_ = now;
    memory_logged_ = bytes;
    memory_freed_ = 0;
    memory_freed_textures_ = 0;
  }
}

void NativeTextureCache::RecomputeTexturePageWord(uint32_t block) {
  if (block >= cached_only_pages_.size()) {
    return;
  }
  const uint32_t block_page_base = block << 6;
  uint64_t mask = 0;
  auto accum_range = [&](uint32_t start, uint32_t length) {
    const auto [first_page, page_count] = GetPhysicalPageRange(start, length);
    if (!page_count) {
      return;
    }
    const uint32_t end_page = first_page + page_count;
    const uint32_t lo = std::max(first_page, block_page_base);
    const uint32_t hi = std::min(end_page, block_page_base + 64u);
    if (lo >= hi) {
      return;
    }
    const uint32_t bit = lo - block_page_base;
    const uint32_t count = hi - lo;
    mask |= (count == 64 ? ~uint64_t(0) : ((uint64_t(1) << count) - 1)) << bit;
  };
  for (const GuestTextureKey* key : texture_buckets_[block]) {
    const auto it = cached_textures_.find(*key);
    if (it == cached_textures_.end()) {
      continue;
    }
    const CachedTexture& texture = *it->second.texture;
    accum_range(texture.base_start, texture.base_length);
    accum_range(texture.mip_start, texture.mip_length);
  }
  std::atomic_ref<uint64_t>(cached_only_pages_[block]).store(mask, std::memory_order_relaxed);
}

void NativeTextureCache::RecomputeResolvedPages() {
  if (resolved_pages_.empty()) {
    return;
  }
  std::fill(scratch_resolved_pages_.begin(), scratch_resolved_pages_.end(), 0);
  for (const auto& [addr, entry] : resolved_images_) {
    const auto [first, count] = GetPhysicalPageRange(entry.guest_start, entry.guest_length);
    SetPageRangeBits(scratch_resolved_pages_, first, count);
  }
  for (size_t i = 0; i < resolved_pages_.size(); ++i) {
    std::atomic_ref<uint64_t>(resolved_pages_[i])
        .store(scratch_resolved_pages_[i], std::memory_order_release);
  }
}

void NativeTextureCache::InvalidateRanges(std::span<const PhysicalRange> ranges,
                                          InvalidationTarget target) {
  if (ranges.empty()) return;
  if (target != InvalidationTarget::kResolves) {
    const bool check_textures =
        cached_only_pages_.empty() ||
        std::any_of(ranges.begin(), ranges.end(), [&](const PhysicalRange& range) {
          const auto [first, count] = GetPhysicalPageRange(range.first, range.second);
          return AtomicHasAnyPageBitSet(cached_only_pages_, first, count);
        });
    if (check_textures) {
      std::vector<const GuestTextureKey*> victims;
      std::vector<uint32_t> dirty_buckets;
      for (const auto& [r_start, r_len] : ranges) {
        if (!r_len || r_start >= kPhysicalMemorySize) {
          continue;
        }
        const uint32_t clamped = std::min(r_len, kPhysicalMemorySize - r_start);
        const uint32_t b_first = r_start >> kBucketShift;
        const uint32_t b_last = (r_start + clamped - 1) >> kBucketShift;
        for (uint32_t b = b_first; b <= b_last; ++b) {
          if (!cached_only_pages_.empty() &&
              std::atomic_ref<uint64_t>(const_cast<uint64_t&>(cached_only_pages_[b]))
                      .load(std::memory_order_relaxed) == 0) {
            continue;
          }
          for (const GuestTextureKey* key : texture_buckets_[b]) {
            const auto it = cached_textures_.find(*key);
            if (it == cached_textures_.end()) {
              continue;
            }
            const CachedTexture& texture = *it->second.texture;
            if (OverlapsPhysicalRanges(ranges, texture.base_start, texture.base_length) ||
                OverlapsPhysicalRanges(ranges, texture.mip_start, texture.mip_length)) {
              victims.push_back(key);
            }
          }
        }
      }
      if (!victims.empty()) {
        std::sort(victims.begin(), victims.end());
        victims.erase(std::unique(victims.begin(), victims.end()), victims.end());
        if (victims.size() <= 64) {
          std::array<const CachedTextureEntry*, 64> erased_entries{};
          size_t erased_count = 0;
          for (const GuestTextureKey* key : victims) {
            const auto it = cached_textures_.find(*key);
            if (it == cached_textures_.end()) {
              continue;
            }
            erased_entries[erased_count++] = &it->second;
            RemoveTextureFromBuckets(*key, *it->second.texture, &dirty_buckets);
            cached_textures_.erase(it);
          }
          InvalidateRawFetchEntries({erased_entries.data(), erased_count});
        } else {
          for (const GuestTextureKey* key : victims) {
            const auto it = cached_textures_.find(*key);
            if (it == cached_textures_.end()) {
              continue;
            }
            RemoveTextureFromBuckets(*key, *it->second.texture, &dirty_buckets);
            cached_textures_.erase(it);
          }
          ++binding_version_;
          ++cache_epoch_;
          ClearDependentFastSlots(dependent_fast_slots_, raw_fetch_cache_);
        }
        if (!cached_only_pages_.empty()) {
          std::sort(dirty_buckets.begin(), dirty_buckets.end());
          dirty_buckets.erase(std::unique(dirty_buckets.begin(), dirty_buckets.end()),
                              dirty_buckets.end());
          for (uint32_t b : dirty_buckets) {
            RecomputeTexturePageWord(b);
          }
        }
      }
    }
  }
  if (target != InvalidationTarget::kTextures) {
    const bool check_resolves =
        resolved_pages_.empty() ||
        std::any_of(ranges.begin(), ranges.end(), [&](const PhysicalRange& range) {
          const auto [first, count] = GetPhysicalPageRange(range.first, range.second);
          return AtomicHasAnyPageBitSet(resolved_pages_, first, count);
        });
    if (check_resolves) {
      const bool resolves_erased =
          std::erase_if(resolved_images_, [&](const auto& entry) {
            if (!OverlapsPhysicalRanges(ranges, entry.second.guest_start,
                                        entry.second.guest_length)) {
              return false;
            }
            InvalidateResolvedFetchEntry(&entry.second);
            if (presented_resolve_address_ == entry.first) {
              presented_resolve_address_.reset();
            }
            return true;
          }) != 0;
      if (resolves_erased) {
        PruneResolvedDependents();
        RecomputeResolvedPages();
      }
    }
  }
}

void NativeTextureCache::PruneResolvedDependents() {
  for (auto it = resolved_crops_.begin(); it != resolved_crops_.end();) {
    if (!resolved_images_.contains(it->first.address)) {
      // Clear the dependent side slots before the entry they point to is erased. They point to the
      // dropped resolve too.
      InvalidateDependentFastSlotsForEntry(&it->second);
      if (it->second.last_use_submission + kResolveImageKeepSubmissions < clock_.next) {
        it = resolved_crops_.erase(it);
        continue;
      }
      // Used a moment ago: the next frame writes the same address again and needs the same crop. Its
      // texels are copied anew then, the new resolve has another version.
    }
    ++it;
  }
  for (auto it = resolved_cubes_.begin(); it != resolved_cubes_.end();) {
    bool alive = true;
    for (uint32_t face_addr : it->second.texture->resolved_face_addresses) {
      if (!face_addr || !resolved_images_.contains(face_addr)) {
        alive = false;
        break;
      }
    }
    if (!alive) {
      // Clear the dependent side slots before the entry they point to is erased.
      InvalidateDependentFastSlotsForEntry(&it->second);
      it = resolved_cubes_.erase(it);
    } else {
      ++it;
    }
  }
}

void NativeTextureCache::RebuildCachedTexturePages() { RecomputeResolvedPages(); }

std::shared_ptr<ColorImage> NativeTextureCache::AcquireResolveImage(VkExtent2D extent,
                                                                    VkFormat format,
                                                                    uint32_t array_layers,
                                                                    bool allow_storage) {
  for (PooledResolveImage& pooled : resolve_image_pool_) {
    const ColorImage& image = *pooled.image;
    if (pooled.image.use_count() != 1 || pooled.allow_storage != allow_storage ||
        image.extent().width != extent.width || image.extent().height != extent.height ||
        image.format() != format || image.array_layers() != array_layers) {
      continue;
    }
    pooled.last_use_submission = clock_.next;
    pooled.image->Recycle();
    return pooled.image;
  }
  auto image = std::make_shared<ColorImage>(device_, allocator_);
  image->set_view_purger(view_purger_);
  if (!image->Initialize(extent, format, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                         array_layers, allow_storage)) {
    // Maybe no room on the card: give back the pool's images nobody uses, then once more.
    if (!std::erase_if(resolve_image_pool_, [](const PooledResolveImage& pooled) {
          return pooled.image.use_count() == 1;
        })) {
      return nullptr;
    }
    image = std::make_shared<ColorImage>(device_, allocator_);
    image->set_view_purger(view_purger_);
    if (!image->Initialize(extent, format, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_ASPECT_COLOR_BIT,
                           array_layers, allow_storage)) {
      return nullptr;
    }
  }
  resolve_image_pool_.push_back({image, allow_storage, clock_.next});
  return image;
}

void NativeTextureCache::TrimResolveImages() {
  std::erase_if(resolve_image_pool_, [this](PooledResolveImage& pooled) {
    if (pooled.image.use_count() != 1) {
      pooled.last_use_submission = clock_.next;
      return false;
    }
    return pooled.last_use_submission + kResolveImageKeepSubmissions < clock_.next;
  });
  // Crops kept for a resolve that was dropped and never came back.
  for (auto it = resolved_crops_.begin(); it != resolved_crops_.end();) {
    if (it->second.last_use_submission + kResolveImageKeepSubmissions < clock_.next &&
        !resolved_images_.contains(it->first.address)) {
      InvalidateDependentFastSlotsForEntry(&it->second);
      it = resolved_crops_.erase(it);
    } else {
      ++it;
    }
  }
}

std::shared_ptr<CachedTexture> NativeTextureCache::CreateCachedTexture(
    const VkImageCreateInfo& image_info) {
  auto texture = std::make_shared<CachedTexture>();
  texture->device = &device_;
  texture->allocator = allocator_;
  texture->view_purger = view_purger_;
  texture->level_count = image_info.mipLevels;
  texture->mutable_format = (image_info.flags & VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) != 0;
  texture->last_use_submission = clock_.next;
  if (!CreateDeviceImage(device_, allocator_, image_info, texture->image, texture->memory,
                         texture->allocation)) {
    return {};
  }
  VkMemoryRequirements requirements{};
  device_.functions().vkGetImageMemoryRequirements(device_.device(), texture->image, &requirements);
  texture->memory_size = requirements.size;
  return texture;
}

bool NativeTextureCache::ApplyKnownPatch(const xenos::xe_gpu_texture_fetch_t& fetch,
                                         const GuestTextureKey& key,
                                         const texture_util::TextureGuestLayout& layout,
                                         CachedTextureEntry& entry) {
  CachedTexture& texture = *entry.texture;
  const auto family = GetPatchFamily(key.format);
  if (!family || !texture.base_length || !layout.base.row_pitch_bytes) {
    return false;
  }
  auto linear = LinearTopLevel(ReadGuestPhysical(memory_, texture.base_start, texture.base_length),
                               *family, key.width, key.height, layout.base.row_pitch_bytes,
                               fetch.tiled != 0, fetch.endianness);
  if (linear.empty()) {
    return false;
  }
  const uint64_t hash = TexturePatchHash(linear, *family, key.width, key.height);
  // Kept without a patch too: a refresh looks at the texture again.
  texture.patch_hash = hash;
  if (!HasTexturePatch(hash)) {
    return false;
  }
  if (const auto known = patched_textures_.find(key);
      known != patched_textures_.end() && known->second->patch_hash == hash &&
      known->second->uploaded) {
    // The same key covers the same guest bytes, so the entry's place in the buckets stays right.
    entry.texture = known->second;
    entry.texture->last_use_submission = clock_.next;
    return true;
  }
  patch_workers_.Queue(
      {key, hash, *family, key.width, key.height, patch_generation_, std::move(linear)});
  return false;
}

void NativeTextureCache::UpdatePatchedTextures() {
  if (!HasTexturePatches()) {
    return;
  }
  if (const uint32_t generation = TexturePatchGeneration(); generation != patch_generation_) {
    patch_generation_ = generation;
    std::vector<GuestTextureKey> victims;
    std::vector<const CachedTextureEntry*> entries;
    for (const auto& [key, entry] : cached_textures_) {
      if (entry.texture->patch_hash && RefreshesTexturePatch(entry.texture->patch_hash)) {
        victims.push_back(key);
        entries.push_back(&entry);
      }
    }
    std::erase_if(patched_textures_, [](const auto& patched) {
      return RefreshesTexturePatch(patched.second->patch_hash);
    });
    EraseTextures(victims, entries);
    REXGPU_INFO("Texture patches: {} texture(s) load again for their patches", victims.size());
  }
  for (PatchResult& result : patch_workers_.TakeReady()) {
    // The texture may have gone since, or hold other data.
    const auto found = cached_textures_.find(result.key);
    if (found == cached_textures_.end() || found->second.texture->patched ||
        found->second.texture->patch_hash != result.hash) {
      continue;
    }
    // Made before a refresh: the texture was queued again since, and this older picture would win.
    if (result.generation != patch_generation_ && RefreshesTexturePatch(result.hash)) {
      continue;
    }
    const CachedTexture& guest = *found->second.texture;
    const PatchedLevels& levels = result.levels;
    const uint32_t max_size = device_.properties().maxImageDimension2D;
    VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    image.imageType = VK_IMAGE_TYPE_2D;
    image.format = GetTextureFormatInfo(result.key.format).format;
    image.extent = {levels.width, levels.height, 1};
    image.mipLevels = uint32_t(levels.levels.size());
    image.arrayLayers = 1;
    image.samples = VK_SAMPLE_COUNT_1_BIT;
    image.tiling = VK_IMAGE_TILING_OPTIMAL;
    image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    image.flags = guest.mutable_format ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0;
    auto patched = levels.width <= max_size && levels.height <= max_size
                       ? CreateCachedTexture(image)
                       : nullptr;
    if (!patched) {
      REXGPU_WARN("Texture replacement: no {}x{} image for the patch of {:016X}", levels.width,
                  levels.height, result.hash);
      continue;
    }
    patched->base_start = guest.base_start;
    patched->base_length = guest.base_length;
    patched->mip_start = guest.mip_start;
    patched->mip_length = guest.mip_length;
    patched->patch_hash = result.hash;
    patched->patched = true;
    ++patches_applied_;
    if (patches_applied_ <= 20 || patches_applied_ % 100 == 0) {
      REXGPU_INFO("Texture replacement: {:016X}.dds ({}x{} -> {}x{}, {} mips, {:.1f} ms), {} so far",
                  result.hash, result.guest_width, result.guest_height, levels.width, levels.height,
                  levels.levels.size(), double(result.make_us) / 1000.0, patches_applied_);
    }
    patched->patched_levels = std::make_shared<const PatchedLevels>(std::move(result.levels));
    // Raw fetch slots hold views of the guest's texture, and so do the textures a draw may take over
    // from an earlier one (native_keep_draw_textures): this drops both, the second through
    // binding_version. Draws already read keep the guest's texture alive.
    const CachedTextureEntry* const changed = &found->second;
    InvalidateRawFetchEntries({&changed, 1});
    found->second.texture = patched;
    patched_textures_[result.key] = std::move(patched);
  }
  std::erase_if(patched_textures_, [this](const auto& known) {
    CachedTexture& texture = *known.second;
    if (texture.uploaded) {
      texture.patched_levels.reset();
    }
    // Used by nothing but this map: no entry, no draw, no submission in flight.
    return known.second.use_count() == 1 &&
           texture.last_use_submission + kPatchedTextureKeepSubmissions < clock_.next;
  });
}

template <typename EntryMap, typename Key, typename OnCreated>
std::shared_ptr<CachedTexture> NativeTextureCache::GetOrCreateCachedTexture(
    EntryMap& cache, size_t max_entries, const Key& key, const VkImageCreateInfo& image_info,
    OnCreated&& on_created, bool& failed, CachedTextureEntry** entry_out) {
  failed = false;
  if (entry_out) {
    *entry_out = nullptr;
  }
  if (auto found = cache.find(key); found != cache.end()) {
    found->second.last_use_submission = clock_.next;
    found->second.texture->last_use_submission = clock_.next;
    if (entry_out) {
      *entry_out = &found->second;
    }
    return found->second.texture;
  }
  if (cache.size() >= max_entries) {
    // The texture cache makes room in batches before calling this; the small resolved cube and
    // crop caches still pick one victim here.
    if constexpr (!std::is_same_v<Key, GuestTextureKey>) {
      const auto victim = SelectRetiredEviction(
          cache, clock_.retired + 1, [](const Key&, const CachedTextureEntry&) { return true; });
      if (victim) {
        // Clear the dependent side slots before the entry they point to is erased.
        const auto victim_it = cache.find(*victim);
        if (victim_it != cache.end()) {
          InvalidateDependentFastSlotsForEntry(&victim_it->second);
          cache.erase(victim_it);
        }
      }
    }
  }
  if (cache.size() >= max_entries) {
    return {};
  }
  auto entry = CreateCachedTexture(image_info);
  if (!entry) {
    failed = true;
    return {};
  }
  on_created(*entry);
  auto [inserted, _] = cache.emplace(key, CachedTextureEntry{entry, clock_.next});
  if (entry_out) {
    *entry_out = &inserted->second;
  }
  if constexpr (std::is_same_v<Key, GuestTextureKey>) {
    AddTextureToBuckets(inserted->first, *entry);
  }
  return entry;
}

void NativeTextureCache::NoteResolveNotSampled(const SlotSubresourceCache& slot_info,
                                               const DrawTexture& texture,
                                               const CachedResolve& resolve) {
  constexpr std::array<const char*, 5> kReasons{"3D texture", "texture with mips", "cube",
                                                "array texture",
                                                "texture of another size or format"};
  const auto& fetch = slot_info.fetch;
  const uint32_t reason = fetch.dimension == xenos::DataDimension::k3D     ? 0
                          : slot_info.mip_max                              ? 1
                          : fetch.dimension == xenos::DataDimension::kCube ? 2
                          : texture.array_layers != 1 || resolve.image->array_layers() != 1
                              ? 3
                              : 4;
  if (resolve_not_sampled_noted_ & (1u << reason)) {
    return;
  }
  resolve_not_sampled_noted_ |= 1u << reason;
  const auto extent = resolve.image->extent();
  REXGPU_INFO(
      "Native Vulkan: a {} at {:08X} ({}x{}, format {}, {} mips) can't use the picture resolved there ({}x{} on the "
      "host), it is read from guest memory",
      kReasons[reason], slot_info.base_page << 12, slot_info.width_minus_1 + 1,
      slot_info.height_minus_1 + 1, uint32_t(fetch.format), slot_info.mip_max + 1, extent.width,
      extent.height);
}

bool NativeTextureCache::ReadTexture(const SlotSubresourceCache& slot_info, DrawTexture& texture,
                                     bool signed_variant,
                                     ui::vulkan::VulkanUploadBufferPool* uploads,
                                     uint64_t submission, CachedTextureEntry** cached_entry_out,
                                     CachedResolve** resolved_entry_out,
                                     ResolvedDependentInfo* dependent_out) {
  const auto& fetch = slot_info.fetch;
  const TextureFormatInfo& info = slot_info.info;
  if (!UsableTextureFetch(fetch.type) || info.format == VK_FORMAT_UNDEFINED) {
    return false;
  }
  const bool cube = fetch.dimension == xenos::DataDimension::kCube;
  const bool is_3d = fetch.dimension == xenos::DataDimension::k3D;
  const uint32_t base_page = slot_info.base_page;
  const uint32_t mip_page = slot_info.mip_page;
  const uint32_t mip_max = slot_info.mip_max;
  texture.width = slot_info.width_minus_1 + 1;
  texture.height = slot_info.height_minus_1 + 1;
  texture.depth = is_3d ? slot_info.depth_minus_1 + 1 : 1;
  // Cube faces and stacked slices are array layers; 3D slices are depth.
  texture.array_layers = is_3d ? 1 : slot_info.depth_minus_1 + 1;
  if ((cube && texture.width != texture.height) || (!base_page && !mip_page)) {
    return false;
  }
  texture.view_type = cube    ? VK_IMAGE_VIEW_TYPE_CUBE
                      : is_3d ? VK_IMAGE_VIEW_TYPE_3D
                              : VK_IMAGE_VIEW_TYPE_2D_ARRAY;
  const bool sign_unpacked = signed_variant && info.unpack_depends_on_sign();
  texture.format = sign_unpacked ? info.signed_format : info.format;
  texture.mutable_format =
      info.needs_signed_view() && texture_util::IsAnySignSigned(slot_info.swizzle_signs);
  const uint32_t block_width = info.block_width;
  const uint32_t block_size = info.block_size;
  const bool depth_texture = info.unpack == TextureUnpack::kDepthUnorm24 ||
                             info.unpack == TextureUnpack::kDepthFloat24;
  // Single 2D or cube level resolves only.
  const bool resolvable =
      base_page && !mip_max && !is_3d && (cube || texture.array_layers == 1);

  // Replicate the guest components that the format actually stores, matching
  // the Xenos Vulkan host format swizzle: RRRR for one channel, RGGG for two,
  // RGBA otherwise. Block sizes don't map to channels, so use the count.
  const uint32_t channel_count = TextureChannelCount(fetch.format);
  const uint32_t address = base_page << 12;
  const bool use_view_swizzle = device_.properties().imageViewFormatSwizzle;
  auto resolved = base_page ? resolved_images_.find(address) : resolved_images_.end();
  const CachedResolve* const resolve_there =
      resolved != resolved_images_.end() ? &resolved->second : nullptr;
  if (!resolvable) {
    resolved = resolved_images_.end();
  }
  // ponytail: array resolves stay in their cached layers; 3D textures decode guest memory.
  if (resolved != resolved_images_.end() && resolved->second.image->array_layers() != 1) {
    resolved = resolved_images_.end();
  }
  if (cube && resolved != resolved_images_.end()) {
    const uint32_t res_sx = resolved->second.resolution_scaled ? draw_resolution_scale_x_ : 1;
    const uint32_t res_sy = resolved->second.resolution_scaled ? draw_resolution_scale_y_ : 1;
    const uint32_t scaled_width = texture.width * res_sx;
    const uint32_t scaled_height = texture.height * res_sy;
    const bool is_scaled = res_sx > 1 || res_sy > 1;
    // Some titles render each cube face as a separate small color target and
    // resolve it to its own slice of the guest layout, leaving guest memory
    // zero. Assemble and cache a cube image from those six resolved faces,
    // re-copying only when a face resolve version advances.
    const auto cube_layout = texture_util::GetGuestTextureLayout(
        fetch.dimension, fetch.pitch, texture.width, texture.height, 1, fetch.tiled, fetch.format,
        fetch.packed_mips, true, mip_max);
    const uint32_t face_stride = cube_layout.base.array_slice_stride_bytes;
    std::array<std::shared_ptr<ColorImage>, kTextureCubeArrayLayers> faces{};
    std::array<uint32_t, kTextureCubeArrayLayers> face_addresses{};
    std::array<uint64_t, kTextureCubeArrayLayers> face_versions{};
    std::array<CachedResolve*, kTextureCubeArrayLayers> face_resolves{};
    std::optional<bool> face_swap;
    bool faces_usable = face_stride != 0;
    for (uint32_t face = 0; faces_usable && face < kTextureCubeArrayLayers; ++face) {
      const uint32_t face_addr = GetResolvedCubeFaceAddress(address, face_stride, face);
      auto face_resolved = resolved_images_.find(face_addr);
      if (face_resolved == resolved_images_.end() ||
          face_resolved->second.image->array_layers() != 1) {
        faces_usable = false;
        break;
      }
      auto& entry = face_resolved->second;
      face_resolves[face] = &entry;
      const auto face_extent = entry.image->extent();
      if (!CanUseResolvedCubeFace(texture.format == entry.image->format(), face_extent.width,
                                  face_extent.height, scaled_width, scaled_height, res_sx,
                                  res_sy)) {
        faces_usable = false;
        break;
      }
      const bool swap_red_blue =
          !depth_texture && reg::RB_COPY_DEST_INFO{entry.dest_info}.copy_dest_swap != 0;
      if (face_swap && *face_swap != swap_red_blue) {
        faces_usable = false;
        break;
      }
      face_swap = swap_red_blue;
      faces[face] = entry.image;
      face_addresses[face] = face_addr;
      face_versions[face] = entry.version;
      entry.last_use_submission = clock_.next;
    }
    if (faces_usable) {
      texture.width = scaled_width;
      texture.height = scaled_height;
      texture.resolution_scaled = is_scaled;
      texture.host_swizzle = MakeHostTextureSwizzle(fetch.swizzle, channel_count, *face_swap);
      texture.swizzle =
          MakeTextureComponentMappingFromHostSwizzle(texture.host_swizzle, use_view_swizzle);
      const ResolvedCubeKey cube_key{address, scaled_width, scaled_height, texture.format,
                                     face_stride};
      VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      image.flags = VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      image.imageType = VK_IMAGE_TYPE_2D;
      image.format = texture.format;
      image.extent = {scaled_width, scaled_height, 1};
      image.mipLevels = 1;
      image.arrayLayers = kTextureCubeArrayLayers;
      image.samples = VK_SAMPLE_COUNT_1_BIT;
      image.tiling = VK_IMAGE_TILING_OPTIMAL;
      image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      bool failed = false;
      CachedTextureEntry* cached_entry = nullptr;
      auto entry = GetOrCreateCachedTexture(
          resolved_cubes_, kMaxResolvedCubes, cube_key, image,
          [&](CachedTexture& created) { created.resolved_face_addresses = face_addresses; },
          failed, &cached_entry);
      if (failed) {
        return false;
      }
      if (entry) {
        entry->resolved_face_addresses = face_addresses;
        const VkImageView image_view = entry->GetOrCreateView(
            VK_IMAGE_VIEW_TYPE_CUBE, texture.format, texture.swizzle, kTextureCubeArrayLayers);
        if (image_view == VK_NULL_HANDLE) {
          return false;
        }
        const bool needs_upload =
            ShouldUploadResolvedCube(entry->uploaded, entry->resolved_face_versions, face_versions);
        texture.cached_texture = KeepTextureAlive(entry);
        texture.cached_view = image_view;
        texture.upload_cached = needs_upload;
        if (!needs_upload && dependent_out && cached_entry) {
          dependent_out->cached_entry = cached_entry;
          dependent_out->resolves = face_resolves;
          dependent_out->resolve_count = uint8_t(kTextureCubeArrayLayers);
          uint32_t min_start = UINT32_MAX;
          uint64_t max_end = 0;
          for (uint32_t f = 0; f < kTextureCubeArrayLayers; ++f) {
            const CachedResolve& face = *face_resolves[f];
            min_start = std::min(min_start, face.guest_start);
            max_end = std::max(max_end, uint64_t(face.guest_start) + face.guest_length);
          }
          dependent_out->guest_start = min_start;
          dependent_out->guest_length = uint32_t(max_end - min_start);
        }
        if (needs_upload && cached_entry) {
          InvalidateDependentFastSlotsForEntry(cached_entry);
          for (uint32_t f = 0; f < kTextureCubeArrayLayers; ++f) {
            texture.resolved_cube_faces[f] = KeepImageAlive(faces[f]);
          }
          texture.resolved_cube_face_versions = face_versions;
        }
        return true;
      }
      for (uint32_t f = 0; f < kTextureCubeArrayLayers; ++f) {
        texture.resolved_cube_faces[f] = KeepImageAlive(faces[f]);
      }
      return true;
    }
  }
  // The packing swaps bytes within each 32-bit texel; the resolve's 8in64 and 8in128 swaps move
  // bytes between texels, so those take the generic path.
  if (!cube && resolved != resolved_images_.end() && resolved->second.is_depth &&
      resolved->second.image->format() == VK_FORMAT_R32_SFLOAT &&
      texture.format == VK_FORMAT_R8G8B8A8_UNORM && !signed_variant &&
      uint32_t(resolved->second.endian) <= uint32_t(xenos::Endian128::k16in32)) {
    const uint32_t res_sx = resolved->second.resolution_scaled ? draw_resolution_scale_x_ : 1;
    const uint32_t res_sy = resolved->second.resolution_scaled ? draw_resolution_scale_y_ : 1;
    const uint32_t scaled_width = texture.width * res_sx;
    const uint32_t scaled_height = texture.height * res_sy;
    const bool is_scaled = res_sx > 1 || res_sy > 1;
    const auto extent = resolved->second.image->extent();
    const uint32_t alignment = resolved->second.tiled_destination ? xenos::kTextureTileWidthHeight
                                                                  : xenos::kResolveAlignmentPixels;
    if ((extent.width == scaled_width && extent.height == scaled_height) ||
        CanCropAlignedResolve(extent.width, extent.height, scaled_width, scaled_height, res_sx,
                              res_sy, alignment)) {
      resolved->second.last_use_submission = clock_.next;
      texture.width = scaled_width;
      texture.height = scaled_height;
      texture.resolution_scaled = is_scaled;
      texture.host_swizzle = MakeHostTextureSwizzle(fetch.swizzle, channel_count, false);
      texture.swizzle =
          MakeTextureComponentMappingFromHostSwizzle(texture.host_swizzle, use_view_swizzle);
      constexpr std::array<uint32_t, 4> kByteXor{0, 1, 3, 2};
      const uint32_t net_swap = kByteXor[uint32_t(resolved->second.endian)] ^
                                kByteXor[uint32_t(fetch.endianness)];
      const ResolvedCropKey pack_key{address, scaled_width, scaled_height,
                                     VK_FORMAT_R8G8B8A8_UNORM, (1u << 2) | net_swap};
      VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      image.imageType = VK_IMAGE_TYPE_2D;
      image.format = VK_FORMAT_R8G8B8A8_UNORM;
      image.extent = {scaled_width, scaled_height, 1};
      image.mipLevels = 1;
      image.arrayLayers = 1;
      image.samples = VK_SAMPLE_COUNT_1_BIT;
      image.tiling = VK_IMAGE_TILING_OPTIMAL;
      image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                    VK_IMAGE_USAGE_SAMPLED_BIT;
      bool failed = false;
      CachedTextureEntry* cached_entry = nullptr;
      auto entry = GetOrCreateCachedTexture(resolved_crops_, kMaxResolvedCrops, pack_key, image,
                                            [](CachedTexture&) {}, failed, &cached_entry);
      if (failed) {
        return false;
      }
      if (entry) {
        const VkImageView image_view = entry->GetOrCreateView(
            VK_IMAGE_VIEW_TYPE_2D_ARRAY, VK_FORMAT_R8G8B8A8_UNORM, texture.swizzle, 1);
        if (image_view == VK_NULL_HANDLE) {
          return false;
        }
        const bool needs_upload = ShouldUploadResolvedCrop(
            entry->uploaded, entry->resolved_crop_version, resolved->second.version);
        texture.cached_texture = KeepTextureAlive(entry);
        texture.cached_view = image_view;
        texture.upload_cached = needs_upload;
        if (!needs_upload && dependent_out && cached_entry) {
          dependent_out->cached_entry = cached_entry;
          dependent_out->resolves[0] = &resolved->second;
          dependent_out->resolve_count = 1;
          dependent_out->guest_start = resolved->second.guest_start;
          dependent_out->guest_length = resolved->second.guest_length;
        }
        if (needs_upload && cached_entry) {
          InvalidateDependentFastSlotsForEntry(cached_entry);
          texture.depth_pack_source = KeepImageAlive(resolved->second.image);
          texture.depth_pack_float =
              resolved->second.depth_format == xenos::DepthRenderTargetFormat::kD24FS8;
          texture.depth_pack_swap = net_swap;
          texture.resolved_crop_version = resolved->second.version;
        }
        return true;
      }
    }
  }
  if (!cube && resolved != resolved_images_.end() &&
      texture.format == resolved->second.image->format()) {
    const uint32_t res_sx = resolved->second.resolution_scaled ? draw_resolution_scale_x_ : 1;
    const uint32_t res_sy = resolved->second.resolution_scaled ? draw_resolution_scale_y_ : 1;
    const uint32_t scaled_width = texture.width * res_sx;
    const uint32_t scaled_height = texture.height * res_sy;
    const bool is_scaled = res_sx > 1 || res_sy > 1;
    // A 32bpp 3/4-channel resolve copied with copy_dest_swap keeps the EDRAM
    // red/blue order, while the guest fetch swizzle expects them swapped in
    // memory, so apply that swap to the host view instead.
    const bool swap_red_blue =
        !depth_texture && reg::RB_COPY_DEST_INFO{resolved->second.dest_info}.copy_dest_swap != 0;
    const auto extent = resolved->second.image->extent();
    if (extent.width == scaled_width && extent.height == scaled_height) {
      resolved->second.last_use_submission = clock_.next;
      texture.width = scaled_width;
      texture.height = scaled_height;
      texture.resolution_scaled = is_scaled;
      texture.host_swizzle = MakeHostTextureSwizzle(fetch.swizzle, channel_count, swap_red_blue);
      texture.swizzle =
          MakeTextureComponentMappingFromHostSwizzle(texture.host_swizzle, use_view_swizzle);
      texture.resolved_image = KeepImageAlive(resolved->second.image);
      if (resolved_entry_out) {
        *resolved_entry_out = &resolved->second;
      }
      return true;
    }
    // Resolves are 8x8-aligned, so the cached image can be up to one alignment
    // unit larger than the texture. Crop its top-left corner during the upload;
    // otherwise fall through to guest memory so a newly written CPU texture at
    // the same address with a different size is not dropped.
    const uint32_t alignment = resolved->second.tiled_destination ? xenos::kTextureTileWidthHeight
                                                                  : xenos::kResolveAlignmentPixels;
    if (CanCropAlignedResolve(extent.width, extent.height, scaled_width, scaled_height, res_sx,
                              res_sy, alignment)) {
      resolved->second.last_use_submission = clock_.next;
      texture.width = scaled_width;
      texture.height = scaled_height;
      texture.resolution_scaled = is_scaled;
      texture.host_swizzle = MakeHostTextureSwizzle(fetch.swizzle, channel_count, swap_red_blue);
      texture.swizzle =
          MakeTextureComponentMappingFromHostSwizzle(texture.host_swizzle, use_view_swizzle);
      const ResolvedCropKey crop_key{address, scaled_width, scaled_height, texture.format};
      VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      image.imageType = VK_IMAGE_TYPE_2D;
      image.format = texture.format;
      image.extent = {scaled_width, scaled_height, 1};
      image.mipLevels = 1;
      image.arrayLayers = 1;
      image.samples = VK_SAMPLE_COUNT_1_BIT;
      image.tiling = VK_IMAGE_TILING_OPTIMAL;
      image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
      bool failed = false;
      CachedTextureEntry* cached_entry = nullptr;
      auto entry = GetOrCreateCachedTexture(resolved_crops_, kMaxResolvedCrops, crop_key, image,
                                            [](CachedTexture&) {}, failed, &cached_entry);
      if (failed) {
        return false;
      }
      if (entry) {
        const VkImageView image_view =
            entry->GetOrCreateView(VK_IMAGE_VIEW_TYPE_2D_ARRAY, texture.format, texture.swizzle, 1);
        if (image_view == VK_NULL_HANDLE) {
          return false;
        }
        const bool needs_upload = ShouldUploadResolvedCrop(
            entry->uploaded, entry->resolved_crop_version, resolved->second.version);
        texture.cached_texture = KeepTextureAlive(entry);
        texture.cached_view = image_view;
        texture.upload_cached = needs_upload;
        if (!needs_upload && dependent_out && cached_entry) {
          dependent_out->cached_entry = cached_entry;
          dependent_out->resolves[0] = &resolved->second;
          dependent_out->resolve_count = 1;
          dependent_out->guest_start = resolved->second.guest_start;
          dependent_out->guest_length = resolved->second.guest_length;
        }
        if (needs_upload && cached_entry) {
          InvalidateDependentFastSlotsForEntry(cached_entry);
          texture.crop_source = KeepImageAlive(resolved->second.image);
          texture.resolved_crop_version = resolved->second.version;
        }
        return true;
      }
      texture.crop_source = KeepImageAlive(resolved->second.image);
      return true;
    }
  }
  if (resolve_there) {
    NoteResolveNotSampled(slot_info, texture, *resolve_there);
  }
  texture.host_swizzle = MakeHostTextureSwizzle(fetch.swizzle, channel_count,
                                                fetch.format == xenos::TextureFormat::k_5_6_5);
  texture.swizzle =
      MakeTextureComponentMappingFromHostSwizzle(texture.host_swizzle, use_view_swizzle);

  GuestTextureKey key;
  key.base_page = base_page;
  key.mip_page = mip_page;
  key.width = texture.width;
  key.height = texture.height;
  key.array_layers = texture.array_layers;
  key.format = fetch.format;
  key.dimension = fetch.dimension;
  key.tiled = fetch.tiled != 0;
  key.packed_mips = fetch.packed_mips != 0;
  key.endianness = fetch.endianness;
  key.pitch = fetch.pitch;
  key.mip_max = mip_max;
  key.depth = texture.depth;
  key.is_signed = sign_unpacked;
  key.signed_view = texture.mutable_format;

  // A cached texture whose texels are already uploaded can be sampled straight
  // away: the guest layout and the physical page checks only matter when the
  // image is created or decoded for the first time.
  const uint32_t view_layers = is_3d ? 1 : texture.array_layers;
  std::shared_ptr<CachedTexture> entry;
  auto cached = cached_textures_.find(key);
  if (cached != cached_textures_.end()) {
    const auto& entry_ref = cached->second.texture;
    cached->second.last_use_submission = clock_.next;
    entry_ref->last_use_submission = clock_.next;
    if (entry_ref->uploaded) {
      const VkImageView image_view = entry_ref->GetOrCreateView(texture.view_type, texture.format,
                                                                texture.swizzle, view_layers);
      if (image_view == VK_NULL_HANDLE) {
        return false;
      }
      texture.level_count = entry_ref->level_count;
      texture.cached_texture = KeepTextureAlive(entry_ref);
      texture.cached_view = image_view;
      texture.upload_cached = false;
      if (cached_entry_out) {
        *cached_entry_out = &cached->second;
      }
      return true;
    }
    if (entry_ref->patched_levels) {
      const PatchedLevels& levels = *entry_ref->patched_levels;
      const VkImageView image_view = entry_ref->GetOrCreateView(texture.view_type, texture.format,
                                                                texture.swizzle, view_layers);
      if (image_view == VK_NULL_HANDLE) {
        return false;
      }
      // Only the upload uses the size here; shaders get the guest's from the fetch constant.
      texture.width = levels.width;
      texture.height = levels.height;
      texture.level_count = entry_ref->level_count;
      texture.levels = levels.levels;
      texture.cached_texture = KeepTextureAlive(entry_ref);
      texture.cached_view = image_view;
      texture.upload_cached = true;
      return true;
    }
    entry = entry_ref;
  }

  const bool has_base = base_page != 0;
  const auto layout = texture_util::GetGuestTextureLayout(
      fetch.dimension, fetch.pitch, texture.width, texture.height,
      is_3d ? texture.depth : texture.array_layers, fetch.tiled, fetch.format, fetch.packed_mips,
      has_base, mip_max);

  // Without a base level (mip_min_level > 0) level 0 exists in the image but is
  // never sampled: the sampler's minLod starts at the first stored mip.
  const uint32_t level_count = layout.max_level + 1;
  const uint32_t first_level = has_base ? 0 : 1;
  if (first_level > layout.max_level) {
    return false;
  }
  texture.level_count = level_count;
  texture.first_level = first_level;
  const uint32_t base_length =
      has_base ? uint32_t(rex::align(layout.base.level_data_extent_bytes, uint32_t(4))) : 0;
  if (has_base && !IsPhysicalRange(address, base_length)) {
    return false;
  }
  uint32_t mip_start = 0;
  uint32_t mip_length = 0;
  if (layout.max_level > 0) {
    mip_start = mip_page << 12;
    mip_length = uint32_t(rex::align(layout.mips_total_extent_bytes, uint32_t(4)));
    if (!IsPhysicalRange(mip_start, mip_length)) {
      return false;
    }
  }

  if (!entry) {
    bool cacheable = cached_textures_.size() < kMaxCachedTextures;
    if (!cacheable) {
      // Evict a batch of retired textures, so the following creations do not scan the map each.
      // If nothing can be evicted yet, the texture is still decoded into the draw's own upload.
      SelectTextureEvictions();
      EvictTextures(cached_textures_.size() + 1 - kMaxCachedTextures);
      cacheable = cached_textures_.size() < kMaxCachedTextures;
    }
    if (cacheable) {
      VkImageCreateInfo image{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
      image.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
      image.format = texture.format;
      image.extent = {texture.width, texture.height, texture.depth};
      image.mipLevels = level_count;
      image.arrayLayers = view_layers;
      image.samples = VK_SAMPLE_COUNT_1_BIT;
      image.tiling = VK_IMAGE_TILING_OPTIMAL;
      // A transfer source for the refresh test (refresh.cpp).
      image.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                    VK_IMAGE_USAGE_SAMPLED_BIT;
      if (cube) {
        image.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
      }
      if (texture.mutable_format) {
        // Signed components sample the same texels through an SNORM view.
        image.flags |= VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT;
      }
      bool failed = false;
      entry = GetOrCreateCachedTexture(
          cached_textures_, kMaxCachedTextures, key, image,
          [&](CachedTexture& created) {
            created.base_start = address;
            created.base_length = base_length;
            created.mip_start = mip_start;
            created.mip_length = mip_length;
            if (!cached_only_pages_.empty()) {
              if (base_length) {
                const auto [base_first, base_count] = GetPhysicalPageRange(address, base_length);
                AtomicSetPageRangeBits(cached_only_pages_, base_first, base_count);
              }
              if (mip_length) {
                const auto [mip_first, mip_count] = GetPhysicalPageRange(mip_start, mip_length);
                AtomicSetPageRangeBits(cached_only_pages_, mip_first, mip_count);
              }
            }
            // Watch the guest pages before reading them, so a write between the read and
            // the next frame invalidates this entry.
            if (watch_range_) {
              if (base_length) {
                watch_range_(address, base_length);
              }
              if (mip_length) {
                watch_range_(mip_start, mip_length);
              }
            } else {
              if (base_length) {
                memory_.EnablePhysicalMemoryAccessCallbacks(address, base_length, true, false);
              }
              if (mip_length) {
                memory_.EnablePhysicalMemoryAccessCallbacks(mip_start, mip_length, true, false);
              }
            }
          },
          failed);
      if (failed) {
        return false;
      }
    }
  }

  bool upload = !entry || !entry->uploaded;
  // Before the guest's texels are read: a patch made for the same data a moment ago needs none.
  if (upload && entry && !cube && !is_3d && texture.array_layers == 1 && !signed_variant &&
      !entry->patch_hash && IsPatchCandidate(key.format, key.width, key.height)) {
    if (const auto created = cached_textures_.find(key);
        created != cached_textures_.end() &&
        ApplyKnownPatch(fetch, key, layout, created->second)) {
      entry = created->second.texture;
      texture.level_count = entry->level_count;
      upload = false;
    }
  }
  if (upload) {
    if (!DecodeTextureLevels(fetch, info, layout, address, mip_page, signed_variant, texture,
                             uploads, submission)) {
      if (copy_steps_) {
        copy_steps_->Skip(CopyStep::kMemoryToTexture, CopySkip::kNothing);
      }
      return false;
    }
    if (copy_steps_) {
      copy_steps_->Done(CopyStep::kMemoryToTexture, uint64_t(base_length) + mip_length);
    }
  }

  if (!entry) {
    return true;
  }
  const VkImageView image_view =
      entry->GetOrCreateView(texture.view_type, texture.format, texture.swizzle, view_layers);
  if (image_view == VK_NULL_HANDLE) {
    return false;
  }
  texture.cached_texture = KeepTextureAlive(entry);
  texture.cached_view = image_view;
  texture.upload_cached = upload;
  return true;
}

namespace {

template <uint32_t BlockSize>
void Dispatch2DCopyBySwap(size_t swap, bool tiled, const uint8_t* source, size_t source_size,
                          uint8_t* dst, uint32_t slices, uint32_t blocks_x, uint32_t blocks_y,
                          uint32_t start_x, uint32_t start_y, uint32_t row_pitch_bytes,
                          uint32_t pitch_aligned, uint32_t bpb_log2, size_t slice_stride_bytes,
                          size_t dst_slice_bytes, uint8_t* row_scratch) {
  if (tiled) {
    switch (swap) {
      case 0:
        DecodeTiled2DCopyLevel<BlockSize, 0>(source, source_size, dst, slices, blocks_x, blocks_y,
                                             start_x, start_y, pitch_aligned, bpb_log2,
                                             slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
      case 1:
        DecodeTiled2DCopyLevel<BlockSize, 1>(source, source_size, dst, slices, blocks_x, blocks_y,
                                             start_x, start_y, pitch_aligned, bpb_log2,
                                             slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
      case 2:
        DecodeTiled2DCopyLevel<BlockSize, 2>(source, source_size, dst, slices, blocks_x, blocks_y,
                                             start_x, start_y, pitch_aligned, bpb_log2,
                                             slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
      default:
        DecodeTiled2DCopyLevel<BlockSize, 3>(source, source_size, dst, slices, blocks_x, blocks_y,
                                             start_x, start_y, pitch_aligned, bpb_log2,
                                             slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
    }
  } else {
    switch (swap) {
      case 0:
        DecodeLinear2DCopyLevel<BlockSize, 0>(source, source_size, dst, slices, blocks_x,
                                              blocks_y, start_x, start_y, row_pitch_bytes,
                                              slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
      case 1:
        DecodeLinear2DCopyLevel<BlockSize, 1>(source, source_size, dst, slices, blocks_x,
                                              blocks_y, start_x, start_y, row_pitch_bytes,
                                              slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
      case 2:
        DecodeLinear2DCopyLevel<BlockSize, 2>(source, source_size, dst, slices, blocks_x,
                                              blocks_y, start_x, start_y, row_pitch_bytes,
                                              slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
      default:
        DecodeLinear2DCopyLevel<BlockSize, 3>(source, source_size, dst, slices, blocks_x,
                                              blocks_y, start_x, start_y, row_pitch_bytes,
                                              slice_stride_bytes, dst_slice_bytes, row_scratch);
        return;
    }
  }
}

}  // namespace

bool NativeTextureCache::DecodeTextureLevels(const xenos::xe_gpu_texture_fetch_t& fetch,
                                             const TextureFormatInfo& info,
                                             const texture_util::TextureGuestLayout& layout,
                                             uint32_t address, uint32_t mip_page,
                                             bool signed_variant, DrawTexture& texture,
                                             ui::vulkan::VulkanUploadBufferPool* uploads,
                                             uint64_t submission) {
  // Two clock reads are nothing next to untiling a texture, so this is always counted.
  struct DecodeTimer {
    DecodeStats& stats;
    std::chrono::steady_clock::time_point start = std::chrono::steady_clock::now();
    ~DecodeTimer() {
      ++stats.count;
      stats.ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count());
    }
  } decode_timer{decode_stats_};
  constexpr std::array<size_t, 4> byte_xor{0, 1, 3, 2};
  const size_t swap = byte_xor[uint32_t(fetch.endianness)];
  const bool is_3d = fetch.dimension == xenos::DataDimension::k3D;
  const uint32_t block_width = info.block_width;
  const uint32_t block_size = info.block_size;
  const uint32_t host_size = info.host_block_size();
  const uint32_t bpb_log2 = uint32_t(std::countr_zero(block_size));

  // Precompute level geometry and total upload size so we can decode directly
  // into a single frame-upload-pool slice when it fits in one page.
  struct LevelPlan {
    uint32_t level;
    uint32_t level_storage;
    std::span<const uint8_t> source;
    uint32_t start_x = 0;
    uint32_t start_y = 0;
    uint32_t start_z = 0;
    uint32_t level_width = 0;
    uint32_t level_height = 0;
    uint32_t blocks_x = 0;
    uint32_t blocks_y = 0;
    uint32_t slices = 0;
    uint32_t host_x = 0;
    uint32_t host_y = 0;
    size_t slice_bytes = 0;
    size_t total_bytes = 0;
    VkDeviceSize pool_offset = 0;
  };
  std::array<LevelPlan, xenos::kTextureMaxMips + 1> plans;
  uint32_t plan_count = 0;
  VkDeviceSize total_upload_bytes = 0;
  for (uint32_t level = texture.first_level; level <= layout.max_level; ++level) {
    auto& plan = plans[plan_count++];
    plan.level = level;
    plan.level_storage = std::min(level, layout.packed_level);
    const auto& level_layout = level ? layout.mips[plan.level_storage] : layout.base;
    const uint64_t level_address =
        level ? (uint64_t(mip_page) << 12) + layout.mip_offsets_bytes[plan.level_storage] : address;
    if (level_address >= kPhysicalMemorySize) {
      return false;
    }
    const size_t level_read_size =
        GetTextureLevelReadSize(level_layout.array_slice_stride_bytes,
                                level_layout.array_slice_data_extent_bytes, texture.array_layers);
    plan.source =
        ReadGuestPhysical(memory_, uint32_t(level_address), rex::align(level_read_size, size_t(4)));
    if (plan.source.empty()) {
      return false;
    }
    if (level >= layout.packed_level) {
      texture_util::GetPackedMipOffset(texture.width, texture.height, texture.depth, fetch.format,
                                       level, plan.start_x, plan.start_y, plan.start_z);
    }
    plan.level_width = std::max(1u, texture.width >> level);
    plan.level_height = std::max(1u, texture.height >> level);
    const uint32_t level_depth = std::max(1u, texture.depth >> level);
    plan.blocks_x = (plan.level_width + block_width - 1) / block_width;
    plan.blocks_y = (plan.level_height + block_width - 1) / block_width;
    plan.slices = is_3d ? level_depth : texture.array_layers;
    plan.host_x = info.decompresses_blocks() ? plan.level_width : plan.blocks_x;
    plan.host_y = info.decompresses_blocks() ? plan.level_height : plan.blocks_y;
    plan.slice_bytes = size_t(plan.host_x) * plan.host_y * host_size;
    plan.total_bytes = plan.slice_bytes * plan.slices;
    total_upload_bytes = rex::align(total_upload_bytes, VkDeviceSize(16));
    plan.pool_offset = total_upload_bytes;
    total_upload_bytes += plan.total_bytes;
  }

  uint8_t* direct_base = nullptr;
  VkBuffer direct_buffer = VK_NULL_HANDLE;
  VkDeviceSize direct_offset = 0;
  if (uploads && total_upload_bytes > 0 && total_upload_bytes <= kDrawUploadPageSize) {
    direct_base = uploads->Request(submission, total_upload_bytes, 16, direct_buffer, direct_offset);
    if (direct_base) {
      texture.direct_upload_buffer = direct_buffer;
      texture.direct_uploads.resize(plan_count);
    }
  }

  for (uint32_t p = 0; p < plan_count; ++p) {
    const auto& plan = plans[p];
    const auto& level_layout =
        plan.level ? layout.mips[plan.level_storage] : layout.base;
    uint8_t* dst = nullptr;
    if (direct_base) {
      dst = direct_base + plan.pool_offset;
      auto& copy = texture.direct_uploads[p];
      copy = {};
      copy.bufferOffset = direct_offset + plan.pool_offset;
      copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, plan.level, 0,
                               is_3d ? 1 : texture.array_layers};
      copy.imageExtent = {plan.level_width, plan.level_height,
                          is_3d ? std::max(1u, texture.depth >> plan.level) : 1};
    } else {
      dst = texture.levels.emplace_back(plan.total_bytes).data();
    }

    const size_t row_bytes = size_t(plan.host_x) * host_size;
    uint8_t* row_scratch = nullptr;
    if (direct_base && row_bytes <= 65536 && (fetch.tiled || swap != 0 || info.unpack != TextureUnpack::kCopy)) {
      if (decode_row_scratch_.size() < row_bytes) {
        decode_row_scratch_.resize(row_bytes);
      }
      row_scratch = decode_row_scratch_.data();
    }

    if (!is_3d && info.unpack == TextureUnpack::kCopy &&
        (block_size == 1 || block_size == 2 || block_size == 4 || block_size == 8 ||
         block_size == 16)) {
      const uint32_t pitch_blocks = level_layout.row_pitch_bytes >> bpb_log2;
      const uint32_t pitch_aligned =
          (pitch_blocks + (xenos::kTextureTileWidthHeight - 1)) &
          ~(xenos::kTextureTileWidthHeight - 1);
      // Verify bounds once for untiled; tiled checks per-slice/per-block inside helper.
      if (!fetch.tiled) {
        const size_t needed =
            size_t(plan.slices - 1) * level_layout.array_slice_stride_bytes +
            size_t(plan.start_y + plan.blocks_y - 1) * level_layout.row_pitch_bytes +
            size_t(plan.start_x + plan.blocks_x) * block_size;
        if (needed > plan.source.size()) {
          return false;
        }
      }
      switch (block_size) {
        case 1:
          Dispatch2DCopyBySwap<1>(swap, fetch.tiled != 0, plan.source.data(), plan.source.size(),
                                  dst, plan.slices, plan.blocks_x, plan.blocks_y, plan.start_x,
                                  plan.start_y, level_layout.row_pitch_bytes, pitch_aligned,
                                  bpb_log2, level_layout.array_slice_stride_bytes,
                                  plan.slice_bytes, row_scratch);
          break;
        case 2:
          Dispatch2DCopyBySwap<2>(swap, fetch.tiled != 0, plan.source.data(), plan.source.size(),
                                  dst, plan.slices, plan.blocks_x, plan.blocks_y, plan.start_x,
                                  plan.start_y, level_layout.row_pitch_bytes, pitch_aligned,
                                  bpb_log2, level_layout.array_slice_stride_bytes,
                                  plan.slice_bytes, row_scratch);
          break;
        case 4:
          Dispatch2DCopyBySwap<4>(swap, fetch.tiled != 0, plan.source.data(), plan.source.size(),
                                  dst, plan.slices, plan.blocks_x, plan.blocks_y, plan.start_x,
                                  plan.start_y, level_layout.row_pitch_bytes, pitch_aligned,
                                  bpb_log2, level_layout.array_slice_stride_bytes,
                                  plan.slice_bytes, row_scratch);
          break;
        case 8:
          Dispatch2DCopyBySwap<8>(swap, fetch.tiled != 0, plan.source.data(), plan.source.size(),
                                  dst, plan.slices, plan.blocks_x, plan.blocks_y, plan.start_x,
                                  plan.start_y, level_layout.row_pitch_bytes, pitch_aligned,
                                  bpb_log2, level_layout.array_slice_stride_bytes,
                                  plan.slice_bytes, row_scratch);
          break;
        case 16:
          Dispatch2DCopyBySwap<16>(swap, fetch.tiled != 0, plan.source.data(), plan.source.size(),
                                   dst, plan.slices, plan.blocks_x, plan.blocks_y, plan.start_x,
                                   plan.start_y, level_layout.row_pitch_bytes, pitch_aligned,
                                   bpb_log2, level_layout.array_slice_stride_bytes,
                                   plan.slice_bytes, row_scratch);
          break;
      }
      continue;
    }

    const uint32_t z_stride_bytes =
        level_layout.row_pitch_bytes * level_layout.z_slice_stride_block_rows;
    const uint32_t pitch_blocks = level_layout.row_pitch_bytes >> bpb_log2;
    const uint32_t pitch_blocks_aligned =
        (pitch_blocks + (xenos::kTextureTileWidthHeight - 1)) &
        ~(xenos::kTextureTileWidthHeight - 1);
    const bool use_row_scratch = row_scratch && !info.decompresses_blocks();
    for (uint32_t slice = 0; slice < plan.slices; ++slice) {
      const size_t slice_base =
          is_3d ? 0 : size_t(slice) * level_layout.array_slice_stride_bytes;
      const uint32_t z = is_3d ? slice + plan.start_z : 0;
      uint8_t* const slice_data = dst + size_t(slice) * plan.slice_bytes;
      for (uint32_t y = 0; y < plan.blocks_y; ++y) {
        const int32_t gy = int32_t(y + plan.start_y);
        uint8_t* const row_dst = slice_data + size_t(y) * row_bytes;
        uint8_t* const out_row = use_row_scratch ? row_scratch : row_dst;
        for (uint32_t x = 0; x < plan.blocks_x; ++x) {
          const int32_t gx = int32_t(x + plan.start_x);
          size_t offset = slice_base;
          if (fetch.tiled) {
            offset += is_3d ? size_t(texture_util::GetTiledOffset3D(
                                  gx, gy, int32_t(z), pitch_blocks,
                                  level_layout.z_slice_stride_block_rows, bpb_log2))
                            : size_t(texture_util::GetTiledOffset2D(gx, gy, pitch_blocks_aligned,
                                                                    bpb_log2));
          } else {
            offset += size_t(z) * z_stride_bytes + size_t(gy) * level_layout.row_pitch_bytes +
                      size_t(gx) * block_size;
          }
          if (offset > plan.source.size() || block_size > plan.source.size() - offset) {
            return false;
          }
          std::array<uint8_t, 16> block;
          for (uint32_t i = 0; i < block_size; ++i) {
            block[i] = plan.source[(offset + i) ^ swap];
          }
          if (info.unpack == TextureUnpack::kDxt3aToR8) {
            uint64_t bits;
            std::memcpy(&bits, block.data(), sizeof(bits));
            const auto alpha = DecodeDxt3aBlock(bits);
            for (uint32_t texel = 0; texel < 16; ++texel) {
              const uint32_t tx = x * 4 + texel % 4;
              const uint32_t ty = y * 4 + texel / 4;
              if (tx < plan.level_width && ty < plan.level_height) {
                slice_data[size_t(ty) * plan.host_x + tx] = alpha[texel];
              }
            }
            continue;
          }
          if (info.unpack == TextureUnpack::kCtx1ToRg8) {
            uint64_t bits;
            std::memcpy(&bits, block.data(), sizeof(bits));
            const auto rg = DecodeCtx1Block(bits);
            for (uint32_t texel = 0; texel < 16; ++texel) {
              const uint32_t tx = x * 4 + texel % 4;
              const uint32_t ty = y * 4 + texel / 4;
              if (tx < plan.level_width && ty < plan.level_height) {
                std::memcpy(slice_data + (size_t(ty) * plan.host_x + tx) * 2, &rg[texel], 2);
              }
            }
            continue;
          }
          UnpackTexel(info, signed_variant, block.data(),
                      out_row + size_t(x) * host_size);
        }
        if (use_row_scratch) {
          std::memcpy(row_dst, row_scratch, row_bytes);
        }
      }
    }
  }
  return true;
}

}  // namespace rex::graphics::native
