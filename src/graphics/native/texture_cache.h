#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/graphics/pipeline/shader/spirv.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/register_file.h>
#include <rex/system/xmemory.h>
#include <rex/ui/vulkan/device.h>

#include <rex/graphics/util/copy_steps.h>

#include "color_image.h"
#include "draw_pass.h"
#include "texture_patches.h"

namespace rex::graphics::native {

// Guest physical bytes, or empty when the range is outside physical memory or
// not accessible.
inline std::span<const uint8_t> ReadGuestPhysical(memory::Memory& memory, uint32_t address,
                                                  size_t size) {
  if (!IsPhysicalRange(address, size) ||
      memory.GetPhysicalHeap()->QueryRangeAccess(address, address + uint32_t(size) - 1) ==
          memory::PageAccess::kNoAccess) {
    return {};
  }
  return {memory.TranslatePhysical(address), size};
}

// Decoded guest textures, GPU resolves and the samplers draws bind, plus the
// physical pages they cover so guest writes to them invalidate the entries.
class NativeTextureCache {
 public:
  struct CachedResolve : CachedImage {
    uint32_t dest_info;
    uint32_t dest_pitch;
    uint64_t version = 0;
    bool tiled_destination = false;
    uint32_t guest_start = 0;
    uint32_t guest_length = 0;
    ResolveRectangle last_rect{};
    uint32_t copy_dest_pitch = 0;
    xenos::Endian128 endian = xenos::Endian128::kNone;
    bool rgba8_readback_valid = false;
    bool resolution_scaled = true;
    bool is_depth = false;
    xenos::DepthRenderTargetFormat depth_format = xenos::DepthRenderTargetFormat::kD24S8;
    // Writes numbered up to this happened before the resolve; only later ones invalidate it.
    uint64_t arm_seq = 0;
  };
  static constexpr size_t kMaxResolvedImages = 256;
  // How many submissions an image no resolve uses any more, and a crop of one, stay for the next.
  static constexpr uint64_t kResolveImageKeepSubmissions = 120;

  using WatchRangeFn = std::function<void(uint32_t start, uint32_t length)>;
  using KeepAliveTextureFn = std::function<void(const std::shared_ptr<CachedTexture>&)>;
  using KeepAliveImageFn = std::function<void(const std::shared_ptr<ColorImage>&)>;

  NativeTextureCache(const ui::vulkan::VulkanDevice& device, VmaAllocator allocator,
                     memory::Memory& memory, const RegisterFile& regs,
                     const SubmissionClock& clock, uint32_t draw_resolution_scale_x,
                     uint32_t draw_resolution_scale_y, WatchRangeFn watch_range = {})
      : device_(device),
        allocator_(allocator),
        memory_(memory),
        regs_(regs),
        clock_(clock),
        draw_resolution_scale_x_(draw_resolution_scale_x),
        draw_resolution_scale_y_(draw_resolution_scale_y),
        watch_range_(std::move(watch_range)) {}
  ~NativeTextureCache();
  NativeTextureCache(const NativeTextureCache&) = delete;
  NativeTextureCache& operator=(const NativeTextureCache&) = delete;

  // watch_pages: track the cached pages, so invalidations can be widened to them.
  bool Initialize(bool watch_pages);
  // Clears the fallback textures and moves them to the shader-read layout once,
  // before any draw that may sample them.
  void RecordNullTextureInitialization(VkCommandBuffer commands);
  // Reads the textures and samplers a vertex or pixel shader binds.
  bool ReadTextures(const SpirvShader& shader, bool vertex, DrawInput& input,
                    ui::vulkan::VulkanUploadBufferPool* uploads = nullptr,
                    uint64_t submission = 0);

  void InvalidateTextures(uint32_t start, uint32_t length);
  void InvalidateResolvedTextures(uint32_t start, uint32_t length);
  // Clears only the raw-fetch slots backed by a cached texture or resolve that overlaps
  // [start, start + length), so a resolve change does not flush unrelated bindings.
  void InvalidateResolvedFetchEntries(uint32_t start, uint32_t length);
  // Clears the raw-fetch slots backed by `entry`, which is about to be erased.
  void InvalidateResolvedFetchEntry(const CachedResolve* entry);
  // Clears dependent fast-cache slots that copied `entry` or its guest range, so a resolve
  // re-published in place re-uploads the cube or crop it backs.
  void NotifyResolveUpdated(const CachedResolve* entry, uint32_t guest_start,
                            uint32_t guest_length);
  // Invalidates both caches in a single walk for sorted, coalesced write ranges.
  // Guest writes: `ranges` (sorted and coalesced) invalidate decoded textures; `writes` erase
  // the resolves they overlap that were armed before them.
  void InvalidateWrittenRanges(std::span<const PhysicalRange> ranges,
                               std::span<const SequencedRange> writes);
  // Drops every texture and resolve, keeping samplers. The caller has waited for the submissions
  // that may still read them.
  void InvalidateAll();
  // Once a second at a guest swap: frees the textures that weren't used for longest while the
  // cache takes more memory than its limits.
  void LimitMemory();
  // Once a frame: puts the textures finished patches made in the place of the guest's, and reads
  // the patched ones again after a RefreshTexturePatches.
  void UpdatePatchedTextures();
  void ClearSamplers();
  void PruneResolvedDependents();
  // An image for a resolve's destination, with undefined contents: one that an earlier resolve left
  // behind and nothing uses any more, or a new one. Null if it can't be made.
  std::shared_ptr<ColorImage> AcquireResolveImage(VkExtent2D extent, VkFormat format,
                                                  uint32_t array_layers, bool allow_storage);
  // Frees the images that have waited for another resolve too long. Once a frame.
  void TrimResolveImages();
  void RebuildCachedTexturePages();
  // Marks guest pages as holding cached resolve data.
  void MarkCachedPages(uint32_t start, uint32_t length);
  void set_view_purger(const DrawBindingsViewPurger* purger) { view_purger_ = purger; }
  // Where the decoded textures are counted for a report.
  void set_copy_steps(CopySteps* steps) { copy_steps_ = steps; }
  void set_keep_alive_texture(KeepAliveTextureFn fn) { keep_alive_texture_ = std::move(fn); }
  void set_keep_alive_image(KeepAliveImageFn fn) { keep_alive_image_ = std::move(fn); }
  // Lock-free atomic read of a 256 KiB block's GPU-resolved-page mask.
  uint64_t ResolvedPagesWord(uint32_t block) const {
    // Acquire pairs with the release in MarkCachedPages (AtomicSetPageRangeBits), so invalidation
    // widening on a guest thread never runs over a resolve it has seen published.
    return block < resolved_pages_.size()
               ? std::atomic_ref<uint64_t>(const_cast<uint64_t&>(resolved_pages_[block]))
                     .load(std::memory_order_acquire)
               : 0;
  }

  // The refresh test (util/refresh_test.h): a texture decoded from the game's memory, and the copy of all its levels, tightly packed
  // from offset 0 on, as they are decoded.
  struct RefreshTexture {
    GuestTextureKey key;
    std::shared_ptr<CachedTexture> texture;
    uint64_t bytes = 0;
    std::vector<VkBufferImageCopy> regions;
  };
  // The ones on the card that were used since submission `mark`. `skipped` counts the ones that can't be compared: replaced by a texture
  // patch, or where the card itself wrote (resolves).
  std::vector<RefreshTexture> RefreshTextures(uint64_t mark, uint32_t& skipped);
  // The levels as the game's memory has them now, in the order of the regions. False when it can't be read.
  bool DecodeForRefresh(const RefreshTexture& texture, std::vector<std::vector<uint8_t>>& levels);
  // False once a write of the game took it out of the cache.
  bool IsStillCached(const RefreshTexture& texture) const {
    const auto found = cached_textures_.find(texture.key);
    return found != cached_textures_.end() && found->second.texture == texture.texture;
  }

  std::unordered_map<uint32_t, CachedResolve>& resolved_images() {
    // The caller may add, replace or drop a resolve.
    ++binding_version_;
    return resolved_images_;
  }
  // Changes whenever the same shaders and fetch constants may be given other textures, views or
  // samplers than before. What ReadTextures returned stays right as long as this, the submission
  // (textures are kept alive per submission) and the sampler settings are the same.
  uint64_t binding_version() const { return binding_version_; }
  // Guest textures decoded since the previous call, for the statistics.
  struct DecodeStats {
    uint64_t count = 0;
    uint64_t ns = 0;
  };
  DecodeStats TakeDecodeStats() { return std::exchange(decode_stats_, {}); }
  // Physical front buffer address of the last presented resolve. Kept across
  // submissions so eviction cannot drop the image the presenter is showing.
  std::optional<uint32_t>& presented_resolve_address() { return presented_resolve_address_; }

 private:
  enum class InvalidationTarget { kTextures, kResolves, kBoth };
  void InvalidateRanges(std::span<const PhysicalRange> ranges, InvalidationTarget target);

  struct CachedSampler {
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t last_use_submission = 0;
    bool custom_border_color = false;
  };
  struct CachedTextureEntry {
    std::shared_ptr<CachedTexture> texture;
    uint64_t last_use_submission = 0;
  };
  static constexpr size_t kMaxSamplers = 256;
  static constexpr size_t kMaxCachedTextures = 8192;
  static constexpr size_t kMaxResolvedCubes = 64;
  static constexpr size_t kMaxResolvedCrops = 64;

  struct SlotSubresourceCache {
    xenos::xe_gpu_texture_fetch_t fetch{};
    TextureFormatInfo info{};
    uint32_t swizzle_signs = 0;
    uint32_t width_minus_1 = 0;
    uint32_t height_minus_1 = 0;
    uint32_t depth_minus_1 = 0;
    uint32_t base_page = 0;
    uint32_t mip_page = 0;
    uint32_t mip_min = 0;
    uint32_t mip_max = 0;
  };
  // ReadTextures' per-slot fetch decode, reused between calls (GPU worker thread only).
  std::array<SlotSubresourceCache, xenos::kTextureFetchConstantCount> slot_cache_scratch_{};

  // A resolved cube or crop assembled from one or more cached resolves, when the
  // cached image is already uploaded and can be sampled directly on later draws.
  struct ResolvedDependentInfo {
    CachedTextureEntry* cached_entry = nullptr;
    std::array<CachedResolve*, kTextureCubeArrayLayers> resolves{};
    uint8_t resolve_count = 0;
    uint32_t guest_start = 0;
    uint32_t guest_length = 0;
  };
  // The side entry of a kResolvedDependent raw-fetch slot. Only live dependents
  // are in dependent_fast_slots_, so resolve updates walk a handful of entries
  // instead of all 1024 raw slots.
  struct DependentFastSlot {
    uint16_t raw_slot = 0;
    uint8_t resolve_count = 0;
    CachedTextureEntry* cached_entry = nullptr;
    std::array<CachedResolve*, kTextureCubeArrayLayers> resolves{};
    RawFetchSlotGuestRanges guest_ranges{};
  };
  void InvalidateDependentFastSlotsForEntry(const CachedTextureEntry* entry);

  // signed_variant: the texels for signed components, for formats whose
  // unpacking depends on the sign.
  bool ReadTexture(const SlotSubresourceCache& slot_info, DrawTexture& texture, bool signed_variant,
                   ui::vulkan::VulkanUploadBufferPool* uploads = nullptr, uint64_t submission = 0,
                   CachedTextureEntry** cached_entry_out = nullptr,
                   CachedResolve** resolved_entry_out = nullptr,
                   ResolvedDependentInfo* dependent_out = nullptr);
  void InvalidateRawFetchEntries(std::span<const CachedTextureEntry* const> erased);
  CachedTexture* KeepTextureAlive(const std::shared_ptr<CachedTexture>& texture) const {
    if (texture && keep_alive_texture_ && texture->last_keepalive_submission != clock_.next) {
      keep_alive_texture_(texture);
    }
    return texture.get();
  }
  ColorImage* KeepImageAlive(const std::shared_ptr<ColorImage>& image) const {
    if (image && keep_alive_image_ && image->last_keepalive_submission() != clock_.next) {
      keep_alive_image_(image);
    }
    return image.get();
  }
  bool DecodeTextureLevels(const xenos::xe_gpu_texture_fetch_t& fetch,
                           const TextureFormatInfo& info,
                           const texture_util::TextureGuestLayout& layout, uint32_t address,
                           uint32_t mip_page, bool signed_variant, DrawTexture& texture,
                           ui::vulkan::VulkanUploadBufferPool* uploads = nullptr,
                           uint64_t submission = 0);
  // Logs, once for each reason, a texture whose memory a resolve wrote on the GPU only and that
  // can't use the resolved image: it is read from guest memory, which may not hold the picture.
  void NoteResolveNotSampled(const SlotSubresourceCache& slot_info, const DrawTexture& texture,
                             const CachedResolve& resolve);
  // Turns a copy of an unsigned texture into its view for signed components.
  bool MakeSignedView(DrawTexture& texture, VkFormat signed_format);
  // `format` is the host format of the guest format's unsigned or signed view (`is_signed`); the
  // answer is cached per guest format and view.
  bool IsLinearFilterable(xenos::TextureFormat guest_format, bool is_signed, VkFormat format);
  VkSampler GetSampler(const DrawSampler& key, uint64_t** last_use_out = nullptr);
  bool InitializeNullTextures();
  void DestroyNullTextures();
  template <typename EntryMap, typename Key, typename OnCreated>
  std::shared_ptr<CachedTexture> GetOrCreateCachedTexture(EntryMap& cache, size_t max_entries,
                                                          const Key& key,
                                                          const VkImageCreateInfo& image_info,
                                                          OnCreated&& on_created, bool& failed,
                                                          CachedTextureEntry** entry_out = nullptr);

  // An image for a cached texture, without texels; null if it can't be made.
  std::shared_ptr<CachedTexture> CreateCachedTexture(const VkImageCreateInfo& image_info);
  // Called with a texture whose guest data was just read into `entry`. If a patch is registered for
  // it, true with `entry` holding the texture the patch made for the same data a moment ago, else
  // the patch is queued.
  bool ApplyKnownPatch(const xenos::xe_gpu_texture_fetch_t& fetch, const GuestTextureKey& key,
                       const texture_util::TextureGuestLayout& layout, CachedTextureEntry& entry);

  static constexpr uint32_t kBucketShift = 18;  // 256 KiB = 64 pages = 1 bitmap word
  static constexpr size_t kBucketCount = kPhysicalMemorySize >> kBucketShift;

  void AddTextureToBuckets(const GuestTextureKey& key, const CachedTexture& texture);
  void RemoveTextureFromBuckets(const GuestTextureKey& key, const CachedTexture& texture,
                                std::vector<uint32_t>* dirty_buckets = nullptr);
  // Refills texture_evictions_ with one scan when it is empty for the least recently used
  // batches of entries that can be evicted.
  void SelectTextureEvictions();
  // Erases up to `count` entries the scan selected, skipping the ones used since.
  void EvictTextures(size_t count);
  // Erases these entries of the map (`entries` are theirs) and everything that points to them.
  void EraseTextures(std::span<const GuestTextureKey> victims,
                     std::span<const CachedTextureEntry* const> entries);
  void RecomputeTexturePageWord(uint32_t block);
  void RecomputeResolvedPages();

  const ui::vulkan::VulkanDevice& device_;
  VmaAllocator allocator_;
  memory::Memory& memory_;
  const RegisterFile& regs_;
  const SubmissionClock& clock_;
  uint32_t draw_resolution_scale_x_;
  uint32_t draw_resolution_scale_y_;
  WatchRangeFn watch_range_;
  // 1x1 zero-cleared cube-compatible image shared by the 2D array and cube
  // fallback views bound for fetch constants that cannot produce texels.
  VkImage null_texture_image_ = VK_NULL_HANDLE;
  VkDeviceMemory null_texture_memory_ = VK_NULL_HANDLE;
  VkImageView null_texture_2d_view_ = VK_NULL_HANDLE;
  VkImageView null_texture_cube_view_ = VK_NULL_HANDLE;
  VkImage null_texture_3d_image_ = VK_NULL_HANDLE;
  VkDeviceMemory null_texture_3d_memory_ = VK_NULL_HANDLE;
  VkImageView null_texture_3d_view_ = VK_NULL_HANDLE;
  bool null_textures_initialized_ = false;
  // Indexed by guest format * 2 + signed view.
  std::array<int8_t, 128> linear_filterable_ = [] {
    std::array<int8_t, 128> a{};
    a.fill(-1);
    return a;
  }();
  uint32_t custom_border_color_samplers_ = 0;
  // The reasons NoteResolveNotSampled has logged.
  uint32_t resolve_not_sampled_noted_ = 0;
  std::unordered_map<uint32_t, CachedResolve> resolved_images_;
  // Every image made for a resolve. Games put several targets of a frame into the same guest memory
  // one after the other, so each drops the one before it, and the next frame needs the same images
  // again (Imaginators: 30 a frame, seven of them as large as the screen). An image only the pool
  // holds is free: resolves, recorded commands and submissions in flight hold their own pointers.
  struct PooledResolveImage {
    std::shared_ptr<ColorImage> image;
    bool allow_storage = false;
    uint64_t last_use_submission = 0;
  };
  std::vector<PooledResolveImage> resolve_image_pool_;
  // Entries a scan selected to evict, least recently used last. Entries are rechecked when
  // evicted, since a selected entry may have been used or dropped in the meantime.
  std::vector<GuestTextureKey> texture_evictions_;
  // clock_.retired when texture_evictions_ was filled: its victims were last used at or before it.
  uint64_t texture_evictions_retired_ = 0;
  // The submission that was the next one at each of LimitMemory's checks within the lifetime of an
  // unused texture.
  struct MemoryCheck {
    std::chrono::steady_clock::time_point time;
    uint64_t next_submission = 0;
  };
  std::deque<MemoryCheck> memory_checks_;
  std::chrono::steady_clock::time_point memory_logged_at_{};
  uint64_t memory_logged_ = 0;
  uint64_t memory_freed_ = 0;
  size_t memory_freed_textures_ = 0;
  std::optional<uint32_t> presented_resolve_address_;
  std::unordered_map<DrawSampler, CachedSampler, DrawSamplerHash> samplers_;
  std::unordered_map<GuestTextureKey, CachedTextureEntry, GuestTextureKeyHash> cached_textures_;
  std::unordered_map<ResolvedCubeKey, CachedTextureEntry, ResolvedCubeKeyHash> resolved_cubes_;
  std::unordered_map<ResolvedCropKey, CachedTextureEntry, ResolvedCropKeyHash> resolved_crops_;
  std::array<std::vector<const GuestTextureKey*>, kBucketCount> texture_buckets_;
  // The textures made by patches. They outlive their entries in cached_textures_ for a moment: a
  // guest write beside a texture drops its entry, and the same data read again needs no new patch.
  std::unordered_map<GuestTextureKey, std::shared_ptr<CachedTexture>, GuestTextureKeyHash>
      patched_textures_;
  static constexpr uint64_t kPatchedTextureKeepSubmissions = 300;
  uint32_t patch_generation_ = 0;
  uint32_t patches_applied_ = 0;
  // Last, so its threads end before anything else here goes.
  TexturePatchWorkers patch_workers_;
  // Fixed-size bitsets; resolved_pages_ is read atomically from guest threads (ResolvedPagesWord).
  std::vector<uint64_t> cached_only_pages_;
  std::vector<uint64_t> resolved_pages_;
  std::vector<uint64_t> scratch_resolved_pages_;
  std::vector<uint8_t> decode_row_scratch_;
  DecodeStats decode_stats_;
  CopySteps* copy_steps_ = nullptr;
  static constexpr size_t kSamplerFastCacheSize = 32;
  struct SamplerFastSlot {
    uint64_t epoch = 0;
    DrawSampler key{};
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t* last_use = nullptr;
  };
  static constexpr size_t kRawSamplerCacheSize = 512;
  struct RawSamplerCacheEntry {
    uint64_t epoch = 0;
    std::array<uint32_t, 6> dwords{};
    uint32_t overrides = 0;
    int32_t aniso_override = 0;
    VkSampler sampler = VK_NULL_HANDLE;
    uint64_t* last_use = nullptr;
  };
  static constexpr size_t kRawFetchCacheSize = 1024;
  struct RawFetchCacheEntry {
    uint64_t epoch = 0;
    std::array<uint32_t, 6> dwords{};
    uint8_t binding_dimension = 0;
    bool binding_signed = false;
    bool signed_variant = false;
    RawFetchKind kind = RawFetchKind::kCached;
    // Guest memory this slot's texture or resolve is backed by.
    RawFetchSlotGuestRanges guest_ranges{};
    uint32_t swizzle_signs = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t array_layers = 1;
    uint32_t level_count = 1;
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool mutable_format = false;
    VkImageViewType view_type = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    uint32_t host_swizzle = 0;
    VkComponentMapping swizzle{};
    CachedTextureEntry* cached_entry = nullptr;
    CachedResolve* resolved_entry = nullptr;
    VkImageView cached_view = VK_NULL_HANDLE;
    VkImageView fallback_view = VK_NULL_HANDLE;
    bool resolution_scaled = false;
    // Index into dependent_fast_slots_ for a kResolvedDependent slot; fits in the
    // struct's existing trailing padding, so the raw cache keeps its old size.
    uint16_t dependent_slot = kNoDependentSlot;
  };
  uint64_t cache_epoch_ = 1;
  uint64_t sampler_epoch_ = 1;
  uint64_t binding_version_ = 1;
  std::array<SamplerFastSlot, kSamplerFastCacheSize> sampler_fast_cache_{};
  std::array<RawSamplerCacheEntry, kRawSamplerCacheSize> raw_sampler_cache_{};
  std::array<RawFetchCacheEntry, kRawFetchCacheSize> raw_fetch_cache_{};
  // Side entries for the raw-fetch slots of kind kResolvedDependent (resolved
  // cubes and crops), kept out of the raw cache so it stays compact.
  std::vector<DependentFastSlot> dependent_fast_slots_;
  KeepAliveTextureFn keep_alive_texture_;
  KeepAliveImageFn keep_alive_image_;
  const DrawBindingsViewPurger* view_purger_ = nullptr;
};

}  // namespace rex::graphics::native
