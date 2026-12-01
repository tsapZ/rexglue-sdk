#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/graphics/xenos.h>
#include <rex/system/xmemory.h>
#include <rex/ui/vulkan/device.h>
#include <rex/ui/vulkan/mem_alloc.h>
#include <rex/ui/vulkan/upload_buffer_pool.h>

#include "color_image.h"
#include "draw_input.h"

namespace rex::graphics::native {

struct IndexCacheKey {
  uint32_t guest_base = 0;
  uint32_t index_count = 0;
  xenos::IndexFormat format = xenos::IndexFormat::kInt16;
  xenos::Endian endianness = xenos::Endian::kNone;
  bool primitive_restart = false;
  uint32_t reset_index = 0;
  bool use_uint16 = false;
  auto operator<=>(const IndexCacheKey&) const = default;
};

struct IndexCacheKeyHash {
  size_t operator()(const IndexCacheKey& key) const noexcept {
    uint64_t h = uint64_t(key.guest_base) * 0x9E3779B97F4A7C15ull;
    h ^= uint64_t(key.index_count) * 0xBF58476D1CE4E5B9ull;
    h ^= (uint64_t(key.format) | (uint64_t(key.endianness) << 4) |
          (uint64_t(key.primitive_restart) << 8) | (uint64_t(key.use_uint16) << 9)) *
         0x94D049BB133111EBull;
    h ^= uint64_t(key.reset_index) * 0x517CC1B727220A95ull;
    return size_t(h ^ (h >> 32));
  }
};

struct CachedIndexUpload {
  VkBuffer src_buffer = VK_NULL_HANDLE;
  VkDeviceSize src_offset = 0;
  VkBuffer dst_buffer = VK_NULL_HANDLE;
  VkDeviceSize dst_offset = 0;
  VkDeviceSize size = 0;
};

// Device-local cache of decoded static DMA index buffers, page-invalidated via
// guest memory write watches.
class NativeIndexCache {
 public:
  using WatchRangeFn = std::function<void(uint32_t start, uint32_t length)>;

  NativeIndexCache(const ui::vulkan::VulkanDevice& device, VmaAllocator allocator,
                   memory::Memory& memory, const SubmissionClock& clock,
                   WatchRangeFn watch_range = {})
      : device_(device),
        allocator_(allocator),
        memory_(memory),
        clock_(clock),
        watch_range_(std::move(watch_range)) {}
  ~NativeIndexCache();
  NativeIndexCache(const NativeIndexCache&) = delete;
  NativeIndexCache& operator=(const NativeIndexCache&) = delete;

  bool Initialize(bool watch_pages);
  void Invalidate(uint32_t start, uint32_t length);
  void InvalidateAll();
  void ClearRecentInvalidations();

  static constexpr uint32_t kMinCachedIndices = 64;

  // Looks up a cached static index buffer without touching guest memory.
  bool Find(const IndexCacheKey& key, IndexBinding& binding_out);

  // Looks up or decodes+caches a static index buffer. Returns true with `binding`
  // populated on hit or queued upload (with `upload_out` filled on miss); returns
  // false when the range should be streamed transiently instead (too small,
  // recently invalidated, or cache full).
  bool GetOrCreate(const IndexCacheKey& key, std::span<const uint8_t> guest_bytes,
                   ui::vulkan::VulkanUploadBufferPool& uploads, IndexBinding& binding_out,
                   CachedIndexUpload& upload_out, bool& uploaded_out, bool skip_find = false);

 private:
  struct Chunk {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    VkDeviceSize used = 0;
    // Bytes of `used` that cached entries still hold.
    VkDeviceSize live = 0;
    // Its entries were dropped to recycle it; it is reset once its last draws retire.
    bool draining = false;
    uint64_t last_use_submission = 0;
  };
  struct Entry {
    size_t chunk_index = 0;
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceSize offset = 0;
    uint32_t guest_start = 0;
    uint32_t guest_length = 0;
    uint64_t last_use_submission = 0;
    VkDeviceSize size = 0;
  };
  using EntryMap = std::unordered_map<IndexCacheKey, Entry, IndexCacheKeyHash>;
  // Erases an entry, gives its bytes back to its chunk's live count and removes it from the
  // buckets. The buckets it was removed from are appended to dirty_buckets for page rebuilding.
  EntryMap::iterator EraseEntry(EntryMap::iterator it,
                                std::vector<uint32_t>* dirty_buckets = nullptr);
  // Drops the entries of the chunk with the least live data so it can be reused once retired.
  void DrainSparsestChunk();

  static constexpr uint32_t kBucketShift = 18;  // 256 KiB = 64 pages = 1 bitmap word
  static constexpr size_t kBucketCount = kPhysicalMemorySize >> kBucketShift;
  void AddEntryToBuckets(const IndexCacheKey& key, const Entry& entry);
  void RemoveEntryFromBuckets(const IndexCacheKey& key, const Entry& entry,
                              std::vector<uint32_t>* dirty_buckets);
  void RecomputeCachedPageWord(uint32_t bucket);

  static constexpr VkDeviceSize kChunkSize = 4 * 1024 * 1024;
  static constexpr size_t kMaxChunks = 8;

  bool AllocateInChunks(VkDeviceSize byte_size, size_t& chunk_index_out, VkBuffer& buffer_out,
                        VkDeviceSize& offset_out);
  void RebuildCachedPages();

  const ui::vulkan::VulkanDevice& device_;
  VmaAllocator allocator_;
  memory::Memory& memory_;
  const SubmissionClock& clock_;
  WatchRangeFn watch_range_;
  std::vector<Chunk> chunks_;
  EntryMap entries_;
  // Entries keyed by the 256 KiB guest-memory buckets their bytes cover, so invalidation only
  // visits the entries near a write.
  std::array<std::vector<const IndexCacheKey*>, kBucketCount> entry_buckets_;
  static constexpr size_t kFastCacheSize = 1024;
  struct FastCacheSlot {
    uint64_t epoch = 0;
    IndexCacheKey key{};
    Entry* entry = nullptr;
  };
  uint64_t fast_cache_epoch_ = 1;
  std::array<FastCacheSlot, kFastCacheSize> fast_cache_{};
  void InvalidateMru() { ++fast_cache_epoch_; }
  std::vector<uint64_t> cached_pages_;
  std::vector<uint64_t> scratch_pages_;
  std::vector<uint64_t> recent_invalidated_pages_;
};

}  // namespace rex::graphics::native
