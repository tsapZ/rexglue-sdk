#include "index_cache.h"

#include <algorithm>
#include <cstring>

#include <rex/math.h>
#include <rex/ui/vulkan/util.h>

#include "draw_pass.h"

namespace rex::graphics::native {

NativeIndexCache::~NativeIndexCache() {
  entries_.clear();
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  for (const auto& chunk : chunks_) {
    if (chunk.allocation != VK_NULL_HANDLE) {
      vmaDestroyBuffer(allocator_, chunk.buffer, chunk.allocation);
    } else {
      vk.vkDestroyBuffer(device, chunk.buffer, nullptr);
      vk.vkFreeMemory(device, chunk.memory, nullptr);
    }
  }
  chunks_.clear();
}

bool NativeIndexCache::Initialize(bool watch_pages) {
  if (watch_pages) {
    const size_t words = (kSharedVertexPageCount + 63) / 64;
    cached_pages_.assign(words, 0);
    scratch_pages_.assign(words, 0);
    recent_invalidated_pages_.assign(words, 0);
  }
  return true;
}

NativeIndexCache::EntryMap::iterator NativeIndexCache::EraseEntry(
    EntryMap::iterator it, std::vector<uint32_t>* dirty_buckets) {
  if (it->second.chunk_index < chunks_.size()) {
    auto& chunk = chunks_[it->second.chunk_index];
    chunk.live -= std::min(chunk.live, it->second.size);
  }
  RemoveEntryFromBuckets(it->first, it->second, dirty_buckets);
  return entries_.erase(it);
}

void NativeIndexCache::AddEntryToBuckets(const IndexCacheKey& key, const Entry& entry) {
  if (!entry.guest_length || entry.guest_start >= kPhysicalMemorySize) {
    return;
  }
  const uint32_t clamped = std::min(entry.guest_length, kPhysicalMemorySize - entry.guest_start);
  const uint32_t first = entry.guest_start >> kBucketShift;
  const uint32_t last = (entry.guest_start + clamped - 1) >> kBucketShift;
  for (uint32_t bucket = first; bucket <= last; ++bucket) {
    entry_buckets_[bucket].push_back(&key);
  }
}

void NativeIndexCache::RemoveEntryFromBuckets(const IndexCacheKey& key, const Entry& entry,
                                              std::vector<uint32_t>* dirty_buckets) {
  if (!entry.guest_length || entry.guest_start >= kPhysicalMemorySize) {
    return;
  }
  const uint32_t clamped = std::min(entry.guest_length, kPhysicalMemorySize - entry.guest_start);
  const uint32_t first = entry.guest_start >> kBucketShift;
  const uint32_t last = (entry.guest_start + clamped - 1) >> kBucketShift;
  for (uint32_t bucket = first; bucket <= last; ++bucket) {
    auto& entries = entry_buckets_[bucket];
    for (size_t i = 0; i < entries.size(); ++i) {
      if (entries[i] == &key) {
        entries[i] = entries.back();
        entries.pop_back();
        if (dirty_buckets) {
          dirty_buckets->push_back(bucket);
        }
        break;
      }
    }
  }
}

void NativeIndexCache::DrainSparsestChunk() {
  std::vector<IndexChunkUse> uses;
  uses.reserve(chunks_.size());
  for (const auto& chunk : chunks_) {
    uses.push_back({chunk.used, chunk.live, chunk.draining});
  }
  const auto victim = PickIndexChunkToDrain(uses);
  if (!victim) {
    return;
  }
  bool erased = false;
  for (auto it = entries_.begin(); it != entries_.end();) {
    if (it->second.chunk_index == *victim) {
      it = EraseEntry(it);
      erased = true;
    } else {
      ++it;
    }
  }
  if (erased) {
    InvalidateMru();
    RebuildCachedPages();
  }
  chunks_[*victim].draining = true;
}

void NativeIndexCache::InvalidateAll() {
  InvalidateMru();
  entries_.clear();
  for (auto& bucket : entry_buckets_) {
    bucket.clear();
  }
  for (auto& chunk : chunks_) {
    chunk.live = 0;
    // A chunk that queued or in-flight draws still read keeps its contents; new indices go
    // after them, and the chunk is recycled once its submission retires.
    if (chunk.last_use_submission <= clock_.retired) {
      chunk.used = 0;
    }
  }
  for (auto& w : cached_pages_) {
    std::atomic_ref<uint64_t>(w).store(0, std::memory_order_relaxed);
  }
  std::fill(recent_invalidated_pages_.begin(), recent_invalidated_pages_.end(), 0);
}

void NativeIndexCache::ClearRecentInvalidations() {
  std::fill(recent_invalidated_pages_.begin(), recent_invalidated_pages_.end(), 0);
}

void NativeIndexCache::RebuildCachedPages() {
  if (cached_pages_.empty()) {
    return;
  }
  std::fill(scratch_pages_.begin(), scratch_pages_.end(), 0);
  for (const auto& [key, entry] : entries_) {
    const auto [first, count] = GetPhysicalPageRange(entry.guest_start, entry.guest_length);
    SetPageRangeBits(scratch_pages_, first, count);
  }
  for (size_t i = 0; i < cached_pages_.size(); ++i) {
    std::atomic_ref<uint64_t>(cached_pages_[i]).store(scratch_pages_[i], std::memory_order_relaxed);
  }
}

void NativeIndexCache::RecomputeCachedPageWord(uint32_t bucket) {
  if (bucket >= cached_pages_.size()) {
    return;
  }
  const uint32_t block_page_base = bucket << 6;
  uint64_t mask = 0;
  for (const IndexCacheKey* key : entry_buckets_[bucket]) {
    const auto it = entries_.find(*key);
    if (it == entries_.end()) {
      continue;
    }
    const auto [first, count] =
        GetPhysicalPageRange(it->second.guest_start, it->second.guest_length);
    if (!count) {
      continue;
    }
    const uint32_t end_page = first + count;
    const uint32_t lo = std::max(first, block_page_base);
    const uint32_t hi = std::min(end_page, block_page_base + 64u);
    if (lo >= hi) {
      continue;
    }
    const uint32_t bit = lo - block_page_base;
    const uint32_t bits = hi - lo;
    mask |= (bits == 64 ? ~uint64_t(0) : ((uint64_t(1) << bits) - 1)) << bit;
  }
  std::atomic_ref<uint64_t>(cached_pages_[bucket]).store(mask, std::memory_order_relaxed);
}

void NativeIndexCache::Invalidate(uint32_t start, uint32_t length) {
  const auto [first_page, page_count] = GetPhysicalPageRange(start, length);
  if (!recent_invalidated_pages_.empty()) {
    SetPageRangeBits(recent_invalidated_pages_, first_page, page_count);
  }
  if (!cached_pages_.empty() && !AtomicHasAnyPageBitSet(cached_pages_, first_page, page_count)) {
    return;
  }
  std::vector<const IndexCacheKey*> victims;
  if (length && start < kPhysicalMemorySize) {
    const uint32_t clamped = std::min(length, kPhysicalMemorySize - start);
    const uint32_t first_bucket = start >> kBucketShift;
    const uint32_t last_bucket = (start + clamped - 1) >> kBucketShift;
    for (uint32_t bucket = first_bucket; bucket <= last_bucket; ++bucket) {
      if (!cached_pages_.empty()) {
        if (bucket >= cached_pages_.size() ||
            std::atomic_ref<uint64_t>(const_cast<uint64_t&>(cached_pages_[bucket]))
                    .load(std::memory_order_relaxed) == 0) {
          continue;
        }
      }
      for (const IndexCacheKey* key : entry_buckets_[bucket]) {
        const auto it = entries_.find(*key);
        if (it == entries_.end()) {
          continue;
        }
        if (RangesOverlap(start, length, it->second.guest_start, it->second.guest_length)) {
          victims.push_back(key);
        }
      }
    }
  }
  if (victims.empty()) {
    return;
  }
  std::sort(victims.begin(), victims.end(), std::less<const IndexCacheKey*>{});
  victims.erase(std::unique(victims.begin(), victims.end()), victims.end());
  std::vector<uint32_t> dirty_buckets;
  for (const IndexCacheKey* key : victims) {
    const auto it = entries_.find(*key);
    if (it != entries_.end()) {
      EraseEntry(it, &dirty_buckets);
    }
  }
  InvalidateMru();
  if (!cached_pages_.empty()) {
    std::sort(dirty_buckets.begin(), dirty_buckets.end());
    dirty_buckets.erase(std::unique(dirty_buckets.begin(), dirty_buckets.end()),
                        dirty_buckets.end());
    for (uint32_t bucket : dirty_buckets) {
      RecomputeCachedPageWord(bucket);
    }
  }
}

bool NativeIndexCache::AllocateInChunks(VkDeviceSize byte_size, size_t& chunk_index_out,
                                        VkBuffer& buffer_out, VkDeviceSize& offset_out) {
  const VkDeviceSize aligned_size = rex::align(byte_size, VkDeviceSize(4));
  for (size_t i = 0; i < chunks_.size(); ++i) {
    auto& chunk = chunks_[i];
    if (chunk.last_use_submission <= clock_.retired && !chunk.live) {
      // Nothing cached and nothing in flight reads it: start over.
      chunk.used = 0;
      chunk.draining = false;
    }
    if (chunk.draining) {
      continue;
    }
    if (chunk.size - chunk.used >= aligned_size) {
      chunk_index_out = i;
      buffer_out = chunk.buffer;
      offset_out = chunk.used;
      chunk.used += aligned_size;
      chunk.live += aligned_size;
      chunk.last_use_submission = clock_.next;
      return true;
    }
  }
  if (chunks_.size() < kMaxChunks) {
    Chunk chunk{};
    chunk.size = std::max(kChunkSize, aligned_size);
    VkBufferCreateInfo info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = chunk.size;
    info.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bool created = false;
    if (allocator_ != VK_NULL_HANDLE) {
      VmaAllocationCreateInfo alloc_info{};
      alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
      created = vmaCreateBuffer(allocator_, &info, &alloc_info, &chunk.buffer, &chunk.allocation,
                                nullptr) == VK_SUCCESS;
    } else {
      created = ui::vulkan::util::CreateDedicatedAllocationBuffer(
          &device_, chunk.size, info.usage, ui::vulkan::util::MemoryPurpose::kDeviceLocal,
          chunk.buffer, chunk.memory);
    }
    if (!created) {
      return false;
    }
    chunk.used = aligned_size;
    chunk.live = aligned_size;
    chunk.last_use_submission = clock_.next;
    chunk_index_out = chunks_.size();
    buffer_out = chunk.buffer;
    offset_out = 0;
    chunks_.push_back(chunk);
    return true;
  }
  // Recycle a retired chunk if all chunks are full and one is no longer in flight.
  for (size_t i = 0; i < chunks_.size(); ++i) {
    auto& chunk = chunks_[i];
    if (chunk.last_use_submission <= clock_.retired && chunk.size >= aligned_size) {
      bool erased = false;
      for (auto it = entries_.begin(); it != entries_.end();) {
        if (it->second.chunk_index == i) {
          it = EraseEntry(it);
          erased = true;
        } else {
          ++it;
        }
      }
      if (erased) {
        InvalidateMru();
        RebuildCachedPages();
      }
      chunk.used = aligned_size;
      chunk.live = aligned_size;
      chunk.draining = false;
      chunk.last_use_submission = clock_.next;
      chunk_index_out = i;
      buffer_out = chunk.buffer;
      offset_out = 0;
      return true;
    }
  }
  // Every chunk is in use: hot entries keep bumping their chunk's last use, so a chunk with
  // mostly dead space would never retire. Recycle the sparsest one; this index buffer streams
  // through the upload pool this time.
  DrainSparsestChunk();
  return false;
}

bool NativeIndexCache::Find(const IndexCacheKey& key, IndexBinding& binding_out) {
  if (key.index_count < kMinCachedIndices || entries_.empty()) {
    return false;
  }
  const size_t idx = IndexCacheKeyHash{}(key) & (kFastCacheSize - 1);
  auto& slot = fast_cache_[idx];
  if (slot.epoch == fast_cache_epoch_ && slot.key == key) {
    Entry* entry = slot.entry;
    entry->last_use_submission = clock_.next;
    chunks_[entry->chunk_index].last_use_submission = clock_.next;
    binding_out = {true, entry->buffer, entry->offset,
                   key.use_uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32, key.index_count};
    return true;
  }
  if (!cached_pages_.empty()) {
    const uint32_t first_page = key.guest_base >> 12;
    const uint32_t word = first_page >> 6;
    if (word >= cached_pages_.size() ||
        (cached_pages_[word] & (UINT64_C(1) << (first_page & 63))) == 0) {
      return false;
    }
  }
  if (auto found = entries_.find(key); found != entries_.end()) {
    slot = {fast_cache_epoch_, key, &found->second};
    found->second.last_use_submission = clock_.next;
    chunks_[found->second.chunk_index].last_use_submission = clock_.next;
    binding_out = {true, found->second.buffer, found->second.offset,
                   key.use_uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32, key.index_count};
    return true;
  }
  return false;
}

bool NativeIndexCache::GetOrCreate(const IndexCacheKey& key, std::span<const uint8_t> guest_bytes,
                                   ui::vulkan::VulkanUploadBufferPool& uploads,
                                   IndexBinding& binding_out, CachedIndexUpload& upload_out,
                                   bool& uploaded_out, bool skip_find) {
  uploaded_out = false;
  if (!skip_find && Find(key, binding_out)) {
    return true;
  }
  if (cached_pages_.empty() || key.index_count < kMinCachedIndices || guest_bytes.empty()) {
    return false;
  }
  const uint32_t guest_length = uint32_t(guest_bytes.size());
  const auto [first_page, page_count] = GetPhysicalPageRange(key.guest_base, guest_length);
  if (HasAnyPageBitSet(recent_invalidated_pages_, first_page, page_count)) {
    return false;
  }
  const VkDeviceSize host_stride = key.use_uint16 ? sizeof(uint16_t) : sizeof(uint32_t);
  const VkDeviceSize host_bytes = VkDeviceSize(key.index_count) * host_stride;
  if (host_bytes > kDrawUploadPageSize) {
    return false;
  }
  VkBuffer src_buffer = VK_NULL_HANDLE;
  VkDeviceSize src_offset = 0;
  uint8_t* staging = uploads.Request(clock_.next, host_bytes, 4, src_buffer, src_offset);
  if (!staging) {
    return false;
  }
  size_t chunk_index = 0;
  VkBuffer dst_buffer = VK_NULL_HANDLE;
  VkDeviceSize dst_offset = 0;
  if (!AllocateInChunks(host_bytes, chunk_index, dst_buffer, dst_offset)) {
    return false;
  }
  if (watch_range_) {
    watch_range_(key.guest_base, guest_length);
  } else {
    memory_.EnablePhysicalMemoryAccessCallbacks(key.guest_base, guest_length, true, false);
  }
  if (key.use_uint16) {
    DecodeDmaIndices16(guest_bytes, key.endianness, reinterpret_cast<uint16_t*>(staging),
                       key.index_count);
  } else {
    DecodeDmaIndices32(guest_bytes, key.format, key.endianness,
                       reinterpret_cast<uint32_t*>(staging), key.index_count, key.primitive_restart,
                       key.reset_index);
  }
  AtomicSetPageRangeBits(cached_pages_, first_page, page_count);
  const VkDeviceSize entry_size = rex::align(host_bytes, VkDeviceSize(4));
  auto [inserted, is_new] =
      entries_.emplace(key, Entry{chunk_index, dst_buffer, dst_offset, key.guest_base,
                                  guest_length, clock_.next, entry_size});
  if (!is_new) {
    // Replaced: the old bytes are dead, the new allocation is live (counted when allocated). The
    // key fixes the guest range, so the entry is already in the right buckets.
    chunks_[inserted->second.chunk_index].live -=
        std::min(chunks_[inserted->second.chunk_index].live, inserted->second.size);
    inserted->second =
        Entry{chunk_index, dst_buffer, dst_offset, key.guest_base, guest_length, clock_.next,
              entry_size};
  } else {
    AddEntryToBuckets(inserted->first, inserted->second);
  }
  fast_cache_[IndexCacheKeyHash{}(key) & (kFastCacheSize - 1)] = {fast_cache_epoch_, key,
                                                                  &inserted->second};
  binding_out = {true, dst_buffer, dst_offset,
                 key.use_uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32, key.index_count};
  upload_out = {src_buffer, src_offset, dst_buffer, dst_offset, host_bytes};
  uploaded_out = true;
  return true;
}

}  // namespace rex::graphics::native
