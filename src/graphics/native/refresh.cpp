// The refresh test of a problem report (util/refresh_test.h) for this renderer, which has caches of its own: the vertex pages on the card
// and the textures, decoded here on the CPU, are copied back and compared with what the game's memory holds now.
#include <algorithm>
#include <cstring>

#include <fmt/format.h>

#include <rex/graphics/util/refresh_test.h>
#include <rex/logging.h>
#include <rex/ui/vulkan/util.h>

#include "command_processor.h"
#include "host_helpers.h"

namespace rex::graphics::native {

namespace {
constexpr uint64_t kBatch = 64ull << 20;
constexpr uint64_t kMostBytes = 768ull << 20;  // of textures
}  // namespace

std::vector<NativeTextureCache::RefreshTexture> NativeTextureCache::RefreshTextures(uint64_t mark, uint32_t& skipped) {
  const auto resolved = [&](uint32_t start, uint32_t length) {
    if (!length) return false;
    const auto [first, count] = GetPhysicalPageRange(start, length);
    for (uint32_t page = first; page < first + count; ++page) {
      if (ResolvedPagesWord(page >> 6) >> (page & 63) & 1) return true;
    }
    return false;
  };
  std::vector<RefreshTexture> textures;
  for (const auto& [key, entry] : cached_textures_) {
    const std::shared_ptr<CachedTexture>& cached = entry.texture;
    if (!cached || !cached->uploaded || entry.last_use_submission < mark) continue;
    const TextureFormatInfo info = GetTextureFormatInfo(key.format);
    if (cached->patched || cached->patched_levels || resolved(cached->base_start, cached->base_length) ||
        resolved(cached->mip_start, cached->mip_length)) {
      ++skipped;
      continue;
    }
    RefreshTexture texture{key, cached, 0, {}};
    const bool is_3d = key.dimension == xenos::DataDimension::k3D;
    // Without a base level in memory level 0 of the image is empty and never sampled.
    for (uint32_t level = key.base_page ? 0 : 1; level < cached->level_count; ++level) {
      const VkExtent3D extent{std::max(1u, key.width >> level), std::max(1u, key.height >> level),
                              is_3d ? std::max(1u, key.depth >> level) : 1};
      const uint32_t block = info.decompresses_blocks() ? 1 : info.block_width;
      texture.bytes = rex::align(texture.bytes, uint64_t(16));
      VkBufferImageCopy& region = texture.regions.emplace_back();
      region.bufferOffset = texture.bytes;
      region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, is_3d ? 1 : key.array_layers};
      region.imageExtent = extent;
      texture.bytes += uint64_t((extent.width + block - 1) / block) * ((extent.height + block - 1) / block) *
                       info.host_block_size() * (is_3d ? extent.depth : key.array_layers);
    }
    if (!texture.regions.empty()) textures.push_back(std::move(texture));
  }
  return textures;
}

bool NativeTextureCache::DecodeForRefresh(const RefreshTexture& texture, std::vector<std::vector<uint8_t>>& levels) {
  const GuestTextureKey& key = texture.key;
  const bool is_3d = key.dimension == xenos::DataDimension::k3D;
  xenos::xe_gpu_texture_fetch_t fetch{};  // what the decoder reads of it
  fetch.format = key.format;
  fetch.dimension = key.dimension;
  fetch.endianness = key.endianness;
  fetch.tiled = key.tiled;
  fetch.packed_mips = key.packed_mips;
  fetch.pitch = key.pitch;
  const auto layout = texture_util::GetGuestTextureLayout(key.dimension, key.pitch, key.width, key.height,
                                                          is_3d ? key.depth : key.array_layers, key.tiled, key.format,
                                                          key.packed_mips, key.base_page != 0, key.mip_max);
  if (layout.max_level + 1 != texture.texture->level_count) return false;
  DrawTexture decoded;
  decoded.width = key.width;
  decoded.height = key.height;
  decoded.depth = key.depth;
  decoded.array_layers = key.array_layers;
  decoded.first_level = key.base_page ? 0 : 1;
  if (!DecodeTextureLevels(fetch, GetTextureFormatInfo(key.format), layout, key.base_page << 12, key.mip_page, key.is_signed, decoded)) {
    return false;
  }
  levels = std::move(decoded.levels);
  return levels.size() == texture.regions.size();
}

bool NativeCommandProcessor::RefreshCopy(uint64_t bytes, const std::function<void(VkBuffer)>& record,
                                         const std::function<void(const uint8_t*)>& read) {
  // As ReadBackMemexport does it.
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint32_t memory_type = UINT32_MAX;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(vulkan_device_, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                                         ui::vulkan::util::MemoryPurpose::kReadback, buffer, memory, &memory_type)) {
    return false;
  }
  const auto release = [&] {
    vk.vkDestroyBuffer(device, buffer, nullptr);
    vk.vkFreeMemory(device, memory, nullptr);
  };
  if (!BeginCommands()) {
    release();
    return false;
  }
  RecordPending();
  VkMemoryBarrier before{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  before.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
  before.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &before, 0, nullptr,
                          0, nullptr);
  record(buffer);
  VkBufferMemoryBarrier after{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  after.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  after.srcQueueFamilyIndex = after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  after.buffer = buffer;
  after.size = VK_WHOLE_SIZE;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &after, 0,
                          nullptr);
  if (!SubmitCommands()) {
    release();
    return false;
  }
  if (!RetireAllSubmissions()) {
    readback_retire_failed_ = true;
    AbandonRecording();
    release();
    return false;
  }
  void* mapped = nullptr;
  const bool ok = vk.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS;
  if (ok) {
    if (!(vulkan_device_->memory_types().host_coherent & (UINT32_C(1) << memory_type))) {
      const VkMappedMemoryRange whole{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory, 0, VK_WHOLE_SIZE};
      vk.vkInvalidateMappedMemoryRanges(device, 1, &whole);
    }
    read(static_cast<const uint8_t*>(mapped));
  }
  release();
  return ok;
}

void NativeCommandProcessor::RefreshCompareVertices(const std::vector<RefreshRange>& buffers, RefreshResult& result) {
  if (!shared_vertex_) return;
  std::vector<RefreshRange> ranges;
  std::vector<uint32_t> pages;
  for (const RefreshRange& range : buffers) {
    if (range.kind != RefreshRange::kVertices || !range.size || !IsPhysicalRange(range.address, range.size)) continue;
    ranges.push_back(range);
    const auto [first, count] = GetPhysicalPageRange(range.address, range.size);
    for (uint32_t page = first; page < first + count; ++page) pages.push_back(page);
  }
  result.buffers = uint32_t(ranges.size());
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  std::erase_if(pages, [&](uint32_t page) {
    return !shared_vertex_->ArePagesValid(page << 12, 4096) || memexport_gpu_newer_.Overlaps(page << 12, 4096) ||
           (!memexport_pages_.empty() && (memexport_pages_[page >> 6] >> (page & 63) & 1));
  });
  RefreshPages old;
  for (size_t from = 0; from < pages.size(); from += kBatch >> 12) {
    const size_t count = std::min<size_t>(pages.size() - from, kBatch >> 12);
    std::vector<VkBufferCopy> copies;
    for (size_t i = 0; i < count; ++i) {
      const VkDeviceSize address = VkDeviceSize(pages[from + i]) << 12;
      if (!copies.empty() && copies.back().srcOffset + copies.back().size == address) {
        copies.back().size += 4096;
      } else {
        copies.push_back({address, VkDeviceSize(i) << 12, 4096});
      }
    }
    if (!RefreshCopy(
            uint64_t(count) << 12,
            [&](VkBuffer buffer) {
              vulkan_device_->functions().vkCmdCopyBuffer(command_buffer_, shared_vertex_->buffer(), buffer, uint32_t(copies.size()),
                                                          copies.data());
            },
            [&](const uint8_t* card) {
              std::vector<uint32_t> differing;
              for (size_t i = 0; i < count; ++i) {
                const uint32_t address = pages[from + i] << 12;
                const auto now = ReadPhysical(address, 4096);
                if (!now.empty() && old.Compare(address, card + (i << 12), now.data())) differing.push_back(address);
              }
              // The game writing it this moment is no old data: such a write is told before it happens.
              DrainMemoryInvalidations();
              for (const uint32_t address : differing) {
                if (!shared_vertex_->ArePagesValid(address, 4096)) old.Drop(address);
              }
            })) {
      break;
    }
  }
  old.Name(ranges, result);
}

void NativeCommandProcessor::RefreshCompareTextures(uint64_t mark, RefreshResult& result) {
  std::vector<NativeTextureCache::RefreshTexture> textures = texture_cache_->RefreshTextures(mark, result.skipped);
  const auto& vk = vulkan_device_->functions();
  uint64_t total = 0;
  for (size_t from = 0; from < textures.size();) {
    std::vector<uint64_t> offsets;
    uint64_t bytes = 0;
    size_t to = from;
    for (; to < textures.size(); ++to) {
      const uint64_t size = rex::align(textures[to].bytes, uint64_t(16));
      if (!offsets.empty() && bytes + size > kBatch) break;
      offsets.push_back(bytes);
      bytes += size;
    }
    total += bytes;
    if (total > kMostBytes) {
      result.skipped += uint32_t(textures.size() - from);
      break;
    }
    const auto record = [&](VkBuffer buffer) {
      std::vector<VkImageMemoryBarrier> barriers;
      for (size_t i = from; i < to; ++i) {
        VkImageMemoryBarrier& barrier = barriers.emplace_back(VkImageMemoryBarrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER});
        barrier.srcAccessMask = VK_ACCESS_MEMORY_WRITE_BIT;
        barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        barrier.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        barrier.image = textures[i].texture->image;
        barrier.subresourceRange = ui::vulkan::util::InitializeSubresourceRange();
      }
      vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0,
                              nullptr, uint32_t(barriers.size()), barriers.data());
      for (size_t i = from; i < to; ++i) {
        std::vector<VkBufferImageCopy> regions = textures[i].regions;
        for (VkBufferImageCopy& region : regions) region.bufferOffset += offsets[i - from];
        vk.vkCmdCopyImageToBuffer(command_buffer_, textures[i].texture->image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, buffer,
                                  uint32_t(regions.size()), regions.data());
      }
      for (VkImageMemoryBarrier& barrier : barriers) {
        std::swap(barrier.oldLayout, barrier.newLayout);
        barrier.srcAccessMask = 0;
        barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
      }
      vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0,
                              nullptr, uint32_t(barriers.size()), barriers.data());
    };
    const auto read = [&](const uint8_t* card) {
      std::vector<size_t> differing;
      std::vector<std::vector<uint8_t>> levels;
      for (size_t i = from; i < to; ++i) {
        levels.clear();
        if (!texture_cache_->DecodeForRefresh(textures[i], levels)) {
          ++result.skipped;
          continue;
        }
        ++result.textures;
        for (size_t level = 0; level < levels.size(); ++level) {
          const uint64_t begin = textures[i].regions[level].bufferOffset;
          const uint64_t end = level + 1 < levels.size() ? textures[i].regions[level + 1].bufferOffset : textures[i].bytes;
          if (levels[level].size() > end - begin ||
              std::memcmp(card + offsets[i - from] + begin, levels[level].data(), levels[level].size())) {
            differing.push_back(i);
            break;
          }
        }
      }
      // What the game wrote in between is out of the cache now and would have been decoded again anyway.
      DrainMemoryInvalidations();
      for (const size_t i : differing) {
        const auto& texture = textures[i];
        if (!texture_cache_->IsStillCached(texture)) {
          --result.textures;
          ++result.skipped;
          continue;
        }
        const GuestTextureKey& key = texture.key;
        result.Old(fmt::format("texture at {:08X}, {} bytes, {}x{}x{} {}{}, {} levels: the card had another picture",
                               texture.texture->base_length ? texture.texture->base_start : texture.texture->mip_start,
                               texture.texture->base_length + texture.texture->mip_length, key.width, key.height,
                               std::max(key.depth, key.array_layers), FormatInfo::Get(key.format)->name, key.tiled ? " tiled" : "",
                               texture.texture->level_count));
      }
    };
    if (!RefreshCopy(bytes, record, read)) break;
    from = to;
  }
}

void NativeCommandProcessor::RefreshCompareAndReload(bool compare, uint64_t mark, const std::vector<RefreshRange>& buffers,
                                                     RefreshResult& result) {
  if (!vulkan_device_ || !texture_cache_) {
    result.cannot = true;
    return;
  }
  DrainMemoryInvalidations();
  if (compare) {
    RefreshCompareVertices(buffers, result);
    RefreshCompareTextures(mark, result);
    result.left_out = "index lists";  // they are converted while loading, and nothing keeps them comparable
  }
  // As InvalidateGpuMemory, without what the card wrote itself: the resolves and the memory exports.
  if (!pending_.empty() && BeginCommands()) {
    RecordPending();
    SubmitCommands();
  }
  WaitForAllSubmissions();
  texture_cache_->InvalidateTextures(0, kPhysicalMemorySize);
  if (index_cache_) index_cache_->InvalidateAll();
  if (shared_vertex_) shared_vertex_->InvalidateExcept(memexport_pages_);
}

}  // namespace rex::graphics::native
