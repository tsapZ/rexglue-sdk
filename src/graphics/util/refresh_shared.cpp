// The refresh test (refresh_test.h) for the renderers that draw from a SharedMemory and a TextureCache: Direct3D 12 and Vulkan.

#include <algorithm>
#include <cstring>

#include <fmt/format.h>

#include <rex/graphics/pipeline/texture/cache.h>
#include <rex/graphics/pipeline/texture/info.h>
#include <rex/graphics/shared_memory.h>
#include <rex/graphics/util/refresh_test.h>
#include <rex/memory/utils.h>

namespace rex::graphics {
namespace {

constexpr uint64_t kBatch = 64 * 1024 * 1024;       // copied and compared at once
constexpr uint64_t kMostBytes = 768 * 1024 * 1024;  // of textures: a report must not take seconds

// Memory the game gave back may be gone while the card's copy of it is still marked as good.
bool Readable(const uint8_t* bytes, size_t length) {
  size_t region = length;
  rex::memory::PageAccess access = rex::memory::PageAccess::kNoAccess;
  return rex::memory::QueryProtect(const_cast<uint8_t*>(bytes), region, access) && region >= length &&
         access != rex::memory::PageAccess::kNoAccess;
}

void ComparePages(SharedMemory& memory, RefreshCard& card, const std::vector<RefreshRange>& ranges, RefreshResult& result) {
  std::vector<uint32_t> pages;
  for (const RefreshRange& range : ranges) {
    const uint32_t last = (range.address + range.size - 1) >> 12;
    for (uint32_t page = range.address >> 12; page <= last && page < (SharedMemory::kBufferSize >> 12); ++page) pages.push_back(page);
  }
  std::sort(pages.begin(), pages.end());
  pages.erase(std::unique(pages.begin(), pages.end()), pages.end());
  std::erase_if(pages, [&](uint32_t page) { return !memory.IsRangeFromCpu(page << 12, 4096); });
  RefreshPages old;
  for (size_t from = 0; from < pages.size();) {
    const size_t count = std::min<size_t>(pages.size() - from, kBatch >> 12);
    if (!card.Begin(uint64_t(count) << 12)) break;
    for (size_t i = 0; i < count;) {
      size_t run = 1;
      while (i + run < count && pages[from + i + run] == pages[from + i] + run) ++run;
      card.CopyPages(pages[from + i] << 12, uint32_t(run << 12), uint64_t(i) << 12);
      i += run;
    }
    const uint8_t* copied = card.End();
    if (!copied) break;
    for (size_t i = 0; i < count; ++i) {
      const uint32_t address = pages[from + i] << 12;
      const uint8_t* now = memory.guest_memory().TranslatePhysical(address);
      if (!Readable(now, 4096) || !old.Compare(address, copied + (i << 12), now)) continue;
      // The game writing it this moment is no old data: such a write is told before it happens, so the page isn't valid any more.
      if (!memory.IsRangeFromCpu(address, 4096)) old.Drop(address);
    }
    from += count;
  }
  old.Name(ranges, result);
}

}  // namespace

// TextureCache's friend: its textures aren't public.
struct RefreshAccess {
struct Compared {
  TextureCache::Texture* texture;
  std::vector<RefreshCard::Rows> rows;
  uint64_t bytes;
};

static bool SameRows(const Compared& entry, const uint8_t* before, const uint8_t* after) {
  for (const RefreshCard::Rows& level : entry.rows) {
    for (uint32_t row = 0; row < level.rows; ++row) {
      const uint64_t at = level.offset + uint64_t(row) * level.pitch;
      if (std::memcmp(before + at, after + at, level.row_bytes)) return false;
    }
  }
  return true;
}

// Each texture as the card has it, and loaded again from the shared memory: another picture means that a change of the memory was missed.
static void CompareTextures(SharedMemory& memory, TextureCache& cache, RefreshCard& card, const std::vector<TextureCache::Texture*>& textures,
                     RefreshResult& result) {
  uint64_t total = 0, batch_bytes = 0;
  std::vector<Compared> batch;
  const auto run = [&] {
    if (batch.empty()) return;
    std::vector<bool> sure(batch.size());
    if (card.Begin(batch_bytes)) {
      uint64_t offset = 0;
      for (size_t i = 0; i < batch.size(); ++i) {
        TextureCache::Texture& texture = *batch[i].texture;
        const auto& key = texture.key();
        // Data that changes right now is loaded again anyway.
        sure[i] = !texture.outdated_mask() && memory.IsRangeFromCpu(key.base_page << 12, texture.GetGuestBaseSize()) &&
                  memory.IsRangeFromCpu(key.mip_page << 12, texture.GetGuestMipsSize());
        if (sure[i]) {
          cache.CopyTextureForRefresh(texture, card.buffer(), offset);
          sure[i] = cache.ReloadTextureNow(texture);
          cache.CopyTextureForRefresh(texture, card.buffer(), offset + batch[i].bytes);
        }
        offset += 2 * batch[i].bytes;
      }
      if (const uint8_t* copied = card.End()) {
        for (size_t i = 0; i < batch.size(); ++i) {
          if (!sure[i]) {
            ++result.skipped;
          } else {
            ++result.textures;
            if (!SameRows(batch[i], copied, copied + batch[i].bytes)) {
              const auto& key = batch[i].texture->key();
              result.Old(fmt::format("texture at {:08X}, {} bytes, {}x{}x{} {}{}, {} levels: the card had another picture",
                                     key.base_page << 12, batch[i].texture->GetGuestBaseSize() + batch[i].texture->GetGuestMipsSize(),
                                     key.GetWidth(), key.GetHeight(), key.GetDepthOrArraySize(), FormatInfo::Get(key.format)->name,
                                     key.tiled ? " tiled" : "", key.mip_max_level + 1));
            }
          }
          copied += 2 * batch[i].bytes;
        }
      }
    }
    batch.clear();
    batch_bytes = 0;
  };
  for (TextureCache::Texture* texture : textures) {
    Compared entry{texture, {}, 0};
    entry.bytes = (cache.GetRefreshRows(*texture, entry.rows) + 511) & ~uint64_t(511);  // Direct3D wants places at 512
    if (!entry.bytes || entry.bytes > kBatch || total + entry.bytes > kMostBytes) {
      ++result.skipped;
      continue;
    }
    if (batch_bytes + 2 * entry.bytes > 2 * kBatch) run();
    total += entry.bytes;
    batch_bytes += 2 * entry.bytes;
    batch.push_back(std::move(entry));
  }
  run();
}

static void Refresh(SharedMemory& memory, TextureCache& cache, RefreshCard& card, bool compare, uint64_t mark,
                   const std::vector<RefreshRange>& buffers, RefreshResult& result) {
  if (compare) {
    std::vector<RefreshRange> ranges = buffers;
    std::vector<TextureCache::Texture*> textures;
    cache.ForEachTexture([&](TextureCache::Texture& texture) {
      if (texture.last_usage_submission_index() < mark) return;
      if (!cache.IsTextureFromCpu(texture)) {
        ++result.skipped;
        return;
      }
      textures.push_back(&texture);
      const auto& key = texture.key();
      if (const uint32_t size = texture.GetGuestBaseSize()) ranges.push_back({RefreshRange::kTexture, uint32_t(key.base_page) << 12, size});
      if (const uint32_t size = texture.GetGuestMipsSize()) ranges.push_back({RefreshRange::kTexture, uint32_t(key.mip_page) << 12, size});
    });
    result.buffers = uint32_t(buffers.size());
    ComparePages(memory, card, ranges, result);
    CompareTextures(memory, cache, card, textures, result);
  }
  cache.ForEachTexture([&](TextureCache::Texture& texture) {
    if (cache.IsTextureFromCpu(texture)) cache.MarkTextureOutdated(texture);
  });
  memory.SetSystemPageBlocksValidWithGpuDataWritten();
}

static bool Spoil(SharedMemory& memory, TextureCache& cache, uint64_t mark, const RefreshRange& vertices, RefreshRange& range) {
  if (!memory.IsRangeFromCpu(vertices.address, vertices.size)) return false;
  TextureCache::Texture* found = nullptr;
  cache.ForEachTexture([&](TextureCache::Texture& texture) {
    const uint32_t size = texture.GetGuestBaseSize();
    if (texture.last_usage_submission_index() < mark || texture.outdated_mask() || !size || size > 4 * 1024 * 1024) return;
    if (!cache.IsTextureFromCpu(texture) || (found && found->GetGuestBaseSize() >= size)) return;
    found = &texture;
  });
  if (!found) return false;
  range = {RefreshRange::kTexture, uint32_t(found->key().base_page) << 12, found->GetGuestBaseSize()};
  cache.MarkTextureOutdated(*found);
  memory.DropCpuPages(range.address, range.size);
  memory.DropCpuPages(vertices.address, vertices.size);
  return true;
}
};

void RefreshShared(SharedMemory& memory, TextureCache& cache, RefreshCard& card, bool compare, uint64_t mark,
                   const std::vector<RefreshRange>& buffers, RefreshResult& result) {
  RefreshAccess::Refresh(memory, cache, card, compare, mark, buffers, result);
}

bool RefreshSharedSpoil(SharedMemory& memory, TextureCache& cache, uint64_t mark, const RefreshRange& vertices, RefreshRange& range) {
  return RefreshAccess::Spoil(memory, cache, mark, vertices, range);
}

}  // namespace rex::graphics
