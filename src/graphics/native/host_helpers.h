#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstring>
#include <optional>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/xenos.h>
#include <rex/math.h>

// Host-side helpers that never touch Vulkan, so tests and non-GPU users can include them without
// the Vulkan headers (which only exist with REXGLUE_USE_VULKAN, off by default on Windows).
namespace rex::graphics::native {

constexpr uint32_t kPhysicalMemorySize = 512 * 1024 * 1024;

inline bool ShouldUseEarlyDepthHint(bool implicit_early_z_write_allowed,
                                    bool writes_color_target0,
                                    bool coverage_depends_on_alpha) {
  return implicit_early_z_write_allowed && (!writes_color_target0 || !coverage_depends_on_alpha);
}

constexpr uint32_t kSharedVertexPageShift = 12;
constexpr uint32_t kSharedVertexPageSize = 1u << kSharedVertexPageShift;
constexpr uint32_t kSharedVertexPageCount = kPhysicalMemorySize >> kSharedVertexPageShift;

constexpr std::pair<uint32_t, uint32_t> GetPhysicalPageRange(uint32_t address, uint32_t size) {
  if (!size || address >= kPhysicalMemorySize) {
    return {0, 0};
  }
  const uint32_t clamped_size = std::min(size, kPhysicalMemorySize - address);
  const uint32_t first_page = address >> kSharedVertexPageShift;
  const uint32_t last_page = (address + clamped_size - 1) >> kSharedVertexPageShift;
  return {first_page, last_page - first_page + 1};
}

// Bit mask of the entries [first, first + count) that fall in bitmap word `word_index`. Entries
// outside the word contribute nothing.
constexpr uint64_t GetBitmapRangeWordMask(uint32_t first, uint32_t count, uint32_t word_index) {
  const uint64_t word_first = uint64_t(word_index) << 6;
  const uint64_t lo = std::max<uint64_t>(first, word_first);
  const uint64_t hi = std::min<uint64_t>(uint64_t(first) + count, word_first + 64);
  if (lo >= hi) {
    return 0;
  }
  const uint64_t bits = hi - lo;
  return (bits == 64 ? ~uint64_t(0) : ((uint64_t(1) << bits) - 1)) << (lo - word_first);
}

// Calls `op(word_index, mask)` for each 64-entry word of `words` that the entries
// [first, first + count) touch, clamped to the bitmap. An op returning bool stops the walk by
// returning false. Both the plain and atomic range helpers share this iteration and only choose
// how to access the word.
template <typename WordOp>
constexpr void ForEachBitRangeWord(std::span<const uint64_t> words, uint32_t first, uint32_t count,
                                   WordOp&& op) {
  if (!count || words.empty()) {
    return;
  }
  // 64-bit so first + count cannot wrap at the top of the uint32_t range.
  const uint64_t end = std::min<uint64_t>(uint64_t(first) + count, uint64_t(words.size()) << 6);
  for (uint64_t entry = first; entry < end;) {
    const uint32_t word = uint32_t(entry >> 6);
    const uint32_t word_count = uint32_t(std::min<uint64_t>(64 - (entry & 63), end - entry));
    const uint64_t mask = GetBitmapRangeWordMask(uint32_t(entry), word_count, word);
    if constexpr (std::is_same_v<std::invoke_result_t<WordOp&, uint32_t, uint64_t>, bool>) {
      if (!op(word, mask)) {
        return;
      }
    } else {
      op(word, mask);
    }
    entry = std::min<uint64_t>(64 * (uint64_t(word) + 1), end);
  }
}

// Calls `op(word_index, mask)` for each 64-page word overlapping
// [first_page, first_page + page_count), clamped to the bitmap, so the plain and atomic range
// helpers share the iteration and only choose how to access the word.
template <typename WordOp>
constexpr void ForEachPageRangeWord(const std::vector<uint64_t>& words, uint32_t first_page,
                                    uint32_t page_count, WordOp&& op) {
  ForEachBitRangeWord(words, first_page, page_count, std::forward<WordOp>(op));
}

// Calls `op(word_index, mask)` for each word of the fixed-size bitmap word array `words` that the
// entries [first, first + count) touch.
template <size_t WordCount, typename WordOp>
constexpr void ForEachBitmapRangeWord(const std::array<uint64_t, WordCount>& words, uint32_t first,
                                      uint32_t count, WordOp&& op) {
  ForEachBitRangeWord(words, first, count, std::forward<WordOp>(op));
}

// Whether any of the vec4 constants [first_vec4, end_vec4_exclusive) is set in a 256-entry float
// constant bitmap (the constants a shader reads).
// Stores `count` big-endian words into registers; returns whether any of them changed. About as
// fast as storing them blindly, which is why it does not stop at the first difference.
inline bool CopyAndSwap32Changed(uint32_t* dst, const uint32_t* src, uint32_t count) {
  uint32_t changed = 0;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t value;
    std::memcpy(&value, src + i, sizeof(value));
    value = rex::byte_swap(value);
    changed |= dst[i] ^ value;
    dst[i] = value;
  }
  return changed != 0;
}

inline bool BitmapOverlapsVec4Range(const std::array<uint64_t, 4>& bitmap, uint32_t first_vec4,
                                    uint32_t end_vec4_exclusive) {
  if (end_vec4_exclusive <= first_vec4) {
    return false;
  }
  bool overlap = false;
  ForEachBitmapRangeWord(bitmap, first_vec4, end_vec4_exclusive - first_vec4,
                         [&](uint32_t word, uint64_t mask) {
                           if ((bitmap[word] & mask) != 0) {
                             overlap = true;
                             return false;
                           }
                           return true;
                         });
  return overlap;
}

// Pairs of fetch constant dwords, by their index: one per vertex fetch constant, three per texture
// fetch constant.
using FetchPairs = std::array<uint32_t, 96 / 32>;
constexpr FetchPairs kAllFetchPairs{UINT32_MAX, UINT32_MAX, UINT32_MAX};

constexpr bool CoversFetchPairs(const FetchPairs& present, const FetchPairs& needed) {
  return !((needed[0] & ~present[0]) | (needed[1] & ~present[1]) | (needed[2] & ~present[2]));
}

// Whether `pairs` has any of the pairs from `first` to `last`.
constexpr bool OverlapsFetchPairs(const FetchPairs& pairs, uint32_t first, uint32_t last) {
  for (uint32_t word = first >> 5; word <= last >> 5; ++word) {
    uint32_t mask = UINT32_MAX;
    if (word == first >> 5) {
      mask &= UINT32_MAX << (first & 31);
    }
    if (word == last >> 5) {
      mask &= UINT32_MAX >> (31 - (last & 31));
    }
    if (pairs[word] & mask) {
      return true;
    }
  }
  return false;
}

// Copies the pairs from `src` to the same place in `dst`, which holds all fetch constants, and
// leaves the rest of it alone.
inline void CopyFetchPairs(uint8_t* dst, const uint32_t* src, const FetchPairs& pairs) {
  for (uint32_t word = 0; word < pairs.size(); ++word) {
    uint64_t bits = pairs[word];
    while (bits) {
      const uint32_t start = uint32_t(std::countr_zero(bits));
      const uint32_t run = uint32_t(std::countr_one(bits >> start));
      const size_t pair = size_t(word) * 32 + start;
      std::memcpy(dst + pair * 8, src + pair * 2, size_t(run) * 8);
      bits &= ~(((UINT64_C(1) << run) - 1) << start);
    }
  }
}

// Whether entry `bit` of the bitmap word array `words` is set, for fixed-size bitmaps.
template <size_t WordCount>
constexpr bool BitmapTest(const std::array<uint64_t, WordCount>& words, uint32_t bit) {
  return (words[bit >> 6] & (UINT64_C(1) << (bit & 63))) != 0;
}

inline void ClearPageRangeBits(std::vector<uint64_t>& valid_words, uint32_t first_page,
                               uint32_t page_count) {
  ForEachPageRangeWord(valid_words, first_page, page_count,
                       [&](uint32_t word, uint64_t mask) { valid_words[word] &= ~mask; });
}

inline void SetPageRangeBits(std::vector<uint64_t>& valid_words, uint32_t first_page,
                             uint32_t page_count) {
  ForEachPageRangeWord(valid_words, first_page, page_count,
                       [&](uint32_t word, uint64_t mask) { valid_words[word] |= mask; });
}

inline bool HasAnyPageBitSet(const std::vector<uint64_t>& words, uint32_t first_page,
                             uint32_t page_count) {
  bool any = false;
  ForEachPageRangeWord(words, first_page, page_count, [&](uint32_t word, uint64_t mask) {
    any = (words[word] & mask) != 0;
    return !any;
  });
  return any;
}

inline bool AreAllPageBitsSet(const std::vector<uint64_t>& words, uint32_t first_page,
                              uint32_t page_count) {
  if (!page_count) {
    return true;
  }
  const uint32_t limit = uint32_t(words.size() * 64);
  if (first_page >= limit || page_count > limit - first_page) {
    return false;
  }
  bool all = true;
  ForEachPageRangeWord(words, first_page, page_count, [&](uint32_t word, uint64_t mask) {
    all = (words[word] & mask) == mask;
    return all;
  });
  return all;
}

inline void AtomicSetPageRangeBits(std::vector<uint64_t>& words, uint32_t first_page,
                                   uint32_t page_count) {
  ForEachPageRangeWord(words, first_page, page_count, [&](uint32_t word, uint64_t mask) {
    // Release: a guest-thread reader that sees these bits also sees the state they publish.
    std::atomic_ref<uint64_t>(words[word]).fetch_or(mask, std::memory_order_release);
  });
}

inline void AtomicClearPageRangeBits(std::vector<uint64_t>& words, uint32_t first_page,
                                     uint32_t page_count) {
  ForEachPageRangeWord(words, first_page, page_count, [&](uint32_t word, uint64_t mask) {
    std::atomic_ref<uint64_t>(words[word]).fetch_and(~mask, std::memory_order_release);
  });
}

inline bool AtomicHasAnyPageBitSet(const std::vector<uint64_t>& words, uint32_t first_page,
                                   uint32_t page_count) {
  bool any = false;
  ForEachPageRangeWord(
      words, first_page, page_count, [&](uint32_t word, uint64_t mask) {
        any = (std::atomic_ref<uint64_t>(const_cast<uint64_t&>(words[word]))
                   .load(std::memory_order_relaxed) &
               mask) != 0;
        return !any;
      });
  return any;
}

inline bool AtomicFindNextUnsetPageRun(const std::vector<uint64_t>& words, uint32_t& cursor,
                                       uint32_t end_page, uint32_t& run_first_page,
                                       uint32_t& run_page_count) {
  const uint32_t limit = std::min(end_page, uint32_t(words.size() * 64));
  while (cursor < limit) {
    const uint32_t word = cursor >> 6;
    const uint32_t bit = cursor & 63;
    const uint64_t inv =
        ~std::atomic_ref<uint64_t>(const_cast<uint64_t&>(words[word])).load(std::memory_order_acquire) &
        (~uint64_t(0) << bit);
    if (!inv) {
      cursor = (word + 1) << 6;
      continue;
    }
    const uint32_t first = (word << 6) + uint32_t(std::countr_zero(inv));
    if (first >= limit) {
      cursor = limit;
      return false;
    }
    run_first_page = first;
    uint32_t end = first;
    while (end < limit) {
      const uint32_t w = end >> 6;
      const uint32_t b = end & 63;
      const uint64_t valid_mask =
          std::atomic_ref<uint64_t>(const_cast<uint64_t&>(words[w])).load(std::memory_order_acquire) >> b;
      if (!valid_mask) {
        end = std::min(limit, (w + 1) << 6);
      } else {
        end = std::min(limit, end + uint32_t(std::countr_zero(valid_mask)));
        break;
      }
    }
    run_page_count = end - first;
    cursor = end;
    return true;
  }
  return false;
}

// Inline 2D Xenos texture tiling offset (matches texture_util::GetTiledOffset2D).
struct Tiled2DRowState {
  int32_t y_macro;
  int32_t y_micro;
  int32_t y_bit0;
  int32_t y_bit4;
  int32_t y_bit3;
};

constexpr Tiled2DRowState MakeTiled2DRowState(int32_t gy, uint32_t pitch_aligned,
                                              uint32_t bpb_log2 = 0) {
  (void)bpb_log2;
  return {(gy >> 5) * int32_t(pitch_aligned >> 5), (gy & 0xE) << 2, (gy & 1) << 4,
          (gy & 16) << 7, (gy & 8) >> 2};
}

template <uint32_t BpbLog2>
constexpr int32_t GetTiledOffset2DFromRowT(int32_t gx, const Tiled2DRowState& row) {
  const int32_t macro = ((gx >> 5) + row.y_macro) << (BpbLog2 + 7);
  const int32_t micro = ((gx & 7) + row.y_micro) << BpbLog2;
  const int32_t offset = macro + ((micro & ~0xF) << 1) + (micro & 0xF) + row.y_bit0;
  return ((offset & ~0x1FF) << 3) + row.y_bit4 + ((offset & 0x1C0) << 2) +
         (((row.y_bit3 + (gx >> 3)) & 3) << 6) + (offset & 0x3F);
}

constexpr int32_t GetTiledOffset2DFromRow(int32_t gx, const Tiled2DRowState& row,
                                          uint32_t bpb_log2) {
  const int32_t macro = ((gx >> 5) + row.y_macro) << (bpb_log2 + 7);
  const int32_t micro = ((gx & 7) + row.y_micro) << bpb_log2;
  const int32_t offset = macro + ((micro & ~0xF) << 1) + (micro & 0xF) + row.y_bit0;
  return ((offset & ~0x1FF) << 3) + row.y_bit4 + ((offset & 0x1C0) << 2) +
         (((row.y_bit3 + (gx >> 3)) & 3) << 6) + (offset & 0x3F);
}

constexpr int32_t GetTiledOffset2DInline(int32_t gx, int32_t gy, uint32_t pitch,
                                         uint32_t bpb_log2) {
  const uint32_t pitch_aligned =
      (pitch + (xenos::kTextureTileWidthHeight - 1)) & ~(xenos::kTextureTileWidthHeight - 1);
  return GetTiledOffset2DFromRow(gx, MakeTiled2DRowState(gy, pitch_aligned, bpb_log2), bpb_log2);
}

template <size_t Swap>
inline void CopySwapDwords(const uint8_t* __restrict src, uint8_t* __restrict dst, size_t dwords) {
  if constexpr (Swap == 0) {
    std::memcpy(dst, src, dwords * 4);
  } else {
    for (size_t i = 0; i < dwords; ++i) {
      uint32_t v;
      std::memcpy(&v, src + i * 4, 4);
      if constexpr (Swap == 1) {
        v = ((v & 0x00FF00FFu) << 8) | ((v & 0xFF00FF00u) >> 8);
      } else if constexpr (Swap == 2) {
        v = std::rotl(v, 16);
      } else {
        v = rex::byte_swap(v);
      }
      std::memcpy(dst + i * 4, &v, 4);
    }
  }
}

template <uint32_t BlockSize, size_t Swap>
inline void CopySwapBlock(const uint8_t* __restrict src, size_t offset,
                          uint8_t* __restrict dst) {
  if constexpr (BlockSize == 1) {
    *dst = src[offset ^ Swap];
  } else if constexpr (BlockSize == 2) {
    uint16_t v;
    if constexpr (Swap == 0) {
      std::memcpy(&v, src + offset, 2);
    } else if constexpr (Swap == 1) {
      std::memcpy(&v, src + offset, 2);
      v = uint16_t((v >> 8) | (v << 8));
    } else if constexpr (Swap == 2) {
      std::memcpy(&v, src + (offset ^ 2), 2);
    } else {
      std::memcpy(&v, src + (offset ^ 2), 2);
      v = uint16_t((v >> 8) | (v << 8));
    }
    std::memcpy(dst, &v, 2);
  } else {
    static_assert(BlockSize % 4 == 0);
    for (uint32_t w = 0; w < BlockSize; w += 4) {
      uint32_t v;
      std::memcpy(&v, src + offset + w, 4);
      if constexpr (Swap == 1) {
        v = ((v & 0x00FF00FFu) << 8) | ((v & 0xFF00FF00u) >> 8);
      } else if constexpr (Swap == 2) {
        v = std::rotl(v, 16);
      } else if constexpr (Swap == 3) {
        v = ((v >> 24) & 0xFFu) | ((v >> 8) & 0xFF00u) | ((v & 0xFF00u) << 8) | (v << 24);
      }
      std::memcpy(dst + w, &v, 4);
    }
  }
}

template <uint32_t BlockSize, size_t Swap>
inline void DecodeTiled2DCopyLevel(const uint8_t* __restrict source, size_t source_size,
                                   uint8_t* __restrict dst, uint32_t slices, uint32_t blocks_x,
                                   uint32_t blocks_y, uint32_t start_x, uint32_t start_y,
                                   uint32_t pitch_aligned, uint32_t bpb_log2,
                                   size_t slice_stride_bytes, size_t dst_slice_bytes,
                                   uint8_t* row_scratch = nullptr) {
  (void)bpb_log2;
  constexpr uint32_t kBpbLog2 = uint32_t(std::countr_zero(BlockSize));
  const size_t row_bytes = size_t(blocks_x) * BlockSize;
  const size_t max_slice_end =
      (blocks_x && blocks_y)
          ? size_t(texture_util::GetTiledAddressUpperBound2D(
                start_x + blocks_x, start_y + blocks_y, pitch_aligned, kBpbLog2))
          : 0;
  const bool in_bounds =
      slices > 0 && blocks_x > 0 && blocks_y > 0 && max_slice_end <= source_size &&
      size_t(slices - 1) * slice_stride_bytes <= source_size - max_slice_end;

  for (uint32_t slice = 0; slice < slices; ++slice) {
    const size_t slice_base = size_t(slice) * slice_stride_bytes;
    uint8_t* slice_dst = dst + size_t(slice) * dst_slice_bytes;
    for (uint32_t y = 0; y < blocks_y; ++y) {
      const auto row = MakeTiled2DRowState(int32_t(y + start_y), pitch_aligned, kBpbLog2);
      uint8_t* row_dst = slice_dst + size_t(y) * row_bytes;
      uint8_t* out = row_scratch ? row_scratch : row_dst;
      if (in_bounds) {
        uint32_t x = 0;
        if constexpr (BlockSize == 4) {
          while (x < blocks_x && ((x + start_x) & 3) != 0) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<2>(int32_t(x + start_x), row));
            CopySwapBlock<4, Swap>(source, off, out + size_t(x) * 4);
            ++x;
          }
          if (((x + start_x) & 7) == 4 && x + 4 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<2>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 4, 4);
            x += 4;
          }
          while (x + 8 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<2>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 4, 4);
            CopySwapDwords<Swap>(source + off + 32, out + size_t(x + 4) * 4, 4);
            x += 8;
          }
          if (x + 4 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<2>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 4, 4);
            x += 4;
          }
        } else if constexpr (BlockSize == 2) {
          while (x < blocks_x && ((x + start_x) & 7) != 0) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<1>(int32_t(x + start_x), row));
            CopySwapBlock<2, Swap>(source, off, out + size_t(x) * 2);
            ++x;
          }
          while (x + 8 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<1>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 2, 4);
            x += 8;
          }
        } else if constexpr (BlockSize == 8) {
          if (x < blocks_x && ((x + start_x) & 1) != 0) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<3>(int32_t(x + start_x), row));
            CopySwapBlock<8, Swap>(source, off, out);
            ++x;
          }
          if (((x + start_x) & 3) == 2 && x + 2 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<3>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 8, 4);
            x += 2;
          }
          while (x + 4 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<3>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 8, 4);
            CopySwapDwords<Swap>(source + off + 32, out + size_t(x + 2) * 8, 4);
            x += 4;
          }
          if (x + 2 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<3>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 8, 4);
            x += 2;
          }
        } else if constexpr (BlockSize == 1) {
          while (x < blocks_x && ((x + start_x) & 7) != 0) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<0>(int32_t(x + start_x), row));
            CopySwapBlock<1, Swap>(source, off, out + x);
            ++x;
          }
          while (x + 8 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<0>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + x, 2);
            x += 8;
          }
        } else if constexpr (BlockSize == 16) {
          if (x < blocks_x && ((x + start_x) & 1) != 0) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<4>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out, 4);
            ++x;
          }
          while (x + 2 <= blocks_x) {
            const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<4>(int32_t(x + start_x), row));
            CopySwapDwords<Swap>(source + off, out + size_t(x) * 16, 4);
            CopySwapDwords<Swap>(source + off + 32, out + size_t(x + 1) * 16, 4);
            x += 2;
          }
        }
        while (x < blocks_x) {
          const size_t off = slice_base + size_t(GetTiledOffset2DFromRowT<kBpbLog2>(int32_t(x + start_x), row));
          CopySwapBlock<BlockSize, Swap>(source, off, out + size_t(x) * BlockSize);
          ++x;
        }
      } else {
        for (uint32_t x = 0; x < blocks_x; ++x) {
          const size_t offset =
              slice_base +
              size_t(GetTiledOffset2DFromRowT<kBpbLog2>(int32_t(x + start_x), row));
          // Narrow blocks are read at offset ^ Swap inside their aligned dword.
          const size_t read_end =
              BlockSize >= 4 ? offset + BlockSize : (offset & ~size_t(3)) + 4;
          if (offset <= source_size && read_end <= source_size) {
            CopySwapBlock<BlockSize, Swap>(source, offset, out + size_t(x) * BlockSize);
          } else {
            // Past the end of guest memory: zero, not the previous row's or the pool's bytes.
            std::memset(out + size_t(x) * BlockSize, 0, BlockSize);
          }
        }
      }
      if (row_scratch) {
        std::memcpy(row_dst, row_scratch, row_bytes);
      }
    }
  }
}

// Blocks past `source_size` (odd pitches, packed mip offsets) decode as zeros, as in the tiled
// variant.
template <uint32_t BlockSize, size_t Swap>
inline void DecodeLinear2DCopyLevel(const uint8_t* __restrict source, size_t source_size,
                                    uint8_t* __restrict dst, uint32_t slices, uint32_t blocks_x,
                                    uint32_t blocks_y, uint32_t start_x, uint32_t start_y,
                                    uint32_t row_pitch_bytes, size_t slice_stride_bytes,
                                    size_t dst_slice_bytes, uint8_t* row_scratch = nullptr) {
  const size_t row_copy_bytes = size_t(blocks_x) * BlockSize;
  // One past the last source byte read for [offset, offset + length). A swapped 1- or 2-byte block
  // is read inside the word around it (CopySwapBlock): 1-byte blocks at offset ^ Swap, 2-byte
  // blocks at offset ^ 2 for the swaps with bit 1 set; 8in16 on 2-byte blocks reads only the block.
  constexpr size_t kReadWord = Swap == 0 || BlockSize >= 4 ? 1
                               : (Swap & 2) != 0          ? 4
                               : BlockSize == 1           ? 2
                                                          : 1;
  const auto read_end = [](size_t offset, size_t length) {
    return (offset + length + kReadWord - 1) & ~(kReadWord - 1);
  };
  // Whether a block is inside the source and so is every byte it reads (exact, for the per-block
  // path; the row check above may reject a row whose last word is only partly present).
  const auto block_fits = [source_size](size_t offset) {
    if (offset > source_size || BlockSize > source_size - offset) {
      return false;
    }
    size_t last;
    if constexpr (BlockSize == 1) {
      last = offset ^ Swap;
    } else if constexpr (BlockSize == 2) {
      last = ((Swap & 2) != 0 ? offset ^ 2 : offset) + 1;
    } else {
      last = offset + BlockSize - 1;
    }
    return last < source_size;
  };
  for (uint32_t slice = 0; slice < slices; ++slice) {
    const size_t slice_base = size_t(slice) * slice_stride_bytes;
    uint8_t* slice_dst = dst + size_t(slice) * dst_slice_bytes;
    for (uint32_t y = 0; y < blocks_y; ++y) {
      const size_t row_src_offset =
          slice_base + size_t(y + start_y) * row_pitch_bytes + size_t(start_x) * BlockSize;
      uint8_t* row_dst = slice_dst + size_t(y) * row_copy_bytes;
      if (row_src_offset > source_size || read_end(row_src_offset, row_copy_bytes) > source_size) {
        for (uint32_t x = 0; x < blocks_x; ++x) {
          const size_t offset = row_src_offset + size_t(x) * BlockSize;
          uint8_t* out = row_dst + size_t(x) * BlockSize;
          if (block_fits(offset)) {
            CopySwapBlock<BlockSize, Swap>(source, offset, out);
          } else {
            std::memset(out, 0, BlockSize);
          }
        }
        continue;
      }
      if constexpr (Swap == 0) {
        std::memcpy(row_dst, source + row_src_offset, row_copy_bytes);
      } else {
        uint8_t* out = row_scratch ? row_scratch : row_dst;
        if constexpr (BlockSize >= 4) {
          CopySwapDwords<Swap>(source + row_src_offset, out, row_copy_bytes / 4);
        } else if ((row_src_offset & 3) == 0) {
          const size_t dwords = row_copy_bytes / 4;
          CopySwapDwords<Swap>(source + row_src_offset, out, dwords);
          const size_t tail_byte = dwords * 4;
          for (size_t b = tail_byte; b < row_copy_bytes; b += BlockSize) {
            CopySwapBlock<BlockSize, Swap>(source, row_src_offset + b, out + b);
          }
        } else {
          for (uint32_t x = 0; x < blocks_x; ++x) {
            CopySwapBlock<BlockSize, Swap>(source, row_src_offset + size_t(x) * BlockSize,
                                           out + size_t(x) * BlockSize);
          }
        }
        if (row_scratch) {
          std::memcpy(row_dst, row_scratch, row_copy_bytes);
        }
      }
    }
  }
}

inline bool FindNextInvalidPageRun(const std::vector<uint64_t>& valid_words, uint32_t& cursor,
                                   uint32_t end_page, uint32_t& run_first_page,
                                   uint32_t& run_page_count) {
  const uint32_t limit = std::min(end_page, uint32_t(valid_words.size() * 64));
  while (cursor < limit) {
    const uint32_t word = cursor >> 6;
    const uint32_t bit = cursor & 63;
    const uint64_t inv = ~valid_words[word] & (~uint64_t(0) << bit);
    if (!inv) {
      cursor = (word + 1) << 6;
      continue;
    }
    const uint32_t first = (word << 6) + uint32_t(std::countr_zero(inv));
    if (first >= limit) {
      cursor = limit;
      return false;
    }
    run_first_page = first;
    uint32_t end = first;
    while (end < limit) {
      const uint32_t w = end >> 6;
      const uint32_t b = end & 63;
      const uint64_t valid_mask = valid_words[w] >> b;
      if (!valid_mask) {
        end = std::min(limit, (w + 1) << 6);
      } else {
        end = std::min(limit, end + uint32_t(std::countr_zero(valid_mask)));
        break;
      }
    }
    run_page_count = end - first;
    cursor = end;
    return true;
  }
  return false;
}

template <typename BlockMaskFn>
inline std::pair<uint32_t, uint32_t> WidenInvalidationPageRangeWithMask(
    BlockMaskFn&& block_mask, uint32_t max_blocks, uint32_t address, uint32_t length) {
  if (!length || address >= kPhysicalMemorySize) {
    return {0, 0};
  }
  const auto [initial_first, initial_count] = GetPhysicalPageRange(address, length);
  if (!initial_count) {
    return {0, 0};
  }
  uint32_t page_first = initial_first;
  uint32_t page_last = initial_first + initial_count - 1;
  const uint32_t block_first = page_first >> 6;
  const uint32_t block_last = page_last >> 6;
  if (block_first < max_blocks && (page_first & 63) != 0) {
    const uint64_t before =
        block_mask(block_first) & ((uint64_t(1) << (page_first & 63)) - 1);
    page_first = (page_first & ~uint32_t(63)) + (64u - uint32_t(std::countl_zero(before)));
  }
  if (block_last < max_blocks && (page_last & 63) != 63) {
    const uint64_t after =
        block_mask(block_last) & ~((uint64_t(1) << ((page_last & 63) + 1)) - 1);
    page_last =
        (page_last & ~uint32_t(63)) + (std::max(uint32_t(std::countr_zero(after)), 1u) - 1u);
  }
  const uint32_t widened_start = page_first << kSharedVertexPageShift;
  const uint32_t widened_length = std::min((page_last - page_first + 1) << kSharedVertexPageShift,
                                           kPhysicalMemorySize - widened_start);
  return {widened_start, widened_length};
}

inline std::pair<uint32_t, uint32_t> WidenInvalidationPageRange(
    const std::vector<uint64_t>& protected_pages, uint32_t address, uint32_t length) {
  return WidenInvalidationPageRangeWithMask(
      [&protected_pages](uint32_t block) { return protected_pages[block]; },
      uint32_t(protected_pages.size()), address, length);
}

// How an index cache chunk is used: bytes allocated (bump allocation, never given back while the
// chunk is in use), bytes still held by cached entries, and whether it is being recycled.
struct IndexChunkUse {
  uint64_t used = 0;
  uint64_t live = 0;
  bool draining = false;
};

// When every index cache chunk is full and none has retired: the chunk to stop serving and
// recycle once the draws reading it retire. It is the one with the smallest live share, so dead
// space left by invalidated entries cannot pin chunks forever. None while another drains.
inline std::optional<size_t> PickIndexChunkToDrain(std::span<const IndexChunkUse> chunks) {
  std::optional<size_t> best;
  for (size_t i = 0; i < chunks.size(); ++i) {
    const auto& chunk = chunks[i];
    if (chunk.draining) {
      return std::nullopt;
    }
    if (!chunk.used) {
      continue;
    }
    // live / used < best.live / best.used, without division.
    if (!best || chunk.live * chunks[*best].used < chunks[*best].live * chunk.used) {
      best = i;
    }
  }
  return best;
}

// Whether two [start, start + length) physical memory ranges share any byte.
// Empty ranges never overlap. Arithmetic is done in 64 bits so a range ending at
// the top of the 512 MB guest address space does not wrap.
constexpr bool RangesOverlap(uint32_t a_start, uint32_t a_length, uint32_t b_start,
                             uint32_t b_length) {
  if (!a_length || !b_length) {
    return false;
  }
  const uint64_t a_end = uint64_t(a_start) + a_length;
  const uint64_t b_end = uint64_t(b_start) + b_length;
  return a_start < b_end && b_start < a_end;
}

using PhysicalRange = std::pair<uint32_t, uint32_t>;  // start, length

// What a raw-fetch fast-cache slot references. Only kResolvedDependent keeps its
// resolve list and cached entry in the side table below, so the 1024-entry raw
// cache stays at its pre-dependent size.
enum class RawFetchKind : uint8_t { kCached, kResolved, kResolvedDependent, kFallback };

// dependent_slot value for a raw-fetch slot that has no dependent side entry.
constexpr uint16_t kNoDependentSlot = UINT16_MAX;

// Guest memory a raw-fetch fast-cache slot is backed by: a decoded texture's
// base and mip ranges, or a resolve's guest range in base with no mip range.
struct RawFetchSlotGuestRanges {
  uint32_t base_start = 0;
  uint32_t base_length = 0;
  uint32_t mip_start = 0;
  uint32_t mip_length = 0;
};

constexpr bool RawFetchSlotOverlapsRange(const RawFetchSlotGuestRanges& slot, uint32_t start,
                                         uint32_t length) {
  return RangesOverlap(start, length, slot.base_start, slot.base_length) ||
         RangesOverlap(start, length, slot.mip_start, slot.mip_length);
}

// Whether a dependent fast-cache slot (a resolved cube or crop) references one
// of the resolves it was copied from.
template <typename Resolve>
constexpr bool RawFetchDependentReferencesResolve(const Resolve* const* resolves,
                                                  uint8_t resolve_count, const Resolve* entry) {
  for (uint8_t i = 0; i < resolve_count; ++i) {
    if (resolves[i] == entry) {
      return true;
    }
  }
  return false;
}

// A resolve re-published in place invalidates a dependent slot that copied it,
// either by pointer or because the published guest range overlaps.
template <typename Resolve>
constexpr bool RawFetchDependentTouchesResolve(const Resolve* const* resolves,
                                               uint8_t resolve_count, const Resolve* entry,
                                               const RawFetchSlotGuestRanges& guest_ranges,
                                               uint32_t start, uint32_t length) {
  return RawFetchDependentReferencesResolve(resolves, resolve_count, entry) ||
         RawFetchSlotOverlapsRange(guest_ranges, start, length);
}

// Clears the live (epoch-matching) cached slots backed by any of `erased`, so no
// slot is left pointing into a decoded texture entry that is about to be erased.
// Resolved images, dependent slots and fallbacks are handled elsewhere.
template <typename SlotRange, typename EntryRange>
constexpr size_t InvalidateRawFetchSlotsForEntries(SlotRange&& slots, uint64_t epoch,
                                                   EntryRange&& erased) {
  size_t cleared = 0;
  for (auto& slot : slots) {
    if (slot.epoch != epoch || slot.kind != RawFetchKind::kCached) {
      continue;
    }
    for (const auto* entry : erased) {
      if (slot.cached_entry == entry) {
        slot.epoch = 0;
        ++cleared;
        break;
      }
    }
  }
  return cleared;
}

// Clears the live slots that sample `entry` directly, as when the resolve is
// about to be erased. Dependents are cleared through the side table below.
template <typename SlotRange, typename Resolve>
constexpr size_t InvalidateRawFetchSlotsForResolve(SlotRange&& slots, uint64_t epoch,
                                                   const Resolve* entry) {
  if (!entry) {
    return 0;
  }
  size_t cleared = 0;
  for (auto& slot : slots) {
    if (slot.epoch != epoch || slot.kind != RawFetchKind::kResolved) {
      continue;
    }
    if (slot.resolved_entry == entry) {
      slot.epoch = 0;
      ++cleared;
    }
  }
  return cleared;
}

// Clears the epoch of every non-dependent slot whose backing guest memory
// overlaps [start, start + length), so only the slots a texture or resolve
// change affects fall through to the slow path. Slots with no guest backing
// (fallbacks) never overlap and are left warm. Dependent slots are tracked in
// the side table, so they are skipped here and cleared by range separately.
template <typename SlotRange>
constexpr size_t InvalidateRawFetchSlots(SlotRange&& slots, uint32_t start, uint32_t length) {
  if (!length) {
    return 0;
  }
  size_t cleared = 0;
  for (auto& slot : slots) {
    if (slot.kind == RawFetchKind::kResolvedDependent) {
      continue;
    }
    if (RawFetchSlotOverlapsRange(slot.guest_ranges, start, length)) {
      slot.epoch = 0;
      ++cleared;
    }
  }
  return cleared;
}

// The raw-fetch slots of kind kResolvedDependent keep their resolve list and
// cached entry in a compact side vector. Only live dependents are in it (zero to
// a few), so a resolve update, resolve erase or texture upload walks the side
// vector instead of all kRawFetchCacheSize raw slots. Each side entry stores its
// raw slot, and each raw slot stores its side index (dependent_slot), so detach
// is O(1).
template <typename FastSlotRange, typename RawSlotRange>
inline void EraseDependentFastSlot(FastSlotRange& fast_slots, RawSlotRange& raw_slots,
                                   size_t index) {
  const size_t last = fast_slots.size() - 1;
  if (index != last) {
    fast_slots[index] = std::move(fast_slots[last]);
    raw_slots[fast_slots[index].raw_slot].dependent_slot = uint16_t(index);
  }
  fast_slots.pop_back();
}

// Detaches and invalidates the side entry at `index`: the raw slot becomes stale
// before the last side entry is swapped into its place.
template <typename FastSlotRange, typename RawSlotRange>
inline void InvalidateDependentFastSlotAt(FastSlotRange& fast_slots, RawSlotRange& raw_slots,
                                          size_t index) {
  const size_t raw_slot = fast_slots[index].raw_slot;
  raw_slots[raw_slot].epoch = 0;
  raw_slots[raw_slot].dependent_slot = kNoDependentSlot;
  EraseDependentFastSlot(fast_slots, raw_slots, index);
}

// Adds a side entry for raw slot `raw_slot`. The caller detaches the slot's
// previous side entry first (ReadTextures does before every overwrite).
template <typename FastSlotRange, typename RawSlotRange, typename FastSlot>
inline void AttachDependentFastSlot(FastSlotRange& fast_slots, RawSlotRange& raw_slots,
                                    size_t raw_slot, FastSlot fast) {
  fast.raw_slot = uint16_t(raw_slot);
  raw_slots[raw_slot].dependent_slot = uint16_t(fast_slots.size());
  fast_slots.push_back(std::move(fast));
}

// Detaches a live dependent raw slot before it is overwritten, restoring the raw
// cache's size and keeping the side indices consistent. The raw slot's epoch is
// cleared too, so a caller that does not repopulate it (early return, texture
// index collision, cached upload) cannot leave it epoch-live without a side entry.
template <typename FastSlotRange, typename RawSlotRange, typename RawEntry>
inline bool DetachDependentFastSlot(FastSlotRange& fast_slots, RawSlotRange& raw_slots,
                                    RawEntry& raw, uint64_t epoch) {
  if (raw.epoch != epoch || raw.kind != RawFetchKind::kResolvedDependent) {
    return false;
  }
  const uint16_t index = raw.dependent_slot;
  if (index == kNoDependentSlot || size_t(index) >= fast_slots.size()) {
    raw.dependent_slot = kNoDependentSlot;
    raw.epoch = 0;
    return false;
  }
  EraseDependentFastSlot(fast_slots, raw_slots, index);
  raw.epoch = 0;
  raw.dependent_slot = kNoDependentSlot;
  return true;
}

// Drops every side entry, as when the cache epoch advances. Resetting the raw
// slots' indices keeps a stale index from being mistaken for a live one.
template <typename FastSlotRange, typename RawSlotRange>
inline void ClearDependentFastSlots(FastSlotRange& fast_slots, RawSlotRange& raw_slots) {
  for (const auto& fast : fast_slots) {
    raw_slots[fast.raw_slot].dependent_slot = kNoDependentSlot;
  }
  fast_slots.clear();
}

// Clears the side entries and their raw slots that were assembled from `entry`
// (a resolved cube or crop cached entry that is about to be erased).
template <typename FastSlotRange, typename RawSlotRange, typename Entry>
inline size_t InvalidateDependentFastSlotsForCachedEntry(FastSlotRange& fast_slots,
                                                         RawSlotRange& raw_slots,
                                                         const Entry* entry) {
  if (!entry) {
    return 0;
  }
  size_t cleared = 0;
  for (size_t i = 0; i < fast_slots.size();) {
    if (fast_slots[i].cached_entry == entry) {
      InvalidateDependentFastSlotAt(fast_slots, raw_slots, i);
      ++cleared;
    } else {
      ++i;
    }
  }
  return cleared;
}

// Clears the side entries that reference `entry`, as when the resolve is erased.
template <typename FastSlotRange, typename RawSlotRange, typename Resolve>
inline size_t InvalidateDependentFastSlotsForResolve(FastSlotRange& fast_slots,
                                                     RawSlotRange& raw_slots,
                                                     const Resolve* entry) {
  if (!entry) {
    return 0;
  }
  size_t cleared = 0;
  for (size_t i = 0; i < fast_slots.size();) {
    if (RawFetchDependentReferencesResolve(fast_slots[i].resolves.data(),
                                           fast_slots[i].resolve_count, entry)) {
      InvalidateDependentFastSlotAt(fast_slots, raw_slots, i);
      ++cleared;
    } else {
      ++i;
    }
  }
  return cleared;
}

// Clears the side entries that copied `entry` or whose guest range overlaps it,
// so a resolve re-published in place re-uploads the cube or crop it backs.
template <typename FastSlotRange, typename RawSlotRange, typename Resolve>
inline size_t InvalidateDependentFastSlotsForResolveUpdate(FastSlotRange& fast_slots,
                                                           RawSlotRange& raw_slots,
                                                           const Resolve* entry, uint32_t start,
                                                           uint32_t length) {
  size_t cleared = 0;
  for (size_t i = 0; i < fast_slots.size();) {
    if (RawFetchDependentTouchesResolve(fast_slots[i].resolves.data(),
                                        fast_slots[i].resolve_count, entry,
                                        fast_slots[i].guest_ranges, start, length)) {
      InvalidateDependentFastSlotAt(fast_slots, raw_slots, i);
      ++cleared;
    } else {
      ++i;
    }
  }
  return cleared;
}

// Clears the side entries whose backing guest range overlaps [start, start +
// length), during a resolve-range invalidation.
template <typename FastSlotRange, typename RawSlotRange>
inline size_t InvalidateDependentFastSlotsForRange(FastSlotRange& fast_slots,
                                                   RawSlotRange& raw_slots, uint32_t start,
                                                   uint32_t length) {
  if (!length) {
    return 0;
  }
  size_t cleared = 0;
  for (size_t i = 0; i < fast_slots.size();) {
    if (RawFetchSlotOverlapsRange(fast_slots[i].guest_ranges, start, length)) {
      InvalidateDependentFastSlotAt(fast_slots, raw_slots, i);
      ++cleared;
    } else {
      ++i;
    }
  }
  return cleared;
}

// Whether IssueSwap should start a background pipeline cache save. It waits for a
// quiet frame (no creation jobs still reporting), backs off 120 frames after a
// skipped or failed attempt, and saves either after a 120-frame quiet spell or
// early once 128 pipelines are pending and creation has been idle for 15 frames.
// last_attempt_frame is empty until the first attempt, which must not be backed off.
constexpr bool ShouldAttemptBackgroundPipelineSave(bool has_unreported_pipelines,
                                                   size_t created_pipelines,
                                                   size_t saved_pipelines, uint64_t frame_count,
                                                   std::optional<uint64_t> last_attempt_frame,
                                                   uint64_t last_created_frame) {
  if (has_unreported_pipelines || created_pipelines <= saved_pipelines) {
    return false;
  }
  if (last_attempt_frame.has_value() && frame_count < *last_attempt_frame + 120) {
    return false;
  }
  return frame_count >= last_created_frame + 120 ||
         (created_pipelines - saved_pipelines >= 128 && frame_count >= last_created_frame + 15);
}

// Whether IssueSwap should look for new entries of the stored pipeline list to write. Unlike the
// save above it does not wait for a quiet frame: some drivers make pipelines for a minute without a
// pause at a first start, and the list is what the next start needs if the game ends in it.
constexpr bool ShouldWriteStoredPipelines(uint64_t frame_count, uint64_t last_write_frame) {
  return frame_count >= last_write_frame + 120;
}

// Input ranges are bounded to physical memory by the invalidation callback.
inline void CoalescePhysicalRanges(std::vector<PhysicalRange>& ranges) {
  std::sort(ranges.begin(), ranges.end());
  size_t count = 0;
  for (const auto [start, length] : ranges) {
    if (!length) continue;
    if (count && start <= ranges[count - 1].first + ranges[count - 1].second) {
      auto& [previous_start, previous_length] = ranges[count - 1];
      previous_length = std::max(previous_length, start + length - previous_start);
    } else {
      ranges[count++] = {start, length};
    }
  }
  ranges.resize(count);
}

// A guest write reported by the physical memory watch. seq numbers the writes in the order their
// callbacks ran (under the global critical region), so they can be ordered against a resolve
// numbered under the same lock.
struct SequencedRange {
  uint32_t start = 0;
  uint32_t length = 0;
  uint64_t seq = 0;
};

// Whether a write numbered after `after_seq` overlaps [start, start + length). Writes numbered up
// to `after_seq` happened before the resolve that took that number and are older than its output.
inline bool OverlapsRangeWrittenAfter(std::span<const SequencedRange> writes, uint32_t start,
                                      uint32_t length, uint64_t after_seq) {
  return std::any_of(writes.begin(), writes.end(), [&](const SequencedRange& write) {
    return write.seq > after_seq && RangesOverlap(write.start, write.length, start, length);
  });
}

// The ranges must be sorted and coalesced so their endpoints are ordered too.
inline bool OverlapsPhysicalRanges(std::span<const PhysicalRange> ranges, uint32_t start,
                                    uint32_t length) {
  const auto entry = std::lower_bound(
      ranges.begin(), ranges.end(), start, [](const PhysicalRange& range, uint32_t address) {
        return uint64_t(range.first) + range.second <= address;
      });
  return entry != ranges.end() && RangesOverlap(entry->first, entry->second, start, length);
}

constexpr bool IsPhysicalRange(uint32_t address, size_t size) {
  return address < kPhysicalMemorySize && size && size <= kPhysicalMemorySize - address;
}

inline void DecodeDmaIndices16(std::span<const uint8_t> source, xenos::Endian endian,
                               uint16_t* __restrict dst, size_t count) {
  const bool swap = endian == xenos::Endian::k8in16 || endian == xenos::Endian::k8in32;
  if (!swap) {
    std::memcpy(dst, source.data(), count * sizeof(uint16_t));
    return;
  }
  const uint8_t* __restrict src = source.data();
  for (size_t i = 0; i < count; ++i) {
    uint16_t v;
    std::memcpy(&v, src + i * 2, 2);
    v = uint16_t((v >> 8) | (v << 8));
    dst[i] = v;
  }
}

template <bool ReplaceRestart>
inline void DecodeDmaIndices32From16(std::span<const uint8_t> source, xenos::Endian endian,
                                     uint32_t* __restrict dst, size_t count, uint32_t reset_value) {
  const bool swap = endian == xenos::Endian::k8in16 || endian == xenos::Endian::k8in32;
  const uint8_t* __restrict src = source.data();
  for (size_t i = 0; i < count; ++i) {
    uint16_t v;
    std::memcpy(&v, src + i * 2, 2);
    if (swap) {
      v = uint16_t((v >> 8) | (v << 8));
    }
    const uint32_t u = uint32_t(v);
    if constexpr (ReplaceRestart) {
      dst[i] = (u == reset_value) ? UINT32_MAX : u;
    } else {
      dst[i] = u;
    }
  }
}

template <xenos::Endian EndianMode, bool ReplaceRestart>
inline void DecodeDmaIndices32From32Loop(const uint8_t* __restrict src, uint32_t* __restrict dst,
                                         size_t count, uint32_t reset_value) {
  for (size_t i = 0; i < count; ++i) {
    uint32_t v;
    std::memcpy(&v, src + i * 4, 4);
    v = xenos::GpuSwap(v, EndianMode) & xenos::kVertexIndexMask;
    if constexpr (ReplaceRestart) {
      dst[i] = (v == reset_value) ? UINT32_MAX : v;
    } else {
      dst[i] = v;
    }
  }
}

inline void DecodeDmaIndices32(std::span<const uint8_t> source, xenos::IndexFormat format,
                               xenos::Endian endian, uint32_t* __restrict dst, size_t count,
                               bool replace_restart = false, uint32_t reset_value = 0) {
  if (format == xenos::IndexFormat::kInt16) {
    if (replace_restart) {
      DecodeDmaIndices32From16<true>(source, endian, dst, count, reset_value);
    } else {
      DecodeDmaIndices32From16<false>(source, endian, dst, count, reset_value);
    }
    return;
  }
  const uint8_t* src = source.data();
  switch (endian) {
    case xenos::Endian::k8in16:
      replace_restart ? DecodeDmaIndices32From32Loop<xenos::Endian::k8in16, true>(
                            src, dst, count, reset_value)
                      : DecodeDmaIndices32From32Loop<xenos::Endian::k8in16, false>(
                            src, dst, count, reset_value);
      break;
    case xenos::Endian::k8in32:
      replace_restart ? DecodeDmaIndices32From32Loop<xenos::Endian::k8in32, true>(
                            src, dst, count, reset_value)
                      : DecodeDmaIndices32From32Loop<xenos::Endian::k8in32, false>(
                            src, dst, count, reset_value);
      break;
    case xenos::Endian::k16in32:
      replace_restart ? DecodeDmaIndices32From32Loop<xenos::Endian::k16in32, true>(
                            src, dst, count, reset_value)
                      : DecodeDmaIndices32From32Loop<xenos::Endian::k16in32, false>(
                            src, dst, count, reset_value);
      break;
    default:
      replace_restart ? DecodeDmaIndices32From32Loop<xenos::Endian::kNone, true>(
                            src, dst, count, reset_value)
                      : DecodeDmaIndices32From32Loop<xenos::Endian::kNone, false>(
                            src, dst, count, reset_value);
      break;
  }
}

inline bool DecodeDmaIndices(std::span<const uint8_t> source, xenos::IndexFormat format,
                             xenos::Endian endian, std::span<uint32_t> indices) {
  const bool wide = format == xenos::IndexFormat::kInt32;
  const size_t stride = wide ? sizeof(uint32_t) : sizeof(uint16_t);
  if (indices.size() > source.size() / stride) {
    return false;
  }
  DecodeDmaIndices32(source, format, endian, indices.data(), indices.size());
  return true;
}

struct ResolveRectangle {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
};

}  // namespace rex::graphics::native
