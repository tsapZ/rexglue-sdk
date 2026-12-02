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

// Host-side helpers that never touch the GPU API, so tests and non-GPU users can include them
// without its headers (which only exist with the GPU backend, off by default on Windows).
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

// Clears the epoch of every slot whose backing guest memory overlaps
// [start, start + length), so only the slots a texture or resolve change affects
// fall through to the slow path. Slots with no guest backing (fallbacks) never
// overlap and are left warm.
template <typename SlotRange>
constexpr size_t InvalidateRawFetchSlots(SlotRange&& slots, uint32_t start, uint32_t length) {
  if (!length) {
    return 0;
  }
  size_t cleared = 0;
  for (auto& slot : slots) {
    if (RawFetchSlotOverlapsRange(slot.guest_ranges, start, length)) {
      slot.epoch = 0;
      ++cleared;
    }
  }
  return cleared;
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

// A 3D texture rendered on the GPU: the guest resolves each Z slice with copy_dest_array, pointing
// RB_COPY_DEST_BASE at the group of 8 slices holding it and selecting the slice in the group with
// copy_dest_slice. Each group is one 8-layer resolve image; a fetch of the whole volume copies
// the groups' layers into the depth slices of a cached 3D image.
constexpr uint32_t kResolvedVolumeGroupDepth = 8;
constexpr uint32_t kMaxResolvedVolumeGroups = 8;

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

// Host pixels of one EDRAM tile of a target: 80x16 samples, half as wide for
// 64bpp formats and 4x MSAA, half as tall for 2x and 4x MSAA.
constexpr std::pair<uint32_t, uint32_t> GetEdramTileHostExtentPixels(
    xenos::MsaaSamples samples, bool is_64bpp, uint32_t scale_x, uint32_t scale_y) {
  const uint32_t width = xenos::kEdramTileWidthSamples >>
                         ((samples >= xenos::MsaaSamples::k4X ? 1 : 0) + (is_64bpp ? 1 : 0));
  const uint32_t height =
      xenos::kEdramTileHeightSamples >> (samples >= xenos::MsaaSamples::k2X ? 1 : 0);
  return {width * scale_x, height * scale_y};
}

struct ResolveRectangle {
  uint32_t x;
  uint32_t y;
  uint32_t width;
  uint32_t height;
};

// Destination host-pixel rectangles covering absolute EDRAM tiles [start, end) of a target at
// `base` (at most 3: the partial first row, whole rows, the partial last row).
inline void GetEdramTransferRectangles(uint32_t start, uint32_t end, uint32_t base,
                                       uint32_t pitch_tiles, xenos::MsaaSamples samples,
                                       bool is_64bpp, uint32_t scale_x, uint32_t scale_y,
                                       uint32_t tile_count, std::vector<ResolveRectangle>& out) {
  out.clear();
  if (end <= start || !pitch_tiles) {
    return;
  }
  const auto [tile_width, tile_height] =
      GetEdramTileHostExtentPixels(samples, is_64bpp, scale_x, scale_y);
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
      out.push_back({x_tiles * tile_width, y_tiles * tile_height, w_tiles * tile_width,
                     h_tiles * tile_height});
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

}  // namespace rex::graphics::native
