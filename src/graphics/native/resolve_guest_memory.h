#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <type_traits>

#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/xenos.h>
#include <rex/platform.h>

#include "host_helpers.h"

namespace rex::graphics::native {

// The tiled byte offset of each 32-bit texel inside one 32x32 tile (4 KB). For 32-bit texels
// GetTiledOffset2D(x, y, pitch, 2) is the tile's index ((x >> 5) + (y >> 5) * (align(pitch, 32) >> 5))
// times 4 KB plus this table's entry for (x & 31, y & 31): the formula per texel cost about 3 ms per
// 1280x704 store on the command processor thread.
inline const std::array<uint16_t, 32 * 32>& TiledOffsets32bpp() {
  static const std::array<uint16_t, 32 * 32> table = [] {
    std::array<uint16_t, 32 * 32> offsets{};
    for (int32_t y = 0; y < 32; ++y) {
      for (int32_t x = 0; x < 32; ++x) {
        offsets[y * 32 + x] = uint16_t(texture_util::GetTiledOffset2D(x, y, 32, 2));
      }
    }
    return offsets;
  }();
  return table;
}

// What every tiled 32-bit store checks before it writes anything: the rectangle inside the pitch
// and the texture limits, a known endian, and the entire tiled extent inside `guest` (so none of
// the writes can fail partway).
inline bool TiledResolve32Fits(std::span<uint8_t> guest, uint32_t pitch,
                               const ResolveRectangle& rect, xenos::Endian128 endian) {
  if (!rect.width || !rect.height || !pitch || rect.x >= pitch || rect.width > pitch - rect.x ||
      rect.y >= xenos::kTexture2DCubeMaxWidthHeight ||
      rect.height > xenos::kTexture2DCubeMaxWidthHeight - rect.y ||
      pitch > xenos::kTexture2DCubeMaxWidthHeight || uint32_t(endian) > 3) {
    return false;
  }
  return texture_util::GetTiledAddressUpperBound2D(rect.x + rect.width, rect.y + rect.height,
                                                   pitch, 2) <= guest.size();
}

// A range of guest bytes, from a tiled 32-bit texture's address on.
struct TiledRows {
  size_t offset = 0;
  size_t size = 0;
};

// The bytes of `rect` if it covers whole rows of tiles, so every byte of them is one of its texels;
// empty otherwise.
inline TiledRows WholeTileRows32bpp(uint32_t pitch, const ResolveRectangle& rect) {
  if (!pitch || !rect.height || rect.x || ((rect.width | rect.y | rect.height) & 31) ||
      rect.width != ((pitch + 31) & ~UINT32_C(31))) {
    return {};
  }
  const size_t row_size = size_t(rect.width >> 5) << 12;
  return {(rect.y >> 5) * row_size, (rect.height >> 5) * row_size};
}

// Writes rect's texels, texel_at(x, y) relative to the rectangle, as tiled 32-bit words, one at a
// time (the reference the faster stores below are tested against).
template <typename TexelAt>
inline bool StoreTiledResolve32(std::span<uint8_t> guest, uint32_t pitch,
                                const ResolveRectangle& rect, xenos::Endian128 endian,
                                TexelAt&& texel_at) {
  if (!TiledResolve32Fits(guest, pitch, rect, endian)) {
    return false;
  }
  const auto& table = TiledOffsets32bpp();
  const size_t tiles_per_row = (pitch + 31) >> 5;
  const auto dword_endian = xenos::Endian(endian);
  for (uint32_t y = 0; y < rect.height; ++y) {
    const uint32_t guest_y = rect.y + y;
    const size_t row_tiles = size_t(guest_y >> 5) * tiles_per_row;
    const uint16_t* row_offsets = table.data() + (guest_y & 31) * 32;
    for (uint32_t x = 0; x < rect.width; ++x) {
      const uint32_t guest_x = rect.x + x;
      const size_t offset = ((row_tiles + (guest_x >> 5)) << 12) + row_offsets[guest_x & 31];
      const uint32_t texel = xenos::GpuSwap(uint32_t(texel_at(x, y)), dword_endian);
      std::memcpy(guest.data() + offset, &texel, sizeof(texel));
    }
  }
  return true;
}

// Walks rect's texels row by row: four(x, y, dest) for texels x..x+3 whose guest x starts at a
// multiple of 4, one(x, y, dest) for the rest of the row (x and y relative to the rectangle).
// Those four are 16 consecutive bytes in guest memory: GetTiledOffset2D for 32-bit texels puts x
// bits 0-1 at byte bits 2-3 and x bit 2 at bit 5 (texels 4-7 follow 32 bytes later). One offset
// and one 16-byte store per four texels: a 1280x704 depth store, which Spyro's Adventure has the
// command processor thread do every frame, ran about 3 times as fast this way with SSE2 as texel
// by texel (2026-12-12, both in one standalone program, the same bytes).
// The caller has checked TiledResolve32Fits. The rectangle comes by value here and in the stores
// below, so the compiler needn't read it again after each byte store (which may alias it).
template <typename Four, typename One>
inline void ForEachTiledResolve32(uint8_t* guest, uint32_t pitch, const ResolveRectangle rect,
                                  Four&& four, One&& one) {
  const uint16_t* table = TiledOffsets32bpp().data();
  const size_t tiles_per_row = (pitch + 31) >> 5;
  for (uint32_t y = 0; y < rect.height; ++y) {
    const uint32_t guest_y = rect.y + y;
    const size_t row_tiles = size_t(guest_y >> 5) * tiles_per_row;
    const uint16_t* row_offsets = table + (guest_y & 31) * 32;
    const auto at = [&](uint32_t x) {
      const uint32_t guest_x = rect.x + x;
      return guest + ((row_tiles + (guest_x >> 5)) << 12) + row_offsets[guest_x & 31];
    };
    uint32_t x = 0;
    for (; x < rect.width && ((rect.x + x) & 3); ++x) {
      one(x, y, at(x));
    }
    for (; rect.width - x >= 4; x += 4) {
      four(x, y, at(x));
    }
    for (; x < rect.width; ++x) {
      one(x, y, at(x));
    }
  }
}

// Calls f with the endian as a compile-time constant (std::integral_constant), and below with a
// bool: the stores' loops then hold no choice per texel (with the endian and the depth format
// chosen inside the loop, that depth store was only about 1.7 times as fast as texel by texel).
template <typename F>
inline void WithEndian(xenos::Endian endian, F&& f) {
  switch (endian) {
    case xenos::Endian::k8in16:
      f(std::integral_constant<xenos::Endian, xenos::Endian::k8in16>{});
      return;
    case xenos::Endian::k8in32:
      f(std::integral_constant<xenos::Endian, xenos::Endian::k8in32>{});
      return;
    case xenos::Endian::k16in32:
      f(std::integral_constant<xenos::Endian, xenos::Endian::k16in32>{});
      return;
    default:
      f(std::integral_constant<xenos::Endian, xenos::Endian::kNone>{});
      return;
  }
}

template <typename F>
inline void WithBool(bool value, F&& f) {
  if (value) {
    f(std::true_type{});
  } else {
    f(std::false_type{});
  }
}

#if REX_ARCH_AMD64
// xenos::GpuSwap of four 32-bit words.
template <xenos::Endian kEndian>
inline __m128i GpuSwap4(__m128i value) {
  if constexpr (kEndian == xenos::Endian::k8in32 || kEndian == xenos::Endian::k16in32) {
    value = _mm_or_si128(_mm_slli_epi32(value, 16), _mm_srli_epi32(value, 16));
  }
  if constexpr (kEndian == xenos::Endian::k8in32 || kEndian == xenos::Endian::k8in16) {
    value = _mm_or_si128(_mm_slli_epi16(value, 8), _mm_srli_epi16(value, 8));
  }
  return value;
}

// xenos::Float32To20e4(f, true) of four floats; false (nothing in `out`) when a lane needs the
// denormal path, a shift per lane that SSE2 doesn't have (depths below 2^-14: rare).
inline bool Float32To20e4x4(__m128 f, __m128i& out) {
  const __m128i bits = _mm_castps_si128(f);
  // Above 0 only: not -0, a negative or NaN (all 0).
  const __m128i positive = _mm_castps_si128(_mm_cmpgt_ps(f, _mm_setzero_ps()));
  if (_mm_movemask_epi8(
          _mm_and_si128(positive, _mm_cmplt_epi32(bits, _mm_set1_epi32(0x38800000))))) {
    return false;
  }
  const __m128i saturate = _mm_cmpgt_epi32(bits, _mm_set1_epi32(0x3FFFFFF7));
  // The exponent rebiased, rounded to nearest even, and the low 3 bits dropped.
  __m128i value = _mm_add_epi32(bits, _mm_set1_epi32(int32_t(0xC8000000u)));
  value = _mm_add_epi32(value, _mm_add_epi32(_mm_set1_epi32(3),
                                             _mm_and_si128(_mm_srli_epi32(value, 3),
                                                           _mm_set1_epi32(1))));
  value = _mm_and_si128(_mm_srli_epi32(value, 3), _mm_set1_epi32(0xFFFFFF));
  value = _mm_or_si128(_mm_andnot_si128(saturate, value),
                       _mm_and_si128(saturate, _mm_set1_epi32(0xFFFFFF)));
  out = _mm_and_si128(value, positive);
  return true;
}
#endif  // REX_ARCH_AMD64

// A 24-bit unorm depth: 0 for NaN and anything at or below 0, 1 and above to the maximum.
inline uint32_t DepthToUnorm24(float value) {
  const float clamped = value > 0.0f ? std::min(value, 1.0f) : 0.0f;
  return uint32_t(std::nearbyint(clamped * 16777215.0f));
}

inline bool StoreTiledResolveRgba8(std::span<uint8_t> guest, uint32_t pitch,
                                   const ResolveRectangle rect, xenos::Endian128 endian,
                                   std::span<const uint8_t> pixels) {
  constexpr uint32_t kTexelBytes = 4;
  if (pixels.size() != uint64_t(rect.width) * rect.height * kTexelBytes ||
      !TiledResolve32Fits(guest, pitch, rect, endian)) {
    return false;
  }
  const uint8_t* data = pixels.data();
  const size_t row_bytes = size_t(rect.width) * kTexelBytes;
  WithEndian(xenos::Endian(endian), [&](auto endian_constant) {
    constexpr xenos::Endian kEndian = decltype(endian_constant)::value;
    const auto one = [&](uint32_t x, uint32_t y, uint8_t* dest) {
      uint32_t texel;
      std::memcpy(&texel, data + y * row_bytes + size_t(x) * kTexelBytes, sizeof(texel));
      texel = xenos::GpuSwap(texel, kEndian);
      std::memcpy(dest, &texel, sizeof(texel));
    };
    ForEachTiledResolve32(
        guest.data(), pitch, rect,
        [&](uint32_t x, uint32_t y, uint8_t* dest) {
#if REX_ARCH_AMD64
          const __m128i texels = _mm_loadu_si128(
              reinterpret_cast<const __m128i*>(data + y * row_bytes + size_t(x) * kTexelBytes));
          _mm_storeu_si128(reinterpret_cast<__m128i*>(dest), GpuSwap4<kEndian>(texels));
#else
          for (uint32_t i = 0; i < 4; ++i) {
            one(x + i, y, dest + i * kTexelBytes);
          }
#endif
        },
        one);
  });
  return true;
}

// A depth resolve's guest words: the 24-bit depth (20e4 float or unorm) over the 8-bit stencil.
// `depth` holds the rectangle's depths as floats at guest resolution (the way depth_pack_rgba8.comp
// reads them for shaders); `stencil` the source's stencil bytes at host resolution,
// `stencil_width` per row, of which the top-left host pixel of each guest pixel is taken (scale_x
// by scale_y host pixels per guest pixel); empty for a stencil of 0 (a multisampled source, as
// depth_pack_rgba8.comp packs it). A stencil that doesn't reach every guest pixel's byte is left
// out the same way: the depth still goes in.
inline bool StoreTiledResolveDepth(std::span<uint8_t> guest, uint32_t pitch,
                                   const ResolveRectangle rect, xenos::Endian128 endian,
                                   std::span<const uint8_t> depth, bool float_depth,
                                   std::span<const uint8_t> stencil, uint32_t stencil_width,
                                   uint32_t scale_x, uint32_t scale_y) {
  if (depth.size() != uint64_t(rect.width) * rect.height * sizeof(float) ||
      !TiledResolve32Fits(guest, pitch, rect, endian)) {
    return false;
  }
  const bool have_stencil =
      !stencil.empty() && scale_x && scale_y &&
      uint64_t(rect.height - 1) * scale_y * stencil_width + uint64_t(rect.width - 1) * scale_x <
          stencil.size();
  const uint8_t* data = depth.data();
  const uint8_t* stencil_data = stencil.data();
  const size_t stencil_row = size_t(scale_y) * stencil_width;
  const auto stencil_at = [&](uint32_t x, uint32_t y) -> uint32_t {
    return have_stencil ? stencil_data[y * stencil_row + size_t(x) * scale_x] : 0;
  };
  WithEndian(xenos::Endian(endian), [&](auto endian_constant) {
    WithBool(float_depth, [&](auto float_constant) {
      constexpr xenos::Endian kEndian = decltype(endian_constant)::value;
      constexpr bool kFloat = decltype(float_constant)::value;
      const auto one = [&](uint32_t x, uint32_t y, uint8_t* dest) {
        float value;
        std::memcpy(&value, data + (size_t(y) * rect.width + x) * sizeof(float), sizeof(value));
        const uint32_t depth24 = kFloat ? xenos::Float32To20e4(value, true) : DepthToUnorm24(value);
        const uint32_t word = xenos::GpuSwap((depth24 << 8) | stencil_at(x, y), kEndian);
        std::memcpy(dest, &word, sizeof(word));
      };
      ForEachTiledResolve32(
          guest.data(), pitch, rect,
          [&](uint32_t x, uint32_t y, uint8_t* dest) {
#if REX_ARCH_AMD64
            const __m128 values = _mm_loadu_ps(reinterpret_cast<const float*>(
                data + (size_t(y) * rect.width + x) * sizeof(float)));
            __m128i depth24;
            if constexpr (kFloat) {
              if (!Float32To20e4x4(values, depth24)) [[unlikely]] {
                for (uint32_t i = 0; i < 4; ++i) {
                  one(x + i, y, dest + i * sizeof(uint32_t));
                }
                return;
              }
            } else {
              // maxps gives its second operand for NaN, so NaN becomes 0 as in DepthToUnorm24;
              // the conversion rounds by the current mode, as std::nearbyint does.
              const __m128 clamped =
                  _mm_min_ps(_mm_max_ps(values, _mm_setzero_ps()), _mm_set1_ps(1.0f));
              depth24 = _mm_cvtps_epi32(_mm_mul_ps(clamped, _mm_set1_ps(16777215.0f)));
            }
            __m128i words = _mm_slli_epi32(depth24, 8);
            if (have_stencil) {
              uint32_t bytes;
              if (scale_x == 1) {
                std::memcpy(&bytes, stencil_data + y * stencil_row + x, sizeof(bytes));
              } else {
                bytes = stencil_at(x, y) | stencil_at(x + 1, y) << 8 |
                        stencil_at(x + 2, y) << 16 | stencil_at(x + 3, y) << 24;
              }
              const __m128i zero = _mm_setzero_si128();
              words = _mm_or_si128(
                  words, _mm_unpacklo_epi16(
                             _mm_unpacklo_epi8(_mm_cvtsi32_si128(int32_t(bytes)), zero), zero));
            }
            _mm_storeu_si128(reinterpret_cast<__m128i*>(dest), GpuSwap4<kEndian>(words));
#else
            for (uint32_t i = 0; i < 4; ++i) {
              one(x + i, y, dest + i * sizeof(uint32_t));
            }
#endif
          },
          one);
    });
  });
  return true;
}

}  // namespace rex::graphics::native
