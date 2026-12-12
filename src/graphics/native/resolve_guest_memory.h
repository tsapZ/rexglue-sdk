#pragma once

#include <array>
#include <cstdint>
#include <cstring>
#include <span>

#include <rex/graphics/pipeline/texture/util.h>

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

// Writes rect's texels, texel_at(x, y) relative to the rectangle, as tiled 32-bit words.
template <typename TexelAt>
inline bool StoreTiledResolve32(std::span<uint8_t> guest, uint32_t pitch,
                                const ResolveRectangle& rect, xenos::Endian128 endian,
                                TexelAt&& texel_at) {
  if (!rect.width || !rect.height || !pitch || rect.x >= pitch || rect.width > pitch - rect.x ||
      rect.y >= xenos::kTexture2DCubeMaxWidthHeight ||
      rect.height > xenos::kTexture2DCubeMaxWidthHeight - rect.y ||
      pitch > xenos::kTexture2DCubeMaxWidthHeight || uint32_t(endian) > 3) {
    return false;
  }
  // The caller maps the entire tiled extent so none of the writes can fail partway.
  const uint32_t end = texture_util::GetTiledAddressUpperBound2D(rect.x + rect.width,
                                                                 rect.y + rect.height, pitch, 2);
  if (end > guest.size()) {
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

inline bool StoreTiledResolveRgba8(std::span<uint8_t> guest, uint32_t pitch,
                                   const ResolveRectangle& rect, xenos::Endian128 endian,
                                   std::span<const uint8_t> pixels) {
  constexpr uint32_t kTexelBytes = 4;
  if (pixels.size() != uint64_t(rect.width) * rect.height * kTexelBytes) {
    return false;
  }
  const uint8_t* data = pixels.data();
  const size_t width = rect.width;
  return StoreTiledResolve32(guest, pitch, rect, endian, [data, width](uint32_t x, uint32_t y) {
    uint32_t texel;
    std::memcpy(&texel, data + (size_t(y) * width + x) * kTexelBytes, sizeof(texel));
    return texel;
  });
}

}  // namespace rex::graphics::native
