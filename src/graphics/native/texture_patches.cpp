#include "texture_patches.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstring>
#include <utility>

#include <xxhash.h>

#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/texture_patch.h>
#include <rex/logging.h>

namespace rex::graphics::native {
namespace {

// DDS_HEADER, after the "DDS " magic.
struct DdsHeader {
  uint32_t size, flags, height, width, pitch_or_linear_size, depth, mip_map_count;
  uint32_t reserved1[11];
  struct {
    uint32_t size, flags, four_cc, rgb_bit_count, r_mask, g_mask, b_mask, a_mask;
  } pixel_format;
  uint32_t caps, caps2, caps3, caps4, reserved2;
};
static_assert(sizeof(DdsHeader) == 124);
constexpr size_t kDdsDataOffset = 4 + sizeof(DdsHeader);
constexpr uint32_t kPixelFormatAlpha = 0x1;
constexpr uint32_t kPixelFormatFourCc = 0x4;

constexpr uint32_t FourCc(char a, char b, char c, char d) {
  return uint32_t(uint8_t(a)) | uint32_t(uint8_t(b)) << 8 | uint32_t(uint8_t(c)) << 16 |
         uint32_t(uint8_t(d)) << 24;
}

constexpr uint32_t BlockEdge(PatchFamily family) { return family == PatchFamily::k8888 ? 1 : 4; }

constexpr uint32_t BlockBytes(PatchFamily family) {
  switch (family) {
    case PatchFamily::k8888:
      return 4;
    case PatchFamily::kBc1:
      return 8;
    default:
      return 16;
  }
}

std::optional<PatchFamily> GetDdsFamily(const DdsHeader& header) {
  const auto& format = header.pixel_format;
  if (format.flags & kPixelFormatFourCc) {
    switch (format.four_cc) {
      case FourCc('D', 'X', 'T', '1'):
        return PatchFamily::kBc1;
      case FourCc('D', 'X', 'T', '3'):
        return PatchFamily::kBc2;
      case FourCc('D', 'X', 'T', '5'):
        return PatchFamily::kBc3;
      default:
        return std::nullopt;
    }
  }
  // B, G, R, A in memory, as the guest's texels are after the endian swap.
  if ((format.flags & kPixelFormatAlpha) && format.rgb_bit_count == 32 &&
      format.r_mask == 0x00FF0000 && format.g_mask == 0x0000FF00 && format.b_mask == 0x000000FF &&
      format.a_mask == 0xFF000000) {
    return PatchFamily::k8888;
  }
  return std::nullopt;
}

}  // namespace

std::optional<PatchFamily> GetPatchFamily(xenos::TextureFormat format) {
  switch (format) {
    case xenos::TextureFormat::k_DXT1:
      return PatchFamily::kBc1;
    case xenos::TextureFormat::k_DXT2_3:
      return PatchFamily::kBc2;
    case xenos::TextureFormat::k_DXT4_5:
      return PatchFamily::kBc3;
    case xenos::TextureFormat::k_8_8_8_8:
      return PatchFamily::k8888;
    default:
      return std::nullopt;
  }
}

bool IsPatchCandidate(xenos::TextureFormat format, uint32_t width, uint32_t height) {
  const auto family = GetPatchFamily(format);
  // Larger 8888 textures are mostly render targets, not atlases.
  return family && width >= 32 && height >= 32 &&
         (*family != PatchFamily::k8888 || (width <= 1024 && height <= 1024)) &&
         HasTexturePatchSize(width, height);
}

std::vector<uint8_t> LinearTopLevel(std::span<const uint8_t> guest, PatchFamily family,
                                    uint32_t width, uint32_t height, uint32_t row_pitch_bytes,
                                    bool tiled, xenos::Endian endian) {
  const uint32_t block_bytes = BlockBytes(family);
  const uint32_t block_bytes_log2 = uint32_t(std::countr_zero(block_bytes));
  const uint32_t edge = BlockEdge(family);
  const uint32_t blocks_x = (width + edge - 1) / edge;
  const uint32_t blocks_y = (height + edge - 1) / edge;
  std::vector<uint8_t> linear(size_t(blocks_x) * blocks_y * block_bytes);
  uint8_t* target = linear.data();
  for (uint32_t y = 0; y < blocks_y; ++y) {
    for (uint32_t x = 0; x < blocks_x; ++x, target += block_bytes) {
      const size_t offset =
          tiled ? size_t(texture_util::GetTiledOffset2D(
                      int32_t(x), int32_t(y), row_pitch_bytes / block_bytes, block_bytes_log2))
                : size_t(y) * row_pitch_bytes + size_t(x) * block_bytes;
      if (offset > guest.size() || guest.size() - offset < block_bytes) {
        return {};
      }
      std::memcpy(target, guest.data() + offset, block_bytes);
    }
  }
  // As in DecodeTextureLevels: byte i of a texel is byte i ^ swap of the guest's.
  constexpr std::array<size_t, 4> kByteXor{0, 1, 3, 2};
  if (const size_t swap = kByteXor[uint32_t(endian) & 3]) {
    for (size_t i = 0; i < linear.size(); i += 4) {
      const std::array<uint8_t, 4> word{linear[i], linear[i + 1], linear[i + 2], linear[i + 3]};
      for (size_t byte = 0; byte < 4; ++byte) {
        linear[i + byte] = word[byte ^ swap];
      }
    }
  }
  return linear;
}

uint64_t TexturePatchHash(std::span<const uint8_t> linear, PatchFamily family, uint32_t width,
                          uint32_t height) {
  return XXH3_64bits_withSeed(linear.data(), linear.size(),
                              uint64_t(family) | uint64_t(width) << 8 | uint64_t(height) << 24);
}

std::optional<PatchedLevels> ParsePatchDds(std::span<const uint8_t> file, PatchFamily family) {
  if (file.size() < kDdsDataOffset || std::memcmp(file.data(), "DDS ", 4) != 0) {
    return std::nullopt;
  }
  DdsHeader header;
  std::memcpy(&header, file.data() + 4, sizeof(header));
  const uint32_t edge = BlockEdge(family);
  const uint32_t mips = std::max(uint32_t(1), header.mip_map_count);
  if (GetDdsFamily(header) != family || !header.width || !header.height || header.width % edge ||
      header.height % edge || header.width > 16384 || header.height > 16384 ||
      mips > uint32_t(std::bit_width(std::max(header.width, header.height)))) {
    return std::nullopt;
  }
  PatchedLevels out;
  out.width = header.width;
  out.height = header.height;
  size_t offset = kDdsDataOffset;
  for (uint32_t mip = 0; mip < mips; ++mip) {
    const size_t blocks_x = (std::max(1u, header.width >> mip) + edge - 1) / edge;
    const size_t blocks_y = (std::max(1u, header.height >> mip) + edge - 1) / edge;
    const size_t bytes = blocks_x * blocks_y * BlockBytes(family);
    if (file.size() - offset < bytes) {
      return std::nullopt;
    }
    const uint8_t* const begin = file.data() + offset;
    out.levels.emplace_back(begin, begin + bytes);
    offset += bytes;
  }
  return out;
}

TexturePatchWorkers::~TexturePatchWorkers() {
  {
    std::lock_guard lock(mutex_);
    stop_ = true;
  }
  wake_.notify_all();
  for (std::thread& thread : threads_) {
    thread.join();
  }
}

void TexturePatchWorkers::Queue(PatchJob job) {
  std::lock_guard lock(mutex_);
  if (threads_.empty()) {
    for (int i = 0; i < 2; ++i) {
      threads_.emplace_back([this] { Run(); });
    }
  }
  jobs_.push_back(std::move(job));
  wake_.notify_one();
}

std::vector<PatchResult> TexturePatchWorkers::TakeReady() {
  std::vector<PatchResult> ready;
  if (ready_.load(std::memory_order_relaxed)) {
    std::lock_guard lock(mutex_);
    ready.swap(results_);
    ready_.store(false, std::memory_order_relaxed);
  }
  return ready;
}

void TexturePatchWorkers::Run() {
  std::unique_lock lock(mutex_);
  while (true) {
    wake_.wait(lock, [this] { return stop_ || !jobs_.empty(); });
    if (stop_) {
      return;
    }
    const PatchJob job = std::move(jobs_.front());
    jobs_.pop_front();
    lock.unlock();
    const auto start = std::chrono::steady_clock::now();
    std::vector<uint8_t> file;
    std::optional<PatchedLevels> levels;
    // A patch may give nothing: the guest's own texture stays then.
    if (ApplyTexturePatch(job.hash, job.width, job.height, job.linear.data(), job.linear.size(),
                          file)) {
      levels = ParsePatchDds(file, job.family);
      if (!levels) {
        REXGPU_WARN("Texture replacement: the patch of {:016X} ({}x{}) gave a DDS of another format",
                    job.hash, job.width, job.height);
      }
    }
    const auto spent = std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now() - start);
    lock.lock();
    if (levels) {
      results_.push_back({job.key, job.hash, job.generation, job.width, job.height,
                          uint64_t(spent.count()), std::move(*levels)});
      ready_.store(true, std::memory_order_relaxed);
    }
  }
}

}  // namespace rex::graphics::native
