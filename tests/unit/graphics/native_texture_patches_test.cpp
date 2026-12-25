// Texture patches in the Native renderer: the guest texture as a patch gets it, the hash patches are
// registered by, the DDS a patch gives back, and the threads that run them. No Vulkan device needed.

#include <chrono>
#include <cstdint>
#include <cstring>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/texture_patch.h>

#include "../../../src/graphics/native/texture_patches.h"

using namespace rex::graphics;
using native::PatchFamily;

namespace {

std::vector<uint8_t> MakeDds(uint32_t width, uint32_t height, uint32_t mips, uint32_t four_cc,
                             size_t data_bytes) {
  std::vector<uint8_t> file(4 + 124 + data_bytes);
  std::memcpy(file.data(), "DDS ", 4);
  const auto put = [&](size_t word, uint32_t value) {
    std::memcpy(file.data() + 4 + word * 4, &value, 4);
  };
  put(0, 124);
  put(2, height);
  put(3, width);
  put(6, mips);
  put(18, 32);
  if (four_cc) {
    put(19, 0x4);
    put(20, four_cc);
  } else {
    put(19, 0x40 | 0x1);
    put(21, 32);
    put(22, 0x00FF0000);
    put(23, 0x0000FF00);
    put(24, 0x000000FF);
    put(25, 0xFF000000);
  }
  for (size_t i = 0; i < data_bytes; ++i) {
    file[4 + 124 + i] = uint8_t(i * 7 + 3);
  }
  return file;
}

constexpr uint32_t kDxt5 = 0x35545844;  // "DXT5"

bool DoubleSize(uint64_t, uint32_t width, uint32_t height, const uint8_t* data, size_t size,
                std::vector<uint8_t>& dds, void*) {
  dds = MakeDds(width * 2, height * 2, 1, 0, size * 4);
  dds.back() = data[0];
  return true;
}

bool GiveNothing(uint64_t, uint32_t, uint32_t, const uint8_t*, size_t, std::vector<uint8_t>&,
                 void*) {
  return false;
}

}  // namespace

TEST_CASE("patch top level: untiled and endian-swapped", "[native][texture_patch]") {
  constexpr uint32_t kSize = 64;
  constexpr uint32_t kPitch = kSize * 4;
  std::vector<uint8_t> tiled(size_t(kPitch) * kSize), linear_guest(tiled.size());
  for (uint32_t y = 0; y < kSize; ++y) {
    for (uint32_t x = 0; x < kSize; ++x) {
      const uint8_t texel[4] = {0xA0, 0xB0, uint8_t(y), uint8_t(x)};
      std::memcpy(&tiled[size_t(texture_util::GetTiledOffset2D(int32_t(x), int32_t(y), kSize, 2))],
                  texel, 4);
      std::memcpy(&linear_guest[(size_t(y) * kSize + x) * 4], texel, 4);
    }
  }
  const auto from_tiled = native::LinearTopLevel(tiled, PatchFamily::k8888, kSize, kSize, kPitch,
                                                 true, xenos::Endian::k8in32);
  REQUIRE(from_tiled.size() == tiled.size());
  CHECK(from_tiled == native::LinearTopLevel(linear_guest, PatchFamily::k8888, kSize, kSize, kPitch,
                                             false, xenos::Endian::k8in32));
  const uint8_t* const texel = &from_tiled[(5 * kSize + 9) * 4];
  CHECK(texel[0] == 9);
  CHECK(texel[1] == 5);
  CHECK(texel[2] == 0xB0);
  CHECK(texel[3] == 0xA0);

  const auto swapped16 = native::LinearTopLevel(linear_guest, PatchFamily::k8888, kSize, kSize,
                                                kPitch, false, xenos::Endian::k8in16);
  CHECK(swapped16[0] == 0xB0);
  CHECK(swapped16[1] == 0xA0);
  const auto halves = native::LinearTopLevel(linear_guest, PatchFamily::k8888, kSize, kSize, kPitch,
                                             false, xenos::Endian::k16in32);
  CHECK(halves[2] == 0xA0);
  CHECK(halves[3] == 0xB0);

  linear_guest.pop_back();
  CHECK(native::LinearTopLevel(linear_guest, PatchFamily::k8888, kSize, kSize, kPitch, false,
                               xenos::Endian::k8in32)
            .empty());
}

TEST_CASE("patch hash covers the format and the size", "[native][texture_patch]") {
  const std::vector<uint8_t> data(4096, 0x5A);
  const uint64_t hash = native::TexturePatchHash(data, PatchFamily::kBc3, 64, 64);
  CHECK(hash == native::TexturePatchHash(data, PatchFamily::kBc3, 64, 64));
  CHECK(hash != native::TexturePatchHash(data, PatchFamily::kBc2, 64, 64));
  CHECK(hash != native::TexturePatchHash(data, PatchFamily::kBc3, 128, 32));
}

TEST_CASE("patch DDS files", "[native][texture_patch]") {
  // 8x8, 4x4, 2x2 and 1x1 in DXT5: 4, 1, 1 and 1 blocks.
  const auto blocks = MakeDds(8, 8, 4, kDxt5, 7 * 16);
  const auto parsed = native::ParsePatchDds(blocks, PatchFamily::kBc3);
  REQUIRE(parsed);
  CHECK(parsed->width == 8);
  REQUIRE(parsed->levels.size() == 4);
  CHECK(parsed->levels[0].size() == 64);
  CHECK(parsed->levels[3].size() == 16);
  CHECK(parsed->levels[1][0] == blocks[128 + 64]);

  CHECK_FALSE(native::ParsePatchDds(blocks, PatchFamily::kBc1));
  CHECK_FALSE(native::ParsePatchDds(std::span(blocks).first(blocks.size() - 1), PatchFamily::kBc3));
  CHECK_FALSE(native::ParsePatchDds(std::span(blocks).first(100), PatchFamily::kBc3));
  // One level more than an 8x8 image has, and a width that isn't whole blocks.
  CHECK_FALSE(native::ParsePatchDds(MakeDds(8, 8, 5, kDxt5, 8 * 16), PatchFamily::kBc3));
  CHECK_FALSE(native::ParsePatchDds(MakeDds(6, 8, 1, kDxt5, 64), PatchFamily::kBc3));

  const auto texels = native::ParsePatchDds(MakeDds(6, 3, 2, 0, (18 + 3) * 4), PatchFamily::k8888);
  REQUIRE(texels);
  CHECK(texels->levels[1].size() == 12);
}

TEST_CASE("patch workers give back what a patch made", "[native][texture_patch]") {
  ClearTexturePatches();
  RegisterTexturePatch(1, 32, 32, &DoubleSize, nullptr);
  RegisterTexturePatch(2, 32, 32, &GiveNothing, nullptr);
  CHECK(native::IsPatchCandidate(xenos::TextureFormat::k_8_8_8_8, 32, 32));
  CHECK_FALSE(native::IsPatchCandidate(xenos::TextureFormat::k_8_8_8_8, 64, 32));
  CHECK_FALSE(native::IsPatchCandidate(xenos::TextureFormat::k_5_6_5, 32, 32));

  native::TexturePatchWorkers workers;
  CHECK(workers.TakeReady().empty());
  for (const uint64_t hash : {2, 1}) {
    native::PatchJob job;
    job.key.width = job.key.height = 32;
    job.hash = hash;
    job.family = PatchFamily::k8888;
    job.width = job.height = 32;
    job.generation = 7;
    job.linear.assign(32 * 32 * 4, 0x42);
    workers.Queue(std::move(job));
  }
  std::vector<native::PatchResult> ready;
  for (int tries = 0; ready.empty() && tries < 500; ++tries) {
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
    ready = workers.TakeReady();
  }
  REQUIRE(ready.size() == 1);
  CHECK(ready[0].hash == 1);
  CHECK(ready[0].generation == 7);
  CHECK(ready[0].key.width == 32);
  CHECK(ready[0].levels.width == 64);
  CHECK(ready[0].levels.levels[0].back() == 0x42);
  ClearTexturePatches();
}
