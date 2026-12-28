#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <optional>
#include <span>
#include <vector>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/pipeline/texture/util.h>

#include "../../../src/graphics/native/draw_chunks.h"
#include "../../../src/graphics/native/draw_profile.h"
#include "../../../src/graphics/native/host_helpers.h"
#include "../../../src/graphics/native/memexport_tracker.h"
#include "../../../src/graphics/native/resolve_guest_memory.h"

using namespace rex::graphics;

TEST_CASE("Native DMA draws decode guest indices", "[gpu][native]") {
  const std::array<uint8_t, 4> index_bytes{0, 6, 0, 7};
  std::array<uint32_t, 2> indices{};
  REQUIRE(native::DecodeDmaIndices(index_bytes, xenos::IndexFormat::kInt16, xenos::Endian::k8in16,
                                   indices));
  CHECK(indices == std::array<uint32_t, 2>{6, 7});
  REQUIRE(native::DecodeDmaIndices(index_bytes, xenos::IndexFormat::kInt32, xenos::Endian::k8in32,
                                   std::span(indices).first(1)));
  CHECK(indices[0] == 0x60007);
  CHECK_FALSE(native::DecodeDmaIndices(index_bytes, xenos::IndexFormat::kInt32,
                                       xenos::Endian::k8in32, indices));
}

TEST_CASE("Native draw runs are cut into chunks completely or not at all", "[gpu][native]") {
  constexpr uint32_t kFull = native::DrawChunker::kChunkDraws;
  constexpr uint32_t kMin = native::DrawChunker::kMinRunDraws;
  // Chunks of a run of `draws` draws whose first pass is `first`.
  const auto cut = [](size_t first, uint32_t draws) {
    std::vector<native::DrawChunk> chunks;
    native::DrawChunker chunker;
    CHECK_FALSE(chunker.CanContinue(first));
    chunker.Begin(first);
    for (uint32_t i = 1; i < draws; ++i) {
      REQUIRE(chunker.CanContinue(first + i));
      if (const auto chunk = chunker.Continue()) {
        chunks.push_back(*chunk);
      }
    }
    if (const auto chunk = chunker.Close()) {
      chunks.push_back(*chunk);
    }
    CHECK_FALSE(chunker.Close());
    return chunks;
  };
  CHECK(cut(7, 1).empty());
  CHECK(cut(7, kMin - 1).empty());
  for (const uint32_t draws : {kMin, kFull - 1, kFull, kFull + 1, kFull * 2, kFull * 3 + 5}) {
    const auto chunks = cut(7, draws);
    CHECK(chunks.size() == (draws + kFull - 1) / kFull);
    size_t next = 7;
    for (const auto& chunk : chunks) {
      CHECK(chunk.first == next);
      CHECK(chunk.count > 0);
      next += chunk.count;
    }
    CHECK(next == 7 + draws);
  }
  native::DrawChunker chunker;
  chunker.Begin(3);
  CHECK_FALSE(chunker.CanContinue(3));
  CHECK_FALSE(chunker.CanContinue(5));
}

TEST_CASE("Native recorded chunks replace a run only when they are exactly it", "[gpu][native]") {
  const std::vector<native::DrawChunk> chunks{{10, 96}, {106, 4}, {200, 96}, {296, 10}};
  const auto at = [&](size_t i) -> const native::DrawChunk& { return chunks[i]; };
  const auto count = [&](size_t& cursor, size_t first, size_t draws) {
    return native::CountRunChunks(at, chunks.size(), cursor, first, draws);
  };
  size_t cursor = 0;
  // A short run without chunks before the first one.
  CHECK(count(cursor, 0, 10) == 0);
  CHECK(cursor == 0);
  CHECK(count(cursor, 10, 100) == 2);
  cursor = 2;
  CHECK(count(cursor, 110, 90) == 0);
  CHECK(cursor == 2);
  // Cut short, too long, or starting earlier: recorded again as a whole.
  CHECK(count(cursor, 200, 100) == 0);
  CHECK(count(cursor, 200, 110) == 0);
  CHECK(count(cursor, 199, 97) == 0);
  CHECK(count(cursor, 200, 106) == 2);
  // Chunks of a run that was recorded without them are passed over.
  cursor = 0;
  CHECK(count(cursor, 200, 106) == 2);
  CHECK(cursor == 2);
  CHECK(count(cursor, 306, 1) == 0);
  CHECK(cursor == 4);
}

TEST_CASE("Native constant writes tell whether anything changed", "[gpu][native]") {
  for (const uint32_t count : {1u, 4u, 7u, 16u, 33u}) {
    std::vector<uint32_t> guest(count);
    std::vector<uint32_t> registers(count, 0);
    for (uint32_t i = 0; i < count; ++i) {
      guest[i] = 0x01020304u + i;
    }
    CHECK(native::CopyAndSwap32Changed(registers.data(), guest.data(), count));
    CHECK(registers[0] == 0x04030201u);
    CHECK_FALSE(native::CopyAndSwap32Changed(registers.data(), guest.data(), count));
    // The last word alone is enough, and the others stay.
    guest[count - 1] ^= 0x80000000u;
    CHECK(native::CopyAndSwap32Changed(registers.data(), guest.data(), count));
    CHECK(registers[count - 1] == ((0x04030201u + ((count - 1) << 24)) ^ 0x80u));
    CHECK_FALSE(native::CopyAndSwap32Changed(registers.data(), guest.data(), count));
  }
}

TEST_CASE("Native draw sections add up", "[gpu][native]") {
  native::DrawSectionTicks sums{};
  const uint64_t start = native::ProfileTicks();
  {
    native::DrawSectionTimer timer(&sums, native::DrawSection::kShaders);
    timer.Next(native::DrawSection::kTextures);
    timer.Next(native::DrawSection::kShaders);
  }
  const uint64_t whole = native::ProfileTicks() - start;
  uint64_t sum = 0;
  for (const uint64_t part : sums) {
    sum += part;
  }
  CHECK(sum <= whole);
  CHECK(sums[size_t(native::DrawSection::kPass)] == 0);
  native::DrawSectionTimer off(nullptr, native::DrawSection::kShaders);
  off.Next(native::DrawSection::kPass);
}

TEST_CASE("Native draw uploads stay inside guest physical memory", "[gpu][native]") {
  CHECK(native::IsPhysicalRange(0, 2));
  CHECK(native::IsPhysicalRange(0x1FFFFFFC, 4));
  CHECK_FALSE(native::IsPhysicalRange(0x1FFFFFFC, 8));
  CHECK_FALSE(native::IsPhysicalRange(0x20000000, 1));
  CHECK_FALSE(native::IsPhysicalRange(0, 0));
  CHECK_FALSE(native::IsPhysicalRange(8, SIZE_MAX));
}

TEST_CASE("Native dirty ranges coalesce without covering clean gaps", "[gpu][native]") {
  using native::PhysicalRange;
  std::vector<PhysicalRange> ranges{
      {0x4000, 0x100}, {0x1100, 0x100}, {0x1080, 0x80}, {0x1000, 0x100},
      {0x1100, 0x100}, {0x2000, 0}, {native::kPhysicalMemorySize - 16, 16}};
  native::CoalescePhysicalRanges(ranges);
  REQUIRE(ranges == std::vector<PhysicalRange>{
                        {0x1000, 0x200}, {0x4000, 0x100},
                        {native::kPhysicalMemorySize - 16, 16}});
  CHECK(native::OverlapsPhysicalRanges(ranges, 0x10FF, 2));
  CHECK_FALSE(native::OverlapsPhysicalRanges(ranges, 0x1200, 0x2E00));
  CHECK(native::OverlapsPhysicalRanges(ranges, 0x1200, 0x2E01));
  CHECK_FALSE(native::OverlapsPhysicalRanges(ranges, 0x1008, 0));
  CHECK_FALSE(native::OverlapsPhysicalRanges(ranges, native::kPhysicalMemorySize, 1));
}

TEST_CASE("Native physical range overlap is inclusive of shared bytes only", "[gpu][native]") {
  // Disjoint ranges never overlap.
  CHECK_FALSE(native::RangesOverlap(0x1000, 0x100, 0x2000, 0x100));
  // Touching at a boundary is not an overlap.
  CHECK_FALSE(native::RangesOverlap(0x1000, 0x100, 0x1100, 0x100));
  CHECK_FALSE(native::RangesOverlap(0x1100, 0x100, 0x1000, 0x100));
  // Partial overlaps in either direction.
  CHECK(native::RangesOverlap(0x1000, 0x200, 0x1100, 0x200));
  CHECK(native::RangesOverlap(0x1100, 0x200, 0x1000, 0x200));
  // Containment, including an identical range.
  CHECK(native::RangesOverlap(0x1000, 0x1000, 0x1800, 0x10));
  CHECK(native::RangesOverlap(0x1800, 0x10, 0x1000, 0x1000));
  CHECK(native::RangesOverlap(0x1000, 0x100, 0x1000, 0x100));
  // Empty ranges never overlap anything.
  CHECK_FALSE(native::RangesOverlap(0x1000, 0, 0x1000, 0x100));
  CHECK_FALSE(native::RangesOverlap(0x1000, 0x100, 0x1000, 0));
  CHECK_FALSE(native::RangesOverlap(0, 0, 0, 0));
  // A range ending at the top of the 512 MB space must not wrap around.
  CHECK_FALSE(native::RangesOverlap(0xFFFFFFF0u, 0x20u, 0, 0x10u));
  CHECK(native::RangesOverlap(0x1FFFFFF0u, 0x10u, 0x1FFFFFF8u, 0x8u));
  CHECK_FALSE(native::RangesOverlap(0x1FFFFFF8u, 0x8u, 0x20000000u, 0x10u));
}

TEST_CASE("Native raw fetch invalidation keeps unrelated slots warm", "[gpu][native]") {
  struct Slot {
    uint64_t epoch = 1;
    native::RawFetchKind kind = native::RawFetchKind::kCached;
    native::RawFetchSlotGuestRanges guest_ranges;
  };
  constexpr uint64_t kLive = 1;
  std::array<Slot, 11> slots{};
  // A cached texture: base range plus a separate mip range.
  slots[0].guest_ranges = {0x1000, 0x2000, 0x8000, 0x1000};
  // A resolved 2D image at the same guest address as the cached texture.
  slots[1].guest_ranges = {0x1000, 0x2000, 0, 0};
  // An unrelated cached texture.
  slots[2].guest_ranges = {0x100000, 0x4000, 0x200000, 0x1000};
  // A fallback slot has no guest backing and must never be touched.
  slots[3].guest_ranges = {};
  // Six resolved cube faces, one slot touching each.
  for (size_t face = 0; face < 6; ++face) {
    slots[4 + face].guest_ranges = {uint32_t(0x300000 + face * 0x10000), 0x4000, 0, 0};
  }
  // A dependent slot at the first face's address: it is tracked by the side table,
  // so the raw scan must leave it for InvalidateDependentFastSlotsForRange.
  slots[10].kind = native::RawFetchKind::kResolvedDependent;
  slots[10].guest_ranges = {0x300000, 0x4000, 0, 0};

  // The resolve overlaps the cached and resolved slots at its address, nothing else.
  CHECK(native::InvalidateRawFetchSlots(std::span(slots), 0x1800, 0x100) == 2);
  CHECK(slots[0].epoch == 0);
  CHECK(slots[1].epoch == 0);
  CHECK(slots[2].epoch == kLive);
  CHECK(slots[3].epoch == kLive);

  // A write into a mip range clears its cached slot too.
  CHECK(native::InvalidateRawFetchSlots(std::span(slots), 0x8800, 0x100) == 1);
  CHECK(slots[0].epoch == 0);
  CHECK(slots[2].epoch == kLive);

  // Invalidating one cube face clears its cached slot and leaves the other five
  // warm; the overlapping dependent slot is skipped for the side-table walk.
  CHECK(native::InvalidateRawFetchSlots(std::span(slots).subspan(4, 7), 0x300000, 0x100) == 1);
  CHECK(slots[4].epoch == 0);
  for (size_t face = 1; face < 6; ++face) {
    CHECK(slots[4 + face].epoch == kLive);
  }
  CHECK(slots[10].epoch == kLive);

  // An empty invalidation clears nothing, and a fallback slot never overlaps.
  CHECK(native::InvalidateRawFetchSlots(std::span(slots), 0x1800, 0) == 0);
  CHECK(slots[2].epoch == kLive);
  CHECK(slots[3].epoch == kLive);
  CHECK_FALSE(native::RawFetchSlotOverlapsRange(slots[3].guest_ranges, 0x1000, 0x100));
}

TEST_CASE("Native pipeline cache saves back off on busy frames", "[gpu][native]") {
  // No save while creation jobs are still reporting, nothing is new, or the count went down.
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(true, 500, 0, 1000, std::nullopt, 0));
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(false, 0, 0, 1000, std::nullopt, 0));
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(false, 10, 10, 1000, std::nullopt, 0));

  // The first attempt is not backed off: with no previous attempt, 128 pipelines
  // pending after 15 idle frames save early, even before frame 120.
  CHECK(native::ShouldAttemptBackgroundPipelineSave(false, 128, 0, 20, std::nullopt, 5));

  // A skipped or failed attempt backs off for 120 frames, even during a burst.
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(false, 500, 0, 119, 0, 0));
  CHECK(native::ShouldAttemptBackgroundPipelineSave(false, 500, 0, 120, 0, 0));

  // After the last creation, 15 idle frames with 128 pipelines pending save early.
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(false, 127, 0, 200, std::nullopt, 190));
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(false, 128, 0, 200, std::nullopt, 186));
  CHECK(native::ShouldAttemptBackgroundPipelineSave(false, 128, 0, 200, std::nullopt, 185));

  // A recent attempt still wins over both paths.
  CHECK_FALSE(native::ShouldAttemptBackgroundPipelineSave(false, 128, 0, 200, 100, 100));
  CHECK(native::ShouldAttemptBackgroundPipelineSave(false, 128, 0, 220, 100, 100));

  // The stored list does not wait for a quiet frame, only for the time since the last look.
  CHECK_FALSE(native::ShouldWriteStoredPipelines(119, 0));
  CHECK(native::ShouldWriteStoredPipelines(120, 0));
  CHECK_FALSE(native::ShouldWriteStoredPipelines(300, 200));
}

TEST_CASE("Native shared vertex page range tracking and invalidation", "[gpu][native]") {
  const auto empty = native::GetPhysicalPageRange(0x1000u, 0);
  CHECK(empty.first == 0u);
  CHECK(empty.second == 0u);

  const auto oob = native::GetPhysicalPageRange(native::kPhysicalMemorySize, 64);
  CHECK(oob.first == 0u);
  CHECK(oob.second == 0u);

  const auto span = native::GetPhysicalPageRange(0x1800u, 0x2000u);
  CHECK(span.first == 1u);
  CHECK(span.second == 3u);

  std::vector<uint64_t> valid(4, 0);
  native::SetPageRangeBits(valid, 1, 3);
  native::SetPageRangeBits(valid, 62, 5);
  native::ClearPageRangeBits(valid, 2, 1);

  uint32_t cursor = 0;
  uint32_t run_first = 0;
  uint32_t run_count = 0;
  REQUIRE(native::FindNextInvalidPageRun(valid, cursor, 70, run_first, run_count));
  CHECK(run_first == 0u);
  CHECK(run_count == 1u);
  REQUIRE(native::FindNextInvalidPageRun(valid, cursor, 70, run_first, run_count));
  CHECK(run_first == 2u);
  CHECK(run_count == 1u);
  REQUIRE(native::FindNextInvalidPageRun(valid, cursor, 70, run_first, run_count));
  CHECK(run_first == 4u);
  CHECK(run_count == 58u);
  REQUIRE(native::FindNextInvalidPageRun(valid, cursor, 70, run_first, run_count));
  CHECK(run_first == 67u);
  CHECK(run_count == 3u);
  CHECK_FALSE(native::FindNextInvalidPageRun(valid, cursor, 70, run_first, run_count));
}

TEST_CASE("Native invalidation widening respects protected texture pages", "[gpu][native]") {
  std::vector<uint64_t> protected_pages(4, 0);

  // Unprotected 256 KiB block widens a single 4 KiB page to the full 64-page block.
  const auto full_block = native::WidenInvalidationPageRange(protected_pages, 0x10000u, 4096u);
  CHECK(full_block.first == 0u);
  CHECK(full_block.second == 64u * 4096u);

  // Protected pages at 5 and 40 constrain page 16 to [6, 39].
  native::SetPageRangeBits(protected_pages, 5, 1);
  native::SetPageRangeBits(protected_pages, 40, 1);
  const auto bounded = native::WidenInvalidationPageRange(protected_pages, 0x10000u, 4096u);
  CHECK(bounded.first == 6u * 4096u);
  CHECK(bounded.second == 34u * 4096u);

  // Adjacent protected pages at 15 and 17 constrain page 16 to [16, 16].
  native::SetPageRangeBits(protected_pages, 15, 1);
  native::SetPageRangeBits(protected_pages, 17, 1);
  const auto tight = native::WidenInvalidationPageRange(protected_pages, 0x10000u, 4096u);
  CHECK(tight.first == 16u * 4096u);
  CHECK(tight.second == 4096u);

  // Protected page on the invalidated page itself (16) with neighbor at 17 still includes 16.
  std::fill(protected_pages.begin(), protected_pages.end(), 0);
  native::SetPageRangeBits(protected_pages, 16, 2);
  const auto self_protected = native::WidenInvalidationPageRange(protected_pages, 0x10000u, 4096u);
  CHECK(self_protected.first == 0u);
  CHECK(self_protected.second == 17u * 4096u);

  // Empty protected_pages leaves the range page-aligned without widening.
  const std::vector<uint64_t> empty_protected;
  const auto no_widen = native::WidenInvalidationPageRange(empty_protected, 0x10000u, 4096u);
  CHECK(no_widen.first == 0x10000u);
  CHECK(no_widen.second == 4096u);

  // End of 512 MiB physical memory clamps safely without overflow.
  const auto end_clamped =
      native::WidenInvalidationPageRange(empty_protected, native::kPhysicalMemorySize - 4096u, 4096u);
  CHECK(end_clamped.first == native::kPhysicalMemorySize - 4096u);
  CHECK(end_clamped.second == 4096u);

  // Union mask across multiple bitmaps stops at the tightest protected boundary
  // even when another bitmap (e.g., shader pages) is all zeros in that block.
  std::vector<uint64_t> tex_pages(4, 0);
  std::vector<uint64_t> idx_pages(4, 0);
  std::vector<uint64_t> shader_pages(4, 0);
  native::AtomicSetPageRangeBits(tex_pages, 10, 1);
  native::AtomicSetPageRangeBits(idx_pages, 20, 1);
  const auto union_widened = native::WidenInvalidationPageRangeWithMask(
      [&](uint32_t b) { return tex_pages[b] | idx_pages[b] | shader_pages[b]; }, 4u, 16u * 4096u,
      4096u);
  CHECK(union_widened.first == 11u * 4096u);
  CHECK(union_widened.second == 9u * 4096u);
}

TEST_CASE("Native atomic watched page run finder skips already-watched pages", "[gpu][native]") {
  std::vector<uint64_t> watched(4, 0);
  native::AtomicSetPageRangeBits(watched, 62, 4);  // spans word 0->1 boundary
  native::AtomicClearPageRangeBits(watched, 63, 1);
  uint32_t cursor = 60;
  uint32_t run_first = 0;
  uint32_t run_count = 0;
  REQUIRE(native::AtomicFindNextUnsetPageRun(watched, cursor, 70, run_first, run_count));
  CHECK(run_first == 60u);
  CHECK(run_count == 2u);
  REQUIRE(native::AtomicFindNextUnsetPageRun(watched, cursor, 70, run_first, run_count));
  CHECK(run_first == 63u);
  CHECK(run_count == 1u);
  REQUIRE(native::AtomicFindNextUnsetPageRun(watched, cursor, 70, run_first, run_count));
  CHECK(run_first == 66u);
  CHECK(run_count == 4u);
  CHECK_FALSE(native::AtomicFindNextUnsetPageRun(watched, cursor, 70, run_first, run_count));
}

TEST_CASE("Native tiled RGBA8 resolve readback scatters and bounds-checks guest memory",
          "[gpu][native]") {
  constexpr uint32_t kPitch = 64;
  const native::ResolveRectangle rect{8, 16, 4, 2};
  const uint32_t upper_bound =
      texture_util::GetTiledAddressUpperBound2D(rect.x + rect.width, rect.y + rect.height, kPitch, 2);
  REQUIRE(upper_bound > 0);

  std::vector<uint8_t> pixels(size_t(rect.width) * rect.height * 4);
  for (uint32_t y = 0; y < rect.height; ++y) {
    for (uint32_t x = 0; x < rect.width; ++x) {
      const size_t idx = (size_t(y) * rect.width + x) * 4;
      pixels[idx + 0] = uint8_t(0x10 + x);
      pixels[idx + 1] = uint8_t(0x20 + y);
      pixels[idx + 2] = uint8_t(0x30 + x + y);
      pixels[idx + 3] = 0xAA;
    }
  }

  std::vector<uint8_t> guest(upper_bound + 16, 0xCC);
  REQUIRE(native::StoreTiledResolveRgba8(guest, kPitch, rect, xenos::Endian128::k8in32, pixels));
  for (uint32_t y = 0; y < rect.height; ++y) {
    for (uint32_t x = 0; x < rect.width; ++x) {
      const size_t tiled_off = size_t(
          texture_util::GetTiledOffset2D(int32_t(rect.x + x), int32_t(rect.y + y), kPitch, 2));
      uint32_t stored = 0;
      std::memcpy(&stored, guest.data() + tiled_off, sizeof(stored));
      const size_t idx = (size_t(y) * rect.width + x) * 4;
      uint32_t expected = 0;
      std::memcpy(&expected, pixels.data() + idx, sizeof(expected));
      expected = xenos::GpuSwap(expected, xenos::Endian::k8in32);
      CHECK(stored == expected);
    }
  }
  for (size_t i = upper_bound; i < guest.size(); ++i) {
    CHECK(guest[i] == 0xCC);
  }

  // A 1-byte-short buffer must be rejected without modifying any guest byte.
  std::vector<uint8_t> short_guest(upper_bound - 1, 0x55);
  CHECK_FALSE(
      native::StoreTiledResolveRgba8(short_guest, kPitch, rect, xenos::Endian128::k8in32, pixels));
  for (uint8_t byte : short_guest) {
    CHECK(byte == 0x55);
  }

  // Out-of-range pitch, rect, endian, and pixel span sizes must be rejected.
  CHECK_FALSE(
      native::StoreTiledResolveRgba8(guest, 0, rect, xenos::Endian128::k8in32, pixels));
  CHECK_FALSE(native::StoreTiledResolveRgba8(guest, kPitch, {kPitch, 0, 4, 2},
                                             xenos::Endian128::k8in32, pixels));
  CHECK_FALSE(native::StoreTiledResolveRgba8(guest, kPitch, rect, xenos::Endian128(4), pixels));
  CHECK_FALSE(native::StoreTiledResolveRgba8(guest, kPitch, rect, xenos::Endian128::k8in32,
                                             std::span(pixels).first(pixels.size() - 4)));
}

namespace {
// A fixed sequence, so a failure repeats.
uint32_t NextTestWord(uint32_t& state) {
  state = state * 1664525u + 1013904223u;
  return state;
}
}  // namespace

TEST_CASE("Native tiled resolve stores match the texel-by-texel reference", "[gpu][native]") {
  constexpr uint32_t kPitch = 160;
  // Aligned and unaligned starts, widths below, at and above 4, tile edges crossed.
  const native::ResolveRectangle rects[] = {
      {0, 0, 160, 40}, {3, 5, 37, 9}, {4, 0, 4, 1}, {1, 2, 2, 3}, {29, 33, 70, 31}, {156, 0, 4, 2}};
  // The cases the depth conversion branches on: cleared, -0, negative, NaN, 20e4 denormals
  // (below 2^-14), the denormal edge, 1, above 1, the saturation edge, infinity.
  const float special[] = {0.0f,    -0.0f,  -0.5f, std::nanf(""), 1e-6f,  3e-5f,    6.1e-5f,
                           6.104e-5f, 1.0f, 1.5f,  1.9999995f,    2.0f,   1e30f,    INFINITY};
  uint32_t state = 7;
  for (const auto& rect : rects) {
    const uint32_t bound = texture_util::GetTiledAddressUpperBound2D(
        rect.x + rect.width, rect.y + rect.height, kPitch, 2);
    const size_t texels = size_t(rect.width) * rect.height;
    std::vector<uint8_t> pixels(texels * 4);
    for (auto& byte : pixels) {
      byte = uint8_t(NextTestWord(state) >> 24);
    }
    std::vector<float> depths(texels);
    for (size_t i = 0; i < texels; ++i) {
      depths[i] = (i % 5 == 0) ? special[(i / 5) % std::size(special)]
                               : float(NextTestWord(state) >> 8) / float(1 << 24);
    }
    const std::span<const uint8_t> depth_bytes(reinterpret_cast<const uint8_t*>(depths.data()),
                                               depths.size() * sizeof(float));
    for (uint32_t endian_index = 0; endian_index < 4; ++endian_index) {
      const auto endian = xenos::Endian128(endian_index);
      std::vector<uint8_t> expected(bound + 16, 0xCC), stored(bound + 16, 0xCC);
      const auto pixel_at = [&](uint32_t x, uint32_t y) {
        uint32_t texel;
        std::memcpy(&texel, pixels.data() + (size_t(y) * rect.width + x) * 4, 4);
        return texel;
      };
      REQUIRE(native::StoreTiledResolve32(expected, kPitch, rect, endian, pixel_at));
      REQUIRE(native::StoreTiledResolveRgba8(stored, kPitch, rect, endian, pixels));
      CHECK(stored == expected);

      for (const bool float_depth : {true, false}) {
        for (const uint32_t scale : {0u, 1u, 2u}) {  // 0: without a stencil
          const uint32_t scale_x = scale ? scale : 1, scale_y = scale ? scale : 1;
          const uint32_t stencil_width = rect.width * scale_x;
          std::vector<uint8_t> stencil(scale ? size_t(stencil_width) * rect.height * scale_y : 0);
          for (auto& byte : stencil) {
            byte = uint8_t(NextTestWord(state) >> 24);
          }
          std::fill(expected.begin(), expected.end(), uint8_t(0xCC));
          std::fill(stored.begin(), stored.end(), uint8_t(0xCC));
          const auto word_at = [&](uint32_t x, uint32_t y) {
            const float value = depths[size_t(y) * rect.width + x];
            const uint32_t depth24 =
                float_depth ? xenos::Float32To20e4(value, true) : native::DepthToUnorm24(value);
            const uint32_t s =
                scale ? stencil[size_t(y) * scale_y * stencil_width + size_t(x) * scale_x] : 0;
            return (depth24 << 8) | s;
          };
          REQUIRE(native::StoreTiledResolve32(expected, kPitch, rect, endian, word_at));
          REQUIRE(native::StoreTiledResolveDepth(stored, kPitch, rect, endian, depth_bytes,
                                                 float_depth, stencil, stencil_width, scale_x,
                                                 scale_y));
          INFO("rect " << rect.x << "," << rect.y << " " << rect.width << "x" << rect.height
                       << " endian " << endian_index << " 20e4 " << float_depth << " scale "
                       << scale);
          CHECK(stored == expected);
        }
      }
    }
  }
}

TEST_CASE("Native tiled depth resolve rejects short buffers and drops only a short stencil",
          "[gpu][native]") {
  constexpr uint32_t kPitch = 64;
  const native::ResolveRectangle rect{3, 1, 9, 5};
  const uint32_t bound = texture_util::GetTiledAddressUpperBound2D(rect.x + rect.width,
                                                                   rect.y + rect.height, kPitch, 2);
  std::vector<float> depths(size_t(rect.width) * rect.height, 0.5f);
  const std::span<const uint8_t> depth_bytes(reinterpret_cast<const uint8_t*>(depths.data()),
                                             depths.size() * sizeof(float));
  std::vector<uint8_t> stencil(size_t(rect.width) * 2 * rect.height * 2, 0x11);
  std::vector<uint8_t> guest(bound, 0x55);
  CHECK_FALSE(native::StoreTiledResolveDepth(guest, kPitch, rect, xenos::Endian128::k8in32,
                                             depth_bytes.first(depth_bytes.size() - 4), true, {},
                                             0, 1, 1));
  std::vector<uint8_t> short_guest(bound - 1, 0x55);
  CHECK_FALSE(native::StoreTiledResolveDepth(short_guest, kPitch, rect, xenos::Endian128::k8in32,
                                             depth_bytes, false, {}, 0, 1, 1));
  for (uint8_t byte : guest) {
    CHECK(byte == 0x55);
  }
  for (uint8_t byte : short_guest) {
    CHECK(byte == 0x55);
  }
  CHECK(native::StoreTiledResolveDepth(guest, kPitch, rect, xenos::Endian128::k8in32, depth_bytes,
                                       true, stencil, rect.width * 2, 2, 2));

  // A stencil that misses the last guest pixel's byte, or a scale of 0: the depth goes in with a
  // stencil of 0.
  std::vector<uint8_t> expected(bound, 0x55);
  REQUIRE(native::StoreTiledResolveDepth(expected, kPitch, rect, xenos::Endian128::k8in32,
                                         depth_bytes, true, {}, 0, 1, 1));
  const auto short_stencil = std::span<const uint8_t>(stencil).first(
      size_t(rect.height - 1) * 2 * rect.width * 2 + size_t(rect.width - 1) * 2);
  for (const uint32_t scale_x : {2u, 0u}) {
    std::vector<uint8_t> stored(bound, 0x55);
    const auto given = scale_x ? short_stencil : std::span<const uint8_t>(stencil);
    CHECK(native::StoreTiledResolveDepth(stored, kPitch, rect, xenos::Endian128::k8in32,
                                         depth_bytes, true, given, rect.width * 2, scale_x, 2));
    CHECK(stored == expected);
  }
}

TEST_CASE("Native unorm depth matches the clamped round", "[gpu][native]") {
  for (const float value : {0.0f, -0.0f, -3.0f, 1e-9f, 0.25f, 0.5f, 0.999999f, 1.0f, 7.0f}) {
    CHECK(native::DepthToUnorm24(value) ==
          uint32_t(std::nearbyint(std::clamp(value, 0.0f, 1.0f) * 16777215.0f)));
  }
  CHECK(native::DepthToUnorm24(std::nanf("")) == 0);
  CHECK(native::DepthToUnorm24(INFINITY) == 0xFFFFFF);
}

TEST_CASE("Native inline 2D tiling and block swap match reference", "[gpu][native]") {
  for (uint32_t bpb_log2 = 0; bpb_log2 <= 4; ++bpb_log2) {
    for (uint32_t pitch : {32u, 64u, 96u, 160u}) {
      for (int32_t y : {0, 1, 7, 15, 16, 31, 32, 47}) {
        for (int32_t x : {0, 1, 3, 7, 8, 15, 31, 32, 63}) {
          CHECK(native::GetTiledOffset2DInline(x, y, pitch, bpb_log2) ==
                texture_util::GetTiledOffset2D(x, y, pitch, bpb_log2));
        }
      }
    }
  }

  // The row state is hoisted out of the x loop; check it against the reference for every block
  // size, including pitches that do not need 32-block alignment.
  for (uint32_t bpb_log2 = 0; bpb_log2 <= 4; ++bpb_log2) {
    for (uint32_t pitch : {32u, 960u, 1600u, 8000u}) {
      const uint32_t pitch_blocks = pitch >> bpb_log2;
      const uint32_t pitch_aligned = (pitch_blocks + 31u) & ~31u;
      for (int32_t y = 0; y <= 64; ++y) {
        const native::Tiled2DRowState row =
            native::MakeTiled2DRowState(y, pitch_aligned, bpb_log2);
        for (int32_t x = 0; x <= 64; ++x) {
          CHECK(native::GetTiledOffset2DFromRow(x, row, bpb_log2) ==
                texture_util::GetTiledOffset2D(x, y, pitch_aligned, bpb_log2));
        }
      }
    }
  }

  std::array<uint8_t, 32> src{};
  for (size_t i = 0; i < src.size(); ++i) {
    src[i] = uint8_t(i + 1);
  }
  auto check_swap = [&](auto tag_bs, auto tag_sw, uint32_t offset) {
    constexpr uint32_t bs = decltype(tag_bs)::value;
    constexpr size_t sw = decltype(tag_sw)::value;
    std::array<uint8_t, bs> got{};
    std::array<uint8_t, bs> ref{};
    native::CopySwapBlock<bs, sw>(src.data(), offset, got.data());
    for (uint32_t i = 0; i < bs; ++i) {
      ref[i] = src[(offset + i) ^ sw];
    }
    CHECK(got == ref);
  };
  for (size_t off1 = 0; off1 < 8; ++off1) {
    check_swap(std::integral_constant<uint32_t, 1>{}, std::integral_constant<size_t, 0>{}, off1);
    check_swap(std::integral_constant<uint32_t, 1>{}, std::integral_constant<size_t, 1>{}, off1);
    check_swap(std::integral_constant<uint32_t, 1>{}, std::integral_constant<size_t, 2>{}, off1);
    check_swap(std::integral_constant<uint32_t, 1>{}, std::integral_constant<size_t, 3>{}, off1);
  }
  for (uint32_t off2 : {0u, 2u, 4u, 6u}) {
    check_swap(std::integral_constant<uint32_t, 2>{}, std::integral_constant<size_t, 0>{}, off2);
    check_swap(std::integral_constant<uint32_t, 2>{}, std::integral_constant<size_t, 1>{}, off2);
    check_swap(std::integral_constant<uint32_t, 2>{}, std::integral_constant<size_t, 2>{}, off2);
    check_swap(std::integral_constant<uint32_t, 2>{}, std::integral_constant<size_t, 3>{}, off2);
  }
  for (uint32_t off4 : {0u, 4u}) {
    check_swap(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 0>{}, off4);
    check_swap(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 1>{}, off4);
    check_swap(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 2>{}, off4);
    check_swap(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 3>{}, off4);
    check_swap(std::integral_constant<uint32_t, 8>{}, std::integral_constant<size_t, 3>{}, off4);
    check_swap(std::integral_constant<uint32_t, 16>{}, std::integral_constant<size_t, 3>{}, off4);
  }
}

TEST_CASE("Native linear texture decode stops at the end of the source", "[gpu][native]") {
  // 4 rows of 6 four-byte blocks at a 32-byte pitch, from block (1, 1); the source ends inside
  // the third row read, so the rest of that row and the last row decode as zeros.
  constexpr uint32_t kPitch = 32, kW = 6, kH = 4;
  const size_t source_size = size_t(3) * kPitch + 3 * 4 + 2;
  std::vector<uint8_t> source(source_size);
  for (size_t i = 0; i < source.size(); ++i) {
    source[i] = uint8_t(i + 1);
  }
  std::vector<uint8_t> got(size_t(kW) * kH * 4, 0xCD);
  native::DecodeLinear2DCopyLevel<4, 0>(source.data(), source.size(), got.data(), 1, kW, kH, 1, 1,
                                        kPitch, 0, got.size());
  for (uint32_t y = 0; y < kH; ++y) {
    for (uint32_t x = 0; x < kW; ++x) {
      const size_t offset = size_t(y + 1) * kPitch + size_t(x + 1) * 4;
      for (uint32_t b = 0; b < 4; ++b) {
        const uint8_t want = offset + 4 <= source_size ? source[offset + b] : 0;
        CHECK(got[(size_t(y) * kW + x) * 4 + b] == want);
      }
    }
  }
}

TEST_CASE("Native linear texture decode keeps swapped reads inside the source", "[gpu][native]") {
  // 2-byte blocks swapped 8in32 read the other half of their 32-bit word: a block whose own bytes
  // fit but whose word does not decodes as zeros.
  const std::vector<uint8_t> source{1, 2, 3, 4, 5, 6};
  std::vector<uint8_t> got(3 * 2, 0xCD);
  native::DecodeLinear2DCopyLevel<2, 2>(source.data(), source.size(), got.data(), 1, 3, 1, 0, 0,
                                        8, 0, got.size());
  CHECK(got == std::vector<uint8_t>{3, 4, 1, 2, 0, 0});
}

TEST_CASE("Native linear texture decode keeps every block whose read fits", "[gpu][native]") {
  // Each block inside the source decodes when every byte it reads is inside it too, and is zero
  // otherwise; 8in16 on 2-byte blocks reads only the block itself, so the last one is kept when
  // the source ends in the middle of a 32-bit word.
  auto run = [](auto tag_bs, auto tag_sw) {
    constexpr uint32_t bs = decltype(tag_bs)::value;
    constexpr size_t sw = decltype(tag_sw)::value;
    for (size_t source_size = 4; source_size <= 8; ++source_size) {
      std::vector<uint8_t> source(source_size);
      for (size_t i = 0; i < source_size; ++i) {
        source[i] = uint8_t(0x10 + i);
      }
      constexpr uint32_t blocks = 8 / bs;
      std::vector<uint8_t> got(size_t(blocks) * bs, 0xCD);
      native::DecodeLinear2DCopyLevel<bs, sw>(source.data(), source.size(), got.data(), 1, blocks,
                                              1, 0, 0, 8, 0, got.size());
      for (uint32_t x = 0; x < blocks; ++x) {
        const size_t o = size_t(x) * bs;
        // The source bytes block x reads, in output order.
        std::vector<size_t> reads;
        if constexpr (bs == 1) {
          reads = {o ^ sw};
        } else if constexpr (sw == 0) {
          reads = {o, o + 1};
        } else if constexpr (sw == 1) {
          reads = {o + 1, o};
        } else if constexpr (sw == 2) {
          reads = {o ^ 2, (o ^ 2) + 1};
        } else {
          reads = {(o ^ 2) + 1, o ^ 2};
        }
        // A block that is itself past the source is outside the texture, whatever its swap reads.
        const bool fits =
            o + bs <= source_size &&
            std::all_of(reads.begin(), reads.end(), [&](size_t r) { return r < source_size; });
        for (uint32_t b = 0; b < bs; ++b) {
          INFO("block size " << bs << ", swap " << sw << ", source " << source_size << ", block "
                             << x << ", byte " << b);
          CHECK(got[o + b] == (fits ? source[reads[b]] : 0));
        }
      }
    }
  };
  using B1 = std::integral_constant<uint32_t, 1>;
  using B2 = std::integral_constant<uint32_t, 2>;
  run(B1{}, std::integral_constant<size_t, 0>{});
  run(B1{}, std::integral_constant<size_t, 1>{});
  run(B1{}, std::integral_constant<size_t, 2>{});
  run(B1{}, std::integral_constant<size_t, 3>{});
  run(B2{}, std::integral_constant<size_t, 0>{});
  run(B2{}, std::integral_constant<size_t, 1>{});
  run(B2{}, std::integral_constant<size_t, 2>{});
  run(B2{}, std::integral_constant<size_t, 3>{});
}

TEST_CASE("Native chunked tiled texture decode matches byte-by-byte reference", "[gpu][native]") {
  auto run_case = [&](auto tag_bs, auto tag_sw, uint32_t pitch, uint32_t sx, uint32_t sy,
                      uint32_t w, uint32_t h) {
    constexpr uint32_t bs = decltype(tag_bs)::value;
    constexpr size_t sw = decltype(tag_sw)::value;
    constexpr uint32_t bpb_log2 = uint32_t(std::countr_zero(bs));
    const uint32_t pitch_aligned = (pitch + 31u) & ~31u;
    const size_t upper =
        size_t(texture_util::GetTiledAddressUpperBound2D(sx + w, sy + h, pitch_aligned, bpb_log2));
    std::vector<uint8_t> src(upper + 64);
    for (size_t i = 0; i < src.size(); ++i) {
      src[i] = uint8_t((i * 131 + 17) & 0xFF);
    }
    const size_t dst_bytes = size_t(w) * h * bs;
    std::vector<uint8_t> got(dst_bytes, 0);
    std::vector<uint8_t> scratch(size_t(w) * bs, 0);
    native::DecodeTiled2DCopyLevel<bs, sw>(src.data(), src.size(), got.data(), 1, w, h, sx, sy,
                                           pitch_aligned, bpb_log2, 0, dst_bytes, scratch.data());
    std::vector<uint8_t> ref(dst_bytes, 0);
    for (uint32_t y = 0; y < h; ++y) {
      for (uint32_t x = 0; x < w; ++x) {
        const size_t off = size_t(texture_util::GetTiledOffset2D(
            int32_t(x + sx), int32_t(y + sy), pitch_aligned, bpb_log2));
        native::CopySwapBlock<bs, sw>(src.data(), off, ref.data() + (size_t(y) * w + x) * bs);
      }
    }
    CHECK(got == ref);
  };
  for (uint32_t pitch : {32u, 64u, 96u}) {
    for (uint32_t sx : {0u, 1u, 4u, 7u}) {
      for (uint32_t w : {1u, 3u, 7u, 13u, 19u, 37u}) {
        run_case(std::integral_constant<uint32_t, 1>{}, std::integral_constant<size_t, 0>{}, pitch, sx, 3, w, 5);
        run_case(std::integral_constant<uint32_t, 1>{}, std::integral_constant<size_t, 3>{}, pitch, sx, 3, w, 5);
        run_case(std::integral_constant<uint32_t, 2>{}, std::integral_constant<size_t, 1>{}, pitch, sx, 5, w, 5);
        run_case(std::integral_constant<uint32_t, 2>{}, std::integral_constant<size_t, 2>{}, pitch, sx, 5, w, 5);
        run_case(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 0>{}, pitch, sx, 4, w, 5);
        run_case(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 1>{}, pitch, sx, 4, w, 5);
        run_case(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 2>{}, pitch, sx, 4, w, 5);
        run_case(std::integral_constant<uint32_t, 4>{}, std::integral_constant<size_t, 3>{}, pitch, sx, 4, w, 5);
        run_case(std::integral_constant<uint32_t, 8>{}, std::integral_constant<size_t, 3>{}, pitch, sx, 1, w, 5);
        run_case(std::integral_constant<uint32_t, 16>{}, std::integral_constant<size_t, 3>{}, pitch, sx, 2, w, 5);
      }
    }
  }
  CHECK(0.0f * (1.0f / 16777215.0f) == 0.0f);
  CHECK(float(0xFFFFFFu) * (1.0f / 16777215.0f) == 1.0f);
  CHECK(float(0x7FFFFFu) * (1.0f / 16777215.0f) == Catch::Approx(0x7FFFFFu / 16777215.0f));
}

TEST_CASE("Native Phase 1 physical page bitmap range helpers", "[gpu][native]") {
  std::vector<uint64_t> pages((native::kSharedVertexPageCount + 63) / 64, 0);
  const auto [p0, c0] = native::GetPhysicalPageRange(0x1000, 0x3000);
  CHECK(p0 == 1);
  CHECK(c0 == 3);
  native::SetPageRangeBits(pages, p0, c0);
  CHECK(native::HasAnyPageBitSet(pages, 1, 1));
  CHECK(native::HasAnyPageBitSet(pages, 3, 2));
  CHECK_FALSE(native::HasAnyPageBitSet(pages, 0, 1));
  CHECK_FALSE(native::HasAnyPageBitSet(pages, 4, 4));
  // Cross-word boundary (page 62..65).
  native::SetPageRangeBits(pages, 62, 4);
  CHECK(native::HasAnyPageBitSet(pages, 63, 1));
  CHECK(native::HasAnyPageBitSet(pages, 64, 1));
  native::ClearPageRangeBits(pages, 62, 4);
  CHECK_FALSE(native::HasAnyPageBitSet(pages, 62, 4));
  CHECK(native::HasAnyPageBitSet(pages, 1, 3));
}

TEST_CASE("Native float constant writes find every overlapping used constant", "[gpu][native]") {
  // A write to vec4 constants [first, end) must mark the buffer dirty exactly when the shader
  // uses one of them, including constants in the upper half of a bitmap word.
  for (uint32_t used = 0; used < 256; used += 7) {
    std::array<uint64_t, 4> bitmap{};
    bitmap[used >> 6] |= UINT64_C(1) << (used & 63);
    for (uint32_t first = 0; first < 256; first += 5) {
      for (uint32_t end : {first + 1, first + 4, first + 37, first + 70}) {
        end = std::min(end, 256u);
        const bool expected = used >= first && used < end;
        INFO("used " << used << ", write [" << first << ", " << end << ")");
        CHECK(native::BitmapOverlapsVec4Range(bitmap, first, end) == expected);
      }
    }
  }
}

TEST_CASE("Native page bitmap word masks match the range helpers", "[gpu][native]") {
  for (uint32_t first : {0u, 1u, 62u, 63u, 64u, 127u, 128u, 190u}) {
    for (uint32_t count : {0u, 1u, 2u, 64u, 65u, 130u, 200u}) {
      // The word mask must cover exactly the in-word entries the vector helpers set.
      std::vector<uint64_t> bitmap(3, 0);
      native::SetPageRangeBits(bitmap, first, count);
      std::array<uint64_t, 3> fixed{bitmap[0], bitmap[1], bitmap[2]};
      for (uint32_t i = 0; i < bitmap.size(); ++i) {
        CHECK(bitmap[i] == native::GetBitmapRangeWordMask(first, count, i));
      }
      for (uint32_t bit = 0; bit < 192; ++bit) {
        CHECK(native::BitmapTest(fixed, bit) == native::HasAnyPageBitSet(bitmap, bit, 1));
      }
    }
  }
}

TEST_CASE("Native memexport tracker tracks only bytes with a shadow", "[gpu][native]") {
  native::MemexportTracker tracker;
  // The range runs past guest memory: 0x10 of its 0x40 bytes could be read.
  const std::vector<uint8_t> guest(0x10, 0xAB);
  tracker.Add(0x1000, 0x40, {1, 0, 0}, guest);
  CHECK(tracker.Overlaps(0x100F, 1));
  CHECK_FALSE(tracker.Overlaps(0x1010, 0x30));
  size_t seen = 0;
  tracker.ForEachOverlap(0x1000, 0x40, [&](const native::MemexportTracker::Segment& s) {
    CHECK(s.length == 0x10);
    CHECK(s.shadow[0x0F] == 0xAB);
    ++seen;
  });
  CHECK(seen == 1);
  // Nothing readable: nothing tracked.
  tracker.clear();
  tracker.Add(0x2000, 0x40, {1, 0, 0}, {});
  CHECK(tracker.empty());
}

TEST_CASE("Native memexport tracker keeps the newest source per byte", "[gpu][native]") {
  using Tracker = native::MemexportTracker;
  Tracker tracker;
  CHECK(tracker.empty());
  // Shadow bytes: guest RAM when the output was tracked; byte i of [0x1000, 0x1100) is i.
  std::vector<uint8_t> guest(0x100);
  for (size_t i = 0; i < guest.size(); ++i) {
    guest[i] = uint8_t(i);
  }
  tracker.Add(0x1000, 0x100, {1, 0, 0}, guest);
  CHECK(tracker.Overlaps(0x10FF, 1));
  CHECK_FALSE(tracker.Overlaps(0x1100, 0x10));
  CHECK_FALSE(tracker.Overlaps(0x0F00, 0x100));

  // A newer export over the middle splits the older one; offsets follow the bytes.
  tracker.Add(0x1040, 0x40, {2, 1, 0x200}, std::span(guest).subspan(0x40, 0x40));
  std::vector<Tracker::Segment> seen;
  tracker.ForEachOverlap(0x1000, 0x100, [&](const Tracker::Segment& s) { seen.push_back(s); });
  REQUIRE(seen.size() == 3);
  CHECK(seen[0].start == 0x1000);
  CHECK(seen[0].length == 0x40);
  CHECK(seen[0].source == Tracker::Source{1, 0, 0});
  CHECK(seen[1].start == 0x1040);
  CHECK(seen[1].length == 0x40);
  CHECK(seen[1].source == Tracker::Source{2, 1, 0x200});
  CHECK(seen[2].start == 0x1080);
  CHECK(seen[2].length == 0x80);
  CHECK(seen[2].source == Tracker::Source{1, 0, 0x80});

  // Clipped iteration reports the offset of the first clipped byte.
  seen.clear();
  tracker.ForEachOverlap(0x1090, 0x10, [&](const Tracker::Segment& s) { seen.push_back(s); });
  REQUIRE(seen.size() == 1);
  CHECK(seen[0].start == 0x1090);
  CHECK(seen[0].source.offset == 0x90);
  CHECK(seen[0].shadow[0] == 0x90);

  // Guest RAM catching up on part of a segment keeps the rest tracked.
  tracker.Erase(0x1020, 0x30);
  CHECK(tracker.Overlaps(0x101F, 1));
  CHECK_FALSE(tracker.Overlaps(0x1020, 0x20));
  CHECK(tracker.Overlaps(0x1050, 1));
  seen.clear();
  tracker.ForEachOverlap(0x1050, 0x40, [&](const Tracker::Segment& s) { seen.push_back(s); });
  REQUIRE(seen.size() == 2);
  CHECK(seen[1].start == 0x1080);
  CHECK(seen[0].start == 0x1050);
  CHECK(seen[0].source == Tracker::Source{2, 1, 0x210});
  // Shadows follow their bytes through splits.
  CHECK(seen[0].shadow[0] == 0x50);
  CHECK(seen[1].shadow[0] == 0x80);

  // The command processor wrote older output into guest RAM for tracked bytes: their shadow
  // becomes that output, the source stays.
  const std::array<uint8_t, 4> written{0xAA, 0xAB, 0xAC, 0xAD};
  tracker.UpdateShadow(0x1052, 4, written.data());
  const auto owned = tracker.CopyOverlaps(0x1050, 8);
  REQUIRE(owned.size() == 1);
  CHECK(owned[0].source == Tracker::Source{2, 1, 0x210});
  CHECK(owned[0].shadow == std::vector<uint8_t>{0x50, 0x51, 0xAA, 0xAB, 0xAC, 0xAD, 0x56, 0x57});

  // Dropping one readback slot's segments leaves the others.
  tracker.EraseIf([](const Tracker::Source& s) { return s.key == 1; });
  CHECK_FALSE(tracker.Overlaps(0x1000, 0x20));
  CHECK_FALSE(tracker.Overlaps(0x1080, 0x80));
  CHECK(tracker.Overlaps(0x1050, 0x30));
  tracker.clear();
  CHECK(tracker.empty());
}

TEST_CASE("Native resolves are invalidated only by writes after they were armed",
          "[gpu][native]") {
  // The resolve of [0x10000, 0x12000) took sequence number 5 while publishing its pages.
  const std::vector<native::SequencedRange> writes{
      {0x10000, 0x1000, 3},   // An older write, queued before the resolve (or widened over it).
      {0x20000, 0x1000, 7},   // A later write elsewhere.
  };
  CHECK_FALSE(native::OverlapsRangeWrittenAfter(writes, 0x10000, 0x2000, 5));
  const std::vector<native::SequencedRange> later{{0x11800, 4, 6}};
  CHECK(native::OverlapsRangeWrittenAfter(later, 0x10000, 0x2000, 5));
  // Adjacent, not overlapping.
  const std::vector<native::SequencedRange> adjacent{{0x12000, 0x1000, 9}};
  CHECK_FALSE(native::OverlapsRangeWrittenAfter(adjacent, 0x10000, 0x2000, 5));
  // A resolve created by another path (arm_seq 0) is invalidated by any overlapping write.
  CHECK(native::OverlapsRangeWrittenAfter(writes, 0x10000, 0x2000, 0));
}

TEST_CASE("Native memexport merge keeps bytes the guest CPU wrote", "[gpu][native]") {
  // Guest RAM against the shadow taken with the GPU output: bytes 2-3 and 6 were written by
  // the CPU since and are kept; the other runs take the GPU output.
  const std::array<uint8_t, 8> shadow{0, 1, 2, 3, 4, 5, 6, 7};
  const std::array<uint8_t, 8> guest{0, 1, 9, 9, 4, 5, 9, 7};
  struct Run {
    uint32_t offset, length;
    bool cpu_written;
    bool operator==(const Run&) const = default;
  };
  std::vector<Run> runs;
  native::ForEachGuestWriteRun(guest.data(), shadow.data(), 8,
                               [&](uint32_t offset, uint32_t length, bool cpu_written) {
                                 runs.push_back({offset, length, cpu_written});
                               });
  CHECK(runs == std::vector<Run>{{0, 2, false}, {2, 2, true}, {4, 2, false}, {6, 1, true},
                                 {7, 1, false}});
  runs.clear();
  native::ForEachGuestWriteRun(guest.data(), shadow.data(), 0,
                               [&](uint32_t offset, uint32_t length, bool cpu_written) {
                                 runs.push_back({offset, length, cpu_written});
                               });
  CHECK(runs.empty());
}

TEST_CASE("Native index cache recycles the chunk with the least live data", "[gpu][native]") {
  using native::IndexChunkUse;
  // Chunk 1 holds one hot 64 KiB buffer in 4 MiB of dead space: it is drained, not the
  // denser chunks, even though every chunk is in use every frame.
  std::vector<IndexChunkUse> chunks{
      {4u << 20, 3u << 20, false},
      {4u << 20, 64u << 10, false},
      {4u << 20, 2u << 20, false},
  };
  CHECK(native::PickIndexChunkToDrain(chunks) == size_t(1));
  // Only one chunk drains at a time.
  chunks[2].draining = true;
  CHECK_FALSE(native::PickIndexChunkToDrain(chunks).has_value());
  // Empty chunks are not candidates; a smaller chunk with the same share is as good.
  const std::vector<IndexChunkUse> mixed{{0, 0, false}, {8u << 20, 4u << 20, false},
                                         {4u << 20, 1u << 20, false}};
  CHECK(native::PickIndexChunkToDrain(mixed) == size_t(2));
  CHECK_FALSE(native::PickIndexChunkToDrain(std::vector<IndexChunkUse>{}).has_value());
}

TEST_CASE("Native resolves of whole tile rows are contiguous in guest memory", "[gpu][native]") {
  using namespace native;
  const auto texel = [](uint32_t x, uint32_t y) { return (y << 16) | x | 0x80000000u; };
  for (const uint32_t pitch : {32u, 96u, 100u, 1280u}) {
    const uint32_t width = (pitch + 31) & ~31u;
    for (const uint32_t y : {0u, 32u, 96u}) {
      const ResolveRectangle rect{0, y, width, 64};
      const TiledRows rows = WholeTileRows32bpp(pitch, rect);
      REQUIRE(rows.size == size_t(width) * 64 * 4);
      // The ones a pitch that is no multiple of a tile can have fail the store itself.
      if (width != pitch) {
        continue;
      }
      std::vector<uint8_t> whole(size_t(width) * 192 * 4);
      std::vector<uint8_t> part(rows.size);
      REQUIRE(StoreTiledResolve32(whole, pitch, rect, xenos::Endian128::k8in32, texel));
      REQUIRE(StoreTiledResolve32(part, pitch, {0, 0, width, 64}, xenos::Endian128::k8in32, texel));
      CHECK(std::memcmp(whole.data() + rows.offset, part.data(), rows.size) == 0);
      // Nothing outside of them was written, and nothing in them left out.
      bool right = true;
      for (size_t i = 0; i < whole.size(); i += 4) {
        uint32_t word;
        std::memcpy(&word, whole.data() + i, 4);
        right &= (word != 0) == (i >= rows.offset && i < rows.offset + rows.size);
      }
      CHECK(right);
    }
  }
  CHECK(WholeTileRows32bpp(1280, {0, 0, 1280, 720}).size == 0);
  CHECK(WholeTileRows32bpp(1280, {0, 16, 1280, 64}).size == 0);
  CHECK(WholeTileRows32bpp(1280, {32, 0, 1248, 64}).size == 0);
  CHECK(WholeTileRows32bpp(1280, {0, 0, 640, 64}).size == 0);
  CHECK(WholeTileRows32bpp(0, {0, 0, 0, 0}).size == 0);
}

TEST_CASE("Native fetch constant pairs match a pair-by-pair oracle", "[gpu][native]") {
  using namespace native;
  const std::vector<FetchPairs> masks{
      {},
      kAllFetchPairs,
      {0x7, 0, 0x80000000},
      {0x80000000, 0x1, 0},
      {0xF0F0F0F0, 0x0F0F0F0F, 0xFFFF0000},
      {0, UINT32_MAX, 0x1},
  };
  const auto has = [](const FetchPairs& pairs, uint32_t pair) {
    return ((pairs[pair >> 5] >> (pair & 31)) & 1) != 0;
  };
  std::array<uint32_t, 192> source{};
  for (uint32_t i = 0; i < source.size(); ++i) {
    source[i] = 0x01000000 + i;
  }
  for (const FetchPairs& pairs : masks) {
    std::array<uint32_t, 192> copy{};
    CopyFetchPairs(reinterpret_cast<uint8_t*>(copy.data()), source.data(), pairs);
    bool right = true;
    for (uint32_t pair = 0; pair < 96; ++pair) {
      for (uint32_t word = pair * 2; word < pair * 2 + 2; ++word) {
        right &= copy[word] == (has(pairs, pair) ? source[word] : 0);
      }
    }
    CHECK(right);
    for (uint32_t first = 0; first < 96; ++first) {
      bool any = false;
      for (uint32_t last = first; last < 96; ++last) {
        any |= has(pairs, last);
        right &= OverlapsFetchPairs(pairs, first, last) == any;
      }
    }
    CHECK(right);
    for (const FetchPairs& needed : masks) {
      bool covered = true;
      for (uint32_t pair = 0; pair < 96; ++pair) {
        covered &= !has(needed, pair) || has(pairs, pair);
      }
      CHECK(CoversFetchPairs(pairs, needed) == covered);
    }
  }
}

TEST_CASE("Native bitmap range walk masks exactly the requested entries", "[gpu][native]") {
  // A fixed-size bitmap of four 64-entry words holds 256 entries.
  using Bitmap = std::array<uint64_t, 4>;
  constexpr uint32_t kBitCount = 256;

  struct VisitedWord {
    uint32_t word;
    uint64_t mask;
  };
  struct MaskMismatch {
    uint32_t first = 0;
    uint32_t count = 0;
    uint32_t word = 0;
    uint64_t got = 0;
    uint64_t want = 0;
  };

  // The bits of [first, first + count) clamped to the bitmap, built one bit at a time.
  const auto reference_mask = [](uint32_t first, uint32_t count, uint32_t word) {
    uint64_t mask = 0;
    const uint64_t end = std::min<uint64_t>(uint64_t(first) + count, kBitCount);
    for (uint64_t entry = first; entry < end; ++entry) {
      if ((entry >> 6) == word) {
        mask |= UINT64_C(1) << (entry & 63);
      }
    }
    return mask;
  };

  // Every mask is compared, but the failures are aggregated so a regression
  // does not print thousands of individual assertions.
  size_t mismatch_count = 0;
  MaskMismatch first_mismatch;

  for (uint32_t first = 0; first <= 130; ++first) {
    for (uint32_t count = 0; count <= 130; ++count) {
      const Bitmap words{};
      std::vector<VisitedWord> visited;
      native::ForEachBitmapRangeWord(words, first, count, [&](uint32_t word, uint64_t mask) {
        visited.push_back({word, mask});
      });

      const uint64_t end = std::min<uint64_t>(uint64_t(first) + count, kBitCount);
      std::vector<uint32_t> expected_words;
      if (end > first) {
        for (uint32_t word = 0; word < words.size(); ++word) {
          const uint64_t word_first = uint64_t(word) << 6;
          if (first < word_first + 64 && end > word_first) {
            expected_words.push_back(word);
          }
        }
      }
      std::vector<uint32_t> visited_words;
      for (const VisitedWord& entry : visited) {
        visited_words.push_back(entry.word);
        const uint64_t want = reference_mask(first, count, entry.word);
        if (entry.mask != want) {
          ++mismatch_count;
          if (mismatch_count == 1) {
            first_mismatch = {first, count, entry.word, entry.mask, want};
          }
        }
      }
      INFO("first=" << first << " count=" << count);
      CHECK(visited_words == expected_words);
    }
  }

  // Bits 32-63 must be reachable: a range inside the upper half of word 0 produces a
  // 64-bit mask, not a truncated 32-bit one.
  {
    const Bitmap words{};
    std::vector<VisitedWord> visited;
    native::ForEachBitmapRangeWord(words, 32, 32, [&](uint32_t word, uint64_t mask) {
      visited.push_back({word, mask});
    });
    REQUIRE(visited.size() == 1);
    CHECK(visited[0].word == 0);
    CHECK(visited[0].mask == (UINT64_C(0xFFFFFFFF) << 32));
  }

  CAPTURE(first_mismatch.first, first_mismatch.count, first_mismatch.word, first_mismatch.got,
          first_mismatch.want);
  CHECK(mismatch_count == 0);
}

TEST_CASE("Native page bitmap predicates match a bit-by-bit oracle", "[gpu][native]") {
  const auto bit_is_set = [](const std::vector<uint64_t>& words, uint32_t bit) {
    return ((words[bit >> 6] >> (bit & 63)) & 1u) != 0;
  };
  const auto reference_any = [&](const std::vector<uint64_t>& words, uint32_t first,
                                 uint32_t count) {
    if (!count || words.empty()) {
      return false;
    }
    const uint64_t limit = uint64_t(words.size()) * 64;
    const uint64_t end = std::min<uint64_t>(uint64_t(first) + count, limit);
    for (uint64_t bit = first; bit < end; ++bit) {
      if (bit_is_set(words, uint32_t(bit))) {
        return true;
      }
    }
    return false;
  };
  const auto reference_all = [&](const std::vector<uint64_t>& words, uint32_t first,
                                 uint32_t count) {
    if (!count) {
      return true;
    }
    const uint32_t limit = uint32_t(words.size() * 64);
    if (first >= limit || count > limit - first) {
      return false;
    }
    for (uint32_t bit = first; bit < first + count; ++bit) {
      if (!bit_is_set(words, bit)) {
        return false;
      }
    }
    return true;
  };
  const auto check_range = [&](const std::vector<uint64_t>& words, uint32_t first,
                               uint32_t count) {
    INFO("first=" << first << " count=" << count);
    CHECK(native::HasAnyPageBitSet(words, first, count) == reference_any(words, first, count));
    CHECK(native::AtomicHasAnyPageBitSet(words, first, count) ==
          reference_any(words, first, count));
    CHECK(native::AreAllPageBitsSet(words, first, count) == reference_all(words, first, count));
  };

  const std::array<uint32_t, 19> first_pages{0,   1,   2,   31,  32,  61,  62,  63,  64,  65,
                                             66,  127, 128, 190, 250, 254, 255, 256, 300};
  const std::array<uint32_t, 13> counts{0, 1, 2, 3, 7, 32, 63, 64, 65, 100, 130, 256, 300};

  std::vector<uint64_t> words(4, 0);
  native::SetPageRangeBits(words, 1, 3);    // 1..3
  native::SetPageRangeBits(words, 62, 8);   // 62..69, crossing the word 0->1 boundary
  native::SetPageRangeBits(words, 130, 5);  // a partial word 2
  native::SetPageRangeBits(words, 250, 6);  // a partial last word, clamped at the end

  for (uint32_t first : first_pages) {
    for (uint32_t count : counts) {
      check_range(words, first, count);
    }
  }

  // Explicit corners for the predicates.
  CHECK(native::HasAnyPageBitSet(words, 1, 1));
  CHECK(native::HasAnyPageBitSet(words, 63, 1));
  CHECK(native::HasAnyPageBitSet(words, 130, 5));
  CHECK_FALSE(native::HasAnyPageBitSet(words, 5, 1));
  CHECK(native::AreAllPageBitsSet(words, 1, 3));
  CHECK_FALSE(native::AreAllPageBitsSet(words, 1, 4));
  CHECK(native::AreAllPageBitsSet(words, 62, 8));
  CHECK_FALSE(native::AreAllPageBitsSet(words, 62, 9));
  CHECK(native::AreAllPageBitsSet(words, 1, 0));
  CHECK(native::AreAllPageBitsSet(words, 256, 0));
  CHECK_FALSE(native::AreAllPageBitsSet(words, 250, 7));
  CHECK_FALSE(native::AreAllPageBitsSet(words, 256, 1));
  CHECK_FALSE(native::HasAnyPageBitSet(words, 256, 1));
  CHECK_FALSE(native::AtomicHasAnyPageBitSet(words, 300, 5));

  // Clearing the same ranges leaves the predicates matching the oracle.
  native::ClearPageRangeBits(words, 63, 4);
  native::ClearPageRangeBits(words, 131, 2);
  native::ClearPageRangeBits(words, 253, 3);
  native::SetPageRangeBits(words, 0, 1);
  for (uint32_t first : first_pages) {
    for (uint32_t count : counts) {
      check_range(words, first, count);
    }
  }

  // An empty bitmap has no set bits and cannot hold any requested range.
  const std::vector<uint64_t> empty;
  CHECK(native::AreAllPageBitsSet(empty, 0, 0));
  CHECK_FALSE(native::AreAllPageBitsSet(empty, 0, 1));
  CHECK_FALSE(native::HasAnyPageBitSet(empty, 0, 1));
  CHECK_FALSE(native::AtomicHasAnyPageBitSet(empty, 5, 10));

  // A fully set bitmap accepts whole ranges and still rejects past-the-end ones.
  const std::vector<uint64_t> full(4, ~uint64_t(0));
  CHECK(native::AreAllPageBitsSet(full, 0, 256));
  CHECK_FALSE(native::AreAllPageBitsSet(full, 0, 257));
  CHECK(native::AreAllPageBitsSet(full, 255, 1));
  CHECK_FALSE(native::AreAllPageBitsSet(full, 255, 2));
  CHECK(native::HasAnyPageBitSet(full, 200, 100));
}

TEST_CASE("Native tiled decode fills slices and zero-fills a truncated source", "[gpu][native]") {
  constexpr uint32_t kPitch = 64;
  constexpr uint32_t kBlocksX = 5;
  constexpr uint32_t kBlocksY = 3;
  constexpr uint32_t kStartX = 3;
  constexpr uint32_t kStartY = 2;
  constexpr uint32_t kSlices = 3;
  constexpr uint32_t kBlockSize = 4;
  constexpr uint32_t kBpbLog2 = 2;
  const size_t dst_slice_bytes = size_t(kBlocksX) * kBlocksY * kBlockSize;
  const uint32_t max_slice_end = texture_util::GetTiledAddressUpperBound2D(
      kStartX + kBlocksX, kStartY + kBlocksY, kPitch, kBpbLog2);
  REQUIRE(max_slice_end > 0);
  const size_t slice_stride = size_t(max_slice_end) + 0x40;

  // The single-slice reference from the chunked tiled decode test, extended to place
  // each slice at its own source stride and to zero blocks past the end.
  const auto reference = [&](const std::vector<uint8_t>& source, size_t source_size,
                             std::vector<uint8_t>& dst) {
    std::fill(dst.begin(), dst.end(), 0);
    for (uint32_t slice = 0; slice < kSlices; ++slice) {
      for (uint32_t y = 0; y < kBlocksY; ++y) {
        for (uint32_t x = 0; x < kBlocksX; ++x) {
          const size_t offset =
              size_t(slice) * slice_stride +
              size_t(texture_util::GetTiledOffset2D(int32_t(x + kStartX), int32_t(y + kStartY),
                                                    kPitch, kBpbLog2));
          uint8_t* out = dst.data() + size_t(slice) * dst_slice_bytes +
                         (size_t(y) * kBlocksX + x) * kBlockSize;
          if (offset + kBlockSize <= source_size) {
            native::CopySwapBlock<kBlockSize, 0>(source.data(), offset, out);
          }
        }
      }
    }
  };

  // Every slice is present: each slice's blocks land at that slice's stride.
  {
    const size_t source_size = size_t(kSlices - 1) * slice_stride + max_slice_end;
    std::vector<uint8_t> source(source_size + 64);
    for (size_t i = 0; i < source.size(); ++i) {
      source[i] = uint8_t((i * 37 + 11) & 0xFF);
    }
    std::vector<uint8_t> got(size_t(kSlices) * dst_slice_bytes, 0xCD);
    native::DecodeTiled2DCopyLevel<kBlockSize, 0>(
        source.data(), source_size, got.data(), kSlices, kBlocksX, kBlocksY, kStartX, kStartY,
        kPitch, kBpbLog2, slice_stride, dst_slice_bytes);
    std::vector<uint8_t> expected(size_t(kSlices) * dst_slice_bytes, 0xCD);
    reference(source, source_size, expected);
    CHECK(got == expected);
  }

  // The source ends just before the last slice: only what fits decodes, the rest is zero.
  {
    const size_t source_size = 2 * slice_stride - 8;
    REQUIRE(source_size >= slice_stride + max_slice_end);
    std::vector<uint8_t> source(source_size + 64);
    for (size_t i = 0; i < source.size(); ++i) {
      source[i] = uint8_t((i * 37 + 11) & 0xFF);
    }
    std::vector<uint8_t> got(size_t(kSlices) * dst_slice_bytes, 0xCD);
    native::DecodeTiled2DCopyLevel<kBlockSize, 0>(
        source.data(), source_size, got.data(), kSlices, kBlocksX, kBlocksY, kStartX, kStartY,
        kPitch, kBpbLog2, slice_stride, dst_slice_bytes);
    std::vector<uint8_t> expected(size_t(kSlices) * dst_slice_bytes, 0xCD);
    reference(source, source_size, expected);
    CHECK(got == expected);
    bool last_slice_zero = true;
    for (size_t i = 2 * dst_slice_bytes; i < got.size(); ++i) {
      last_slice_zero = last_slice_zero && got[i] == 0;
    }
    CHECK(last_slice_zero);
    // The slices that do fit still decoded real bytes.
    bool first_slice_nonzero = false;
    for (size_t i = 0; i < dst_slice_bytes; ++i) {
      first_slice_nonzero = first_slice_nonzero || got[i] != 0;
    }
    CHECK(first_slice_nonzero);
  }
}

TEST_CASE("Native memexport tracker spans segments when adding erasing and shadowing",
          "[gpu][native]") {
  using Tracker = native::MemexportTracker;

  // Add over two existing segments replaces both with one covering segment.
  {
    Tracker tracker;
    const std::vector<uint8_t> head(0x10, 0x11);
    const std::vector<uint8_t> tail(0x10, 0x22);
    tracker.Add(0x100, 0x10, {1, 2, 0x10}, head);
    tracker.Add(0x120, 0x10, {1, 3, 0x30}, tail);
    CHECK(tracker.size() == 2);
    CHECK_FALSE(tracker.Overlaps(0x110, 0x10));  // the gap between them
    std::vector<uint8_t> covering(0x40);
    for (size_t i = 0; i < covering.size(); ++i) {
      covering[i] = uint8_t(0xA0 + i);
    }
    tracker.Add(0x100, 0x40, {9, 4, 0x400}, covering);
    CHECK(tracker.size() == 1);
    std::vector<Tracker::Segment> segments;
    tracker.ForEach([&](const Tracker::Segment& segment) { segments.push_back(segment); });
    REQUIRE(segments.size() == 1);
    CHECK(segments[0].start == 0x100);
    CHECK(segments[0].length == 0x40);
    CHECK(segments[0].source == Tracker::Source{9, 4, 0x400});
    CHECK(std::vector<uint8_t>(segments[0].shadow, segments[0].shadow + 0x40) == covering);
  }

  // Erasing across the boundary of two segments keeps their tails and advances the
  // surviving tail's source offset by the bytes removed before it.
  {
    Tracker tracker;
    std::vector<uint8_t> head(0x10);
    std::vector<uint8_t> tail(0x20);
    for (size_t i = 0; i < head.size(); ++i) head[i] = uint8_t(0x10 + i);
    for (size_t i = 0; i < tail.size(); ++i) tail[i] = uint8_t(0x40 + i);
    tracker.Add(0x100, 0x10, {2, 0, 0x10}, head);
    tracker.Add(0x120, 0x20, {2, 0, 0x40}, tail);
    tracker.Erase(0x108, 0x20);  // [0x108, 0x128)
    std::vector<Tracker::Segment> segments;
    tracker.ForEach([&](const Tracker::Segment& segment) { segments.push_back(segment); });
    REQUIRE(segments.size() == 2);
    CHECK(segments[0].start == 0x100);
    CHECK(segments[0].length == 0x08);
    CHECK(segments[0].source == Tracker::Source{2, 0, 0x10});
    CHECK(segments[0].shadow[0] == head[0]);
    CHECK(segments[1].start == 0x128);
    CHECK(segments[1].length == 0x18);
    CHECK(segments[1].source == Tracker::Source{2, 0, 0x48});
    CHECK(segments[1].shadow[0] == tail[0x08]);
    CHECK(segments[1].shadow[0x17] == tail[0x1F]);
  }

  // UpdateShadow covering both segments writes each segment's overlapping bytes only.
  {
    Tracker tracker;
    std::array<uint8_t, 0x10> head{};
    std::array<uint8_t, 0x20> tail{};
    for (size_t i = 0; i < head.size(); ++i) head[i] = uint8_t(0x60 + i);
    for (size_t i = 0; i < tail.size(); ++i) tail[i] = uint8_t(0x80 + i);
    tracker.Add(0x100, 0x10, {3, 1, 0}, head);
    tracker.Add(0x120, 0x20, {4, 2, 0x80}, tail);
    std::array<uint8_t, 0x20> written{};
    for (size_t i = 0; i < written.size(); ++i) written[i] = uint8_t(0xC0 + i);
    tracker.UpdateShadow(0x108, uint32_t(written.size()), written.data());  // [0x108, 0x128)

    const auto head_copy = tracker.CopyOverlaps(0x100, 0x10);
    REQUIRE(head_copy.size() == 1);
    CHECK(head_copy[0].source == Tracker::Source{3, 1, 0});
    for (size_t i = 0; i < 8; ++i) {
      CHECK(head_copy[0].shadow[i] == head[i]);
      CHECK(head_copy[0].shadow[8 + i] == written[i]);
    }
    const auto tail_copy = tracker.CopyOverlaps(0x120, 0x20);
    REQUIRE(tail_copy.size() == 1);
    CHECK(tail_copy[0].source == Tracker::Source{4, 2, 0x80});
    for (size_t i = 0; i < 8; ++i) {
      CHECK(tail_copy[0].shadow[i] == written[0x18 + i]);
    }
    for (size_t i = 8; i < 0x20; ++i) {
      CHECK(tail_copy[0].shadow[i] == tail[i]);
    }
  }

  // ForEach walks the tracked segments in address order.
  {
    Tracker tracker;
    const std::array<uint8_t, 4> low{0, 1, 2, 3};
    const std::array<uint8_t, 2> high{4, 5};
    tracker.Add(0x40, 2, {5, 0, 0x20}, high);
    tracker.Add(0x10, 4, {5, 1, 0}, low);
    std::vector<Tracker::Segment> segments;
    tracker.ForEach([&](const Tracker::Segment& segment) { segments.push_back(segment); });
    REQUIRE(segments.size() == 2);
    CHECK(segments[0].start == 0x10);
    CHECK(segments[0].length == 4);
    CHECK(segments[0].source == Tracker::Source{5, 1, 0});
    CHECK(segments[1].start == 0x40);
    CHECK(segments[1].length == 2);
    CHECK(segments[1].source == Tracker::Source{5, 0, 0x20});
    CHECK(segments[0].shadow[3] == 3);
    CHECK(segments[1].shadow[1] == 5);
  }
}
