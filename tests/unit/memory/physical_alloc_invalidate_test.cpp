/**
 * @file        physical_alloc_invalidate_test.cpp
 * @brief       A new physical allocation invalidates what the GPU caches know
 *
 * The GPU lags behind the CPU: a draw queued before MmFreePhysicalMemory can
 * ask for the memory after it. The shared memory then marks the freed pages
 * valid, and EnableAccessCallbacks sets no watch, because they aren't
 * allocated. The next owner of the pages wrote its data without a fault, and
 * the GPU went on with the old bytes. The tests play that late request by
 * calling EnablePhysicalMemoryAccessCallbacks at the same points.
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 */

#include <cstdint>
#include <utility>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <rex/memory.h>
#include <rex/system/xmemory.h>

#include "test_memory.h"

namespace {

using rex::testing::GetTestMemory;

constexpr uint32_t kAT = rex::memory::kMemoryAllocationReserve | rex::memory::kMemoryAllocationCommit;
constexpr uint32_t kRW = rex::memory::kMemoryProtectRead | rex::memory::kMemoryProtectWrite;
constexpr uint32_t kSize = 0x10000;

// Stands in for the GPU caches: notes every range it is told to forget.
class Recorder {
 public:
  explicit Recorder(rex::memory::Memory& memory) : memory_(memory) {
    handle_ = memory_.RegisterPhysicalMemoryInvalidationCallback(Callback, this);
  }
  ~Recorder() { memory_.UnregisterPhysicalMemoryInvalidationCallback(handle_); }

  // Whether one call covered all of the range.
  bool Covered(uint32_t start, uint32_t length) const {
    for (const auto& [first, size] : calls) {
      if (first <= start && first + size >= start + length) {
        return true;
      }
    }
    return false;
  }

  std::vector<std::pair<uint32_t, uint32_t>> calls;
  bool all_exact = true;
  bool all_new = true;   // every call said it was for memory just handed out
  bool none_new = true;  // no call did

 private:
  static std::pair<uint32_t, uint32_t> Callback(void* context, uint32_t physical_address_start,
                                                uint32_t length, bool exact_range) {
    auto& recorder = *static_cast<Recorder*>(context);
    recorder.calls.emplace_back(physical_address_start, length);
    recorder.all_exact &= exact_range;
    const bool is_new = recorder.memory_.IsAnnouncingNewAllocation();
    recorder.all_new &= is_new;
    recorder.none_new &= !is_new;
    return {physical_address_start, length};
  }

  rex::memory::Memory& memory_;
  void* handle_;
};

// vE0000000, 4 KB pages; Alloc is always top-down, so a freed range is the next one handed out.
rex::memory::PhysicalHeap* PhysicalHeapE0000000() {
  return static_cast<rex::memory::PhysicalHeap*>(GetTestMemory().LookupHeapByType(true, 4096));
}

struct LateRequest {
  uint32_t physical_address;
  int calls = 0;
};

void RequestInReleaseWindow(void* context) {
  auto& request = *static_cast<LateRequest*>(context);
  ++request.calls;
  GetTestMemory().EnablePhysicalMemoryAccessCallbacks(request.physical_address, kSize, true, false);
}

}  // namespace

TEST_CASE("A new physical allocation invalidates pages the GPU asked for after they were freed",
          "[memory][physical][allocinvalidate]") {
  auto& memory = GetTestMemory();
  auto* heap = PhysicalHeapE0000000();
  REQUIRE(heap != nullptr);

  uint32_t a = 0;
  REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &a));
  const uint32_t physical = heap->GetPhysicalAddress(a);
  Recorder recorder(memory);
  memory.EnablePhysicalMemoryAccessCallbacks(physical, kSize, true, false);
  REQUIRE(heap->Release(a, nullptr));
  REQUIRE(recorder.Covered(physical, kSize));
  CHECK(recorder.none_new);  // a release isn't a new allocation

  // The late draw: valid for the GPU again from here on, with no watch.
  memory.EnablePhysicalMemoryAccessCallbacks(physical, kSize, true, false);
  recorder.calls.clear();
  recorder.all_exact = true;
  recorder.all_new = true;

  uint32_t b = 0;
  SECTION("Alloc") {
    REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &b));
  }
  SECTION("AllocRange") {
    REQUIRE(heap->AllocRange(heap->heap_base(), heap->heap_base() + heap->heap_size() - 1, kSize,
                             4096, kAT, kRW, true, &b));
  }
  REQUIRE(b == a);
  CHECK(recorder.Covered(physical, kSize));  // old: no call at all
  // Exact, and no further than the host pages of the allocation: GPU-written data next to it must
  // not be thrown away.
  CHECK(recorder.all_exact);
  CHECK(recorder.all_new);
  CHECK_FALSE(memory.IsAnnouncingNewAllocation());
  const uint32_t host_page_mask = uint32_t(rex::memory::page_size()) - 1;
  for (const auto& [first, size] : recorder.calls) {
    CHECK(first >= (physical & ~host_page_mask));
    CHECK(first + size <= ((physical + kSize + host_page_mask) & ~host_page_mask));
  }
  heap->Release(b, nullptr);
}

TEST_CASE("A new physical allocation can be watched after a request in the middle of Release",
          "[memory][physical][allocinvalidate]") {
  auto& memory = GetTestMemory();
  auto* heap = PhysicalHeapE0000000();
  REQUIRE(heap != nullptr);

  uint32_t a = 0;
  REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &a));
  LateRequest request{heap->GetPhysicalAddress(a)};
  // After Release's invalidation, before its page table change: the watch flags get set on pages
  // that are about to be free.
  rex::memory::heaprace::SetReleaseWindowHook(RequestInReleaseWindow, &request);
  bool released = heap->Release(a, nullptr);
  rex::memory::heaprace::SetReleaseWindowHook(nullptr, nullptr);
  REQUIRE(released);
  REQUIRE(request.calls == 1);

  uint32_t b = 0;
  REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &b));
  REQUIRE(b == a);

  // The new owner's data is used by the GPU, then written again: the write must be noticed.
  memory.EnablePhysicalMemoryAccessCallbacks(request.physical_address, kSize, true, false);
  Recorder recorder(memory);
  *memory.TranslateVirtual<volatile uint8_t*>(b + 0x8000) = 1;
  CHECK(recorder.Covered(request.physical_address + 0x8000, 1));  // old: no call, watch flag stale
  heap->Release(b, nullptr);
}
