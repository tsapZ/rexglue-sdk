/**
 * @file        physical_release_race_test.cpp
 * @brief       Known-answer tests for the PhysicalHeap::Release race
 *
 * PhysicalHeap::Release used to free the parent (physical) pages first and
 * clear this view's page table later, holding no lock that PhysicalHeap::Alloc
 * takes in between. An Alloc on another thread in that window got the freed
 * physical pages and pinned them in the view; the late view release then wiped
 * the new allocation's page entries. Both cases run that Alloc on a second
 * thread at a fixed point inside Release, so they are deterministic:
 *
 *  1. Callback injection (no test seam): a physical-memory invalidation
 *     callback, which old code ran inside the window and fixed code runs before
 *     the parent release. Old code: b == a and b is not committed in the view.
 *  2. Release-window seam (heaprace::SetReleaseWindowHook): called after the
 *     parent release, before the view release, on both old and fixed code.
 *     Old code: the Alloc completes inside the window and b is wiped. Fixed
 *     code: the Alloc blocks on heap_mutex_ until Release returns, then gets a
 *     fully committed region. Case 1 alone would also pass a fix that only
 *     reordered the callbacks; this one checks the lock.
 *
 * @copyright   Copyright (c) 2026 dcmpbass (NCAA BB Forever)
 * @license     BSD 3-Clause License
 */

#include <chrono>
#include <future>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include <rex/memory.h>
#include <rex/system/xmemory.h>

#include "test_memory.h"

namespace {

using rex::testing::GetTestMemory;

constexpr uint32_t kAT = rex::memory::kMemoryAllocationReserve | rex::memory::kMemoryAllocationCommit;
constexpr uint32_t kRW = rex::memory::kMemoryProtectRead | rex::memory::kMemoryProtectWrite;
constexpr uint32_t kSize = 0x10000;

rex::memory::PhysicalHeap* PhysicalHeapE0000000() {
  // vE0000000, 4 KB pages; Alloc is always top-down (highest free run first).
  return static_cast<rex::memory::PhysicalHeap*>(GetTestMemory().LookupHeapByType(true, 4096));
}

// Case 1: allocate from inside the first invalidation callback and wait for it.
struct CallbackCtx {
  rex::memory::PhysicalHeap* heap;
  uint32_t b = 0;
  bool b_ok = false;
  bool joined = false;
  int calls = 0;
  // Kept here, not in the callback: a std::async future's destructor waits for its thread, so a
  // deadlocked Alloc would hang the whole run there instead of failing `joined` (code review).
  std::future<bool> alloc{};
};

std::pair<uint32_t, uint32_t> InjectAllocCallback(void* context, uint32_t physical_address_start,
                                                  uint32_t length, bool /*exact_range*/) {
  auto& c = *static_cast<CallbackCtx*>(context);
  if (c.calls++ == 0) {
    c.alloc = std::async(std::launch::async,
                         [&c] { return c.heap->Alloc(kSize, 4096, kAT, kRW, true, &c.b); });
    c.joined = c.alloc.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    c.b_ok = c.joined && c.alloc.get();
  }
  return {physical_address_start, length};
}

// Case 2: start an Alloc from inside the release window and give it time to finish there.
struct WindowCtx {
  rex::memory::PhysicalHeap* heap;
  uint32_t b = 0;
  int calls = 0;
  bool finished_in_window = false;
  std::future<bool> alloc{};
};

void InjectAllocWindow(void* context) {
  auto& c = *static_cast<WindowCtx*>(context);
  if (c.calls++ == 0) {
    c.alloc = std::async(std::launch::async,
                         [&c] { return c.heap->Alloc(kSize, 4096, kAT, kRW, true, &c.b); });
    // Old code: nothing blocks the Alloc, it is done within microseconds. Fixed code: it waits for
    // heap_mutex_, which this thread holds until Release returns, so it can never finish here.
    // 300 ms is still far above the old code's microseconds, and every passing run waits it out.
    c.finished_in_window =
        c.alloc.wait_for(std::chrono::milliseconds(300)) == std::future_status::ready;
  }
}

}  // namespace

TEST_CASE("PhysicalHeap::Release is atomic against an Alloc from an invalidation callback",
          "[memory][physical][heaprace]") {
  if (rex::memory::page_size() > 4096) {
    // The fixed Release holds the global lock while calling back; Alloc takes it too on
    // large-page hosts (host page > 4 KB: AcquireHostPageReconcileLock), so the injected Alloc
    // would only time out there. Case 2 covers them.
    SKIP("host pages larger than 4 KB");
  }
  auto& memory = GetTestMemory();
  auto* heap = PhysicalHeapE0000000();
  REQUIRE(heap != nullptr);

  uint32_t a = 0;
  REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &a));
  CallbackCtx ctx{heap};
  void* handle = memory.RegisterPhysicalMemoryInvalidationCallback(InjectAllocCallback, &ctx);
  // Watch the range so that Release has to call back.
  heap->EnableAccessCallbacks(heap->GetPhysicalAddress(a), kSize, true, false);
  bool released = heap->Release(a, nullptr);
  memory.UnregisterPhysicalMemoryInvalidationCallback(handle);
  REQUIRE(released);
  REQUIRE(ctx.calls >= 1);
  REQUIRE(ctx.joined);  // no deadlock
  REQUIRE(ctx.b_ok);

  rex::memory::HeapAllocationInfo ib{};
  REQUIRE(heap->QueryRegionInfo(ctx.b, &ib));
  CHECK(ctx.b != a);  // old: b == a (freed pages handed out mid-Release)
  CHECK((ib.state & rex::memory::kMemoryAllocationCommit) != 0);  // old: 0 (wiped)
  CHECK(ib.allocation_base == ctx.b);
  CHECK(ib.allocation_size == kSize);

  rex::memory::HeapAllocationInfo ia{};
  REQUIRE(heap->QueryRegionInfo(a, &ia));
  CHECK(ia.state == 0);  // a really released in the view
  uint32_t c = 0;
  REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &c));
  CHECK(c == a);  // and its physical pages are reusable (top-down again)
  if (c != ctx.b) {
    heap->Release(c, nullptr);
  }
  heap->Release(ctx.b, nullptr);
}

TEST_CASE("PhysicalHeap::Release holds Alloc off between the parent and view release",
          "[memory][physical][heaprace]") {
  auto* heap = PhysicalHeapE0000000();
  REQUIRE(heap != nullptr);

  uint32_t a = 0;
  REQUIRE(heap->Alloc(kSize, 4096, kAT, kRW, true, &a));
  WindowCtx ctx{heap};
  rex::memory::heaprace::SetReleaseWindowHook(InjectAllocWindow, &ctx);
  bool released = heap->Release(a, nullptr);
  rex::memory::heaprace::SetReleaseWindowHook(nullptr, nullptr);
  REQUIRE(released);
  REQUIRE(ctx.calls == 1);
  REQUIRE(ctx.alloc.valid());
  REQUIRE(ctx.alloc.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  REQUIRE(ctx.alloc.get());

  CHECK_FALSE(ctx.finished_in_window);  // old: true (Alloc ran inside Release)
  rex::memory::HeapAllocationInfo ib{};
  REQUIRE(heap->QueryRegionInfo(ctx.b, &ib));
  CHECK((ib.state & rex::memory::kMemoryAllocationCommit) != 0);  // old: 0 (wiped)
  CHECK(ib.allocation_base == ctx.b);
  CHECK(ib.allocation_size == kSize);
  CHECK(heap->Release(ctx.b, nullptr));  // old: false ("not a region start" in the view)
}
