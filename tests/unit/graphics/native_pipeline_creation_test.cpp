// Creation of graphics pipelines off the recording thread: ownership of the create-info a job
// describes, deduplication in the draw pipeline cache, and the wait/hand-off semantics of the
// creation queue. The Vulkan calls themselves need a device, so these tests use a creator that
// completes the job directly.

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "../../../src/graphics/native/pipeline_creation.h"

using namespace rex::graphics;

namespace {

native::DrawPipelineKey MakeKey(uintptr_t vertex, uintptr_t pixel = 0, uint64_t state0 = 1,
                                uint64_t state1 = 2) {
  return native::DrawPipelineKey{reinterpret_cast<const void*>(vertex),
                                 reinterpret_cast<const void*>(pixel), state0, state1};
}

native::PendingPipeline* FindOrInsert(native::DrawPipelines& pipelines,
                                      const native::DrawPipelineKey& key) {
  if (native::PendingPipeline* const found = pipelines.FindOrNull(key)) {
    return found;
  }
  return pipelines.Insert(key, std::make_shared<native::PendingPipeline>(key));
}

VkPipeline FakePipeline(uintptr_t value) {
  return reinterpret_cast<VkPipeline>(value);
}

}  // namespace

TEST_CASE("Native pipeline job owns the create-info its structures point at", "[gpu][native]") {
  const native::DrawPipelineKey key = MakeKey(0x1000, 0, 7, 8);
  native::PendingPipeline job(key);
  CHECK(job.key == key);
  // Every pointer is inside the job, so a creation thread reading it needs no shared state.
  const auto inside = [&job](const void* pointer) {
    const auto address = reinterpret_cast<uintptr_t>(pointer);
    const auto first = reinterpret_cast<uintptr_t>(&job);
    return address >= first && address < first + sizeof(job);
  };
  CHECK(inside(job.pipeline.pNext));
  CHECK(job.pipeline.pNext == &job.rendering);
  CHECK(job.rendering.pColorAttachmentFormats == job.color_formats.data());
  CHECK(inside(job.pipeline.pStages));
  CHECK(inside(job.pipeline.pVertexInputState));
  CHECK(inside(job.pipeline.pInputAssemblyState));
  CHECK(inside(job.pipeline.pViewportState));
  CHECK(inside(job.pipeline.pRasterizationState));
  CHECK(inside(job.pipeline.pMultisampleState));
  CHECK(inside(job.pipeline.pDepthStencilState));
  CHECK(inside(job.pipeline.pColorBlendState));
  CHECK(inside(job.pipeline.pDynamicState));
  CHECK(job.blend.pAttachments == job.attachments.data());
  CHECK(job.dynamic.pDynamicStates == job.dynamic_states.data());
  // The state the constructor promises.
  CHECK(job.viewport.viewportCount == 1);
  CHECK(job.viewport.scissorCount == 1);
  CHECK(job.raster.polygonMode == VK_POLYGON_MODE_FILL);
  CHECK(job.raster.lineWidth == 1.0f);
  CHECK(job.dynamic.dynamicStateCount == 7);
  CHECK(job.dynamic_states[0] == VK_DYNAMIC_STATE_VIEWPORT);
  CHECK(job.dynamic_states[6] == VK_DYNAMIC_STATE_STENCIL_REFERENCE);
  CHECK(job.pipeline_handle() == VK_NULL_HANDLE);
}

TEST_CASE("Native pipeline cache reuses an entry for the same key", "[gpu][native]") {
  native::DrawPipelines pipelines;
  const native::DrawPipelineKey first = MakeKey(0x1000, 0, 1, 2);
  const native::DrawPipelineKey second = MakeKey(0x2000, 0, 1, 2);
  // A different shading state is a different pipeline.
  native::DrawPipelineKey other_state = first;
  other_state.state0 ^= 1;
  native::PendingPipeline* const inserted = FindOrInsert(pipelines, first);
  REQUIRE(inserted != nullptr);
  CHECK(pipelines.size() == 1);
  // Pending, failed or ready, the entry is reused rather than created again.
  CHECK(FindOrInsert(pipelines, first) == inserted);
  CHECK(pipelines.size() == 1);
  native::PendingPipeline* const other = FindOrInsert(pipelines, second);
  CHECK(other != inserted);
  CHECK(FindOrInsert(pipelines, second) == other);
  CHECK(pipelines.size() == 2);
  // The fast cache path and the map path find the same entry.
  CHECK(pipelines.FindOrNull(first) == inserted);
  CHECK(pipelines.FindOrNull(other_state) == nullptr);
  native::PendingPipeline* const pending_state = FindOrInsert(pipelines, other_state);
  CHECK(pending_state != inserted);
  CHECK(pipelines.FindOrNull(other_state) == pending_state);
  CHECK(pipelines.size() == 3);
  inserted->Complete(FakePipeline(0x10), false, 1);
  CHECK(FindOrInsert(pipelines, first) == inserted);
  // After a clear (a new cache), the entry is a new one rather than the old one left over.
  pipelines.clear();
  CHECK(pipelines.size() == 0);
  native::PendingPipeline* const after_clear = FindOrInsert(pipelines, first);
  CHECK(pipelines.FindOrNull(first) == after_clear);
  CHECK(FindOrInsert(pipelines, first) == after_clear);
}

TEST_CASE("Native pipeline cache replaces a failed entry and keeps the old job alive",
          "[gpu][native]") {
  native::DrawPipelines pipelines;
  const native::DrawPipelineKey key = MakeKey(0x1000, 0, 1, 2);
  native::PendingPipeline* const first = FindOrInsert(pipelines, key);
  REQUIRE(first != nullptr);
  CHECK_FALSE(first->Failed());  // Queued: not failed yet.
  first->Complete(VK_NULL_HANDLE, true, 1);
  CHECK(first->Failed());
  auto retry = std::make_shared<native::PendingPipeline>(key);
  retry->attempt = first->attempt + 1;
  native::PendingPipeline* const second = pipelines.Replace(key, retry);
  CHECK(second == retry.get());
  CHECK(pipelines.FindOrNull(key) == second);
  CHECK(pipelines.size() == 1);
  // A pass queued before the retry still points at the failed job, which stays valid.
  REQUIRE(pipelines.retired.size() == 1);
  CHECK(pipelines.retired.front().get() == first);
  CHECK(first->Failed());
  CHECK(second->attempt == 1);
  CHECK(second->attempt + 1 < native::kMaxPipelineAttempts);
  pipelines.clear();
  CHECK(pipelines.retired.empty());
  CHECK(pipelines.FindOrNull(key) == nullptr);
}

TEST_CASE("Native pipeline lookup finds the same entries through the large table",
          "[gpu][native]") {
  native::DrawPipelines pipelines;
  // More keys than either table has slots, so slots are shared.
  constexpr uintptr_t kKeys = 3000;
  std::vector<native::PendingPipeline*> entries;
  pipelines.SetWide(true);
  for (uintptr_t i = 0; i < kKeys; ++i) {
    entries.push_back(FindOrInsert(pipelines, MakeKey(0x1000 + i * 0x40, 0, i % 7, 2)));
  }
  bool right = pipelines.size() == kKeys;
  for (const bool wide : {true, false, true}) {
    pipelines.SetWide(wide);
    for (uintptr_t i = 0; i < kKeys; ++i) {
      const auto key = MakeKey(0x1000 + i * 0x40, 0, i % 7, 2);
      right &= pipelines.FindOrNull(key) == entries[i];
      right &= pipelines.FindOrNull(key) == entries[i];
    }
  }
  CHECK(right);
  // Neither a replaced entry nor one from before a clear is found again, though it was looked up
  // last.
  const auto key = MakeKey(0x1000, 0, 0, 2);
  CHECK(pipelines.FindOrNull(key) == entries[0]);
  entries[0]->Complete(VK_NULL_HANDLE, true, 1);
  native::PendingPipeline* const retry =
      pipelines.Replace(key, std::make_shared<native::PendingPipeline>(key));
  CHECK(retry != entries[0]);
  CHECK(pipelines.FindOrNull(key) == retry);
  CHECK(pipelines.FindOrNull(key) == retry);
  pipelines.clear();
  CHECK(pipelines.FindOrNull(key) == nullptr);
}

TEST_CASE("Native pipeline retries wait for a later frame", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0xE000));
  job.attempt = 0;
  job.attempt_frame = 10;
  // The frame that made the attempt does not retry, so its draws reuse the failed entry.
  CHECK_FALSE(job.CanRetryAtFrame(10));
  CHECK(job.CanRetryAtFrame(11));
  job.attempt = 1;
  job.attempt_frame = 11;
  CHECK_FALSE(job.CanRetryAtFrame(11));
  CHECK(job.CanRetryAtFrame(12));
  // The last attempt is kept for the rest of the cache's life, however many frames pass.
  job.attempt = native::kMaxPipelineAttempts - 1;
  CHECK_FALSE(job.CanRetryAtFrame(1000));
}

TEST_CASE("Native pipeline wait blocks until the creation finishes", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x3000));
  std::atomic<bool> start{false};
  VkPipeline result = VK_NULL_HANDLE;
  uint64_t wait_ns = 0;
  std::thread creator([&]() {
    job.Begin();
    while (!start.load()) {
      std::this_thread::yield();
    }
    job.Complete(FakePipeline(0x1234), false, 500);
  });
  start.store(true);
  CHECK(job.Wait(result, wait_ns));
  creator.join();
  CHECK(result == FakePipeline(0x1234));
  CHECK(job.pipeline_handle() == FakePipeline(0x1234));
}

TEST_CASE("Native pipeline wait reports a failed creation", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x4000));
  job.Begin();
  job.Complete(VK_NULL_HANDLE, true, 42);
  VkPipeline result = FakePipeline(0x1);
  uint64_t wait_ns = 0;
  CHECK_FALSE(job.Wait(result, wait_ns));
  CHECK(result == VK_NULL_HANDLE);
  CHECK(job.pipeline_handle() == VK_NULL_HANDLE);
}

TEST_CASE("Native pipeline completed state is readable without blocking", "[gpu][native]") {
  native::PendingPipeline done(MakeKey(0xC000));
  done.Begin();
  done.Complete(FakePipeline(0xDEAD), false, 11);
  CHECK_FALSE(done.Failed());
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint64_t wait_ns = 123;
  CHECK(done.Wait(pipeline, wait_ns));
  CHECK(pipeline == FakePipeline(0xDEAD));
  // The published state is final, so a warm hit does not wait.
  CHECK(wait_ns == 0);

  native::PendingPipeline failed(MakeKey(0xD000));
  failed.Begin();
  failed.Complete(VK_NULL_HANDLE, true, 22);
  CHECK(failed.Failed());
  pipeline = FakePipeline(0x1);
  wait_ns = 123;
  CHECK_FALSE(failed.Wait(pipeline, wait_ns));
  CHECK(pipeline == VK_NULL_HANDLE);
  CHECK(wait_ns == 0);
}

TEST_CASE("Native pipeline wait wakes every waiter", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x5000));
  job.Begin();
  std::atomic<uint32_t> waiting{0};
  std::atomic<uint32_t> succeeded{0};
  auto wait = [&]() {
    ++waiting;
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint64_t wait_ns = 0;
    if (job.Wait(pipeline, wait_ns)) {
      ++succeeded;
    }
  };
  std::thread first(wait);
  std::thread second(wait);
  while (waiting.load() < 2) {
    std::this_thread::yield();
  }
  job.Complete(FakePipeline(0x5678), false, 1);
  first.join();
  second.join();
  CHECK(succeeded.load() == 2);
}

TEST_CASE("Native pipeline wait-for succeeds immediately when already done", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x5100));
  job.Begin();
  job.Complete(FakePipeline(0x1357), false, 3);
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint64_t wait_ns = 123;
  // The result is final, so a zero wait still succeeds without reading the clock.
  CHECK(job.WaitFor(pipeline, wait_ns, 0));
  CHECK(pipeline == FakePipeline(0x1357));
  CHECK(wait_ns == 0);
}

TEST_CASE("Native pipeline wait-for times out and succeeds once complete", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x5200));
  job.Begin();
  VkPipeline pipeline = FakePipeline(0x1);
  uint64_t wait_ns = 123;
  // A zero budget reports not ready without locking or reading the clock.
  CHECK_FALSE(job.WaitFor(pipeline, wait_ns, 0));
  CHECK(pipeline == VK_NULL_HANDLE);
  CHECK(wait_ns == 0);
  // A short non-zero timeout expires while the job is still in flight.
  pipeline = FakePipeline(0x1);
  CHECK_FALSE(job.WaitFor(pipeline, wait_ns, 1000));
  CHECK(pipeline == VK_NULL_HANDLE);
  // A timeout leaves the job running for a later frame, not failed.
  CHECK_FALSE(job.Failed());
  job.Complete(FakePipeline(0x2468), false, 4);
  CHECK(job.WaitFor(pipeline, wait_ns, 0));
  CHECK(pipeline == FakePipeline(0x2468));
  CHECK(wait_ns == 0);
}

TEST_CASE("Native pipeline wait-for reports a failed job with a zero budget", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x5300));
  job.Begin();
  job.Complete(VK_NULL_HANDLE, true, 5);
  VkPipeline pipeline = FakePipeline(0x1);
  uint64_t wait_ns = 123;
  CHECK_FALSE(job.WaitFor(pipeline, wait_ns, 0));
  CHECK(pipeline == VK_NULL_HANDLE);
  CHECK(wait_ns == 0);
  CHECK(job.Failed());
}

TEST_CASE("Native pipeline stats are taken once", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0x6000));
  job.Begin();
  job.Complete(FakePipeline(0x9), false, 1234);
  uint64_t creation_ns = 0;
  bool created = false;
  CHECK(job.TakeStats(creation_ns, created));
  CHECK(created);
  CHECK(creation_ns == 1234);
  CHECK_FALSE(job.TakeStats(creation_ns, created));

  native::PendingPipeline failed(MakeKey(0x7000));
  failed.Begin();
  failed.Complete(VK_NULL_HANDLE, true, 77);
  CHECK(failed.TakeStats(creation_ns, created));
  CHECK_FALSE(created);
  CHECK(creation_ns == 77);
}

TEST_CASE("Native pipeline queue runs every pushed job", "[gpu][native]") {
  std::atomic<uint32_t> created{0};
  native::PipelineCreationQueue queue(2, [&created](native::PendingPipeline& job) {
    job.Begin();
    job.Complete(FakePipeline(0x100 + created.load()), false, 3);
    ++created;
  });
  REQUIRE(queue.thread_count() >= 1);
  constexpr uint32_t kJobCount = 32;
  std::vector<std::shared_ptr<native::PendingPipeline>> jobs;
  jobs.reserve(kJobCount);
  for (uint32_t i = 0; i < kJobCount; ++i) {
    auto job = std::make_shared<native::PendingPipeline>(MakeKey(0x8000 + i));
    jobs.push_back(job);
    queue.Push(std::move(job));
  }
  queue.WaitAll();
  CHECK(created.load() == kJobCount);
  for (const auto& job : jobs) {
    CHECK(job->pipeline_handle() != VK_NULL_HANDLE);
    uint64_t creation_ns = 0;
    bool was_created = false;
    CHECK(job->TakeStats(creation_ns, was_created));
    CHECK(was_created);
    CHECK(creation_ns == 3);
  }
}

TEST_CASE("Native pipeline queue drains on shutdown", "[gpu][native]") {
  std::atomic<uint32_t> created{0};
  constexpr uint32_t kJobCount = 16;
  {
    native::PipelineCreationQueue queue(1, [&created](native::PendingPipeline& job) {
      job.Begin();
      job.Complete(FakePipeline(0x200 + created.load()), false, 5);
      ++created;
    });
    for (uint32_t i = 0; i < kJobCount; ++i) {
      queue.Push(std::make_shared<native::PendingPipeline>(MakeKey(0x9000 + i)));
    }
  }
  // The destructor waits for the jobs it accepted, so none may still touch the cache.
  CHECK(created.load() == kJobCount);
}

TEST_CASE("Native pipeline queue creates the pipelines of draws before the stored ones",
          "[gpu][native]") {
  std::atomic<bool> started{false};
  std::atomic<bool> release{false};
  std::vector<uint64_t> order;  // Written by the one thread, read after WaitAll.
  native::PipelineCreationQueue queue(1, [&](native::PendingPipeline& job) {
    started.store(true);
    while (!release.load()) {
      std::this_thread::yield();
    }
    order.push_back(job.key.state0);
    job.Complete(FakePipeline(0x300), false, 1);
  });
  REQUIRE(queue.thread_count() == 1);
  const auto make = [](uint64_t id) {
    return std::make_shared<native::PendingPipeline>(MakeKey(0xF000, 0, id));
  };
  // Holds the thread while the others are queued.
  queue.Push(make(1));
  while (!started.load()) {
    std::this_thread::yield();
  }
  const auto wanted = make(12);
  queue.PushPreload(make(10));
  queue.PushPreload(make(11));
  queue.PushPreload(wanted);
  queue.Push(make(2));
  // A draw asks for a stored one, twice; it goes behind the draw before it, once.
  queue.Promote(*wanted);
  queue.Promote(*wanted);
  CHECK_FALSE(queue.PreloadsDone());
  release.store(true);
  queue.WaitAll();
  CHECK(queue.PreloadsDone());
  CHECK(order == std::vector<uint64_t>{1, 2, 12, 10, 11});
}

TEST_CASE("Native pipeline queue keeps a thread for the pipelines of draws", "[gpu][native]") {
  std::atomic<uint32_t> preloads_running{0};
  std::atomic<uint32_t> most_preloads{0};
  std::atomic<bool> release{false};
  native::PipelineCreationQueue queue(3, [&](native::PendingPipeline& job) {
    if (job.key.state0 >= 10) {
      most_preloads.store(std::max(most_preloads.load(), ++preloads_running));
      while (!release.load()) {
        std::this_thread::yield();
      }
      --preloads_running;
    }
    job.Complete(FakePipeline(0x400), false, 1);
  });
  REQUIRE(queue.thread_count() == 3);
  for (uint64_t i = 0; i < 6; ++i) {
    queue.PushPreload(std::make_shared<native::PendingPipeline>(MakeKey(0xF100, 0, 10 + i)));
  }
  while (preloads_running.load() < 2) {
    std::this_thread::yield();
  }
  // Every stored pipeline is stuck, and the draw's is still created.
  const auto draw = std::make_shared<native::PendingPipeline>(MakeKey(0xF100, 0, 1));
  queue.Push(draw);
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint64_t wait_ns = 0;
  CHECK(draw->Wait(pipeline, wait_ns));
  CHECK(preloads_running.load() == 2);
  release.store(true);
  queue.WaitAll();
  CHECK(most_preloads.load() == 2);
}

TEST_CASE("Native pipeline queue drops the stored pipelines on shutdown", "[gpu][native]") {
  std::atomic<bool> started{false};
  std::atomic<bool> release{false};
  std::atomic<uint32_t> created{0};
  std::vector<std::shared_ptr<native::PendingPipeline>> preloads;
  {
    native::PipelineCreationQueue queue(1, [&](native::PendingPipeline& job) {
      started.store(true);
      while (!release.load()) {
        std::this_thread::yield();
      }
      ++created;
      job.Complete(FakePipeline(0x500), false, 1);
    });
    REQUIRE(queue.thread_count() == 1);
    queue.Push(std::make_shared<native::PendingPipeline>(MakeKey(0xF200)));
    while (!started.load()) {
      std::this_thread::yield();
    }
    queue.Push(std::make_shared<native::PendingPipeline>(MakeKey(0xF201)));
    for (uint32_t i = 0; i < 4; ++i) {
      preloads.push_back(std::make_shared<native::PendingPipeline>(MakeKey(0xF210 + i)));
      queue.PushPreload(preloads.back());
    }
    queue.DropPreloads();
    CHECK(queue.PreloadsDone());
    release.store(true);
  }
  CHECK(created.load() == 2);
  for (const auto& preload : preloads) {
    // Failed rather than queued forever, so a draw can ask for it anew.
    CHECK(preload->Failed());
    CHECK(preload->CanRetryAtFrame(1));
  }
}

TEST_CASE("Native pipeline queue fails a job whose creator throws", "[gpu][native]") {
  native::PipelineCreationQueue queue(1, [](native::PendingPipeline& job) {
    job.Begin();
    throw std::runtime_error("creator failed");
  });
  REQUIRE(queue.thread_count() >= 1);
  auto job = std::make_shared<native::PendingPipeline>(MakeKey(0xA000));
  std::atomic<uint32_t> waiting{0};
  std::atomic<uint32_t> failed{0};
  std::atomic<uint32_t> wrong_pipeline{0};
  auto wait = [&]() {
    ++waiting;
    VkPipeline pipeline = FakePipeline(0x1);
    uint64_t wait_ns = 0;
    if (!job->Wait(pipeline, wait_ns)) {
      ++failed;
    }
    if (pipeline != VK_NULL_HANDLE) {
      ++wrong_pipeline;
    }
  };
  std::thread first(wait);
  std::thread second(wait);
  while (waiting.load() < 2) {
    std::this_thread::yield();
  }
  queue.Push(job);
  queue.WaitAll();
  first.join();
  second.join();
  // The exception is reported as a failed pipeline and wakes every waiter.
  CHECK(failed.load() == 2);
  CHECK(wrong_pipeline.load() == 0);
  CHECK(job->pipeline_handle() == VK_NULL_HANDLE);
  uint64_t creation_ns = 0;
  bool created = true;
  REQUIRE(job->TakeStats(creation_ns, created));
  CHECK_FALSE(created);
  CHECK(creation_ns == 0);
}

TEST_CASE("Native pipeline queue keeps a job result completed before the creator throws",
          "[gpu][native]") {
  native::PipelineCreationQueue queue(1, [](native::PendingPipeline& job) {
    job.Begin();
    job.Complete(FakePipeline(0xABCD), false, 7);
    throw std::runtime_error("after complete");
  });
  REQUIRE(queue.thread_count() >= 1);
  auto job = std::make_shared<native::PendingPipeline>(MakeKey(0xB000));
  queue.Push(job);
  queue.WaitAll();
  // The exception handler's failed Complete must not overwrite the published result.
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint64_t wait_ns = 0;
  CHECK(job->Wait(pipeline, wait_ns));
  CHECK(pipeline == FakePipeline(0xABCD));
  CHECK(job->pipeline_handle() == FakePipeline(0xABCD));
  uint64_t creation_ns = 0;
  bool created = false;
  REQUIRE(job->TakeStats(creation_ns, created));
  CHECK(created);
  CHECK(creation_ns == 7);
}

TEST_CASE("Native pipeline job goes from the quick pipeline to the good one", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0xB000));
  job.vs_code.assign(8, 1);
  job.Complete(FakePipeline(0x10), false, 1, true);
  CHECK(job.IsQuick());
  // Kept for the good one.
  CHECK(job.vs_code.size() == 8);
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint64_t wait_ns = 0;
  CHECK(job.WaitFor(pipeline, wait_ns, 0));
  CHECK(pipeline == FakePipeline(0x10));
  job.Improve(FakePipeline(0x20));
  CHECK(job.WaitFor(pipeline, wait_ns, 0));
  CHECK(pipeline == FakePipeline(0x20));
  CHECK(job.Wait(pipeline, wait_ns));
  CHECK(pipeline == FakePipeline(0x20));
  CHECK(job.vs_code.empty());
  // Both are there to be destroyed.
  CHECK(job.pipeline_handle() == FakePipeline(0x10));
  CHECK(job.improved_handle() == FakePipeline(0x20));
}

TEST_CASE("Native pipeline job keeps the quick pipeline without a good one", "[gpu][native]") {
  native::PendingPipeline job(MakeKey(0xB001));
  job.vs_code.assign(8, 1);
  job.Complete(FakePipeline(0x10), false, 1, true);
  job.Improve(VK_NULL_HANDLE);
  VkPipeline pipeline = VK_NULL_HANDLE;
  uint64_t wait_ns = 0;
  CHECK(job.Wait(pipeline, wait_ns));
  CHECK(pipeline == FakePipeline(0x10));
  CHECK_FALSE(job.Failed());
  CHECK(job.vs_code.empty());
}

TEST_CASE("Native pipeline queue improves the quick pipelines after the draws", "[gpu][native]") {
  std::atomic<uint32_t> quick{0}, improved{0}, preloaded{0}, early{0};
  constexpr uint32_t kJobCount = 12;
  std::vector<std::shared_ptr<native::PendingPipeline>> jobs;
  std::atomic<bool> go{false};
  native::PipelineCreationQueue queue(
      1,
      [&](native::PendingPipeline& job) {
        while (!go.load()) {
          std::this_thread::yield();
        }
        if (job.IsQuick()) {
          early += quick.load() != kJobCount || preloaded.load() != 1;
          job.Improve(FakePipeline(0x20));
          ++improved;
          return;
        }
        job.Begin();
        ++(job.quick_first ? quick : preloaded);
        job.Complete(FakePipeline(0x10), false, 1, job.quick_first);
      },
      true);
  for (uint32_t i = 0; i < kJobCount; ++i) {
    jobs.push_back(std::make_shared<native::PendingPipeline>(MakeKey(0xC000 + i)));
    queue.Push(jobs.back());
  }
  // One nobody waits for is made well at once.
  auto preload = std::make_shared<native::PendingPipeline>(MakeKey(0xD000));
  queue.PushPreload(preload);
  go = true;
  for (int i = 0; i < 5000 && improved.load() != kJobCount; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(quick.load() == kJobCount);
  CHECK(improved.load() == kJobCount);
  CHECK(preloaded.load() == 1);
  CHECK(early.load() == 0);
  CHECK_FALSE(preload->IsQuick());
  queue.WaitAll();
  CHECK(queue.ImprovementsLeft() == 0);
}

TEST_CASE("Native pipeline queue gives the good pipelines up when all is waited for",
          "[gpu][native]") {
  std::atomic<uint32_t> improved{0};
  constexpr uint32_t kJobCount = 8;
  std::vector<std::shared_ptr<native::PendingPipeline>> jobs;
  native::PipelineCreationQueue queue(
      2,
      [&](native::PendingPipeline& job) {
        if (job.IsQuick()) {
          std::this_thread::sleep_for(std::chrono::milliseconds(20));
          job.Improve(FakePipeline(0x20));
          ++improved;
          return;
        }
        job.Complete(FakePipeline(0x10), false, 1, job.quick_first);
      },
      true);
  for (uint32_t i = 0; i < kJobCount; ++i) {
    jobs.push_back(std::make_shared<native::PendingPipeline>(MakeKey(0xE000 + i)));
    jobs.back()->vs_code.assign(8, 1);
    queue.Push(jobs.back());
  }
  queue.WaitAll();
  CHECK(queue.ImprovementsLeft() == 0);
  CHECK(improved.load() < kJobCount);
  for (const auto& job : jobs) {
    VkPipeline pipeline = VK_NULL_HANDLE;
    uint64_t wait_ns = 0;
    CHECK(job->WaitFor(pipeline, wait_ns, 0));
    // Given up or improved, nothing is left to be read.
    CHECK(job->vs_code.empty());
  }
  // Work after the wait is improved again.
  const uint32_t before = improved.load();
  queue.Push(std::make_shared<native::PendingPipeline>(MakeKey(0xF000)));
  for (int i = 0; i < 5000 && improved.load() == before; ++i) {
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(improved.load() == before + 1);
}
