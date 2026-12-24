#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include <vulkan/vulkan_core.h>

#include <rex/thread.h>

#include "draw_input.h"

namespace rex::ui::vulkan {
class VulkanDevice;
}

namespace rex::graphics::native {

// One graphics pipeline being created. Every structure VkGraphicsPipelineCreateInfo points at is
// owned by the job, and the shader binaries are copied out of the shader storage, so a creation
// thread never reads anything the recording thread can change. The state below `invalid` is
// written once before the job is pushed, and the creation result is published through Complete.
struct PendingPipeline {
  explicit PendingPipeline(DrawPipelineKey key);
  PendingPipeline(const PendingPipeline&) = delete;
  PendingPipeline& operator=(const PendingPipeline&) = delete;

  // Pipeline state taken from the draw and never changed after the job is pushed.
  const DrawPipelineKey key;
  VkDevice device = VK_NULL_HANDLE;
  VkPipelineCache pipeline_cache = VK_NULL_HANDLE;
  VkPipelineLayout layout = VK_NULL_HANDLE;
  // Modules are made per job, as they were when creation was synchronous: a shared module would
  // be destroyed while a recorded command buffer can still refer to it.
  std::vector<uint8_t> vs_code;
  std::vector<uint8_t> ps_code;
  std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
       VK_NULL_HANDLE, "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
       VK_SHADER_STAGE_FRAGMENT_BIT, VK_NULL_HANDLE, "main"},
  }};
  uint32_t stage_count = 1;
  VkPipelineVertexInputStateCreateInfo vertex_input{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo assembly{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  VkPipelineRasterizationStateCreateInfo raster{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  VkPipelineMultisampleStateCreateInfo multisample{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  VkPipelineDepthStencilStateCreateInfo depth_stencil{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  VkPipelineColorBlendStateCreateInfo blend{
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  std::array<VkPipelineColorBlendAttachmentState, xenos::kMaxColorRenderTargets> attachments{};
  std::array<VkDynamicState, 7> dynamic_states{};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  std::array<VkFormat, xenos::kMaxColorRenderTargets> color_formats{};
  VkGraphicsPipelineCreateInfo pipeline{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  // How many earlier jobs for this key failed (see kMaxPipelineAttempts).
  uint32_t attempt = 0;
  // Frame serial of the attempt above; a retry waits for a later frame so the attempts are spread
  // out instead of all being spent in the frame that first saw the failure.
  uint64_t attempt_frame = 0;
  // Made from the stored list and not drawn with yet. Only the thread issuing draws uses it.
  bool preloaded = false;

  // Fills the create-info with the state the key describes. The shaders, the layout and the cache
  // are not part of it.
  void SetStateFromKey();

  // Creation. Begin is called by the creation thread (or by the recording thread in synchronous
  // mode); Complete publishes the result and wakes every waiter.
  void Begin();
  void Complete(VkPipeline pipeline, bool failed, uint64_t creation_ns);
  // Blocks until Complete; false if the pipeline could not be created.
  bool Wait(VkPipeline& pipeline, uint64_t& wait_ns);
  // Blocks until Complete or max_wait_us elapses; false on timeout (the job stays pending for a
  // later call) or if the pipeline could not be created. A zero wait reports an already-complete
  // job without reading the clock or locking.
  bool WaitFor(VkPipeline& pipeline, uint64_t& wait_ns, uint64_t max_wait_us);
  // Whether creation finished and failed; false while it is queued or running.
  bool Failed() const;
  // Whether a failed job may be replaced by its next attempt at this frame: only on a frame after
  // the attempt was made in, and only below kMaxPipelineAttempts.
  bool CanRetryAtFrame(uint64_t frame_serial) const;
  // The pipeline handle, valid after Wait or after the creation queue's WaitAll.
  VkPipeline pipeline_handle() const { return pipeline_handle_; }
  // Takes this job's creation time once, after it finished.
  bool TakeStats(uint64_t& creation_ns, bool& created);

 private:
  enum class State : uint8_t { kQueued, kRunning, kDone, kFailed };
  mutable std::mutex mutex_;
  std::condition_variable done_cond_;
  // Read without the mutex once the result is published, so a warm cache hit does not lock.
  std::atomic<State> state_{State::kQueued};
  VkPipeline pipeline_handle_ = VK_NULL_HANDLE;
  uint64_t creation_ns_ = 0;
  bool stats_taken_ = false;
  // Checked before the mutex by the statistics pass, which visits every cached pipeline.
  std::atomic<bool> stats_pending_{false};
};

// Creations of one pipeline key tried before its failure is kept for the rest of the cache's life:
// a failure can be transient (memory pressure), but a pipeline the driver rejects must not be
// created again for every draw.
constexpr uint32_t kMaxPipelineAttempts = 3;

// The pipeline cache: keyed by everything that makes a distinct VkPipeline. Entries are never
// removed before a clear (a creation thread, or a recorded draw, may still need one); a failed
// entry keeps its key. The queue owns the job while it is being created, and a DrawPass points
// into the map only until the map is cleared, after which the passes using it have already been
// destroyed.
struct DrawPipelines {
  static constexpr size_t kFastCacheSize = 64;
  // With native_fast_pipeline_lookup: levels with thousands of draws use hundreds of pipelines.
  static constexpr size_t kWideFastCacheSize = 1024;
  struct FastSlot {
    uint64_t epoch = 0;
    DrawPipelineKey key{};
    PendingPipeline* pipeline = nullptr;
  };
  using Map =
      std::unordered_map<DrawPipelineKey, std::shared_ptr<PendingPipeline>, DrawPipelineKeyHash>;
  Map map;
  // Failed jobs replaced by a new attempt. Passes queued before the replacement may still point
  // at them, so they live until the cache is cleared.
  std::vector<std::shared_ptr<PendingPipeline>> retired;
  // Jobs whose statistics were not taken yet: the stats pass visits only these, not the whole cache.
  // They point into `map` or `retired`, which keep them alive until clear().
  std::vector<PendingPipeline*> unreported;
  uint64_t fast_epoch_ = 1;
  std::array<FastSlot, kWideFastCacheSize> fast_cache_{};
  size_t fast_mask_ = kFastCacheSize - 1;
  // For the statistics: lookups that found the same pipeline as the one before, and lookups that
  // had to go to the map.
  uint64_t repeated_lookups = 0;
  uint64_t map_lookups = 0;
  // What the lookup before found, null if that entry may have changed since.
  PendingPipeline* last_found_ = nullptr;
  DrawPipelineKey last_key_{};

  // Uses the large table, and compares with the draw before first.
  void SetWide(bool wide) {
    const size_t mask = (wide ? kWideFastCacheSize : kFastCacheSize) - 1;
    if (fast_mask_ != mask) {
      fast_mask_ = mask;
      ++fast_epoch_;
    }
  }

  PendingPipeline* FindOrNull(const DrawPipelineKey& key) {
    if (fast_mask_ == kWideFastCacheSize - 1 && last_found_ && last_key_ == key) {
      ++repeated_lookups;
      return last_found_;
    }
    const size_t idx = DrawPipelineKeyHash{}(key) & fast_mask_;
    auto& slot = fast_cache_[idx];
    PendingPipeline* found = nullptr;
    if (slot.epoch == fast_epoch_ && slot.key == key) {
      found = slot.pipeline;
    } else {
      ++map_lookups;
      if (auto it = map.find(key); it != map.end()) {
        found = it->second.get();
        slot = {fast_epoch_, key, found};
      }
    }
    repeated_lookups += found && found == last_found_;
    last_found_ = found;
    last_key_ = key;
    return found;
  }
  PendingPipeline* Insert(const DrawPipelineKey& key, std::shared_ptr<PendingPipeline> pipeline) {
    auto [it, inserted_new] = map.emplace(key, std::move(pipeline));
    PendingPipeline* const inserted = it->second.get();
    if (inserted_new) {
      unreported.push_back(inserted);
    }
    fast_cache_[DrawPipelineKeyHash{}(key) & fast_mask_] = {fast_epoch_, key, inserted};
    last_found_ = nullptr;
    return inserted;
  }
  // Replaces a failed entry with a new attempt; the failed job moves to `retired`.
  PendingPipeline* Replace(const DrawPipelineKey& key, std::shared_ptr<PendingPipeline> pipeline) {
    auto& entry = map[key];
    if (entry) {
      retired.push_back(std::move(entry));
    }
    entry = std::move(pipeline);
    PendingPipeline* const inserted = entry.get();
    unreported.push_back(inserted);
    fast_cache_[DrawPipelineKeyHash{}(key) & fast_mask_] = {fast_epoch_, key, inserted};
    last_found_ = nullptr;
    return inserted;
  }
  size_t size() const { return map.size(); }
  void clear() {
    map.clear();
    retired.clear();
    unreported.clear();
    ++fast_epoch_;
    last_found_ = nullptr;
  }
  auto begin() { return map.begin(); }
  auto end() { return map.end(); }
  auto begin() const { return map.begin(); }
  auto end() const { return map.end(); }
};

// Creates the job's shader modules and pipeline from its own state, taking the shared side of the
// pipeline cache mutex for vkCreateGraphicsPipelines (or no lock if none is supplied). Called by
// a creation thread, or by the recording thread when no creation threads exist.
void CreatePendingPipelineJob(const ui::vulkan::VulkanDevice& vulkan_device, PendingPipeline& job,
                              std::shared_timed_mutex* pipeline_cache_mutex);

// A small pool of threads creating graphics pipelines. Jobs are independent; a job is run by
// exactly one thread, so creation calls never wait for each other. The pipelines of draws come
// before the ones created ahead of them from the stored list, and one thread (if there are more)
// never takes one of the latter, so a draw does not wait for a long creation nobody needs yet.
// WaitAll only waits for the jobs it has accepted, and the destructor drains the ones of draws
// before returning.
class PipelineCreationQueue {
 public:
  // Called with a job taken from the queue. Jobs must call PendingPipeline::Complete exactly
  // once; an exception is reported as a failed pipeline.
  using Creator = std::function<void(PendingPipeline&)>;

  PipelineCreationQueue(size_t thread_count, Creator creator);
  ~PipelineCreationQueue();
  PipelineCreationQueue(const PipelineCreationQueue&) = delete;
  PipelineCreationQueue& operator=(const PipelineCreationQueue&) = delete;

  // The number of threads that were actually started (0 if the platform refused all of them).
  size_t thread_count() const { return threads_.size(); }

  void Push(std::shared_ptr<PendingPipeline> job);
  // Queues a pipeline no draw needs yet.
  void PushPreload(std::shared_ptr<PendingPipeline> job);
  // A draw needs this one now: moves it behind the other draws' jobs if it is still waiting among
  // the preloads.
  void Promote(const PendingPipeline& job);
  // Fails the preloads that were not started, so nobody waits for them any more.
  void DropPreloads();
  // Whether no preload is queued or running.
  bool PreloadsDone();
  // Blocks until no job is queued or running.
  void WaitAll();

 private:
  void Run();
  bool CanTakePreload() const {
    return !preloads_.empty() &&
           (threads_wanted_ < 2 || running_preloads_ < threads_wanted_ - 1);
  }

  Creator creator_;
  // Set before the threads start, unlike threads_.size().
  const size_t threads_wanted_;
  std::vector<std::unique_ptr<rex::thread::Thread>> threads_;
  std::mutex mutex_;
  std::condition_variable cond_;
  std::condition_variable idle_cond_;
  std::deque<std::shared_ptr<PendingPipeline>> jobs_;
  std::deque<std::shared_ptr<PendingPipeline>> preloads_;
  size_t running_ = 0;
  size_t running_preloads_ = 0;
  bool stopping_ = false;
};

}  // namespace rex::graphics::native
