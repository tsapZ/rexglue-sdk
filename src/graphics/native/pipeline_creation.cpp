// Vulkan-Hpp needs the rex Vulkan API macros (VK_NO_PROTOTYPES, beta extensions) before the C
// header is first included, so the device header must come first.
#include <rex/ui/vulkan/device.h>

#include "pipeline_creation.h"

#include <chrono>
#include <mutex>
#include <shared_mutex>
#include <utility>

namespace rex::graphics::native {
namespace {

uint64_t SteadyNowNs() {
  return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                      std::chrono::steady_clock::now().time_since_epoch())
                      .count());
}

VkShaderModule CreateShaderModule(const ui::vulkan::VulkanDevice& device,
                                  const std::vector<uint8_t>& code) {
  if (code.empty() || code.size() % sizeof(uint32_t)) {
    return VK_NULL_HANDLE;
  }
  VkShaderModuleCreateInfo info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  info.codeSize = code.size();
  info.pCode = reinterpret_cast<const uint32_t*>(code.data());
  VkShaderModule module = VK_NULL_HANDLE;
  return device.functions().vkCreateShaderModule(device.device(), &info, nullptr, &module) ==
                 VK_SUCCESS
             ? module
             : VK_NULL_HANDLE;
}

}  // namespace

PendingPipeline::PendingPipeline(DrawPipelineKey key) : key(key) {
  // The create-info points into this job only.
  viewport.viewportCount = viewport.scissorCount = 1;
  raster.polygonMode = VK_POLYGON_MODE_FILL;
  raster.lineWidth = 1.0f;
  dynamic_states = {VK_DYNAMIC_STATE_VIEWPORT,
                    VK_DYNAMIC_STATE_SCISSOR,
                    VK_DYNAMIC_STATE_DEPTH_BIAS,
                    VK_DYNAMIC_STATE_BLEND_CONSTANTS,
                    VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                    VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                    VK_DYNAMIC_STATE_STENCIL_REFERENCE};
  dynamic.dynamicStateCount = uint32_t(dynamic_states.size());
  dynamic.pDynamicStates = dynamic_states.data();
  blend.pAttachments = attachments.data();
  rendering.pColorAttachmentFormats = color_formats.data();
  pipeline.pNext = &rendering;
  pipeline.pStages = stages.data();
  pipeline.pVertexInputState = &vertex_input;
  pipeline.pInputAssemblyState = &assembly;
  pipeline.pViewportState = &viewport;
  pipeline.pRasterizationState = &raster;
  pipeline.pMultisampleState = &multisample;
  pipeline.pDepthStencilState = &depth_stencil;
  pipeline.pColorBlendState = &blend;
  pipeline.pDynamicState = &dynamic;
}

void PendingPipeline::Begin() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_.load(std::memory_order_relaxed) == State::kQueued) {
    state_.store(State::kRunning, std::memory_order_relaxed);
  }
}

void PendingPipeline::Complete(VkPipeline pipeline, bool failed, uint64_t creation_ns) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const State current = state_.load(std::memory_order_relaxed);
    if (current == State::kDone || current == State::kFailed) {
      // Already published (for example by an exception handler after the creator completed).
      return;
    }
    pipeline_handle_ = pipeline;
    creation_ns_ = creation_ns;
    // The handle and time are written before the state that publishes them.
    state_.store(failed || pipeline == VK_NULL_HANDLE ? State::kFailed : State::kDone,
                 std::memory_order_release);
    // The SPIR-V is only needed for vkCreateShaderModule; the entry lives as long as the cache.
    std::vector<uint8_t>().swap(vs_code);
    std::vector<uint8_t>().swap(ps_code);
    stats_pending_.store(true, std::memory_order_release);
  }
  done_cond_.notify_all();
}

bool PendingPipeline::Wait(VkPipeline& pipeline, uint64_t& wait_ns) {
  // Warm cache hit: the state is final after Complete, so read it without the mutex.
  const State fast = state_.load(std::memory_order_acquire);
  if (fast == State::kDone || fast == State::kFailed) {
    wait_ns = 0;
    pipeline = (fast == State::kDone) ? pipeline_handle_ : VK_NULL_HANDLE;
    return fast == State::kDone;
  }
  const auto start = std::chrono::steady_clock::now();
  std::unique_lock<std::mutex> lock(mutex_);
  done_cond_.wait(lock, [this]() {
    const State state = state_.load(std::memory_order_relaxed);
    return state == State::kDone || state == State::kFailed;
  });
  wait_ns = uint64_t(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
          .count());
  const bool created = state_.load(std::memory_order_relaxed) == State::kDone;
  pipeline = created ? pipeline_handle_ : VK_NULL_HANDLE;
  return created;
}

bool PendingPipeline::WaitFor(VkPipeline& pipeline, uint64_t& wait_ns, uint64_t max_wait_us) {
  // Warm cache hit: the state is final after Complete, so read it without the mutex.
  const State fast = state_.load(std::memory_order_acquire);
  if (fast == State::kDone || fast == State::kFailed) {
    wait_ns = 0;
    pipeline = (fast == State::kDone) ? pipeline_handle_ : VK_NULL_HANDLE;
    return fast == State::kDone;
  }
  // The budget is already spent: report not ready without locking or reading the clock, so the
  // job is never affected.
  if (max_wait_us == 0) {
    wait_ns = 0;
    pipeline = VK_NULL_HANDLE;
    return false;
  }
  const auto start = std::chrono::steady_clock::now();
  const auto deadline = start + std::chrono::microseconds(max_wait_us);
  std::unique_lock<std::mutex> lock(mutex_);
  done_cond_.wait_until(lock, deadline, [this]() {
    const State state = state_.load(std::memory_order_relaxed);
    return state == State::kDone || state == State::kFailed;
  });
  wait_ns = uint64_t(
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
          .count());
  const bool created = state_.load(std::memory_order_relaxed) == State::kDone;
  pipeline = created ? pipeline_handle_ : VK_NULL_HANDLE;
  return created;
}

bool PendingPipeline::Failed() const {
  return state_.load(std::memory_order_acquire) == State::kFailed;
}

bool PendingPipeline::CanRetryAtFrame(uint64_t frame_serial) const {
  return attempt + 1 < kMaxPipelineAttempts && frame_serial > attempt_frame;
}

bool PendingPipeline::TakeStats(uint64_t& creation_ns, bool& created) {
  if (!stats_pending_.load(std::memory_order_acquire)) {
    return false;
  }
  std::lock_guard<std::mutex> lock(mutex_);
  if (stats_taken_) {
    stats_pending_.store(false, std::memory_order_release);
    return false;
  }
  stats_taken_ = true;
  stats_pending_.store(false, std::memory_order_release);
  creation_ns = creation_ns_;
  created = state_.load(std::memory_order_relaxed) == State::kDone;
  return true;
}

void CreatePendingPipelineJob(const ui::vulkan::VulkanDevice& vulkan_device, PendingPipeline& job,
                              std::shared_timed_mutex* pipeline_cache_mutex) {
  job.Begin();
  const uint64_t start = SteadyNowNs();
  const auto& vk = vulkan_device.functions();
  VkShaderModule vs = VK_NULL_HANDLE;
  VkShaderModule ps = VK_NULL_HANDLE;
  bool failed = false;
  {
    vs = CreateShaderModule(vulkan_device, job.vs_code);
    if (!vs) {
      failed = true;
    } else if (job.stage_count == 2) {
      ps = CreateShaderModule(vulkan_device, job.ps_code);
      failed = ps == VK_NULL_HANDLE;
    }
  }
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (!failed) {
    job.stages[0].module = vs;
    job.stages[1].module = ps;
    // Concurrent creation with one cache is allowed, so jobs take the shared side and only a
    // merge (or reading the cache data) takes it exclusively.
    std::shared_lock<std::shared_timed_mutex> cache_lock;
    if (pipeline_cache_mutex) {
      cache_lock = std::shared_lock<std::shared_timed_mutex>(*pipeline_cache_mutex);
    }
    failed = vk.vkCreateGraphicsPipelines(job.device, job.pipeline_cache, 1, &job.pipeline, nullptr,
                                          &pipeline) != VK_SUCCESS;
    if (failed) {
      pipeline = VK_NULL_HANDLE;
    }
  }
  if (vs) {
    vk.vkDestroyShaderModule(job.device, vs, nullptr);
  }
  if (ps) {
    vk.vkDestroyShaderModule(job.device, ps, nullptr);
  }
  job.Complete(pipeline, failed, SteadyNowNs() - start);
}

PipelineCreationQueue::PipelineCreationQueue(size_t thread_count, Creator creator)
    : creator_(std::move(creator)) {
  threads_.reserve(thread_count);
  for (size_t i = 0; i < thread_count; ++i) {
    auto thread = rex::thread::Thread::Create({}, [this]() { Run(); });
    if (!thread) {
      break;
    }
    thread->set_name("Vulkan Pipelines");
    threads_.push_back(std::move(thread));
  }
}

PipelineCreationQueue::~PipelineCreationQueue() {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  cond_.notify_all();
  for (const auto& thread : threads_) {
    rex::thread::Wait(thread.get(), false);
  }
  threads_.clear();
  std::lock_guard<std::mutex> lock(mutex_);
  stopping_ = false;
  jobs_.clear();
}

void PipelineCreationQueue::Push(std::shared_ptr<PendingPipeline> job) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    jobs_.push_back(std::move(job));
  }
  cond_.notify_one();
}

void PipelineCreationQueue::WaitAll() {
  std::unique_lock<std::mutex> lock(mutex_);
  idle_cond_.wait(lock, [this]() { return jobs_.empty() && running_ == 0; });
}

void PipelineCreationQueue::Run() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    cond_.wait(lock, [this]() { return stopping_ || !jobs_.empty(); });
    if (jobs_.empty()) {
      // The destructor set stopping_ and every queued job has been drained.
      return;
    }
    std::shared_ptr<PendingPipeline> job = std::move(jobs_.front());
    jobs_.pop_front();
    ++running_;
    lock.unlock();
    try {
      creator_(*job);
    } catch (...) {
      job->Complete(VK_NULL_HANDLE, true, 0);
    }
    lock.lock();
    --running_;
    idle_cond_.notify_all();
  }
}

}  // namespace rex::graphics::native
