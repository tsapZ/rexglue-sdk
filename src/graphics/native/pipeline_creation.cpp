// Vulkan-Hpp needs the rex Vulkan API macros (VK_NO_PROTOTYPES, beta extensions) before the C
// header is first included, so the device header must come first.
#include <rex/ui/vulkan/device.h>

#include "pipeline_creation.h"

#include <rex/logging.h>

#include <algorithm>
#include <atomic>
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

void PendingPipeline::SetStateFromKey() {
  // The bits MakeDrawPipelineKey (draw_pass.h) puts there.
  const auto state0_bits = [this](uint32_t shift, uint32_t count) {
    return uint32_t((key.state0 >> shift) & ((uint64_t(1) << count) - 1));
  };
  assembly.topology = VkPrimitiveTopology(state0_bits(0, 4));
  assembly.primitiveRestartEnable = state0_bits(4, 1);
  raster.cullMode = state0_bits(5, 2);
  raster.frontFace = VkFrontFace(state0_bits(7, 1));
  raster.depthClampEnable = state0_bits(52, 1);
  raster.rasterizerDiscardEnable = state0_bits(53, 1);
  multisample.rasterizationSamples = VkSampleCountFlagBits(state0_bits(11, 4));
  depth_stencil.depthTestEnable = state0_bits(15, 1);
  depth_stencil.depthWriteEnable = state0_bits(16, 1);
  depth_stencil.depthCompareOp = VkCompareOp(state0_bits(17, 3));
  depth_stencil.stencilTestEnable = state0_bits(20, 1);
  // The stencil masks and references are dynamic state.
  const auto stencil_face = [&state0_bits](uint32_t shift) {
    VkStencilOpState face{};
    face.failOp = VkStencilOp(state0_bits(shift, 3));
    face.passOp = VkStencilOp(state0_bits(shift + 3, 3));
    face.depthFailOp = VkStencilOp(state0_bits(shift + 6, 3));
    face.compareOp = VkCompareOp(state0_bits(shift + 9, 3));
    return face;
  };
  depth_stencil.front = stencil_face(21);
  depth_stencil.back = stencil_face(33);
  const auto depth_format = VkFormat(uint32_t(key.state1));
  raster.depthBiasEnable = depth_format != VK_FORMAT_UNDEFINED ? VK_TRUE : VK_FALSE;
  rendering.depthAttachmentFormat = depth_format;
  rendering.stencilAttachmentFormat = depth_format;
  const uint32_t color_count = std::min(state0_bits(8, 3), uint32_t(xenos::kMaxColorRenderTargets));
  blend.attachmentCount = color_count;
  rendering.colorAttachmentCount = color_count;
  for (uint32_t i = 0; i < color_count; ++i) {
    const auto color_bits = [word = key.colors[i]](uint32_t shift, uint32_t count) {
      return uint32_t((word >> shift) & ((uint64_t(1) << count) - 1));
    };
    color_formats[i] = VkFormat(color_bits(0, 16));
    auto& attachment = attachments[i];
    attachment.blendEnable = color_bits(16, 1);
    attachment.srcColorBlendFactor = VkBlendFactor(color_bits(17, 5));
    attachment.dstColorBlendFactor = VkBlendFactor(color_bits(22, 5));
    attachment.colorBlendOp = VkBlendOp(color_bits(27, 3));
    attachment.srcAlphaBlendFactor = VkBlendFactor(color_bits(30, 5));
    attachment.dstAlphaBlendFactor = VkBlendFactor(color_bits(35, 5));
    attachment.alphaBlendOp = VkBlendOp(color_bits(40, 3));
    attachment.colorWriteMask = color_bits(43, 4);
  }
}

void PendingPipeline::Begin() {
  std::lock_guard<std::mutex> lock(mutex_);
  if (state_.load(std::memory_order_relaxed) == State::kQueued) {
    state_.store(State::kRunning, std::memory_order_relaxed);
  }
}

void PendingPipeline::Complete(VkPipeline pipeline, bool failed, uint64_t creation_ns,
                               bool quick) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const State current = state_.load(std::memory_order_relaxed);
    if (current == State::kDone || current == State::kFailed) {
      // Already published (for example by an exception handler after the creator completed).
      return;
    }
    pipeline_handle_ = pipeline;
    creation_ns_ = creation_ns;
    quick_ = quick;
    // The handle and time are written before the state that publishes them.
    state_.store(failed || pipeline == VK_NULL_HANDLE ? State::kFailed : State::kDone,
                 std::memory_order_release);
    // The SPIR-V is only needed for vkCreateShaderModule; the entry lives as long as the cache.
    if (!quick) {
      std::vector<uint8_t>().swap(vs_code);
      std::vector<uint8_t>().swap(ps_code);
    }
    stats_pending_.store(true, std::memory_order_release);
  }
  done_cond_.notify_all();
}

void PendingPipeline::Improve(VkPipeline pipeline) {
  std::lock_guard<std::mutex> lock(mutex_);
  if (pipeline != VK_NULL_HANDLE) {
    improved_.store(pipeline, std::memory_order_release);
  }
  std::vector<uint8_t>().swap(vs_code);
  std::vector<uint8_t>().swap(ps_code);
}

bool PendingPipeline::Wait(VkPipeline& pipeline, uint64_t& wait_ns) {
  // Warm cache hit: the state is final after Complete, so read it without the mutex.
  const State fast = state_.load(std::memory_order_acquire);
  if (fast == State::kDone || fast == State::kFailed) {
    wait_ns = 0;
    pipeline = (fast == State::kDone) ? Current() : VK_NULL_HANDLE;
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
  pipeline = created ? Current() : VK_NULL_HANDLE;
  return created;
}

bool PendingPipeline::WaitFor(VkPipeline& pipeline, uint64_t& wait_ns, uint64_t max_wait_us) {
  // Warm cache hit: the state is final after Complete, so read it without the mutex.
  const State fast = state_.load(std::memory_order_acquire);
  if (fast == State::kDone || fast == State::kFailed) {
    wait_ns = 0;
    pipeline = (fast == State::kDone) ? Current() : VK_NULL_HANDLE;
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
  pipeline = created ? Current() : VK_NULL_HANDLE;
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
                              std::shared_timed_mutex* pipeline_cache_mutex,
                              QuickPipelineCounters* quick_counters) {
  // The second call for a job completed with a quick pipeline.
  const bool improving = job.IsQuick();
  bool quick = false;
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
  VkResult result = VK_SUCCESS;
  if (!failed) {
    job.stages[0].module = vs;
    job.stages[1].module = ps;
    // Concurrent creation with one cache is allowed, so jobs take the shared side and only a
    // merge (or reading the cache data) takes it exclusively.
    std::shared_lock<std::shared_timed_mutex> cache_lock;
    if (pipeline_cache_mutex) {
      cache_lock = std::shared_lock<std::shared_timed_mutex>(*pipeline_cache_mutex);
    }
    // What the driver says each stage took (VK_EXT_pipeline_creation_feedback, core in 1.3).
    VkPipelineCreationFeedback whole{};
    std::array<VkPipelineCreationFeedback, 2> stages{};
    const bool log_slow = quick_counters &&
                          quick_counters->log_slow.load(std::memory_order_relaxed) &&
                          vulkan_device.properties().apiVersion >= VK_MAKE_API_VERSION(0, 1, 3, 0);
    const auto create = [&](VkPipelineCreateFlags flags, VkPipelineCache cache) {
      VkGraphicsPipelineCreateInfo info = job.pipeline;
      info.flags |= flags;
      VkPipelineCreationFeedbackCreateInfo feedback{
          VK_STRUCTURE_TYPE_PIPELINE_CREATION_FEEDBACK_CREATE_INFO};
      if (log_slow) {
        feedback.pNext = info.pNext;
        feedback.pPipelineCreationFeedback = &whole;
        feedback.pipelineStageCreationFeedbackCount = std::min(info.stageCount, uint32_t(2));
        feedback.pPipelineStageCreationFeedbacks = stages.data();
        info.pNext = &feedback;
      }
      // VK_PIPELINE_COMPILE_REQUIRED is a success code without a pipeline.
      result = vk.vkCreateGraphicsPipelines(job.device, cache, 1, &info, nullptr, &pipeline);
      if (result != VK_SUCCESS) {
        pipeline = VK_NULL_HANDLE;
      }
      return pipeline != VK_NULL_HANDLE;
    };
    bool created = false;
    if (job.quick_first && !improving) {
      // At a warm start the good one is only looked up: ask for it without compiling.
      if (vulkan_device.properties().pipelineCreationCacheControl) {
        created = create(VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT,
                         job.pipeline_cache);
        if (created && quick_counters) {
          quick_counters->cached.fetch_add(1, std::memory_order_relaxed);
        }
      }
      if (!created) {
        // Not into the cache that is saved: the next start makes the good one ahead of the draws.
        quick = created = create(VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT, VK_NULL_HANDLE);
      }
    }
    if (!created) {
      created = create(0, job.pipeline_cache);
    }
    failed = !created;
    if (log_slow && created) {
      const auto ms = [](const VkPipelineCreationFeedback& feedback) {
        return (feedback.flags & VK_PIPELINE_CREATION_FEEDBACK_VALID_BIT)
                   ? int64_t(feedback.duration / 1000000)
                   : int64_t(-1);
      };
      const uint64_t took = (SteadyNowNs() - start) / 1000000;
      if (took >= 100) {
        REXGPU_INFO("Native Vulkan: slow pipeline, {} ms{}{}{}; the driver says {} ms, vertex "
                    "shader {} ms ({} bytes), pixel shader {} ms ({} bytes)",
                    took, job.from_list ? ", from the list" : "", quick ? ", unoptimised" : "",
                    improving ? ", the good one" : "",
                    ms(whole), ms(stages[0]), job.vs_code.size(), ms(stages[1]),
                    job.stage_count == 2 ? job.ps_code.size() : 0);
      }
    }
  }
  if (failed) {
    // Its draws are left out for good.
    static std::atomic<uint32_t> failures{0};
    if (failures.fetch_add(1, std::memory_order_relaxed) < 20) {
      REXGPU_ERROR(
          "Native Vulkan: the driver could not make a pipeline (result {}, vertex shader {} bytes, "
          "pixel shader {} bytes), what it draws stays missing",
          int32_t(result), job.vs_code.size(), job.stage_count == 2 ? job.ps_code.size() : 0);
    }
  }
  if (vs) {
    vk.vkDestroyShaderModule(job.device, vs, nullptr);
  }
  if (ps) {
    vk.vkDestroyShaderModule(job.device, ps, nullptr);
  }
  const uint64_t creation_ns = SteadyNowNs() - start;
  if (quick_counters && !failed && (improving || quick)) {
    (improving ? quick_counters->improved : quick_counters->quick)
        .fetch_add(1, std::memory_order_relaxed);
    (improving ? quick_counters->improved_us : quick_counters->quick_us)
        .fetch_add(creation_ns / 1000, std::memory_order_relaxed);
  }
  if (improving) {
    job.Improve(pipeline);
  } else {
    job.Complete(pipeline, failed, creation_ns, quick);
  }
}

PipelineCreationQueue::PipelineCreationQueue(size_t thread_count, Creator creator, bool quick_first)
    : creator_(std::move(creator)), threads_wanted_(thread_count), quick_first_(quick_first) {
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
  DropPreloads();
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
    DropImprovementsLocked();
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

void PipelineCreationQueue::PushPreload(std::shared_ptr<PendingPipeline> job) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    preloads_.push_back(std::move(job));
  }
  cond_.notify_one();
}

void PipelineCreationQueue::Promote(const PendingPipeline& job) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    const auto found = std::find_if(preloads_.begin(), preloads_.end(),
                                    [&job](const auto& queued) { return queued.get() == &job; });
    if (found == preloads_.end()) {
      return;
    }
    jobs_.push_back(std::move(*found));
    preloads_.erase(found);
  }
  // The thread that keeps away from preloads may be waiting.
  cond_.notify_one();
}

void PipelineCreationQueue::DropPreloads() {
  std::deque<std::shared_ptr<PendingPipeline>> dropped;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    dropped.swap(preloads_);
  }
  for (const auto& job : dropped) {
    job->Complete(VK_NULL_HANDLE, true, 0);
  }
  idle_cond_.notify_all();
}

bool PipelineCreationQueue::PreloadsDone() {
  std::lock_guard<std::mutex> lock(mutex_);
  return preloads_.empty() && running_preloads_ == 0;
}

size_t PipelineCreationQueue::ImprovementsLeft() {
  std::lock_guard<std::mutex> lock(mutex_);
  return improvements_.size() + running_improvements_;
}

void PipelineCreationQueue::DropImprovementsLocked() {
  for (const auto& job : improvements_) {
    // Frees the shaders.
    job->Improve(VK_NULL_HANDLE);
  }
  improvements_.clear();
}

void PipelineCreationQueue::WaitAll() {
  std::unique_lock<std::mutex> lock(mutex_);
  ++waiting_for_all_;
  DropImprovementsLocked();
  idle_cond_.wait(lock,
                  [this]() { return jobs_.empty() && preloads_.empty() && running_ == 0; });
  --waiting_for_all_;
}

void PipelineCreationQueue::Run() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    cond_.wait(lock, [this]() {
      return stopping_ || !jobs_.empty() || CanTakePreload() || CanTakeImprovement();
    });
    const bool draw = !jobs_.empty();
    const bool preload = !draw && CanTakePreload();
    const bool improvement = !draw && !preload && CanTakeImprovement();
    if (!draw && !preload && !improvement) {
      // The destructor set stopping_, dropped the preloads and the improvements, and every queued
      // job has been drained.
      return;
    }
    auto& queue = draw ? jobs_ : preload ? preloads_ : improvements_;
    std::shared_ptr<PendingPipeline> job = std::move(queue.front());
    queue.pop_front();
    ++running_;
    running_preloads_ += preload;
    running_improvements_ += improvement;
    lock.unlock();
    if (!improvement) {
      // Nobody waits for a preload yet, so that one is made well at once.
      job->quick_first = draw && quick_first_;
    }
    try {
      creator_(*job);
    } catch (...) {
      if (improvement) {
        job->Improve(VK_NULL_HANDLE);
      } else {
        job->Complete(VK_NULL_HANDLE, true, 0);
      }
    }
    lock.lock();
    --running_;
    running_preloads_ -= preload;
    running_improvements_ -= improvement;
    if (!improvement && job->IsQuick()) {
      if (stopping_ || waiting_for_all_) {
        job->Improve(VK_NULL_HANDLE);
      } else {
        improvements_.push_back(std::move(job));
        cond_.notify_one();
      }
    }
    idle_cond_.notify_all();
  }
}

}  // namespace rex::graphics::native
