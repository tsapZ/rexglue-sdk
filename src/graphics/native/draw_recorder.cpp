#include <rex/ui/vulkan/device.h>

#include "draw_recorder.h"

#include <algorithm>
#include <chrono>
#include <utility>

namespace rex::graphics::native {

DrawRecorder::~DrawRecorder() {
  if (thread_) {
    {
      std::lock_guard<std::mutex> lock(mutex_);
      stopping_ = true;
    }
    work_cond_.notify_all();
    rex::thread::Wait(thread_.get(), false);
    thread_.reset();
  }
  Destroy(commands_);
}

bool DrawRecorder::Initialize() {
  if (!ResetCommands()) {
    return false;
  }
  thread_ = rex::thread::Thread::Create({}, [this]() { Run(); });
  if (!thread_) {
    return false;
  }
  thread_->set_name("Vulkan Recorder");
  return true;
}

void DrawRecorder::Push(const DrawChunk& chunk, const Target& target, DrawPass* passes) {
  auto& job = *jobs_.emplace_back(std::make_unique<Job>());
  job.chunk = chunk;
  job.target = target;
  job.passes = passes;
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(&job);
    ++outstanding_;
  }
  work_cond_.notify_one();
}

void DrawRecorder::Wait(const Job& job) {
  if (job.done.load(std::memory_order_acquire)) {
    return;
  }
  std::unique_lock<std::mutex> lock(mutex_);
  waiting_ = true;
  done_cond_.wait(lock, [&job]() { return job.done.load(std::memory_order_acquire); });
  waiting_ = false;
}

void DrawRecorder::WaitIdle() {
  std::unique_lock<std::mutex> lock(mutex_);
  waiting_ = true;
  done_cond_.wait(lock, [this]() { return outstanding_ == 0; });
  waiting_ = false;
}

void DrawRecorder::Submitted(Commands& retired) {
  WaitIdle();
  jobs_.clear();
  std::swap(commands_, retired);
  ResetCommands();
}

void DrawRecorder::Discard() {
  WaitIdle();
  jobs_.clear();
  ResetCommands();
}

void DrawRecorder::Destroy(Commands& commands) {
  if (commands.pool != VK_NULL_HANDLE) {
    // Frees its command buffers too.
    device_.functions().vkDestroyCommandPool(device_.device(), commands.pool, nullptr);
  }
  commands = {};
}

bool DrawRecorder::ResetCommands() {
  const auto& vk = device_.functions();
  if (commands_.pool != VK_NULL_HANDLE) {
    commands_.used = 0;
    if (vk.vkResetCommandPool(device_.device(), commands_.pool, 0) == VK_SUCCESS) {
      return true;
    }
    Destroy(commands_);
  }
  VkCommandPoolCreateInfo info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  info.queueFamilyIndex = device_.queue_family_graphics_compute();
  if (vk.vkCreateCommandPool(device_.device(), &info, nullptr, &commands_.pool) != VK_SUCCESS) {
    // Without a pool no job completes, and every draw is recorded inline.
    commands_.pool = VK_NULL_HANDLE;
    return false;
  }
  return true;
}

VkCommandBuffer DrawRecorder::NextCommandBuffer() {
  if (commands_.used < commands_.buffers.size()) {
    return commands_.buffers[commands_.used++];
  }
  if (commands_.pool == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  constexpr uint32_t kGrowth = 16;
  VkCommandBufferAllocateInfo info{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  info.commandPool = commands_.pool;
  info.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
  info.commandBufferCount = kGrowth;
  std::array<VkCommandBuffer, kGrowth> added{};
  if (device_.functions().vkAllocateCommandBuffers(device_.device(), &info, added.data()) !=
      VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  commands_.buffers.insert(commands_.buffers.end(), added.begin(), added.end());
  return commands_.buffers[commands_.used++];
}

void DrawRecorder::Run() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    work_cond_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
    if (queue_.empty()) {
      return;
    }
    Job& job = *queue_.front();
    queue_.pop_front();
    lock.unlock();
    Record(job);
    job.done.store(true, std::memory_order_release);
    lock.lock();
    --outstanding_;
    if (waiting_) {
      done_cond_.notify_one();
    }
  }
}

void DrawRecorder::Record(Job& job) {
  const auto start = std::chrono::steady_clock::now();
  const auto& vk = device_.functions();
  const Target& target = job.target;

  // Must describe the same attachments as the render pass the commands are executed in; a color
  // slot without an image is UNDEFINED there too.
  std::array<VkFormat, xenos::kMaxColorRenderTargets> color_formats{};
  VkSampleCountFlagBits samples = VK_SAMPLE_COUNT_1_BIT;
  for (uint32_t i = 0; i < target.color_count; ++i) {
    if (target.colors[i]) {
      color_formats[i] = target.colors[i]->format();
      samples = target.colors[i]->samples();
    }
  }
  VkCommandBufferInheritanceRenderingInfo rendering{
      VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO};
  rendering.colorAttachmentCount = target.color_count;
  rendering.pColorAttachmentFormats = color_formats.data();
  if (target.depth) {
    rendering.depthAttachmentFormat = rendering.stencilAttachmentFormat = target.depth->format();
    samples = target.depth->samples();
  }
  rendering.rasterizationSamples = samples;
  VkCommandBufferInheritanceInfo inheritance{VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO};
  inheritance.pNext = &rendering;
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
                VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
  begin.pInheritanceInfo = &inheritance;

  const VkCommandBuffer commands = NextCommandBuffer();
  if (commands == VK_NULL_HANDLE || vk.vkBeginCommandBuffer(commands, &begin) != VK_SUCCESS) {
    return;
  }
  // Nothing bound outside carries over into a secondary command buffer, nor out of it.
  DrawRenderState state;
  bool complete = true;
  for (uint32_t i = 0; i < job.chunk.count; ++i) {
    DrawPass& pass = job.passes[i];
    const VkExtent2D bounds = ComputeClippedDrawBounds(pass.scissor(), pass.viewport(),
                                                       pass.clip_disable(), pass.is_point());
    job.covered.width = std::max(job.covered.width, bounds.width);
    job.covered.height = std::max(job.covered.height, bounds.height);
    job.texture_record_ops |= pass.has_texture_record_ops();
    const DrawPass::RecordResult result = pass.Record(commands, target.extent, state, 0);
    if (result == DrawPass::RecordResult::kDeferred) {
      complete = false;
      break;
    }
    job.pipeline_wait_ns += pass.TakePipelineWaitNs();
    ++(result == DrawPass::RecordResult::kDropped ? job.dropped : job.recorded);
  }
  complete &= vk.vkEndCommandBuffer(commands) == VK_SUCCESS;
  job.commands = commands;
  job.complete = complete;
  job.record_ns = uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                               std::chrono::steady_clock::now() - start)
                               .count());
}

}  // namespace rex::graphics::native
