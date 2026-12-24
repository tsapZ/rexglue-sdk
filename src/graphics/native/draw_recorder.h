#pragma once

#include <array>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <vector>

#include <rex/graphics/xenos.h>
#include <rex/thread.h>

#include "color_image.h"
#include "draw_chunks.h"
#include "draw_pass.h"

namespace rex::graphics::native {

// Records chunks of draws into secondary command buffers on its own thread while the command
// processor thread still issues the rest of the frame. Only what is inside a render pass moves
// here: layouts, barriers, clears and resolves are known no earlier than when the whole frame is
// recorded, and stay in the primary command buffer.
//
// Everything but the recording itself is called by the command processor thread.
class DrawRecorder {
 public:
  // The attachments of the render pass the draws go into.
  struct Target {
    std::array<ColorImage*, xenos::kMaxColorRenderTargets> colors{};
    ColorImage* depth = nullptr;
    uint32_t color_count = 0;
    // The smallest attachment.
    VkExtent2D extent{};
  };
  struct Job {
    DrawChunk chunk;
    Target target;
    DrawPass* passes = nullptr;
    // The results, written before `done`.
    VkCommandBuffer commands = VK_NULL_HANDLE;
    // False if a pipeline was still being created (the frame's wait budget is the command
    // processor thread's to spend) or a Vulkan call failed: the draws have to be recorded again.
    bool complete = false;
    uint32_t recorded = 0;
    uint32_t dropped = 0;
    // What the render pass has to know of its draws: how much of the attachments they cover, and
    // whether any of them has textures to upload or move to another layout first.
    VkExtent2D covered{};
    bool texture_record_ops = false;
    uint64_t pipeline_wait_ns = 0;
    uint64_t record_ns = 0;
    std::atomic<bool> done{false};
  };
  // The command buffers of one submission.
  struct Commands {
    VkCommandPool pool = VK_NULL_HANDLE;
    std::vector<VkCommandBuffer> buffers;
    size_t used = 0;
  };

  explicit DrawRecorder(const ui::vulkan::VulkanDevice& device) : device_(device) {}
  ~DrawRecorder();
  DrawRecorder(const DrawRecorder&) = delete;
  DrawRecorder& operator=(const DrawRecorder&) = delete;

  // Creates the command pool and starts the thread.
  bool Initialize();

  // Hands `chunk` over. `passes` points to its first pass; the passes must neither move nor go
  // away before WaitIdle.
  void Push(const DrawChunk& chunk, const Target& target, DrawPass* passes);
  size_t job_count() const { return jobs_.size(); }
  const Job& job(size_t index) const { return *jobs_[index]; }
  // Waits until the job is recorded.
  void Wait(const Job& job);
  // Waits until every job is recorded.
  void WaitIdle();

  // The recorded commands were submitted: `retired` takes them, and the ones it held before,
  // which the GPU is done with, are used for the next frame.
  void Submitted(Commands& retired);
  // Drops everything recorded since the last submission.
  void Discard();
  void Destroy(Commands& commands);

 private:
  void Run();
  void Record(Job& job);
  VkCommandBuffer NextCommandBuffer();
  bool ResetCommands();

  const ui::vulkan::VulkanDevice& device_;
  // The jobs since the last submission, in the order they were pushed.
  std::vector<std::unique_ptr<Job>> jobs_;
  // Used by the thread while a job is outstanding, by the command processor thread otherwise.
  Commands commands_;
  std::unique_ptr<rex::thread::Thread> thread_;
  std::mutex mutex_;
  std::condition_variable work_cond_;
  std::condition_variable done_cond_;
  std::deque<Job*> queue_;
  size_t outstanding_ = 0;
  bool waiting_ = false;
  bool stopping_ = false;
};

}  // namespace rex::graphics::native
