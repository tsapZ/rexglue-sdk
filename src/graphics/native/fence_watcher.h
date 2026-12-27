#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>

#include <rex/thread.h>
#include <rex/ui/vulkan/device.h>

namespace rex::graphics::native {

// Waits for the submissions' fences in order on a thread of its own and publishes the last one that
// is done. For drivers whose vkGetFenceStatus doesn't return at once: Mesa Turnip on kgsl (before
// Mesa's kgsl_poll_timestamp) asks the kernel to wait with a timeout of 0, which it takes as no
// timeout. A fence may only be reset or destroyed once its submission is awaited here or the
// thread is stopped.
class FenceWatcher {
 public:
  FenceWatcher() = default;
  ~FenceWatcher() { Stop(); }
  FenceWatcher(const FenceWatcher&) = delete;
  FenceWatcher& operator=(const FenceWatcher&) = delete;

  bool running() const { return thread_.joinable(); }

  // After a successful vkQueueSubmit with the fence.
  void Push(const ui::vulkan::VulkanDevice& device, uint64_t submission, VkFence fence) {
    std::lock_guard lock(mutex_);
    if (!thread_.joinable()) {
      device_ = &device;
      thread_ = std::thread([this] { Run(); });
    }
    queue_.emplace_back(submission, fence);
    work_.notify_one();
  }

  uint64_t completed() const { return completed_.load(std::memory_order_acquire); }

  // Blocks until the submission is done; anything but VK_SUCCESS means the device is lost.
  VkResult Await(uint64_t submission) {
    std::unique_lock lock(mutex_);
    done_.wait(lock, [&] { return completed() >= submission || error_ != VK_SUCCESS; });
    return completed() >= submission ? VK_SUCCESS : error_;
  }

  // Before the fences and the device go.
  void Stop() {
    {
      std::lock_guard lock(mutex_);
      stop_ = true;
    }
    work_.notify_all();
    if (thread_.joinable()) {
      thread_.join();
    }
    queue_.clear();
    completed_.store(0, std::memory_order_release);
    error_ = VK_SUCCESS;
    stop_ = false;
    device_ = nullptr;
  }

 private:
  void Run() {
    rex::thread::set_current_thread_name("GPU Fences");
    std::unique_lock lock(mutex_);
    while (true) {
      work_.wait(lock, [this] { return stop_ || (!queue_.empty() && error_ == VK_SUCCESS); });
      if (stop_) {
        return;
      }
      const auto [submission, fence] = queue_.front();
      lock.unlock();
      // Not without a limit, so that Stop never hangs on a lost device.
      constexpr uint64_t kTimeoutNs = 100000000;
      const VkResult result =
          device_->functions().vkWaitForFences(device_->device(), 1, &fence, VK_TRUE, kTimeoutNs);
      lock.lock();
      if (result == VK_TIMEOUT) {
        continue;
      }
      if (result == VK_SUCCESS) {
        queue_.pop_front();
        completed_.store(submission, std::memory_order_release);
      } else {
        error_ = result;
      }
      done_.notify_all();
    }
  }

  std::mutex mutex_;
  std::condition_variable work_;
  std::condition_variable done_;
  std::deque<std::pair<uint64_t, VkFence>> queue_;
  std::atomic<uint64_t> completed_{0};
  VkResult error_ = VK_SUCCESS;
  bool stop_ = false;
  const ui::vulkan::VulkanDevice* device_ = nullptr;
  std::thread thread_;
};

}  // namespace rex::graphics::native
