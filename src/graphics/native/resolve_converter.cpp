#include "resolve_converter.h"

#include <utility>

namespace rex::graphics::native {

void ResolveConversion::Convert() {
  // The rows start at a tile, so the resolve's first row is the first row here.
  const ResolveRectangle rect{0, 0, width, height};
  guest.resize(rows.size);
  converted = depth ? StoreTiledResolveDepth(guest, pitch, rect, endian, pixels, float_depth,
                                             stencil, stencil_width, scale_x, scale_y)
                    : StoreTiledResolveRgba8(guest, pitch, rect, endian, pixels);
}

ResolveConverter::~ResolveConverter() {
  if (!thread_) {
    return;
  }
  {
    std::lock_guard<std::mutex> lock(mutex_);
    stopping_ = true;
  }
  work_cond_.notify_all();
  rex::thread::Wait(thread_.get(), false);
}

bool ResolveConverter::Initialize() {
  thread_ = rex::thread::Thread::Create({}, [this]() { Run(); });
  if (!thread_) {
    return false;
  }
  thread_->set_name("Vulkan Resolves");
  return true;
}

void ResolveConverter::Push(std::shared_ptr<ResolveConversion> conversion) {
  {
    std::lock_guard<std::mutex> lock(mutex_);
    queue_.push_back(std::move(conversion));
    ++outstanding_;
  }
  work_cond_.notify_one();
}

void ResolveConverter::Wait(const ResolveConversion& conversion) {
  if (conversion.done.load(std::memory_order_acquire)) {
    return;
  }
  std::unique_lock<std::mutex> lock(mutex_);
  done_cond_.wait(lock,
                  [&conversion]() { return conversion.done.load(std::memory_order_acquire); });
}

void ResolveConverter::WaitIdle() {
  std::unique_lock<std::mutex> lock(mutex_);
  done_cond_.wait(lock, [this]() { return outstanding_ == 0; });
}

void ResolveConverter::Run() {
  std::unique_lock<std::mutex> lock(mutex_);
  for (;;) {
    work_cond_.wait(lock, [this]() { return stopping_ || !queue_.empty(); });
    if (queue_.empty()) {
      return;
    }
    const std::shared_ptr<ResolveConversion> conversion = std::move(queue_.front());
    queue_.pop_front();
    lock.unlock();
    conversion->Convert();
    lock.lock();
    // Under the lock, so a waiter cannot miss it between its check and its wait.
    conversion->done.store(true, std::memory_order_release);
    --outstanding_;
    done_cond_.notify_all();
  }
}

}  // namespace rex::graphics::native
