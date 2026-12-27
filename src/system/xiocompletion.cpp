/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/system/xiocompletion.h>
#include <rex/thread/guest_turns.h>

namespace rex::system {

namespace turns = rex::thread::turns;

XIOCompletion::XIOCompletion(KernelState* kernel_state) : XObject(kernel_state, kObjectType) {
  notification_semaphore_ = rex::thread::Semaphore::Create(0, kMaxNotifications);
  assert_not_null(notification_semaphore_);
  if (turns::On()) turn_object_ = turns::NewObject(turns::Kind::kSemaphore, 0, kMaxNotifications);
}

XIOCompletion::~XIOCompletion() = default;

void XIOCompletion::QueueNotification(IONotification& notification) {
  std::unique_lock<std::mutex> lock(notification_lock_);

  notifications_.push(notification);
  if (turn_object_ && turns::On()) {
    turns::ReleaseSemaphore(turn_object_, 1, nullptr);
    return;
  }
  notification_semaphore_->Release(1, nullptr);
}

bool XIOCompletion::WaitForNotification(uint64_t wait_ticks, IONotification* notify) {
  bool notified = false;
  if (turn_object_ && turns::On()) {
    const int64_t timeout = int64_t(wait_ticks);
    notified = turns::Wait(&turn_object_, 1, false, false, turns::FromGuestTimeout(&timeout)).end ==
               turns::WaitEnd::kSignalled;
  } else {
    auto ms = std::chrono::milliseconds(TimeoutTicksToMs(wait_ticks));
    notified = rex::thread::Wait(notification_semaphore_.get(), false, ms) ==
               rex::thread::WaitResult::kSuccess;
  }
  if (notified) {
    std::unique_lock<std::mutex> lock(notification_lock_);
    // Empty when the title's end woke it (turns::LetGo).
    if (notifications_.empty()) return false;

    std::memcpy(notify, &notifications_.front(), sizeof(IONotification));
    notifications_.pop();

    return true;
  }

  return false;
}

}  // namespace rex::system
