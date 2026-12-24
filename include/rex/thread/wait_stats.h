/**
 * @file        rex/thread/wait_stats.h
 * @brief       How the guest's wait loops end, per host thread
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

// How the guest's wait loops end up on each host thread, for the FPS log lines (Core of Light #136, 2026-12-07: on a
// Steam Deck "JQ Worker 0" still used 79 % of a core with the cctpl back-off that took it under 10 % in a Linux test;
// the counts show whether such a thread waits through GuestSpinPause / BackoffYield at all, and how its waits end).
// Each thread that waits gets one WaitStats on its first wait, shared by both wait paths. Only that thread writes its
// counters (relaxed load + store, no locked instruction on the hot path); the logger reads them.

#include <atomic>
#include <cstdint>

namespace rex::thread {

struct WaitStats {
  // GuestSpinPause (spin_pause.h): the waits it started, the guest's time between steps (tight: stepping; up to the
  // 50 us that still continue a wait: e.g. a fence wait's time-out check), and the time the back-off yielded or slept.
  std::atomic<uint64_t> spin_waits{0};
  std::atomic<uint64_t> spin_step_ns{0};
  std::atomic<uint64_t> spin_gap_ns{0};
  std::atomic<uint64_t> spin_yield_ns{0};
  std::atomic<uint64_t> spin_sleep_ns{0};
  // BackoffYield (thread.h, NtYieldExecution): the calls, the guest's time between two calls of one poll (up to the
  // 50 us that still continue it), and the time spent yielding and napping.
  std::atomic<uint64_t> polls{0};
  std::atomic<uint64_t> poll_gap_ns{0};
  std::atomic<uint64_t> poll_yield_ns{0};
  std::atomic<uint64_t> poll_nap_ns{0};

  static void Add(std::atomic<uint64_t>& counter, uint64_t value) {
    counter.store(counter.load(std::memory_order_relaxed) + value, std::memory_order_relaxed);
  }
};

// This thread's counters: made on the first call, the same ones after (out of line; callers keep the pointer).
WaitStats* RegisterWaitStats();

// The threads whose waits took the most time since the last call, one line each (at most four, those over 1 % of the
// window), by the name they have now. From the GPU backends' FPS lines; window_seconds <= 0 only takes the baseline
// (at the first frame, so the first line doesn't count the loading).
void LogWaitStats(double window_seconds);

}  // namespace rex::thread
