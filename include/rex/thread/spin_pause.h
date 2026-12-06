#pragma once

// A guest spin-wait step. Xbox 360 code lowers its hardware thread's priority (cctpl) inside its
// spin-wait delays, so the other hardware thread of the core gets the cycles. Recompiled, that
// instruction did nothing and such a wait ran a host core at full speed for as long as it lasted:
// on a Steam Deck the game's job workers and the GPU thread kept the CPU at 7 W and the fan at
// 5300 rpm at 60 FPS (Core of Light #136, 2026-12-02).
//
// A wait is the same cctpl reached again and again, with no pause of more than 50 us between two
// steps and most of the time spent stepping. Its first 20 us only hint the CPU (a short wait stays
// as fast as before); then the thread yields its core, and on POSIX a wait past 200 us sleeps 50 us
// per step. Windows only yields (SwitchToThread): a timed sleep there lasts 1 to 15.6 ms depending
// on the timer resolution, far longer than these waits are meant to be.
//
// Why the same site and the time spent stepping (a code review and a measurement in Spyro's
// Adventure, 2026-12-06): its spinlock runs a delay with eight cctpl before every attempt, even an
// uncontended one, so a step count that only a long pause resets went on over separate lock
// acquires and would have slept in the middle of a hot lock; the eight are eight sites, so a
// lock never counts as one wait here (the game yields there itself after 16 delays). Its D3D fence
// wait, one cctpl per step, steps every few tens of ns with a 5 to 20 us time-out check about every
// 100 us: one wait by both tests. Short separate waits at one site (a fence that has already
// passed) leave long gaps between their steps, so they stay in the hint phase.

#include <chrono>
#include <cstdint>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
#elif defined(_MSC_VER) && defined(_M_ARM64)
#include <intrin.h>
#endif

namespace rex::thread {

inline void CpuRelaxHint() {
#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
  _mm_pause();
#elif defined(__aarch64__) || defined(_M_ARM64)
#if defined(_MSC_VER)
  __yield();
#else
  __asm__ __volatile__("yield");
#endif
#endif
}

// site: the guest address of the cctpl.
inline void GuestSpinPause(uint32_t site) {
  using Clock = std::chrono::steady_clock;
  constexpr Clock::duration kWaitGap = std::chrono::microseconds(50);  // a longer pause ends the wait
  constexpr Clock::duration kTightGap = std::chrono::microseconds(1);  // closer steps are spinning
  constexpr Clock::duration kYieldAfter = std::chrono::microseconds(20);
  constexpr Clock::duration kSleepAfter = std::chrono::microseconds(200);
  static thread_local uint32_t last_site = 0;
  static thread_local Clock::time_point last{};
  static thread_local Clock::time_point wait_start{};
  static thread_local Clock::duration spinning{};  // time of the wait spent stepping, yielding or sleeping
  const Clock::time_point now = Clock::now();
  const Clock::duration gap = now - last;
  if (site != last_site || gap > kWaitGap) {
    last_site = site;
    wait_start = now;
    spinning = Clock::duration::zero();
  } else if (gap < kTightGap) {
    spinning += gap;
  }
  last = now;
  const Clock::duration waited = now - wait_start;
  if (waited < kYieldAfter || spinning * 2 < waited) {
    CpuRelaxHint();
    return;
  }
#if defined(_WIN32)
  std::this_thread::yield();
#else
  if (waited < kSleepAfter) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
#endif
  const Clock::time_point after = Clock::now();
  spinning += after - now;
  last = after;
}

}  // namespace rex::thread
