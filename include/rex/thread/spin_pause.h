/**
 * @file        rex/thread/spin_pause.h
 * @brief       A step of a guest spin-wait
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

// A guest spin-wait step. Xbox 360 code lowers its hardware thread's priority (cctpl) inside its
// spin-wait delays, so the other hardware thread of the core gets the cycles. Recompiled, that
// instruction did nothing and such a wait ran a host core at full speed for as long as it lasted:
// on a Steam Deck the game's job workers and the GPU thread kept the CPU at 7 W and the fan at
// 5300 rpm at 60 FPS (Core of Light #136, 2026-12-02).
//
// A wait is the same cctpl reached again and again, with no pause of more than 50 us between two
// steps and most of the time spent stepping. Its first 20 us only hint the CPU (a short wait stays
// as fast as before); then the thread yields, and on POSIX a wait past 200 us sleeps 50 us per step.
// On Windows a yield (SwitchToThread) returns at once when no other thread wants the core, so the
// wait still burns it (97 % of a core in a test, 2026-12-06), and Sleep(1) lasts up to 15.6 ms. A
// wait past 1 ms there naps on a high-resolution waitable timer instead (GuestSpinNap): no CPU, but
// its tick is about 0.5 ms (a 50, 100 or 250 us request all took ~535 us), so it may wake up to
// 0.5 ms after the fence passed, which only a wait that already took 1 ms gets.
//
// Why the same site and the time spent stepping (a code review and a measurement in Spyro's
// Adventure, 2026-12-06): its spinlock runs a delay with eight cctpl before every attempt, even an
// uncontended one, so a step count that only a long pause resets went on over separate lock
// acquires and would have slept in the middle of a hot lock; the eight are eight sites, so a
// lock never counts as one wait here (the game yields there itself after 16 delays). Its D3D fence
// wait, one cctpl per step, steps every few tens of ns with a 5 to 20 us time-out check about every
// 100 us: one wait by both tests. Short separate waits at one site leave long gaps between their
// steps, so they stay in the hint phase.
//
// What the six games have (2026-12-06): that D3D fence-wait step, one site in each game, called only
// from loops that wait for a fence and checked for a passed fence before the first step; and Spyro's
// Adventure's lock delay. A loop with two cctpl, or one that runs a cctpl a fixed number of times,
// would not fit this model (the first would never back off, the second would sleep per step); look
// at a new game's sites (codegen output, "// cctpl") before relying on it.

#include <chrono>
#include <cstdint>
#include <thread>

#include <rex/thread/guest_turns.h>
#include <rex/thread/wait_stats.h>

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

#if defined(_WIN32)
// One tick of a high-resolution waitable timer (threading_win.cpp); a yield where there is none and
// under Wine / Proton (whose timer tick isn't measured).
void GuestSpinNap();
#endif

// site: the guest address of the cctpl.
inline void GuestSpinPause(uint32_t site) {
  if (turns::On()) {
    turns::SpinPause(site);
    return;
  }
  using Clock = std::chrono::steady_clock;
  constexpr Clock::duration kWaitGap = std::chrono::microseconds(50);  // a longer pause ends the wait
  // Closer steps are spinning. 2 us, not less: a gap holds a clock read too, about 1 us where the
  // clock is HPET (some virtual machines); the fence wait's steps come every few tens of ns.
  constexpr Clock::duration kTightGap = std::chrono::microseconds(2);
  constexpr Clock::duration kYieldAfter = std::chrono::microseconds(20);
  struct State {
    uint32_t site = 0;
    Clock::time_point last{};
    Clock::time_point wait_start{};
    Clock::duration spinning{};  // time of the wait spent stepping, yielding or sleeping
    WaitStats* stats = nullptr;  // this thread's counters for the log (wait_stats.h)
  };
  static thread_local State s;  // one thread_local: one TLS lookup per step
  if (!s.stats) s.stats = RegisterWaitStats();
  const Clock::time_point now = Clock::now();
  const Clock::duration gap = now - s.last;
  if (site != s.site || gap > kWaitGap) {
    s.site = site;
    s.wait_start = now;
    s.spinning = Clock::duration::zero();
    WaitStats::Add(s.stats->spin_waits, 1);
  } else if (gap < kTightGap) {
    s.spinning += gap;
    WaitStats::Add(s.stats->spin_step_ns, std::chrono::duration_cast<std::chrono::nanoseconds>(gap).count());
  } else {
    WaitStats::Add(s.stats->spin_gap_ns, std::chrono::duration_cast<std::chrono::nanoseconds>(gap).count());
  }
  s.last = now;
  const Clock::duration waited = now - s.wait_start;
  if (waited < kYieldAfter || s.spinning * 2 < waited) {
    CpuRelaxHint();
    return;
  }
#if defined(_WIN32)
  constexpr Clock::duration kNapAfter = std::chrono::milliseconds(1);
  const bool sleep = waited >= kNapAfter;
  if (!sleep) {
    std::this_thread::yield();
  } else {
    GuestSpinNap();
  }
#else
  constexpr Clock::duration kSleepAfter = std::chrono::microseconds(200);
  const bool sleep = waited >= kSleepAfter;
  if (!sleep) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
#endif
  const Clock::time_point after = Clock::now();
  s.spinning += after - now;
  s.last = after;
  WaitStats::Add(sleep ? s.stats->spin_sleep_ns : s.stats->spin_yield_ns,
                 std::chrono::duration_cast<std::chrono::nanoseconds>(after - now).count());
}

// db16cyc, the other pause of the guest's loops: some wait for another thread's memory with nothing
// else in them. Only for guest threads in turn; it does nothing without them, as ever.
// site: the guest address of the db16cyc.
inline void GuestSpinHint(uint32_t site) {
  if (turns::On()) turns::SpinHint(site);
}

// An atomic (lwarx, or "interrupts off" around it) or a memory barrier: where guest threads speak to each other without the kernel. Only
// for a thread beside the one that has the turn (guest_turns.h, BesideBegin); it does nothing otherwise. site: its guest address.
inline void GuestSyncPoint(uint32_t site) {
  if (turns::On()) turns::InOrder(site);
}

}  // namespace rex::thread
