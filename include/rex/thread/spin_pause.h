#pragma once

// A guest spin-wait step. Xbox 360 code lowers its hardware thread's priority (cctpl) inside its
// spin-wait delays, so the other hardware thread of the core gets the cycles. Recompiled, that
// instruction did nothing and such a wait ran a host core at full speed for as long as it lasted:
// on a Steam Deck the game's job workers and the GPU thread kept the CPU at 7 W and the fan at
// 5300 rpm at 60 FPS (Core of Light #136, 2026-12-02).
//
// The first steps of a wait only hint the CPU (a short wait stays as fast as before); a thread
// that keeps spinning gives its core away. Windows only yields (SwitchToThread): a timed sleep
// there lasts 1 to 15.6 ms depending on the timer resolution, far longer than these waits are
// meant to be. Elsewhere a long wait yields first and then sleeps 50 us per step. A pause of
// more than 500 us since the thread's last step starts a new wait.

#include <chrono>
#include <cstdint>
#include <thread>

#if defined(_M_X64) || defined(__x86_64__) || defined(_M_IX86) || defined(__i386__)
#include <immintrin.h>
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

inline void GuestSpinPause() {
  using Clock = std::chrono::steady_clock;
  constexpr uint32_t kHintSteps = 256;     // about the first few microseconds of a wait
  constexpr uint32_t kYieldSteps = 4096;   // then giving the core away
  static thread_local Clock::time_point last{};
  static thread_local uint32_t steps = 0;
  const Clock::time_point now = Clock::now();
  if (now - last > std::chrono::microseconds(500)) steps = 0;
  last = now;
  if (++steps <= kHintSteps) {
    for (int i = 0; i < 4; ++i) CpuRelaxHint();
    return;
  }
#if defined(_WIN32)
  std::this_thread::yield();
#else
  if (steps <= kYieldSteps) {
    std::this_thread::yield();
  } else {
    std::this_thread::sleep_for(std::chrono::microseconds(50));
  }
#endif
  last = Clock::now();
}

}  // namespace rex::thread
