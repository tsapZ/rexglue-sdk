/**
 * @file        rex/system/title_mixer.h
 * @brief       The title's own mixing thread (MixerWatch): its sleeps, who waits for it, and where its time goes
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <chrono>
#include <cstdint>

#include <rex/system/mixer_watch.h>

namespace rex::system::title_mixer {

MixerWatch& Watch();

// A title can mix sound on two threads, one of them for something else than the console's own output (Trap Team's second
// FMOD output feeds the toy portal's speaker). Both do the same, so MixerWatch can't tell them apart and would follow neither.
// The title's application can: `other` gets the start context of a time critical thread at its first short sleep, on that
// thread, and answers whether its sound goes elsewhere. Set it before the title runs.
void SetOtherOutput(bool (*other)(uint32_t start_context));

// A time critical title thread sleeps 1 or 2 ms (XThread::Delay).
void Sleep(std::chrono::milliseconds duration);

// For the one who calls the sound callback: until the mixer has mixed what it looked for, or a few milliseconds. In a hurry
// (little sound left in the queue) the mixer's sleep ends at once.
void WaitForMixer(bool hurry);
// No hurry any more: the mixer sleeps as the title asks.
void NoHurry();

// What the mixer's time went into, for the log: only counted on that thread, two clock reads each.
enum class Part { kWaiting, kDecoding };
class PartTimer {
 public:
  explicit PartTimer(Part part);
  ~PartTimer();
  PartTimer(const PartTimer&) = delete;
  PartTimer& operator=(const PartTimer&) = delete;

 private:
  Part part_;
  bool counting_;
  MixerWatch::Clock::time_point begin_{};
};

// Milliseconds since the last Take(). The mixing is all of the time between two sleeps: what is neither `waiting` (for another
// title thread) nor `processor` was spent ready to run, with no processor free.
struct Times {
  uint64_t looks = 0;
  double mixing = 0, mixing_worst = 0;
  double processor = 0;  // to about a second's worth
  double waiting = 0;
  double decoding = 0;  // XMA, part of processor
  double sleeping = 0, sleeping_worst = 0;
};
Times Take();

}  // namespace rex::system::title_mixer
