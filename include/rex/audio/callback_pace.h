/**
 * @file        rex/audio/callback_pace.h
 * @brief       Spreads the title's mixer calls out when the output takes many blocks at once
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License
 */
#pragma once

#include <algorithm>
#include <chrono>

namespace rex::audio {

// On the console the mixer callback comes once per block (256 samples at 48 kHz, 5.33 ms). Here it comes once per block
// the output has taken, and an output that asks for 1024 samples at a time takes 4 or 5 in one go; the mixer then ran as
// often within a fraction of a millisecond.
//
// FMOD's Xbox 360 output can't follow that. Its source voice loops over a ring of 4 blocks, and its mixer thread looks
// about every millisecond at (samples played / 256) % 4 and mixes until it has caught up with that block. When the voice
// moves on by exactly 4 blocks between two looks, nothing seems to have happened: nothing is mixed and the ring plays once
// more. That is a buzz, or slowed-down and choppy sound, and no queue ever runs empty, so the log shows nothing.
//
// Two calls may come together (what a 10 ms output takes), then one every kGap. That is shorter than a block plays, so
// the queue still fills up again after a hitch.
class CallbackPace {
 public:
  using Clock = std::chrono::steady_clock;
  static constexpr std::chrono::microseconds kGap{4000};

  // How long to wait before the next call; zero or less: call now.
  Clock::duration WaitFor(Clock::time_point now) const { return next_due_ - kGap - now; }

  // A call starts now.
  void Called(Clock::time_point now) { next_due_ = std::max(next_due_, now) + kGap; }

  // A call starts before its time, because the title's mixer is known to be ready (rex/system/mixer_watch.h). It isn't
  // made up for later.
  void CalledEarly(Clock::time_point now) { next_due_ = now + kGap; }

 private:
  Clock::time_point next_due_{};
};

}  // namespace rex::audio
