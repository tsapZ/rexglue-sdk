/**
 ******************************************************************************
 * ReXGlue SDK: Skylanders fork                                               *
 ******************************************************************************
 * Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors        *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>

namespace rex::ui {

// What reached the screen over a stretch of a session: the FPS line counts the frames the game began, so pictures that
// come late or in bunches stay hidden in it (Spyro's Adventure #78: "it gets slow", while the log said 30.0 FPS). One
// clock read and a few comparisons per picture.
class SessionHealth {
 public:
  struct Moment {
    int64_t at_us = 0;  // when it was over, 0 = there was none
    double value = 0;   // a gap in ms, or pictures per second
  };
  struct Summary {
    double seconds = 0;
    double pictures_per_second = 0;
    std::array<Moment, 3> gaps;  // the longest times without a new picture, the longest first
    Moment slowest;              // the ten seconds with the fewest pictures; loading screens are left out
  };

  // A picture was given to the screen at now_us. The first one only starts the clock.
  void Picture(int64_t now_us) {
    if (last_us_ == 0) {
      last_us_ = since_us_ = part_us_ = now_us;
      return;
    }
    const int64_t gap_us = now_us - last_us_;
    last_us_ = now_us;
    ++pictures_;
    ++part_pictures_;
    NoteGap(now_us, double(gap_us) / 1000.0);
    if (gap_us >= kHoldUs) {
      // Loading, or the window was minimized: no slow stretch, the ten seconds begin again behind it.
      part_us_ = now_us;
      part_pictures_ = 0;
      return;
    }
    const int64_t part_us = now_us - part_us_;
    if (part_us < kPartUs) return;
    const double fps = double(part_pictures_) * 1000000.0 / double(part_us);
    if (slowest_.at_us == 0 || fps < slowest_.value) slowest_ = {now_us, fps};
    part_us_ = now_us;
    part_pictures_ = 0;
  }

  int64_t LengthUs(int64_t now_us) const { return since_us_ ? now_us - since_us_ : 0; }

  Summary Summarize(int64_t now_us) const {
    Summary s;
    s.seconds = double(LengthUs(now_us)) / 1000000.0;
    s.pictures_per_second = s.seconds > 0 ? double(pictures_) / s.seconds : 0;
    s.gaps = gaps_;
    s.slowest = slowest_;
    return s;
  }

  // The next stretch; the clock goes on, so a gap that lasts over the border counts in it.
  void Reset(int64_t now_us) {
    since_us_ = part_us_ = now_us;
    pictures_ = part_pictures_ = 0;
    gaps_ = {};
    slowest_ = {};
  }

 private:
  static constexpr int64_t kPartUs = 10000000;
  static constexpr int64_t kHoldUs = 1000000;

  void NoteGap(int64_t now_us, double ms) {
    if (ms <= gaps_.back().value) return;
    gaps_.back() = {now_us, ms};
    std::sort(gaps_.begin(), gaps_.end(), [](const Moment& a, const Moment& b) { return a.value > b.value; });
  }

  int64_t last_us_ = 0;
  int64_t since_us_ = 0;
  uint64_t pictures_ = 0;
  int64_t part_us_ = 0;
  uint64_t part_pictures_ = 0;
  std::array<Moment, 3> gaps_ = {};
  Moment slowest_ = {};
};

// The presenter's own: a picture was given to the screen. Writes the line below every ten minutes.
void NoteSessionPicture();

// Two lines into the log now: what the screen got since the last ones, and how much memory, handles and threads the
// program has. For the moment a player notes a problem: the last regular ones may be ten minutes old.
void LogSessionHealth(const char* why);

}  // namespace rex::ui
