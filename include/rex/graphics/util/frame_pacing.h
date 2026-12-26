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
#include <chrono>
#include <cstdint>

namespace rex::graphics {

// How even the frames came, next to the average FPS (an average hides stutters): one count per frame time in 0.25 ms
// steps, so a frame costs one clock read and one increment, and nothing is kept per frame. The "1 % low" is the usual
// one of benchmarks: the slowest 1 % of the frames taken together, as FPS. Loading a level counts too: its frames are
// long ones.
class FramePacing {
 public:
  struct Summary {
    uint64_t frames = 0;
    double median_ms = 0;
    double low_1_fps = 0;    // the slowest 1 % of the frames
    double low_01_fps = 0;   // the slowest 0.1 %
    double worst_ms = 0;
    uint64_t stutters = 0;   // frames that took more than twice the median
  };

  // A frame began at now_us (steady clock). The first one only starts the clock.
  void Frame(int64_t now_us) {
    if (last_us_ != 0 && now_us > last_us_) {
      const int64_t us = now_us - last_us_;
      const size_t bucket = std::min<size_t>(size_t(us / kStepUs), kBuckets - 1);
      ++counts_[bucket];
      ++frames_;
      if (bucket == kBuckets - 1) long_us_ += us;
      worst_us_ = std::max(worst_us_, us);
    }
    last_us_ = now_us;
  }

  Summary Summarize() const {
    Summary s;
    s.frames = frames_;
    if (!frames_) return s;
    s.worst_ms = double(worst_us_) / 1000.0;
    uint64_t seen = 0;
    size_t median = 0;
    while (median < kBuckets - 1 && (seen += counts_[median]) * 2 < frames_) ++median;
    const double median_us = BucketUs(median);
    s.median_ms = median_us / 1000.0;
    s.low_1_fps = SlowestFps(std::max<uint64_t>(1, frames_ / 100));
    s.low_01_fps = SlowestFps(std::max<uint64_t>(1, frames_ / 1000));
    for (size_t i = 0; i < kBuckets; ++i) {
      if (BucketUs(i) > median_us * 2) s.stutters += counts_[i];
    }
    return s;
  }

  // The next window; the clock goes on, so the first frame of it counts.
  void Reset() {
    counts_.fill(0);
    frames_ = 0;
    long_us_ = 0;
    worst_us_ = 0;
  }

 private:
  static constexpr int64_t kStepUs = 250;
  static constexpr size_t kBuckets = 1001;  // up to 250 ms, the last one everything above

  double BucketUs(size_t i) const {
    if (i == kBuckets - 1) return counts_[i] ? double(long_us_) / double(counts_[i]) : double(i * kStepUs);
    return double(i * kStepUs) + kStepUs / 2.0;
  }

  double SlowestFps(uint64_t count) const {
    double us = 0;
    uint64_t left = count;
    for (size_t i = kBuckets; i-- > 0 && left;) {
      const uint64_t take = std::min<uint64_t>(left, counts_[i]);
      us += double(take) * BucketUs(i);
      left -= take;
    }
    return us > 0 ? double(count) * 1000000.0 / us : 0;
  }

  std::array<uint32_t, kBuckets> counts_ = {};
  uint64_t frames_ = 0;
  int64_t long_us_ = 0;
  int64_t worst_us_ = 0;
  int64_t last_us_ = 0;
};

// The minutes that were much slower than the run's fastest one. The FPS line comes every 10 minutes, so a session that
// suddenly turned slow just before the player reported it had no number for that. Says something when a slow stretch
// begins, every 5th minute while it lasts and when it is over, 40 times a run at most.
class SlowMinutes {
 public:
  struct Minute {
    bool slow = false;  // false: a slow stretch is over
    double fps = 0;
    double best_fps = 0;
    double wait_percent = 0;  // of the minute, spent waiting for the GPU
  };

  // A frame began at now_us (steady clock). wait_us: the caller's running sum of the waits for the GPU, which may start
  // from 0 again at any time. True: `out` is worth a line.
  bool Frame(int64_t now_us, uint64_t wait_us, Minute& out) {
    wait_us_ += wait_us >= last_wait_us_ ? wait_us - last_wait_us_ : wait_us;
    last_wait_us_ = wait_us;
    if (since_us_ == 0) {
      Next(now_us);
      return false;
    }
    ++frames_;
    const int64_t span_us = now_us - since_us_;
    if (span_us < kMinuteUs) return false;
    const double frame_us = double(span_us) / double(frames_);
    out.wait_percent = 100.0 * double(wait_us_) / double(span_us);
    Next(now_us);
    if (best_us_ == 0 || frame_us < best_us_) best_us_ = frame_us;
    out.slow = frame_us > best_us_ * 1.25;
    out.fps = 1000000.0 / frame_us;
    out.best_fps = 1000000.0 / best_us_;
    const bool changed = out.slow != (slow_minutes_ != 0);
    slow_minutes_ = out.slow ? slow_minutes_ + 1 : 0;
    if (lines_ >= 40 || !(changed || (out.slow && slow_minutes_ % 5 == 0))) return false;
    ++lines_;
    return true;
  }

 private:
  static constexpr int64_t kMinuteUs = 60000000;

  void Next(int64_t now_us) {
    since_us_ = now_us;
    frames_ = 0;
    wait_us_ = 0;
  }

  int64_t since_us_ = 0;
  uint64_t frames_ = 0;
  uint64_t wait_us_ = 0;
  uint64_t last_wait_us_ = 0;
  double best_us_ = 0;  // microseconds per frame in the fastest minute so far
  uint32_t slow_minutes_ = 0;
  uint32_t lines_ = 0;
};

// Drops of a few seconds, which neither the minute above nor the 10 minutes show (Spyro's Adventure #78: "it slows down for a few
// seconds", and the report's averages said 30.0). Three seconds at a time are compared with the fastest three of the last minute;
// only below 55 FPS, where a player sees it. A frame of over a second is a menu that holds the game or a loading screen, no drop:
// the three seconds begin again behind it. One entry per drop, when it is over or after 30 s, 40 times a run at most.
class SlowDips {
 public:
  struct Dip {
    double seconds = 0;
    double fps = 0;
    double usual_fps = 0;     // the fastest three seconds of the minute before
    double wait_percent = 0;  // of the drop, spent waiting for the GPU
  };

  // As SlowMinutes::Frame.
  bool Frame(int64_t now_us, uint64_t wait_us, Dip& out) {
    wait_us_ += wait_us >= last_wait_us_ ? wait_us - last_wait_us_ : wait_us;
    last_wait_us_ = wait_us;
    const int64_t frame_us = last_us_ ? now_us - last_us_ : kHoldUs;
    last_us_ = now_us;
    if (frame_us >= kHoldUs) {
      Next(now_us);
      return End(out);
    }
    ++frames_;
    const int64_t span_us = now_us - since_us_;
    if (span_us < kPartUs) return false;
    const double part_us = double(span_us) / double(frames_);
    const double usual_us = Usual();
    const bool slow = usual_us > 0 && part_us > usual_us / 0.75 && part_us > 1000000.0 / 55.0;
    if (slow) {
      dip_us_ += span_us;
      dip_frames_ += frames_;
      dip_wait_us_ += wait_us_;
      Next(now_us);
      if (dip_us_ < kLongestUs) return false;
      const bool told = End(out);
      parts_.fill(0);  // from here on this is what the run does
      return told;
    }
    const bool told = End(out);
    parts_[next_part_++ % parts_.size()] = part_us;
    Next(now_us);
    return told;
  }

 private:
  static constexpr int64_t kPartUs = 3000000;
  static constexpr int64_t kHoldUs = 1000000;
  static constexpr int64_t kLongestUs = 30000000;

  double Usual() const {
    double best = 0;
    for (const double part : parts_) {
      if (part > 0 && (best == 0 || part < best)) best = part;
    }
    return best;
  }

  void Next(int64_t now_us) {
    since_us_ = now_us;
    frames_ = 0;
    wait_us_ = 0;
  }

  bool End(Dip& out) {
    if (!dip_frames_) return false;
    out.seconds = double(dip_us_) / 1000000.0;
    out.fps = double(dip_frames_) * 1000000.0 / double(dip_us_);
    out.usual_fps = Usual() > 0 ? 1000000.0 / Usual() : 0;
    out.wait_percent = 100.0 * double(dip_wait_us_) / double(dip_us_);
    dip_us_ = 0;
    dip_frames_ = 0;
    dip_wait_us_ = 0;
    return ++lines_ <= 40;
  }

  std::array<double, 20> parts_ = {};  // microseconds per frame of the last three seconds each that were no drop
  size_t next_part_ = 0;
  int64_t last_us_ = 0;
  int64_t since_us_ = 0;
  uint64_t frames_ = 0;
  uint64_t wait_us_ = 0;
  uint64_t last_wait_us_ = 0;
  int64_t dip_us_ = 0;
  uint64_t dip_frames_ = 0;
  uint64_t dip_wait_us_ = 0;
  uint32_t lines_ = 0;
};

// How fast the core this runs on is right now, in million steps a second of a chain in which every step waits for the one before:
// a laptop that has become hot runs at a fraction of its speed, and no counter of Windows says so reliably. Only worth comparing
// with the same run's other values. Takes well under a millisecond: the best of four rounds, as one can be interrupted.
inline double CoreSpeed() {
  constexpr uint32_t kSteps = 50000;
  double best = 0;
  for (int round = 0; round < 4; ++round) {
    const auto start = std::chrono::steady_clock::now();
    volatile uint64_t seed = uint64_t(start.time_since_epoch().count()) | 1;  // not known to the compiler, nor is the end unused
    uint64_t value = seed;
    for (uint32_t i = 0; i < kSteps; ++i) value = (value ^ (value >> 7)) * 0x9E3779B97F4A7C15ull;
    seed = value;
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
    if (us > 0) best = std::max(best, kSteps / us);
  }
  return best;
}

}  // namespace rex::graphics
