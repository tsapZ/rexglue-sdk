/**
 ******************************************************************************
 * ReXGlue SDK: Skylanders fork                                               *
 ******************************************************************************
 */

#pragma once

#include <algorithm>
#include <array>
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

}  // namespace rex::graphics
