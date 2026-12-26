/**
 * @file        tests/unit/graphics/frame_pacing_test.cpp
 * @brief       Tests for the frame pacing numbers
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/util/frame_pacing.h>

using Catch::Approx;
using rex::graphics::FramePacing;
using rex::graphics::SlowDips;
using rex::graphics::SlowMinutes;

namespace {

// `count` frames of `us` each, on a running clock.
void Run(FramePacing& pacing, int64_t& now, int count, int64_t us) {
  for (int i = 0; i < count; ++i) pacing.Frame(now += us);
}

}  // namespace

TEST_CASE("A sudden drop is said once, then every 5th minute, and when it is over", "[graphics][pacing]") {
  SlowMinutes minutes;
  int64_t now = 1000;
  uint64_t wait = 0;
  SlowMinutes::Minute m;
  int said = 0;
  auto run = [&](int count, int64_t frame_us, int64_t wait_us) {
    said = 0;
    for (int64_t end = now + count * int64_t(60000000); now < end;) {
      now += frame_us;
      wait += wait_us;
      if (minutes.Frame(now, wait, m)) ++said;
    }
  };
  minutes.Frame(now, 0, m);
  run(20, 20000, 1000);
  CHECK(said == 0);
  wait = 0;  // the caller's sum starts again with its 10 minute window
  run(1, 50000, 40000);
  CHECK(said == 1);
  CHECK(m.slow);
  CHECK(m.fps == Approx(20).margin(0.1));
  CHECK(m.best_fps == Approx(50).margin(0.1));
  CHECK(m.wait_percent == Approx(80).margin(1));
  run(9, 50000, 40000);
  CHECK(said == 2);  // the 5th and the 10th
  run(1, 20000, 1000);
  CHECK(said == 1);
  CHECK(!m.slow);
}

namespace {
// `seconds` of frames of `us` each, a third of every one waiting for the GPU; how many drops were told, the last one in `dip`.
int Dips(SlowDips& dips, int64_t& now, uint64_t& wait, double seconds, int64_t us, SlowDips::Dip& dip) {
  int told = 0;
  for (int64_t n = int64_t(seconds * 1000000) / us; n > 0; --n) {
    now += us;
    wait += uint64_t(us) / 3;
    told += dips.Frame(now, wait, dip);
  }
  return told;
}
}  // namespace

TEST_CASE("A drop of a few seconds is told once, when it is over", "[graphics][pacing]") {
  SlowDips dips;
  SlowDips::Dip dip;
  int64_t now = 1000;
  uint64_t wait = 0;
  dips.Frame(now, wait, dip);
  CHECK(Dips(dips, now, wait, 30, 33333, dip) == 0);
  CHECK(Dips(dips, now, wait, 10, 62500, dip) == 0);
  CHECK(Dips(dips, now, wait, 10, 33333, dip) == 1);
  CHECK(dip.usual_fps == Approx(30).margin(0.5));
  CHECK(dip.fps == Approx(17).margin(2));
  CHECK(dip.seconds == Approx(9).margin(3.2));
  CHECK(dip.wait_percent == Approx(33).margin(1));
}

TEST_CASE("A menu that holds the game is no drop, nor is 90 instead of 200 FPS", "[graphics][pacing]") {
  SlowDips dips;
  SlowDips::Dip dip;
  int64_t now = 1000;
  uint64_t wait = 0;
  dips.Frame(now, wait, dip);
  CHECK(Dips(dips, now, wait, 20, 33333, dip) == 0);
  now += 26000000;
  CHECK(!dips.Frame(now, wait, dip));
  CHECK(Dips(dips, now, wait, 20, 33333, dip) == 0);
  SlowDips fast;
  fast.Frame(now, wait, dip);
  CHECK(Dips(fast, now, wait, 20, 5000, dip) == 0);
  CHECK(Dips(fast, now, wait, 20, 11111, dip) == 0);
}

TEST_CASE("A drop that stays is told after 30 s and is the usual speed from then on", "[graphics][pacing]") {
  SlowDips dips;
  SlowDips::Dip dip;
  int64_t now = 1000;
  uint64_t wait = 0;
  dips.Frame(now, wait, dip);
  CHECK(Dips(dips, now, wait, 30, 16667, dip) == 0);
  CHECK(Dips(dips, now, wait, 120, 50000, dip) == 1);
  CHECK(dip.seconds >= 30);
  CHECK(dip.usual_fps == Approx(60).margin(1));
}

TEST_CASE("The core's speed is a number", "[graphics][pacing]") {
  CHECK(rex::graphics::CoreSpeed() > 10);
}

TEST_CASE("No frames: nothing to divide by", "[graphics][pacing]") {
  FramePacing pacing;
  CHECK(pacing.Summarize().frames == 0);
  pacing.Frame(1000);  // only starts the clock
  CHECK(pacing.Summarize().frames == 0);
  CHECK(pacing.Summarize().low_1_fps == 0);
}

TEST_CASE("Even frames: the lows are the average", "[graphics][pacing]") {
  FramePacing pacing;
  int64_t now = 1000;
  pacing.Frame(now);
  Run(pacing, now, 1800, 16667);
  const auto s = pacing.Summarize();
  CHECK(s.frames == 1800);
  CHECK(s.median_ms == Approx(16.667).margin(0.2));
  CHECK(s.low_1_fps == Approx(60).margin(1));
  CHECK(s.low_01_fps == Approx(60).margin(1));
  CHECK(s.stutters == 0);
}

TEST_CASE("A few long frames move the lows, not the median", "[graphics][pacing]") {
  FramePacing pacing;
  int64_t now = 1000;
  pacing.Frame(now);
  Run(pacing, now, 990, 10000);
  Run(pacing, now, 9, 50000);
  Run(pacing, now, 1, 100000);
  const auto s = pacing.Summarize();
  CHECK(s.median_ms == Approx(10).margin(0.2));
  CHECK(s.low_1_fps == Approx(1000.0 / 55.0).margin(0.2));  // nine of 50 ms and one of 100 ms
  CHECK(s.low_01_fps == Approx(10).margin(0.1));
  CHECK(s.worst_ms == Approx(100));
  CHECK(s.stutters == 10);
}

TEST_CASE("Frames above the last step keep their real length", "[graphics][pacing]") {
  FramePacing pacing;
  int64_t now = 1000;
  pacing.Frame(now);
  Run(pacing, now, 99, 10000);
  Run(pacing, now, 1, 2000000);
  CHECK(pacing.Summarize().low_1_fps == Approx(0.5));
  CHECK(pacing.Summarize().worst_ms == Approx(2000));
}

TEST_CASE("Reset starts a new window on the same clock", "[graphics][pacing]") {
  FramePacing pacing;
  int64_t now = 1000;
  pacing.Frame(now);
  Run(pacing, now, 10, 500000);
  pacing.Reset();
  CHECK(pacing.Summarize().frames == 0);
  Run(pacing, now, 1, 20000);
  CHECK(pacing.Summarize().frames == 1);
  CHECK(pacing.Summarize().worst_ms == Approx(20));
}
