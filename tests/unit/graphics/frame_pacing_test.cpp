#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/util/frame_pacing.h>

using Catch::Approx;
using rex::graphics::FramePacing;

namespace {

// `count` frames of `us` each, on a running clock.
void Run(FramePacing& pacing, int64_t& now, int count, int64_t us) {
  for (int i = 0; i < count; ++i) pacing.Frame(now += us);
}

}  // namespace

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
