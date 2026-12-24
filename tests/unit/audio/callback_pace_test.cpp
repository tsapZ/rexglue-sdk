/**
 * @file        tests/unit/audio/callback_pace_test.cpp
 * @brief       The pace of the title's mixer calls, against a model of FMOD's mix ring
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License
 */

#include <algorithm>
#include <chrono>
#include <cstdint>

#include <catch2/catch_test_macros.hpp>

#include <rex/audio/callback_pace.h>

namespace {

using rex::audio::CallbackPace;
using std::chrono::microseconds;

struct Result {
  uint32_t laps = 0;    // looks that missed a whole ring: 4 blocks or more played since the last one
  uint32_t silent = 0;  // blocks the output wanted that weren't queued
};

// Ten seconds in steps of 50 us. The output takes `period_us` of sound at once, the worker answers each block it took with
// a mixer call of one step, FMOD's thread looks every 1.2 ms.
Result Play(int64_t period_us, bool paced) {
  constexpr double kBlockUs = 256.0 * 1e6 / 48000.0;
  Result result;
  CallbackPace pace;
  const uint32_t blocks_queued_max =
      std::max<uint32_t>(8, static_cast<uint32_t>(2.0 * period_us / kBlockUs) + 2);
  uint32_t tokens = blocks_queued_max, queued = 0;
  uint32_t played = 0, seen = 0;
  double wanted = 0;
  const CallbackPace::Clock::time_point start{std::chrono::hours(1)};
  int64_t next_output = 100000;
  for (int64_t us = 0; us < 10000000; us += 50) {
    const auto now = start + microseconds(us);
    if (us >= next_output) {
      next_output += period_us;
      for (wanted += static_cast<double>(period_us); wanted > 0; wanted -= kBlockUs) {
        if (queued) {
          --queued;
          ++tokens;
        } else {
          ++result.silent;
        }
      }
    }
    if (tokens && (!paced || pace.WaitFor(now) <= CallbackPace::Clock::duration::zero())) {
      if (paced) pace.Called(now);
      --tokens;
      ++queued;
      ++played;
    }
    if (us % 1200 == 0) {
      if (played - seen >= 4) ++result.laps;
      seen = played;
    }
  }
  return result;
}

}  // namespace

TEST_CASE("CallbackPace: an output that takes much at once", "[audio]") {
  // 1024 samples at 48 kHz and at 44.1 kHz, 20 ms, 2048 samples.
  for (int64_t period_us : {21333, 23220, 20000, 42667}) {
    CAPTURE(period_us);
    CHECK(Play(period_us, false).laps > 100);
    const Result paced = Play(period_us, true);
    CHECK(paced.laps == 0);
    CHECK(paced.silent == 0);
  }
}

TEST_CASE("CallbackPace: a 10 ms output's two blocks aren't held up", "[audio]") {
  CallbackPace pace;
  CallbackPace::Clock::time_point now{std::chrono::hours(1)};
  for (int i = 0; i < 100; ++i, now += std::chrono::milliseconds(10)) {
    CHECK(pace.WaitFor(now) <= CallbackPace::Clock::duration::zero());
    pace.Called(now);
    CHECK(pace.WaitFor(now) <= CallbackPace::Clock::duration::zero());
    pace.Called(now);
    // A third one at the same time is.
    CHECK(pace.WaitFor(now) == CallbackPace::kGap);
  }
  CHECK(Play(10000, true).silent == 0);
}
