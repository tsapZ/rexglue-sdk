/**
 * @file        tests/unit/graphics/session_health_test.cpp
 * @brief       Tests for what reached the screen in a session
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <rex/ui/session_health.h>

using Catch::Approx;
using rex::ui::SessionHealth;

namespace {

void Run(SessionHealth& health, int64_t& now, int count, int64_t us) {
  for (int i = 0; i < count; ++i) health.Picture(now += us);
}

}  // namespace

TEST_CASE("An even session has no slow stretch and no long gap", "[ui][session]") {
  SessionHealth health;
  int64_t now = 5000;
  health.Picture(now);
  Run(health, now, 1800, 20000);
  const SessionHealth::Summary s = health.Summarize(now);
  CHECK(s.seconds == Approx(36.0));
  CHECK(s.pictures_per_second == Approx(50.0));
  CHECK(s.slowest.value == Approx(50.0));
  CHECK(s.gaps[0].value == Approx(20.0));
}

TEST_CASE("The slowest ten seconds are found, with their end", "[ui][session]") {
  SessionHealth health;
  int64_t now = 5000;
  health.Picture(now);
  Run(health, now, 1000, 20000);
  Run(health, now, 200, 50000);
  const int64_t slow_end = now;
  Run(health, now, 1000, 20000);
  const SessionHealth::Summary s = health.Summarize(now);
  CHECK(s.slowest.value == Approx(20.0));
  CHECK(s.slowest.at_us == slow_end);
}

TEST_CASE("A loading screen is a long gap and no slow stretch", "[ui][session]") {
  SessionHealth health;
  int64_t now = 5000;
  health.Picture(now);
  Run(health, now, 250, 20000);
  Run(health, now, 1, 4000000);
  const int64_t loaded = now;
  Run(health, now, 1, 300000);
  Run(health, now, 1000, 20000);
  Run(health, now, 1, 200000);
  Run(health, now, 1, 100000);
  const SessionHealth::Summary s = health.Summarize(now);
  CHECK(s.gaps[0].value == Approx(4000.0));
  CHECK(s.gaps[0].at_us == loaded);
  CHECK(s.gaps[1].value == Approx(300.0));
  CHECK(s.gaps[2].value == Approx(200.0));
  CHECK(s.slowest.value > 45.0);
}

TEST_CASE("The next stretch begins empty and the clock goes on", "[ui][session]") {
  SessionHealth health;
  int64_t now = 5000;
  health.Picture(now);
  Run(health, now, 600, 50000);
  health.Reset(now);
  CHECK(health.LengthUs(now) == 0);
  CHECK(health.Summarize(now).pictures_per_second == 0);
  Run(health, now, 1, 700000);
  const SessionHealth::Summary s = health.Summarize(now);
  CHECK(s.gaps[0].value == Approx(700.0));
  CHECK(s.slowest.at_us == 0);
}

TEST_CASE("Nothing shown yet gives zeros", "[ui][session]") {
  const SessionHealth health;
  const SessionHealth::Summary s = health.Summarize(123456);
  CHECK(s.seconds == 0);
  CHECK(s.pictures_per_second == 0);
  CHECK(s.gaps[0].at_us == 0);
}
