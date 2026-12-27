/**
 * @file        tests/unit/system/guest_priority_test.cpp
 * @brief       What a title's thread priority means for the host thread
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 * @license     BSD 3-Clause License
 */

#include <catch2/catch_test_macros.hpp>

#include <rex/system/guest_priority.h>

using rex::system::HostPriority;
using rex::system::HostPriorityFor;

TEST_CASE("Guest priorities: a time critical thread is raised though the others don't count", "[system]") {
  // SetThreadPriority(15) of FMOD's mixer and XAudio2's workers, and the library worker's 17.
  CHECK(HostPriorityFor(16, true, true) == HostPriority::kHighest);
  CHECK(HostPriorityFor(17, true, true) == HostPriority::kHighest);
  for (int increment : {-16, -2, -1, 0, 1, 2, 15}) {
    CAPTURE(increment);
    CHECK(HostPriorityFor(increment, true, true) == HostPriority::kNormal);
  }
  CHECK(HostPriorityFor(16, true, false) == HostPriority::kNormal);
}

TEST_CASE("Guest priorities: with the title's own priorities 16 and -16 count", "[system]") {
  CHECK(HostPriorityFor(16, false, false) == HostPriority::kHighest);
  CHECK(HostPriorityFor(17, false, false) == HostPriority::kHighest);
  CHECK(HostPriorityFor(-16, false, false) == HostPriority::kLowest);
  CHECK(HostPriorityFor(2, false, false) == HostPriority::kNormal);
}
