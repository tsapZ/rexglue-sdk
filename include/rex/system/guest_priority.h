/**
 * @file        rex/system/guest_priority.h
 * @brief       What a title's thread priority means for the host thread
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <cstdint>

namespace rex::system {

// The increments KeSetBasePriorityThread gets from the Xbox 360's libraries: SetThreadPriority passes -2 to 2 as they are,
// THREAD_PRIORITY_TIME_CRITICAL (15) as 16 and THREAD_PRIORITY_IDLE (-15) as -16; one library worker asks for 17.
inline constexpr int32_t kGuestTimeCritical = 16;
inline constexpr int32_t kGuestIdle = -16;

enum class HostPriority { kLowest, kNormal, kHighest };

// ignore_all: the title's priorities don't count (ignore_thread_priorities), time critical threads apart when
// raise_critical is on.
inline HostPriority HostPriorityFor(int32_t increment, bool ignore_all, bool raise_critical) {
  if (increment >= kGuestTimeCritical) return !ignore_all || raise_critical ? HostPriority::kHighest : HostPriority::kNormal;
  if (increment <= kGuestIdle && !ignore_all) return HostPriority::kLowest;
  return HostPriority::kNormal;
}

}  // namespace rex::system
