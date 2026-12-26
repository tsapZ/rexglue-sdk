/**
 * @file        system/xam/profile_users.h
 * @brief       Which of the four local users the one profile is signed in for.
 *
 * There is one profile, and it always belongs to user 0, the first controller. A game asks about the user whose
 * controller pressed Start, though: on the second controller it heard "nobody is signed in", asked for the sign-in
 * screen (which only closed again here) and then played on without ever saving
 * (tsapZ/SkylandersCoreOfLight#262). So the sign-in screen does what the player would do there: the controller
 * that asked for it gets the profile too. Saves are kept per profile, not per user (xeXamContentCreate), so it is
 * the same save folder.
 *
 * Nothing changes until a game asks: users 1 to 3 stay signed out, as a second player's always were. User 0
 * never loses the profile.
 */

#pragma once

#include <array>
#include <atomic>
#include <cstdint>

namespace rex::system::xam {

class ProfileUsers {
 public:
  static constexpr uint32_t kUsers = 4;

  // Every controller state the game reads: a button that was up at this user's last read makes it the last to press.
  void Buttons(uint32_t user, uint16_t buttons) {
    if (user >= kUsers) {
      return;
    }
    const uint16_t before = held_[user].exchange(buttons, std::memory_order_relaxed);
    if (buttons & ~before) {
      last_pressed_.store(user, std::memory_order_relaxed);
    }
  }

  // The game asked for the sign-in screen: the user who pressed last gets the profile. Returns that user.
  uint32_t SignIn() {
    const uint32_t user = last_pressed_.load(std::memory_order_relaxed);
    signed_in_.fetch_or(1u << user, std::memory_order_relaxed);
    return user;
  }

  bool SignedIn(uint32_t user) const { return user < kUsers && ((mask() >> user) & 1); }

  // One bit per signed-in user, what XN_SYS_SIGNINCHANGED carries.
  uint32_t mask() const { return signed_in_.load(std::memory_order_relaxed); }

 private:
  std::array<std::atomic<uint16_t>, kUsers> held_{};
  std::atomic<uint32_t> last_pressed_{0};
  std::atomic<uint32_t> signed_in_{1};
};

inline ProfileUsers& profile_users() {
  static ProfileUsers users;
  return users;
}

}  // namespace rex::system::xam
