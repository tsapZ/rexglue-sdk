/**
 * Guest threads in turn in two copies of a game (guest_turns_link): each copy sends what its own
 * player presses, stamped with the guest frame it counts for, and waits for the other's. Both
 * copies then calculate the same game.
 */

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <string>

#include <rex/system/guest_turns_session.h>

namespace rex::system {

class GuestTurnsLink {
 public:
  // The link guest_turns_link names, connected at the first call (waits for the other copy for up to
  // two minutes); null: no link, or none came about.
  static GuestTurnsLink* Get();
  // What the setting asks for, without waiting for anybody.
  static bool Wanted();
  static bool WantedAsHost();

  // Which player this copy is: 0 the one that waits for the other ("host:<port>"), 1 the other.
  uint32_t player() const { return player_; }
  // How many frames later an input counts (guest_turns_link_delay), the time it has for its way.
  uint64_t delay() const { return delay_; }

  // Sends one line (without a line break). Lines arrive in order.
  void Send(const std::string& line);
  // The next line of the other copy, waiting for it. None: the other copy is gone, or nothing came
  // until then (the link counts as gone from there on).
  using Clock = std::chrono::steady_clock;
  std::optional<std::string> Receive(std::optional<Clock::time_point> until = std::nullopt);
  bool gone() const { return gone_; }
  // Ends the link; what was sent still arrives.
  void Close();

  // AgreeOnGuestTurnsSession on this link.
  GuestTurnsRefusal Agree(const GuestTurnsSession& session);
  // The settings agreed on, as they are now, as a line; empty when nothing was agreed.
  std::string State() const;
  // The other copy's State(). Another one than ours: tells the handler and closes the link.
  void CheckState(std::string_view theirs);

  // How long the last Receive calls waited altogether, in milliseconds; starts anew at each call.
  double TakeWaited();

 private:
  GuestTurnsLink(int64_t socket, uint32_t player, uint64_t delay);

  int64_t socket_;
  uint32_t player_;
  uint64_t delay_;
  bool gone_ = false;
  std::string in_;
  double waited_ = 0;
  std::vector<GuestTurnsSetting> agreed_;
  // Their values now, and what else must be the same in both copies.
  std::vector<GuestTurnsSetting> Now() const;
};

}  // namespace rex::system
