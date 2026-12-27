/**
 * What two linked copies of a game (guest_turns_link) must have the same before their first frame:
 * the same game (facts), and the settings that change what it calculates. The host's settings count
 * in both copies for this session (rex::cvar::HoldForSession). Where the two can't agree, both know
 * why, and nobody waits for the other for longer than a few seconds.
 *
 * Everything the other copy sends is untrusted: names and values are checked, and nothing it says
 * can set a setting that isn't on this copy's own list.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace rex::system {

struct GuestTurnsSetting {
  std::string name;
  bool chosen = false;  // as rex::cvar::SessionValue
  std::string value;
};

// What a setting needs from both PCs (a larger 3D scene: a renderer that has room for it). When one of
// them can't do it, both copies take `without` instead of the host's values.
struct GuestTurnsNeed {
  std::string name;
  bool here = false;
  std::vector<GuestTurnsSetting> without;
};

struct GuestTurnsSession {
  // What can only be compared (name and value): the game, its version, the disc, the save. In both
  // copies the same names in the same order.
  std::vector<std::pair<std::string, std::string>> facts;
  // The settings the host decides. In both copies the same names; the guest's values stay here, only
  // its names are sent.
  std::vector<GuestTurnsSetting> settings;
  // Settings with one value in every linked session, whatever either player has.
  std::vector<GuestTurnsSetting> fixed;
  // In both copies the same names in the same order.
  std::vector<GuestTurnsNeed> needs;
};

struct GuestTurnsRefusal {
  enum class Why {
    kNone,
    kSetup,     // this copy's own settings can't start a session (name: which)
    kNobody,    // the other copy did not come
    kGone,      // it closed, or did not answer in time
    kProtocol,  // it speaks another version of this
    kFact,      // name: which fact; here, there: the values
    kSetting,   // name: a setting only one of them has, or can't take the value of
  };
  Why why = Why::kNone;
  std::string name, here, there;
  explicit operator bool() const { return why != Why::kNone; }
};

// Before the title starts, from the thread that starts it (settings loaded, nothing has read them
// yet). Not linked: does nothing. Else it waits for the other copy (up to two minutes), and when both
// have agreed it holds the host's settings and the fixed ones. After a refusal the link is closed; the
// app says why and ends.
GuestTurnsRefusal AgreeOnGuestTurnsSession(const GuestTurnsSession& session);

// At the end of the first linked frame both copies compare the settings once more, as they are by
// then. When they differ, or the other copy found that, the link ends and this hears it, on the
// guest's thread. Set it before the game runs.
void SetGuestTurnsRefusalHandler(std::function<void(const GuestTurnsRefusal&)> handler);

// The parts, for guest_turns_link.cpp and the unit test: no socket and no cvar in them.
struct GuestTurnsLine {
  std::function<void(const std::string&)> send;
  std::function<std::optional<std::string>()> receive;  // none: gone, or too late
};
GuestTurnsRefusal AgreeOverLine(bool host, const GuestTurnsSession& own, const GuestTurnsLine& line,
                                const std::function<bool(const GuestTurnsSetting&)>& hold);
// "name=value name=value ...", and the first name whose value isn't the same in `line`.
std::string WriteGuestTurnsState(const std::vector<GuestTurnsSetting>& settings);
GuestTurnsRefusal CompareGuestTurnsState(const std::vector<GuestTurnsSetting>& own,
                                         std::string_view line);

// GuestTurnsShare (guest_turns_share.h) on the line: "B <lines still to come> <base64>".
constexpr size_t kMostSharedBytes = 4u << 20;
std::vector<std::string> WriteGuestTurnsBytes(const std::vector<uint8_t>& data);
class GuestTurnsBytes {
 public:
  // One such line. False: not one, or more than anybody sends.
  bool Take(std::string_view line);
  // What came first of what is complete.
  std::optional<std::vector<uint8_t>> Next();

 private:
  std::vector<uint8_t> part_;
  std::optional<size_t> to_come_;  // lines of part_ still to come
  std::deque<std::vector<uint8_t>> complete_;
};

}  // namespace rex::system
