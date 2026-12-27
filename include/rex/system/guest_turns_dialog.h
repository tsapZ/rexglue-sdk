/**
 * The console's own windows (the keyboard, a message box) in two linked copies of a game
 * (guest_turns_link): one player answers, and the answer reaches the game in both copies at the
 * same guest time. Meanwhile both games go on, as they do under such a window on the console.
 *
 * The thread that shows the window stays in the order: it sleeps by the guest's clock and looks for
 * the answer, which comes as an event at the end of a guest frame (GuestTurnsPost). Should the game
 * draw no frames while it waits for the window, that thread ends the frames for the link instead,
 * at fixed guest times, or no answer could ever come.
 */

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace rex::system {

struct GuestTurnsAnswer {
  enum class Kind {
    kDefault,    // nobody could be asked: what the game itself suggests
    kCancelled,  // the keyboard only
    kButton,
    kText,
  };
  Kind kind = Kind::kDefault;
  uint32_t button = 0;
  std::string text;  // UTF-8, no zero bytes
  bool operator==(const GuestTurnsAnswer&) const = default;
};

enum class GuestTurnsQuestion { kKeyboard, kMessageBox };

// Whether the next window is one for both copies: two are linked, neither has gone, and the calling
// thread has its turn. Not linked (every normal start) it is one look at a flag.
bool GuestTurnsAskBoth();

// Asks one of the two players and returns the answer in both copies at the same guest time. Called
// by a thread with its turn, at the same place of the game in both; it gives its turn up meanwhile.
// user: the guest player whose controller asked, or any other number for nobody's (the host
// answers). show: opens the window and returns, `done` takes the answer from any thread, once;
// false: it can't be shown. Called only where the player is asked: here, there, or in both when the
// link ends first. None: the title ends.
std::optional<GuestTurnsAnswer> GuestTurnsAsk(
    GuestTurnsQuestion question, uint32_t user,
    const std::function<bool(std::function<void(const GuestTurnsAnswer&)> done)>& show);

// While the other player is asked, for a line on this one's screen; none: it is over. Called by a
// guest thread that has its turn, so it must not wait for anything. Set it before the game runs.
void SetGuestTurnsAskedListener(std::function<void(std::optional<GuestTurnsQuestion>)> listener);

// The parts, for the unit test: no link and no clock in them.

// Which player answers: 0 the host, 1 the other one.
uint32_t GuestTurnsAnswerer(uint32_t user);
// "<number of the window> <answer>", without a line break. A text that isn't UTF-8 or is longer
// than any name goes as kDefault.
std::string WriteGuestTurnsAnswer(uint32_t number, const GuestTurnsAnswer& answer);
// None: no window's number. An answer that makes no sense is kDefault, so that the window still
// ends, in both copies in the same way.
std::optional<std::pair<uint32_t, GuestTurnsAnswer>> ReadGuestTurnsAnswer(std::string_view line);

// What the waiting thread does each time it has looked for the answer and found none.
class GuestTurnsAskWait {
 public:
  enum class Next {
    kWait,
    kEndFrame,  // no frame for a while: end one for the link
    kShowHere,  // the link has ended: ask this copy's own player. Said once
  };
  // here: this copy's player is asked already. frame: the frame's number now. delay: how many
  // frames later an event counts.
  GuestTurnsAskWait(bool here, uint64_t frame, uint64_t delay)
      : here_(here), frame_(frame), delay_(delay) {}
  Next Look(uint64_t frame, bool link_gone);

  // Half a second by the guest's clock.
  static constexpr uint32_t kLookMs = 33;
  static constexpr uint32_t kLooksWithoutFrame = 15;

 private:
  bool here_;
  uint64_t frame_;
  uint64_t delay_;
  uint32_t still_ = 0;
  std::optional<uint64_t> gone_since_;
};

}  // namespace rex::system
