/**
 * @file        rex/input/sdl/steam_pairs.h
 * @brief       Which controllers are Steam Input's copies of real ones
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rex::input::sdl {

// Steam Input shows a game a virtual copy of each controller, with the real one's name and ids, and tells SDL to leave
// the real one out. When that second part fails (seen with a DualSense on Windows, Skylanders Core of Light #310), one
// controller comes in twice and every press counts for two players. The two are one device then: Steam's copy feeds it,
// because the player's own button layout is in the copy, and the real one stands by.
//
// No SDL in here, so it is unit-tested (tests/unit/input/steam_pairs_test.cpp).

struct SteamPad {
  uint32_t instance = 0;  // SDL's id of the controller, never 0
  uint32_t kind = 0;      // vendor << 16 | product; for a copy those of the real one, 0 unknown
  bool copy = false;      // Steam Input's
  uint32_t partner = 0;   // the instance it is one controller with, 0 for none
};

// Pairs each copy with a real controller of the same kind, in connection order. Pairs stay as they are while both are
// connected. A copy can come a few seconds after the real one, so nothing is paired while fewer copies than real ones
// are left over: nobody could tell whose copy it is, and a second player's controller must never disappear.
inline void PairSteamCopies(std::vector<SteamPad>& pads) {
  const auto find = [&](uint32_t instance) {
    return std::find_if(pads.begin(), pads.end(), [&](const SteamPad& p) { return p.instance == instance; });
  };
  for (SteamPad& pad : pads) {
    if (!pad.partner) continue;
    const auto other = find(pad.partner);
    if (other == pads.end() || other->partner != pad.instance) pad.partner = 0;
  }
  for (size_t i = 0; i < pads.size(); ++i) {
    if (!pads[i].copy || pads[i].partner || !pads[i].kind) continue;
    std::vector<SteamPad*> copies, real;
    for (SteamPad& pad : pads) {
      if (pad.kind == pads[i].kind && !pad.partner) (pad.copy ? copies : real).push_back(&pad);
    }
    if (copies.size() < real.size()) continue;
    for (size_t n = 0; n < real.size(); ++n) {
      copies[n]->partner = real[n]->instance;
      real[n]->partner = copies[n]->instance;
    }
  }
}

// Whether the real controller of a pair has to step in because its copy is dead: connected, but nothing the player does
// arrives in it. Four presses in a row, or a stick or trigger held for a while, on the real one alone; anything from a
// copy ends it at once. Not on the first press: with Steam's overlay open the copy is silent on purpose, and a button
// the player's layout puts on a key or on nothing isn't the game's.
class SteamCopyWatch {
 public:
  static constexpr int kPresses = 4;
  static constexpr uint64_t kHeldMs = 1500;

  // `copy_touched`: any copy of this kind of controller has something pressed. Of all of them, because with two people
  // the pairs may be crossed, and one playing alone must not end up on the other's controller too.
  bool RealFeeds(bool copy_touched, uint16_t real_buttons, bool real_analog, uint64_t now_ms) {
    if (copy_touched) {
      presses_ = 0;
      held_ = feeds_ = false;
    } else {
      if (real_buttons & ~last_buttons_) ++presses_;
      if (real_analog && !held_) held_since_ = now_ms;
      held_ = real_analog;
      feeds_ = feeds_ || presses_ >= kPresses || (held_ && now_ms - held_since_ >= kHeldMs);
    }
    last_buttons_ = real_buttons;
    return feeds_;
  }
  bool feeds() const { return feeds_; }

 private:
  uint16_t last_buttons_ = 0;
  int presses_ = 0;
  bool held_ = false;
  bool feeds_ = false;
  uint64_t held_since_ = 0;
};

}  // namespace rex::input::sdl
