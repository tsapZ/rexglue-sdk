/**
 * @file        rex/input/sdl/steam_pairs.h
 * @brief       Which controllers are Steam Input's copies of real ones
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <utility>
#include <vector>

namespace rex::input::sdl {

// Steam Input shows a game a virtual copy of each controller, with the real one's name and ids, and tells SDL to leave
// the real one out. When that second part fails (seen with a DualSense on Windows, Skylanders Core of Light #310), one
// controller comes in twice and every press counts for two players. The two are one device then: Steam's copy feeds it,
// because the player's own button layout is in the copy, and the real one stands by.
//
// Nothing says which real one a copy belongs to, only the model. So the first guess goes by when they came, and what the
// players press puts it right (SteamPresses): a second person's controller must never disappear behind the first one's.
//
// No SDL in here, so it is unit-tested (tests/unit/input/steam_pairs_test.cpp).

struct SteamPad {
  uint32_t instance = 0;    // SDL's id of the controller, never 0
  uint32_t kind = 0;        // vendor << 16 | product; for a copy those of the real one, 0 unknown
  bool copy = false;        // Steam Input's
  uint32_t partner = 0;     // the instance it is one controller with, 0 for none
  uint64_t arrived_ms = 0;  // when it connected
};

// A real one that comes this much later than a copy isn't what the copy was made of: Steam hides that one as it should,
// and this is somebody else's.
inline constexpr uint64_t kSteamCopyFirstMs = 5000;

using SteamPairList = std::vector<std::pair<uint32_t, uint32_t>>;  // instances: the real one, the copy

// Pairs real controllers with copies of the same kind, each with the copy that came nearest to it in time. Pairs stay as
// they are while both are connected. A copy can come a few seconds after the real one, so nothing is paired while fewer
// copies than real ones are left over: nobody could tell whose copy it is. `apart`: never one controller (SteamPresses).
inline void PairSteamCopies(std::vector<SteamPad>& pads, const SteamPairList& apart = {}) {
  const auto find = [&](uint32_t instance) {
    return std::find_if(pads.begin(), pads.end(), [&](const SteamPad& p) { return p.instance == instance; });
  };
  for (SteamPad& pad : pads) {
    if (!pad.partner) continue;
    const auto other = find(pad.partner);
    if (other == pads.end() || other->partner != pad.instance) pad.partner = 0;
  }
  const auto free = [&](uint32_t kind, bool copy) {
    return std::count_if(pads.begin(), pads.end(),
                         [&](const SteamPad& p) { return p.kind == kind && p.copy == copy && !p.partner; });
  };
  for (size_t i = 0; i < pads.size(); ++i) {
    const uint32_t kind = pads[i].kind;
    if (!pads[i].copy || pads[i].partner || !kind || free(kind, true) < free(kind, false)) continue;
    for (SteamPad& real : pads) {
      if (real.copy || real.partner || real.kind != kind) continue;
      SteamPad* best = nullptr;
      const auto between = [&](const SteamPad& copy) {
        return copy.arrived_ms > real.arrived_ms ? copy.arrived_ms - real.arrived_ms : real.arrived_ms - copy.arrived_ms;
      };
      for (SteamPad& copy : pads) {
        if (!copy.copy || copy.partner || copy.kind != kind) continue;
        if (copy.arrived_ms + kSteamCopyFirstMs < real.arrived_ms) continue;
        if (std::find(apart.begin(), apart.end(), std::pair(real.instance, copy.instance)) != apart.end()) continue;
        if (!best || between(copy) < between(*best)) best = &copy;
      }
      if (!best) continue;
      best->partner = real.instance;
      real.partner = best->instance;
    }
  }
}

// Which of them belong together, by what the players press. A press of a real controller arrives in its own copy at the same
// moment; a copy never does anything while its real one lies there.
//   - The two of a pair each pressed alone: they are two people's, and stay apart for good. For the copy it takes two such
//     presses (a layout in Steam can hold one back), for the real one a single one (a button without a job in the layout
//     never arrives in the copy, so this alone says nothing).
//   - A real one and another one's copy pressed together with nobody else, kCrossed times: the pairs were crossed.
class SteamPresses {
 public:
  static constexpr uint64_t kTogetherMs = 150;  // around a press: the other one has to show up in it
  static constexpr int kCopyAlone = 2;
  static constexpr int kCrossed = 3;

  // Controller `instance` did something at `now`; `held`: something on it is still held. Any button or finger counts, also
  // one that isn't the game's. `pressed`: one of the game's buttons just went down.
  void Touch(uint32_t instance, bool held, bool pressed, uint64_t now) {
    Seen& seen = seen_[instance];
    seen.at = now;
    seen.held = held;
    if (pressed) open_.push_back({instance, now});
  }

  // A stick moved and nothing is held: the end of a push, or one that rests a little off the middle, which sends events all
  // the time and is no hand on it.
  void Rest(uint32_t instance, uint64_t now) {
    Seen& seen = seen_[instance];
    if (seen.held) seen = {now, false};
  }

  // Looks at the presses that are old enough by `now` and changes the partners in `pads`. True when it did.
  bool Settle(std::vector<SteamPad>& pads, uint64_t now) {
    bool changed = false;
    while (!open_.empty() && now >= open_.front().at + kTogetherMs) {
      const Press press = open_.front();
      open_.erase(open_.begin());
      changed = Look(pads, press) || changed;
    }
    return changed;
  }
  bool Waiting() const { return !open_.empty(); }
  const SteamPairList& apart() const { return apart_; }

  // The two are a pair from now on: what each did before doesn't count.
  void Paired(uint32_t real, uint32_t copy) { alone_[real] = alone_[copy] = 0; }
  // A controller is gone; its number is never used again.
  void Forget(uint32_t instance) {
    seen_.erase(instance);
    alone_.erase(instance);
    std::erase_if(open_, [&](const Press& p) { return p.instance == instance; });
    std::erase_if(apart_, [&](const auto& p) { return p.first == instance || p.second == instance; });
    if (crossed_real_ == instance || crossed_copy_ == instance) crossed_ = 0;
  }

 private:
  struct Seen {
    uint64_t at = 0;
    bool held = false;
  };
  struct Press {
    uint32_t instance = 0;
    uint64_t at = 0;
  };

  bool Look(std::vector<SteamPad>& pads, const Press& press) {
    const auto find = [&](uint32_t instance) -> SteamPad* {
      const auto it = std::find_if(pads.begin(), pads.end(), [&](const SteamPad& p) { return p.instance == instance; });
      return it == pads.end() ? nullptr : &*it;
    };
    SteamPad* const pad = find(press.instance);
    if (!pad || !pad->kind) return false;
    size_t reals = 0, copies = 0;
    SteamPad* other = nullptr;  // the one of the other sort
    for (SteamPad& p : pads) {
      if (p.kind != pad->kind) continue;
      const auto seen = seen_.find(p.instance);
      const bool touched = &p == pad || (seen != seen_.end() && (seen->second.held || seen->second.at + kTogetherMs >= press.at));
      if (!touched) continue;
      ++(p.copy ? copies : reals);
      if (p.copy != pad->copy) other = &p;
    }
    if (!other) {
      ++alone_[pad->instance];
      SteamPad* const partner = find(pad->partner);
      if (!partner) return false;
      SteamPad& real = pad->copy ? *partner : *pad;
      SteamPad& copy = pad->copy ? *pad : *partner;
      if (alone_[copy.instance] < kCopyAlone || !alone_[real.instance]) return false;
      apart_.push_back({real.instance, copy.instance});
      real.partner = copy.partner = 0;
      return true;
    }
    if (pad->copy || reals != 1 || copies != 1) return false;
    if (pad->partner == other->instance) {
      if (crossed_real_ == pad->instance || crossed_copy_ == other->instance) crossed_ = 0;
      return false;
    }
    if (!pad->partner && !other->partner) return false;  // two on their own: only the arrival pairs those
    if (crossed_real_ != pad->instance || crossed_copy_ != other->instance) crossed_ = 0;
    crossed_real_ = pad->instance;
    crossed_copy_ = other->instance;
    if (++crossed_ < kCrossed) return false;
    crossed_ = 0;
    SteamPad* const old_copy = find(pad->partner);
    SteamPad* const old_real = find(other->partner);
    pad->partner = other->instance;
    other->partner = pad->instance;
    if (old_copy) old_copy->partner = old_real ? old_real->instance : 0;
    if (old_real) old_real->partner = old_copy ? old_copy->instance : 0;
    std::erase(apart_, std::pair(pad->instance, other->instance));
    for (const SteamPad* p : {pad, other, old_copy, old_real}) {
      if (p) alone_[p->instance] = 0;
    }
    return true;
  }

  std::map<uint32_t, Seen> seen_;
  std::map<uint32_t, int> alone_;  // presses nobody of the other sort had a part in
  std::vector<Press> open_;        // the oldest first
  SteamPairList apart_;
  uint32_t crossed_real_ = 0, crossed_copy_ = 0;
  int crossed_ = 0;
};

// Whether the real controller of a pair has to step in because its copy is dead: connected, but nothing the player does
// arrives in it. Four presses in a row, or a stick or trigger held for a while, on the real one alone; anything from a
// copy ends it at once. Not on the first press: with Steam's overlay open the copy is silent on purpose, and a button
// the player's layout puts on a key or on nothing isn't the game's.
class SteamCopyWatch {
 public:
  static constexpr int kPresses = 4;
  static constexpr uint64_t kHeldMs = 1500;

  // `copy_touched`: any copy of this kind of controller has something pressed. Of all of them, because with two people
  // the pairs may be crossed at first, and one playing alone must not end up on the other's controller too.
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
