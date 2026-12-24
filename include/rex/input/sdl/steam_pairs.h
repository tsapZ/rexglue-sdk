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
// Nothing says which real one a copy belongs to, only the model. So a real one and a copy that come within a few seconds of
// each other are taken for one, everything else goes by what the players press (SteamPresses), which also puts a wrong
// guess right: a second person's controller must never disappear behind the first one's.
//
// No SDL in here, so it is unit-tested (tests/unit/input/steam_pairs_test.cpp).

struct SteamPad {
  uint32_t instance = 0;    // SDL's id of the controller, never 0
  uint32_t kind = 0;        // vendor << 16 | product; for a copy those of the real one, 0 unknown
  bool copy = false;        // Steam Input's
  uint32_t partner = 0;     // the instance it is one controller with, 0 for none
  uint64_t arrived_ms = 0;  // when it connected
  bool settled = false;     // something happened since: when it came says nothing any more, only presses pair it
};

// A real one and a copy that come further apart than this can be two people's: Steam hides the one's real controller as it
// should, and it was the copy that dropped out and came back.
inline constexpr uint64_t kSteamCopyApartMs = 5000;

using SteamPairList = std::vector<std::pair<uint32_t, uint32_t>>;  // instances: the real one, the copy

// Ends the pairs whose other half is gone or has become a copy of another model.
inline void EndSteamPairs(std::vector<SteamPad>& pads) {
  const std::vector<SteamPad> before = pads;
  for (SteamPad& pad : pads) {
    if (!pad.partner) continue;
    const auto other =
        std::find_if(before.begin(), before.end(), [&](const SteamPad& p) { return p.instance == pad.partner; });
    const bool there = other != before.end() && other->partner == pad.instance;
    if (there && other->kind == pad.kind) continue;
    pad.partner = 0;
    pad.settled = !(there && pad.copy);  // the copy of another model is a new one, from `arrived_ms` on
  }
}

// A controller of this kind went. Nothing is paired now, and what is left over of its kind doesn't go by the time any more:
// the copy of the one that went is still there for a moment, and must not find another person's controller.
inline void SteamPadGone(std::vector<SteamPad>& pads, uint32_t kind) {
  EndSteamPairs(pads);
  for (SteamPad& pad : pads) pad.settled |= pad.kind == kind && !pad.partner;
}

// A controller came, or Steam's data for one. Pairs real controllers with copies of the same kind that came at about the
// same time, each with the nearest. Pairs stay as they are while both are connected. A copy can come a few seconds after
// the real one, so nothing is paired while fewer copies than real ones are left over: nobody could tell whose copy it is.
// `apart`: never one controller (SteamPresses).
inline void PairSteamCopies(std::vector<SteamPad>& pads, const SteamPairList& apart = {}) {
  EndSteamPairs(pads);
  const auto free = [&](uint32_t kind, bool copy) {
    return std::count_if(pads.begin(), pads.end(),
                         [&](const SteamPad& p) { return p.kind == kind && p.copy == copy && !p.partner; });
  };
  for (size_t i = 0; i < pads.size(); ++i) {
    const uint32_t kind = pads[i].kind;
    if (!pads[i].copy || pads[i].partner || !kind || free(kind, true) < free(kind, false)) continue;
    for (SteamPad& real : pads) {
      if (real.copy || real.partner || real.settled || real.kind != kind) continue;
      SteamPad* best = nullptr;
      const auto between = [&](const SteamPad& copy) {
        return copy.arrived_ms > real.arrived_ms ? copy.arrived_ms - real.arrived_ms : real.arrived_ms - copy.arrived_ms;
      };
      for (SteamPad& copy : pads) {
        if (!copy.copy || copy.partner || copy.settled || copy.kind != kind) continue;
        if (between(copy) > kSteamCopyApartMs) continue;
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
//   - A real one and a copy without a partner each, pressed and let go together kTaps times in a row, and the copy never
//     alone: they are one. Stricter than the others, because one of two people would lose the controller: mashing
//     doesn't count, two who do it at once meet all the time.
class SteamPresses {
 public:
  static constexpr uint64_t kTogetherMs = 150;  // around a press: the other one has to show up in it
  static constexpr int kCopyAlone = 2;
  static constexpr int kCrossed = 3;
  static constexpr int kTaps = 3;
  static constexpr uint64_t kQuietMs = 300;                  // no other press this long before one that counts
  static constexpr uint64_t kAheadMs = 20, kBehindMs = 60;  // a copy's press against the real one's, seen by the game's reads

  // Controller `instance` did something at `now`; `held`: something on it is still held. Any button or finger counts, also
  // one that isn't the game's. `pressed`: one of the game's buttons just went down.
  void Touch(uint32_t instance, bool held, bool pressed, uint64_t now) {
    Seen& seen = seen_[instance];
    seen.at = now;
    seen.held = held;
    if (pressed) {
      open_.push_back({instance, now});
      taps_.push_back({instance, now});
    }
  }
  // One of the game's buttons went up.
  void Release(uint32_t instance, uint64_t now) {
    for (Tap& tap : taps_) {
      if (tap.instance == instance && !tap.up) tap.up = now;
    }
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
    for (size_t i = 0; i < taps_.size(); ++i) {
      if (taps_[i].seen || !taps_[i].up || now < taps_[i].up + kAheadMs + kBehindMs) continue;
      taps_[i].seen = true;
      changed = LookAtTap(pads, taps_[i]) || changed;
    }
    // Kept a little longer than they are needed, for the other one's tap.
    std::erase_if(taps_, [now](const Tap& t) { return t.seen && now >= t.up + 1000; });
    return changed;
  }
  bool Waiting() const {
    return !open_.empty() || std::any_of(taps_.begin(), taps_.end(), [](const Tap& t) { return t.up && !t.seen; });
  }
  const SteamPairList& apart() const { return apart_; }

  // The two are a pair from now on: what each did before doesn't count.
  void Paired(uint32_t real, uint32_t copy) {
    alone_[real] = alone_[copy] = 0;
    ForgetTaps(real);
    ForgetTaps(copy);
  }
  // A controller is gone; its number is never used again.
  void Forget(uint32_t instance) {
    seen_.erase(instance);
    alone_.erase(instance);
    std::erase_if(open_, [&](const Press& p) { return p.instance == instance; });
    std::erase_if(apart_, [&](const auto& p) { return p.first == instance || p.second == instance; });
    std::erase_if(taps_, [&](const Tap& t) { return t.instance == instance; });
    ForgetTaps(instance);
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
  struct Tap {
    uint32_t instance = 0;
    uint64_t down = 0, up = 0;  // up: 0 while it is held
    bool seen = false;
  };

  void ForgetTaps(uint32_t instance) {
    std::erase_if(together_, [&](const auto& t) { return t.first.first == instance || t.first.second == instance; });
  }
  bool IsApart(uint32_t real, uint32_t copy) const {
    return std::find(apart_.begin(), apart_.end(), std::pair(real, copy)) != apart_.end();
  }

  // Two that have no partner yet: are they always pressed and let go together?
  bool LookAtTap(std::vector<SteamPad>& pads, const Tap& tap) {
    const auto find = [&](uint32_t instance) -> SteamPad* {
      const auto it = std::find_if(pads.begin(), pads.end(), [&](const SteamPad& p) { return p.instance == instance; });
      return it == pads.end() ? nullptr : &*it;
    };
    const auto follows = [](uint64_t real, uint64_t copy) { return copy + kAheadMs >= real && copy <= real + kBehindMs; };
    // The one of the other sort with the same tap; null when there is none or more than one.
    const auto same = [&](const SteamPad& pad, const Tap& own) -> SteamPad* {
      SteamPad* found = nullptr;
      for (const Tap& t : taps_) {
        SteamPad* const p = find(t.instance);
        if (!p || p->copy == pad.copy || p->kind != pad.kind || !t.up) continue;
        const Tap& real = pad.copy ? t : own;
        const Tap& copy = pad.copy ? own : t;
        if (!follows(real.down, copy.down) || !follows(real.up, copy.up)) continue;
        if (found && found != p) return nullptr;
        found = p;
      }
      return found;
    };
    SteamPad* const pad = find(tap.instance);
    if (!pad || !pad->kind || pad->partner) return false;
    SteamPad* const other = same(*pad, tap);
    if (!other || other->partner) {
      ForgetTaps(pad->instance);
      return false;
    }
    if (pad->copy) return false;  // counted with the real one's tap
    for (const Tap& t : taps_) {
      if ((t.instance == pad->instance || t.instance == other->instance) && t.down + kAheadMs < tap.down &&
          t.down + kQuietMs > tap.down) {
        return false;
      }
    }
    int& times = together_[{pad->instance, other->instance}];
    if (++times < kTaps || IsApart(pad->instance, other->instance) || alone_[other->instance] >= kCopyAlone) return false;
    pad->partner = other->instance;
    other->partner = pad->instance;
    ForgetTaps(pad->instance);
    ForgetTaps(other->instance);
    alone_[pad->instance] = alone_[other->instance] = 0;
    return true;
  }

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
      real.settled = copy.settled = true;
      return true;
    }
    if (pad->copy || reals != 1 || copies != 1) return false;
    if (pad->partner == other->instance) {
      if (crossed_real_ == pad->instance || crossed_copy_ == other->instance) crossed_ = 0;
      return false;
    }
    if (!pad->partner && !other->partner) return false;  // two on their own: LookAtTap
    if (crossed_real_ != pad->instance || crossed_copy_ != other->instance) crossed_ = 0;
    crossed_real_ = pad->instance;
    crossed_copy_ = other->instance;
    if (++crossed_ < kCrossed) return false;
    crossed_ = 0;
    SteamPad* const old_copy = find(pad->partner);
    SteamPad* const old_real = find(other->partner);
    pad->partner = other->instance;
    other->partner = pad->instance;
    const bool rest = old_copy && old_real && !IsApart(old_real->instance, old_copy->instance);
    if (old_copy) old_copy->partner = rest ? old_real->instance : 0;
    if (old_real) old_real->partner = rest ? old_copy->instance : 0;
    for (SteamPad* p : {pad, other, old_copy, old_real}) {
      if (p) p->settled = true;
    }
    std::erase(apart_, std::pair(pad->instance, other->instance));
    for (const SteamPad* p : {pad, other, old_copy, old_real}) {
      if (p) alone_[p->instance] = 0;
    }
    return true;
  }

  std::map<uint32_t, Seen> seen_;
  std::map<uint32_t, int> alone_;  // presses nobody of the other sort had a part in
  std::vector<Press> open_;        // the oldest first
  std::vector<Tap> taps_;          // the oldest first
  std::map<std::pair<uint32_t, uint32_t>, int> together_;  // the real one, the copy: taps together in a row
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
