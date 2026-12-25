#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include <rex/input/sdl/steam_pairs.h>

using rex::input::sdl::PairSteamCopies;
using rex::input::sdl::SteamCopyWatch;
using rex::input::sdl::SteamPad;
using rex::input::sdl::SteamPadGone;
using rex::input::sdl::SteamPresses;

namespace {

constexpr uint32_t kDualSense = 0x054C0CE6, kXbox = 0x045E0B13;

SteamPad Real(uint32_t instance, uint32_t kind = kDualSense, uint64_t at = 0) { return {instance, kind, false, 0, at}; }
SteamPad Copy(uint32_t instance, uint32_t kind = kDualSense, uint64_t at = 0) { return {instance, kind, true, 0, at}; }

// The driver's part: pads come, are pressed, and the pairs are settled.
struct Room {
  std::vector<SteamPad> pads;
  SteamPresses presses;
  uint64_t now = 10000;

  void Pair() {
    const std::vector<SteamPad> before = pads;
    PairSteamCopies(pads, presses.apart());
    for (size_t i = 0; i < pads.size(); ++i) {
      if (!pads[i].copy && pads[i].partner && pads[i].partner != before[i].partner) {
        presses.Paired(pads[i].instance, pads[i].partner);
      }
    }
  }
  void Come(SteamPad pad) {
    pad.arrived_ms = now;
    pads.push_back(pad);
    Pair();
  }
  void Go(uint32_t id) {
    uint32_t kind = 0;
    for (const SteamPad& pad : pads) {
      if (pad.instance == id) kind = pad.kind;
    }
    std::erase_if(pads, [id](const SteamPad& pad) { return pad.instance == id; });
    presses.Forget(id);
    SteamPadGone(pads, kind);
  }
  void Settle() {
    const std::vector<SteamPad> before = pads;
    if (!presses.Settle(pads, now)) return;
    for (size_t i = 0; i < pads.size(); ++i) {
      if (!pads[i].copy && pads[i].partner && pads[i].partner != before[i].partner) {
        presses.Paired(pads[i].instance, pads[i].partner);
      }
    }
  }
  void Down(uint32_t id) { presses.Touch(id, true, true, now); }
  void Up(uint32_t id) {
    presses.Touch(id, false, false, now);
    presses.Release(id, now);
  }
  void Wait(uint64_t ms) {
    for (uint64_t i = 0; i < ms; i += 5) {
      now += 5;
      Settle();
    }
  }
  // All of them pressed for 80 ms, one after the other 5 ms apart; then nothing for `rest`.
  void Press(const std::vector<uint32_t>& ids, uint64_t rest = 400) {
    for (const uint32_t id : ids) {
      now += 5;
      Down(id);
    }
    Settle();
    now += 80;
    for (const uint32_t id : ids) {
      now += 5;
      Up(id);
    }
    Settle();
    now += rest;
    Settle();
  }
  uint32_t PartnerOf(uint32_t id) const {
    for (const SteamPad& pad : pads) {
      if (pad.instance == id) return pad.partner;
    }
    return 0;
  }
};

// How many controllers the game gets.
size_t Players(const std::vector<SteamPad>& pads) {
  size_t paired = 0;
  for (const SteamPad& pad : pads) paired += pad.partner != 0;
  return pads.size() - paired / 2;
}

}  // namespace

TEST_CASE("One controller and Steam's copy of it are one, whichever comes first", "[input]") {
  std::vector<SteamPad> pads{Real(1), Copy(2)};
  PairSteamCopies(pads);
  CHECK(Players(pads) == 1);
  CHECK(pads[0].partner == 2);
  CHECK(pads[1].partner == 1);

  pads = {Copy(1), Real(2)};
  PairSteamCopies(pads);
  CHECK(Players(pads) == 1);
}

TEST_CASE("Without a copy, or without the real one, nothing is paired", "[input]") {
  std::vector<SteamPad> pads{Real(1), Real(2)};  // two people, no Steam
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);

  pads = {Copy(1), Copy(2)};  // Steam hides the real ones (a Steam Deck, and as it should be)
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);

  pads = {Real(1, kXbox), Copy(2)};  // two different controllers
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);

  pads = {Real(1, 0), Copy(2, 0)};  // Steam's file not read yet
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);
}

TEST_CASE("Two people with two copies are two players", "[input]") {
  for (const auto& start : std::vector<std::vector<SteamPad>>{{Real(1), Real(2), Copy(3), Copy(4)},
                                                              {Real(1), Copy(2), Real(3), Copy(4)},
                                                              {Copy(1), Copy(2), Real(3), Real(4)}}) {
    std::vector<SteamPad> pads = start;
    PairSteamCopies(pads);
    CHECK(Players(pads) == 2);
    for (const SteamPad& pad : pads) CHECK(pad.partner != 0);
  }
}

TEST_CASE("A copy that comes later never takes the second player's controller away", "[input]") {
  std::vector<SteamPad> pads{Real(1), Copy(2)};
  PairSteamCopies(pads);
  pads.push_back(Real(3));  // the second person turns theirs on
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);
  CHECK(pads[2].partner == 0);
  pads.push_back(Copy(4));  // Steam's copy, seconds later
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);
  CHECK(pads[0].partner == 2);
  CHECK(pads[2].partner == 4);

  // Both real ones there first, the copies one after the other: nobody is taken out in between.
  pads = {Real(1), Real(2), Copy(3)};
  PairSteamCopies(pads);
  CHECK(pads[0].partner == 0);
  CHECK(pads[1].partner == 0);
  pads.push_back(Copy(4));
  PairSteamCopies(pads);
  CHECK(Players(pads) == 2);
}

TEST_CASE("Somebody else's controller long after a copy is not paired with it", "[input]") {
  // The first person's real controller is hidden by Steam as it should be; the second one's isn't.
  Room room;
  room.Come(Copy(1));
  room.now += 60000;
  room.Come(Real(2));
  CHECK(Players(room.pads) == 2);
  // Its own copy may still follow.
  room.now += 2000;
  room.Come(Copy(3));
  CHECK(room.PartnerOf(2) == 3);
  CHECK(room.PartnerOf(1) == 0);
  CHECK(Players(room.pads) == 2);
}

TEST_CASE("Two people's controllers that were paired come apart as soon as each was pressed alone", "[input]") {
  // Both there when the game starts: nothing tells them from a controller and its copy, until they are pressed.
  for (const bool copy_first : {false, true}) {
    Room room;
    if (copy_first) room.Come(Copy(1));
    room.Come(Real(2));
    if (!copy_first) room.Come(Copy(1));
    REQUIRE(Players(room.pads) == 1);
    for (int i = 0; i < 10; ++i) room.Press({1});  // the first person alone
    CHECK(Players(room.pads) == 1);
    room.Press({2});  // the second one's first press
    CHECK(Players(room.pads) == 2);
    for (int i = 0; i < 20; ++i) room.Press({1, 2});  // and from now on for good, whatever they press together
    CHECK(Players(room.pads) == 2);
    room.Come(Copy(3));  // the second one's own copy, later
    CHECK(room.PartnerOf(2) == 0);
    for (int i = 0; i < 3; ++i) room.Press({2, 3});
    CHECK(room.PartnerOf(2) == 3);
    CHECK(room.PartnerOf(1) == 0);
  }
}

TEST_CASE("One controller and its copy stay one, whatever the layout in Steam does", "[input]") {
  Room room;
  room.Come(Real(1));
  room.now += 3000;
  room.Press({1});  // the real one played alone before the copy came
  room.Press({1});
  room.Come(Copy(2));
  REQUIRE(Players(room.pads) == 1);
  for (int i = 0; i < 30; ++i) {
    room.Press({1, 2});
    room.Press({1});  // a button without a job, Steam's overlay
    room.Press({2, 1});
  }
  room.presses.Touch(1, true, false, room.now);  // held on the real one: the copy fires on and on
  for (int i = 0; i < 10; ++i) room.Press({2});
  room.presses.Rest(1, room.now);
  room.now += 1000;
  room.Press({2});  // a press Steam held back, once
  room.Press({1});
  CHECK(Players(room.pads) == 1);
}

TEST_CASE("Crossed pairs of two people are put right by their presses", "[input]") {
  Room room;
  room.Come(Real(1));
  room.Come(Real(2));
  room.now += 1000;
  room.Come(Copy(4));  // the second one's copy first
  room.now += 200;
  room.Come(Copy(3));
  REQUIRE(room.PartnerOf(1) == 4);  // crossed
  REQUIRE(room.PartnerOf(2) == 3);
  // Both mash at once: nothing is concluded, nobody is taken out.
  for (int i = 0; i < 20; ++i) room.Press({1, 2, 3, 4}, 60);
  CHECK(Players(room.pads) == 2);
  room.now += 1000;
  for (int i = 0; i < 3; ++i) room.Press({1, 3});
  CHECK(room.PartnerOf(1) == 3);
  CHECK(room.PartnerOf(2) == 4);
  for (int i = 0; i < 50; ++i) {
    room.Press({2, 4});
    room.Press({1, 3});
    room.Press({1, 3, 2, 4}, 30);
  }
  CHECK(room.PartnerOf(1) == 3);
  CHECK(room.PartnerOf(2) == 4);
}

TEST_CASE("A copy without a real one doesn't take somebody else's", "[input]") {
  // The first person's real one is hidden, the second one has both, and all came at once: 2 is the second one's.
  Room room;
  room.Come(Copy(1));
  room.Come(Real(2));
  room.Come(Copy(3));
  CHECK(Players(room.pads) == 2);
  for (int i = 0; i < 4; ++i) room.Press({2, 3});
  CHECK(room.PartnerOf(2) == 3);
  CHECK(room.PartnerOf(1) == 0);
  for (int i = 0; i < 10; ++i) {
    room.Press({1});
    room.Press({2, 3});
  }
  CHECK(room.PartnerOf(2) == 3);
  CHECK(Players(room.pads) == 2);
}

TEST_CASE("Losing one side of a pair leaves the other one playing", "[input]") {
  std::vector<SteamPad> pads{Real(1), Copy(2)};
  PairSteamCopies(pads);
  pads.pop_back();  // Steam closed
  PairSteamCopies(pads);
  CHECK(Players(pads) == 1);
  CHECK(pads[0].partner == 0);

  // A crossed pair of two people: the first one's real controller and copy go, the rest finds together by the presses.
  Room room;
  for (const SteamPad& pad : {Real(1), Real(2), Copy(4), Copy(3)}) room.Come(pad);
  REQUIRE(room.PartnerOf(1) == 4);
  room.Go(1);
  room.Go(3);
  CHECK(room.PartnerOf(2) == 0);
  for (int i = 0; i < 3; ++i) room.Press({2, 4});
  CHECK(room.PartnerOf(2) == 4);
}

TEST_CASE("A copy that comes back is not paired with somebody else's controller", "[input]") {
  // The first person's real controller is hidden by Steam, the second one's isn't.
  Room room;
  room.Come(Copy(1));
  room.now += 60000;
  room.Come(Real(2));
  room.now += 60000;
  for (uint32_t back = 3; back < 6; ++back) {
    room.Go(back == 3 ? 1 : back - 1);  // the first one's drops out for ten seconds
    room.now += 10000;
    room.Come(Copy(back));
    CHECK(room.PartnerOf(back) == 0);
    CHECK(Players(room.pads) == 2);
    for (int i = 0; i < 10; ++i) {
      room.Press({back});
      room.Press({2});
    }
    CHECK(Players(room.pads) == 2);
  }
  // The other way round: the second one's real controller drops out.
  room.Go(2);
  room.now += 10000;
  room.Come(Real(9));
  CHECK(room.PartnerOf(9) == 0);
}

TEST_CASE("Nothing is paired because a controller went", "[input]") {
  // The first person's real controller goes a moment before its copy, the second one's has no copy.
  Room room;
  room.Come(Real(1));
  room.Come(Copy(2));
  room.Come(Real(3));
  REQUIRE(room.PartnerOf(1) == 2);
  room.Go(1);
  CHECK(room.PartnerOf(2) == 0);
  CHECK(room.PartnerOf(3) == 0);
  // Nor when something else comes after that.
  room.Come(Real(4, kXbox));
  CHECK(room.PartnerOf(3) == 0);
  room.Go(2);
  room.now += 10000;
  room.Come(Real(5));
  room.Come(Copy(6));
  CHECK(room.PartnerOf(3) == 0);
  CHECK(Players(room.pads) == 4);  // the first one's two find each other by the presses
  for (int i = 0; i < 3; ++i) room.Press({5, 6});
  CHECK(room.PartnerOf(5) == 6);
  CHECK(room.PartnerOf(3) == 0);
  CHECK(Players(room.pads) == 3);

  // Two real ones and a copy nobody can place: one real one goes, the other isn't given the copy.
  Room other;
  other.Come(Real(1));
  other.Come(Real(2));
  other.Come(Copy(3));
  other.Go(1);
  CHECK(other.PartnerOf(2) == 0);
}

TEST_CASE("Far apart in time, a controller and its copy are paired by three presses together", "[input]") {
  for (const bool copy_first : {false, true}) {
    Room room;
    room.Come(copy_first ? Copy(1) : Real(1));
    room.now += 60000;
    room.Come(copy_first ? Real(2) : Copy(2));  // Steam started later, or the real one back while the copy stayed
    CHECK(Players(room.pads) == 2);
    const uint32_t real = copy_first ? 2 : 1, copy = copy_first ? 1 : 2;
    room.Press({real, copy});
    room.Press({real, copy});
    CHECK(Players(room.pads) == 2);
    room.Press({real, copy});
    CHECK(room.PartnerOf(real) == copy);
    for (int i = 0; i < 10; ++i) room.Press({real, copy});
    CHECK(Players(room.pads) == 1);
  }
}

TEST_CASE("Two people pressing at the same time are not paired", "[input]") {
  // Only the first one's copy and the second one's real controller are there.
  const auto start = [](Room& room) {
    room.Come(Real(1));
    room.now += 60000;
    room.Come(Copy(2));
  };
  {
    Room room;  // each has played alone before: never, whatever they press together from then on
    start(room);
    room.Press({2});
    room.Press({2});
    for (int i = 0; i < 100; ++i) room.Press({1, 2}, 60);
    CHECK(Players(room.pads) == 2);
  }
  {
    Room room;  // twice at the same moment by chance, then each for themselves, over and over
    start(room);
    for (int i = 0; i < 20; ++i) {
      room.Press({1, 2});
      room.Press({1, 2});
      room.Press({1});
    }
    CHECK(Players(room.pads) == 2);
  }
  {
    Room room;  // pressed at the same moment, but let go at different ones
    start(room);
    for (int i = 0; i < 20; ++i) {
      room.Down(1);
      room.Wait(10);
      room.Down(2);
      room.Wait(80);
      room.Up(1);
      room.Wait(100);
      room.Up(2);
      room.Wait(200);
    }
    CHECK(Players(room.pads) == 2);
  }
  {
    Room room;  // both mash, 5 and 6 times a second
    start(room);
    for (uint64_t ms = 0; ms < 60000; ms += 5) {
      if (ms % 200 == 0) room.Down(1);
      if (ms % 200 == 80) room.Up(1);
      if (ms % 165 == 0) room.Down(2);
      if (ms % 165 == 70) room.Up(2);
      room.Wait(5);
    }
    CHECK(Players(room.pads) == 2);
  }
}

TEST_CASE("A copy that becomes another model leaves its pair", "[input]") {
  Room room;
  room.Come(Real(1));
  room.Come(Copy(2));
  REQUIRE(room.PartnerOf(1) == 2);
  room.now += 60000;
  room.pads[1].kind = kXbox;  // Steam gives the slot to another person's controller
  room.pads[1].arrived_ms = room.now;
  room.Pair();
  CHECK(room.PartnerOf(1) == 0);
  CHECK(room.PartnerOf(2) == 0);
  room.now += 1000;
  room.Come(Real(3, kXbox));  // and that one isn't hidden
  CHECK(room.PartnerOf(3) == 2);
  CHECK(Players(room.pads) == 2);
}

TEST_CASE("The real controller steps in only for a copy that is dead", "[input]") {
  SteamCopyWatch watch;
  uint64_t now = 1000;
  const auto press = [&](bool copy) {
    const bool down = watch.RealFeeds(false, 0x1000, false, now += 5);  // the real one is a moment earlier
    if (copy) watch.RealFeeds(true, 0x1000, false, now += 5);
    watch.RealFeeds(copy, 0x1000, false, now += 50);
    watch.RealFeeds(false, 0, false, now += 50);
    return down;
  };
  for (int i = 0; i < 50; ++i) CHECK_FALSE(press(true));  // all is well
  CHECK_FALSE(press(false));
  CHECK_FALSE(press(false));
  CHECK_FALSE(press(false));
  CHECK(press(false));  // the fourth in a row nothing came of
  CHECK(watch.feeds());
  press(true);  // the copy is back
  CHECK_FALSE(watch.feeds());

  // A stick held.
  CHECK_FALSE(watch.RealFeeds(false, 0, true, now));
  CHECK_FALSE(watch.RealFeeds(false, 0, true, now + 1400));
  CHECK(watch.RealFeeds(false, 0, true, now + 1500));
  CHECK_FALSE(watch.RealFeeds(true, 0, true, now + 1510));
  CHECK_FALSE(watch.RealFeeds(false, 0, false, now + 1520));
  CHECK_FALSE(watch.RealFeeds(false, 0, true, now + 9000));  // a new push starts the time again
}
