#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <vector>

#include <rex/input/sdl/steam_pairs.h>

using rex::input::sdl::PairSteamCopies;
using rex::input::sdl::SteamCopyWatch;
using rex::input::sdl::SteamPad;

namespace {

constexpr uint32_t kDualSense = 0x054C0CE6, kXbox = 0x045E0B13;

SteamPad Real(uint32_t instance, uint32_t kind = kDualSense) { return {instance, kind, false, 0}; }
SteamPad Copy(uint32_t instance, uint32_t kind = kDualSense) { return {instance, kind, true, 0}; }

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

TEST_CASE("Losing one side of a pair leaves the other one playing", "[input]") {
  std::vector<SteamPad> pads{Real(1), Copy(2)};
  PairSteamCopies(pads);
  pads.pop_back();  // Steam closed
  PairSteamCopies(pads);
  CHECK(Players(pads) == 1);
  CHECK(pads[0].partner == 0);

  // A crossed pair of two people: the first one's real controller and copy go, the rest finds together.
  pads = {Real(1), Real(2), Copy(4), Copy(3)};
  PairSteamCopies(pads);
  REQUIRE(pads[0].partner == 4);
  pads = {pads[1], pads[2]};
  PairSteamCopies(pads);
  CHECK(Players(pads) == 1);
  CHECK(pads[0].partner == 4);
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
