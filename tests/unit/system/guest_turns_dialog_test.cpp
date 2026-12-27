/**
 * @file        tests/unit/system/guest_turns_dialog_test.cpp
 * @brief       One player's answer to a window of the console's in two linked copies, without a
 * link
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstdint>
#include <optional>
#include <string>

#include <catch2/catch_test_macros.hpp>
#include <rex/system/guest_turns_dialog.h>

using namespace rex::system;
using Kind = GuestTurnsAnswer::Kind;
using Next = GuestTurnsAskWait::Next;

namespace {

GuestTurnsAnswer Text(std::string text) {
  return {.kind = Kind::kText, .text = std::move(text)};
}

// What the other copy reads of an answer.
std::optional<GuestTurnsAnswer> Sent(const GuestTurnsAnswer& answer) {
  const std::string line = WriteGuestTurnsAnswer(7, answer);
  CHECK(line.find('\n') == std::string::npos);
  const auto read = ReadGuestTurnsAnswer(line);
  if (!read || read->first != 7)
    return std::nullopt;
  return read->second;
}

}  // namespace

TEST_CASE("Guest turns window: every answer arrives as it was", "[system][turns]") {
  for (const GuestTurnsAnswer& answer :
       {GuestTurnsAnswer{}, GuestTurnsAnswer{.kind = Kind::kCancelled},
        GuestTurnsAnswer{.kind = Kind::kButton, .button = 0},
        GuestTurnsAnswer{.kind = Kind::kButton, .button = 3}, Text(""), Text("Rex"),
        Text(" a b\n\t%"), Text("Gr\xC3\xBC\xC3\x9F\x65 \xE2\x82\xAC \xF0\x9F\x90\x89"),
        Text(std::string(4096, 'x'))}) {
    INFO(WriteGuestTurnsAnswer(7, answer).substr(0, 60));
    CHECK(Sent(answer) == answer);
  }
}

TEST_CASE("Guest turns window: a text that is none becomes the default", "[system][turns]") {
  using namespace std::string_literals;
  for (const std::string& text :
       {"a\0b"s, "\xC3"s, "\x80"s, "\xC0\x80"s, "\xE0\x80\x80"s, "\xED\xA0\x80"s,
        "\xF4\x90\x80\x80"s, "\xF8\x88\x80\x80\x80"s, "\xFF"s, std::string(4097, 'x')}) {
    CHECK(Sent(Text(text)) == GuestTurnsAnswer{});
  }
}

TEST_CASE("Guest turns window: nonsense from the other copy", "[system][turns]") {
  // No number: no window's.
  for (const char* line : {"", " ", "7", "x c", "-1 c", "7x c", "9999999999 c", " 7 c"}) {
    INFO(line);
    CHECK_FALSE(ReadGuestTurnsAnswer(line));
  }
  // With one the window still ends, in both copies in the same way.
  for (const char* line : {"7 ", "7 d", "7 x", "7 cc", "7 b", "7 b-1", "7 b9999999999", "7 b1 ",
                           "7 t4", "7 t4G", "7 t4a", "7 t00", "7 tFF", "7 t41 "}) {
    INFO(line);
    const auto read = ReadGuestTurnsAnswer(line);
    REQUIRE(read);
    CHECK(read->first == 7);
    CHECK(read->second == GuestTurnsAnswer{});
  }
  CHECK(ReadGuestTurnsAnswer("7 t" + std::string(2 * 4097, '4'))->second == GuestTurnsAnswer{});
}

TEST_CASE("Guest turns window: who answers", "[system][turns]") {
  CHECK(GuestTurnsAnswerer(0) == 0);
  CHECK(GuestTurnsAnswerer(1) == 1);
  // Nobody's controller, or a player neither copy has: the host.
  for (const uint32_t user : {2u, 3u, 0xFEu, 0xFFu, ~0u})
    CHECK(GuestTurnsAnswerer(user) == 0);
}

TEST_CASE("Guest turns window: a game that draws is only waited for", "[system][turns]") {
  for (const bool here : {false, true}) {
    GuestTurnsAskWait wait(here, 100, 3);
    // 10 frames a second: every third look finds a new one.
    for (uint64_t look = 1; look < 1000; ++look)
      CHECK(wait.Look(100 + look / 3, false) == Next::kWait);
  }
}

TEST_CASE("Guest turns window: a game that stands still gets its frames ended", "[system][turns]") {
  GuestTurnsAskWait wait(true, 100, 3);
  uint64_t frame = 100;
  for (uint32_t i = 1; i < GuestTurnsAskWait::kLooksWithoutFrame; ++i) {
    CHECK(wait.Look(frame, false) == Next::kWait);
  }
  // From here on with every look, though the number goes up by it.
  for (int i = 0; i < 20; ++i) {
    CHECK(wait.Look(frame, false) == Next::kEndFrame);
    ++frame;
  }
  // The game draws again.
  frame += 2;
  CHECK(wait.Look(frame, false) == Next::kWait);
  CHECK(wait.Look(frame, false) == Next::kWait);
}

TEST_CASE("Guest turns window: the link ends while the other player is asked", "[system][turns]") {
  GuestTurnsAskWait wait(false, 100, 3);
  CHECK(wait.Look(101, false) == Next::kWait);
  // An answer from before the end may still have to wait for its frame.
  for (uint64_t frame = 102; frame <= 105; ++frame)
    CHECK(wait.Look(frame, true) == Next::kWait);
  CHECK(wait.Look(106, true) == Next::kShowHere);
  for (uint64_t frame = 107; frame < 200; ++frame)
    CHECK(wait.Look(frame, true) == Next::kWait);
}

TEST_CASE("Guest turns window: the link ends and the game stands still", "[system][turns]") {
  GuestTurnsAskWait wait(false, 100, 3);
  uint64_t frame = 100;
  int looks = 0;
  for (; looks < 100; ++looks) {
    const Next next = wait.Look(frame, true);
    if (next == Next::kShowHere)
      break;
    if (next == Next::kEndFrame)
      ++frame;
  }
  CHECK(frame == 104);
  CHECK(looks < 25);
  // The own player's answer needs frames too.
  CHECK(wait.Look(frame, true) == Next::kEndFrame);
}

TEST_CASE("Guest turns window: the player asked here is not asked again", "[system][turns]") {
  GuestTurnsAskWait wait(true, 100, 3);
  for (uint64_t frame = 101; frame < 200; ++frame)
    CHECK(wait.Look(frame, true) == Next::kWait);
}

TEST_CASE("Guest turns window: both copies do the same at every look", "[system][turns]") {
  // One is asked, the other one waits; the frames come as the game likes, with two long stops.
  GuestTurnsAskWait asked(true, 5, 4), waiting(false, 5, 4);
  uint64_t frame = 5;
  for (int look = 0; look < 500; ++look) {
    const bool stands = (look > 60 && look < 120) || look > 300;
    if (!stands && look % 2)
      ++frame;
    const Next next = asked.Look(frame, false);
    REQUIRE(waiting.Look(frame, false) == next);
    if (next == Next::kEndFrame)
      ++frame;
  }
}
