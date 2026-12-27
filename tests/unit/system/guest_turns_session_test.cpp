/**
 * @file        tests/unit/system/guest_turns_session_test.cpp
 * @brief       How two linked copies of a game agree on one set of settings, without a socket
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <condition_variable>
#include <deque>
#include <map>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <rex/system/guest_turns_session.h>

using namespace rex::system;
using Why = GuestTurnsRefusal::Why;

namespace {

// One direction of a connection.
class Pipe {
 public:
  void Send(const std::string& line) {
    std::lock_guard lock(mutex_);
    lines_.push_back(line);
    sent_.push_back(line);
    came_.notify_all();
  }
  void Close() {
    std::lock_guard lock(mutex_);
    closed_ = true;
    came_.notify_all();
  }
  std::optional<std::string> Receive() {
    std::unique_lock lock(mutex_);
    came_.wait(lock, [this] { return closed_ || !lines_.empty(); });
    if (lines_.empty()) return std::nullopt;
    std::string line = lines_.front();
    lines_.pop_front();
    return line;
  }
  const std::vector<std::string>& sent() const { return sent_; }

 private:
  std::mutex mutex_;
  std::condition_variable came_;
  std::deque<std::string> lines_;
  std::vector<std::string> sent_;
  bool closed_ = false;
};

struct Copy {
  GuestTurnsSession session;
  std::map<std::string, std::string> held;
  std::string refuses;  // a setting this copy doesn't take the value of
  GuestTurnsRefusal result;

  void Run(bool host, Pipe& out, Pipe& in) {
    const GuestTurnsLine line{[&out](const std::string& text) { out.Send(text); },
                              [&in] { return in.Receive(); }};
    result = AgreeOverLine(host, session, line, [this](const GuestTurnsSetting& s) {
      if (s.name == refuses) return false;
      held[s.name] = s.value + (s.chosen ? " c" : " d");
      return true;
    });
    out.Close();
  }
};

void RunBoth(Copy& host, Copy& guest) {
  Pipe to_guest, to_host;
  std::thread other([&] { guest.Run(false, to_host, to_guest); });
  host.Run(true, to_guest, to_host);
  other.join();
}

GuestTurnsSession Session(std::string language, std::string cheat) {
  return {{{"game", "A Game"}, {"disc", "00112233"}},
          {{"language", true, std::move(language)}, {"cheat_a", false, std::move(cheat)}},
          {{"free_camera", true, "false"}}};
}

// A copy against lines made up here.
GuestTurnsRefusal Against(bool host, const std::vector<std::string>& lines) {
  Pipe out, in;
  for (const std::string& line : lines) in.Send(line);
  in.Close();
  Copy copy;
  copy.session = Session("english", "false");
  copy.Run(host, out, in);
  return copy.result;
}

Copy With(GuestTurnsSession session) {
  Copy copy;
  copy.session = std::move(session);
  return copy;
}

}  // namespace

TEST_CASE("Guest turns session: both copies hold the host's settings", "[system][turns]") {
  Copy host = With(Session("english", "false")), guest = With(Session("german", "true"));
  RunBoth(host, guest);
  CHECK_FALSE(bool(host.result));
  CHECK_FALSE(bool(guest.result));
  CHECK(guest.held == host.held);
  CHECK(guest.held["language"] == "english c");
  CHECK(guest.held["cheat_a"] == "false d");
  CHECK(guest.held["free_camera"] == "false c");
}

TEST_CASE("Guest turns session: what one PC can't do is left out in both", "[system][turns]") {
  const auto session = [](bool can) {
    GuestTurnsSession s = Session("english", "false");
    s.settings.push_back({"scene_size", false, "1280x720"});
    s.needs.push_back({"large_scene", can, {{"scene_size", true, ""}, {"edram_tile_count", true, "2048"}}});
    return s;
  };
  for (const bool host_can : {false, true}) {
    for (const bool guest_can : {false, true}) {
      Copy host = With(session(host_can)), guest = With(session(guest_can));
      RunBoth(host, guest);
      CHECK_FALSE(bool(host.result));
      CHECK_FALSE(bool(guest.result));
      CHECK(guest.held == host.held);
      const bool both = host_can && guest_can;
      CHECK(guest.held["scene_size"] == (both ? "1280x720 d" : " c"));
      CHECK(guest.held.count("edram_tile_count") == (both ? 0 : 1));
    }
  }
  // Another list: another version of the game.
  Copy host = With(session(true)), guest = With(Session("english", "false"));
  guest.session.settings = host.session.settings;
  RunBoth(host, guest);
  CHECK(host.result.why == Why::kProtocol);
  CHECK(guest.result.why == Why::kProtocol);
  // A value this copy doesn't take.
  Copy odd = With(session(false)), other = With(session(true));
  other.refuses = "edram_tile_count";
  RunBoth(odd, other);
  CHECK(odd.result.why == Why::kSetting);
  CHECK(other.result.name == "edram_tile_count");
}

TEST_CASE("Guest turns session: any text survives as a value", "[system][turns]") {
  const std::string odd = "a b%=\n\t\x01 \xC3\xA4";
  Copy host = With(Session(odd, "")), guest = With(Session("german", "true"));
  RunBoth(host, guest);
  CHECK_FALSE(bool(guest.result));
  CHECK(guest.held["language"] == odd + " c");
  CHECK(guest.held["cheat_a"] == " d");
}

TEST_CASE("Guest turns session: another fact ends it in both", "[system][turns]") {
  Copy host = With(Session("english", "false")), guest = With(Session("english", "false"));
  guest.session.facts[1].second = "44556677";
  RunBoth(host, guest);
  CHECK(host.result.why == Why::kFact);
  CHECK(host.result.name == "disc");
  CHECK(host.result.here == "00112233");
  CHECK(host.result.there == "44556677");
  CHECK(guest.result.why == Why::kFact);
  CHECK(guest.result.there == "00112233");
  CHECK(guest.held.empty());
}

TEST_CASE("Guest turns session: a setting only one of them has", "[system][turns]") {
  Copy host = With(Session("english", "false")), guest = With(Session("english", "false"));
  host.session.settings.push_back({"cheat_new", false, "false"});
  RunBoth(host, guest);
  CHECK(host.result.why == Why::kSetting);
  CHECK(host.result.name == "cheat_new");
  CHECK(guest.result.why == Why::kSetting);
  CHECK(guest.result.name == "cheat_new");
  CHECK(guest.held.empty());
}

TEST_CASE("Guest turns session: a value only one of them takes", "[system][turns]") {
  Copy host = With(Session("english", "false")), guest = With(Session("english", "false"));
  guest.refuses = "language";
  RunBoth(host, guest);
  CHECK(guest.result.why == Why::kSetting);
  CHECK(guest.result.name == "language");
  CHECK(host.result.why == Why::kSetting);
  CHECK(host.result.name == "language");
}

TEST_CASE("Guest turns session: the other copy leaves or talks nonsense", "[system][turns]") {
  CHECK(Against(false, {}).why == Why::kGone);
  CHECK(Against(false, {"SESSION 2", "f game =A%20Game"}).why == Why::kGone);
  CHECK(Against(false, {"SESSION 2", ".", "ok"}).why == Why::kProtocol);
  const std::string game = "f game =A%20Game", disc = "f disc =00112233";
  const std::string language = "s language c =english", cheat = "s cheat_a d =false";
  CHECK_FALSE(bool(Against(false, {"SESSION 2", game, disc, language, cheat, ".", "ok"})));
  CHECK(Against(false, {"SESSION 2", game, disc, language, cheat, "."}).why == Why::kGone);
  CHECK(Against(false, {"SESSION 2", game, disc, language, cheat, ".", "what"}).why ==
        Why::kProtocol);
  // Not a setting's name, a broken value, a zero byte, no value.
  for (const char* bad : {"s ../x c =1", "s cheat_a c =%4", "s cheat_a c =%G1", "s cheat_a c =%00",
                          "s cheat_a c 1", "s cheat_a", "x", ""}) {
    INFO(bad);
    CHECK(Against(false, {"SESSION 2", game, disc, language, bad, ".", "ok"}).why ==
          Why::kProtocol);
  }
  // Twice the same one.
  CHECK(Against(false, {"SESSION 2", game, disc, language, language, cheat, ".", "ok"}).why ==
        Why::kSetting);
  CHECK(Against(false, std::vector<std::string>(5000, "SESSION 2")).why == Why::kProtocol);
  // The guest has no say in the values.
  CHECK(Against(true, {"SESSION 2", game, disc, language, cheat, ".", "ok"}).why == Why::kProtocol);
  CHECK_FALSE(bool(Against(true, {"SESSION 2", game, disc, "s language", "s cheat_a", ".", "ok"})));
}

TEST_CASE("Guest turns session: the guest's values are not sent", "[system][turns]") {
  Copy guest = With(Session("german", "true"));
  Pipe out, in;
  in.Close();
  guest.Run(false, out, in);
  CHECK_FALSE(out.sent().empty());
  for (const std::string& line : out.sent()) CHECK(line.find("german") == std::string::npos);
}

TEST_CASE("Guest turns session: the settings compared once more", "[system][turns]") {
  const std::vector<GuestTurnsSetting> here = {{"a", true, "x y"}, {"b", false, ""}};
  CHECK_FALSE(bool(CompareGuestTurnsState(here, WriteGuestTurnsState(here))));
  auto there = here;
  there[1].value = "2";
  const GuestTurnsRefusal refusal = CompareGuestTurnsState(here, WriteGuestTurnsState(there));
  CHECK(refusal.why == Why::kSetting);
  CHECK(refusal.name == "b");
  CHECK(refusal.there == "2");
  CHECK(CompareGuestTurnsState(here, "a=x").why == Why::kProtocol);
  CHECK(CompareGuestTurnsState(here, "a=x%20y c=").why == Why::kProtocol);
  CHECK(CompareGuestTurnsState(here, "").why == Why::kProtocol);
}

TEST_CASE("guest turns: bytes for both copies come over the line as they were", "[guest_turns]") {
  GuestTurnsBytes other;
  REQUIRE(!other.Next());
  for (const size_t size : {size_t(0), size_t(1), size_t(2), size_t(3), size_t(48 * 1024),
                            size_t(48 * 1024 + 1), size_t(230000), kMostSharedBytes}) {
    std::vector<uint8_t> data(size);
    for (size_t i = 0; i < size; ++i) data[i] = uint8_t(i * 7 + i / 251);
    const std::vector<std::string> lines = WriteGuestTurnsBytes(data);
    REQUIRE(lines.size() == (size ? (size + 48 * 1024 - 1) / (48 * 1024) : 1));
    for (size_t i = 0; i < lines.size(); ++i) {
      REQUIRE(!other.Next());
      REQUIRE(lines[i].size() < 100 * 1024);
      REQUIRE(lines[i].find('\n') == std::string::npos);
      REQUIRE(other.Take(lines[i]));
    }
    const std::optional<std::vector<uint8_t>> came = other.Next();
    REQUIRE(came);
    REQUIRE(*came == data);
  }
}

TEST_CASE("guest turns: bytes that make no sense are refused", "[guest_turns]") {
  for (const char* line : {"", "B", "B ", "B 0", "B x AAAA", "B 0 A", "B 0 AA=A", "B 99999 AAAA",
                           "B 9999 AAAA", "D 0 AAAA"}) {
    GuestTurnsBytes other;
    INFO(line);
    REQUIRE(!other.Take(line));
  }
  // A line is missing.
  GuestTurnsBytes other;
  REQUIRE(other.Take("B 2 AAAA"));
  REQUIRE(!other.Take("B 0 AAAA"));
  // Nobody asks for them.
  GuestTurnsBytes waiting;
  int taken = 0;
  while (taken < 1000 && waiting.Take("B 0 AAAA")) ++taken;
  REQUIRE(taken == 16);
}
