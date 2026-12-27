/**
 * Guest threads in turn: what a PC does for itself leaves no trace in what the game sees.
 */

#include <atomic>
#include <cstring>
#include <thread>

#include <rex/cvar.h>
#include <rex/system/guest_turns_log.h>
#include <rex/thread/guest_turns.h>

#include <catch2/catch_test_macros.hpp>

namespace turns = rex::thread::turns;

namespace {

constexpr uint32_t kNotConnected = 0x048F;
constexpr uint32_t kEmpty = 0x10D2;

struct Seen {
  bool on = false;
  bool turn = false;
  uint64_t plain = 0;          // two reads of the game's, one after the other
  uint64_t host = 0;           // the same with 5000 of the host's in between
  uint64_t in_host = 0;        // what the host's reads gave: from the first to the last
  uint64_t driver = 0;         // two of the game's with a controller read whose driver looks at the clock
  uint64_t queue = 0;          // the same with a keystroke read
  uint32_t before = 0;         // vibration before the game asked for that controller
  uint32_t there = 0;          // a controller that is there; this PC's own refused the vibration
  uint32_t missing = 0;        // one that isn't; this PC's own took it
};

// On the thread that has the turn.
Seen Play() {
  Seen seen;
  seen.on = turns::On();
  seen.turn = turns::HasTurn();
  const auto clock = [] { return turns::ReadClock(); };

  uint64_t start = clock();
  seen.plain = clock() - start;

  start = clock();
  {
    const turns::HostReads host;
    const uint64_t first = clock();
    // More than a turn's worth of reads: counted, they would also have given the turn away.
    for (int i = 0; i < 5000; ++i) clock();
    seen.in_host = clock() - first;
  }
  seen.host = clock() - start;

  uint8_t bytes[16] = {};
  seen.before = rex::system::GuestTurnsPadAnswer(0, 0);
  start = clock();
  rex::system::GuestTurnsInput('S', 0, bytes, sizeof(bytes), [&](uint32_t) -> uint32_t {
    clock();
    return 0;
  });
  seen.driver = clock() - start;
  start = clock();
  rex::system::GuestTurnsInputQueue('K', 0, bytes, sizeof(bytes), [&](uint32_t) -> uint32_t {
    clock();
    return kEmpty;
  });
  seen.queue = clock() - start;
  rex::system::GuestTurnsInput('S', 1, bytes, sizeof(bytes), [&](uint32_t) -> uint32_t { return kNotConnected; });
  seen.there = rex::system::GuestTurnsPadAnswer(0, kNotConnected);
  seen.missing = rex::system::GuestTurnsPadAnswer(1, 0);
  return seen;
}

}  // namespace

// One case: turns can only be started once in a process.
TEST_CASE("guest turns: this PC's own clock reads and controllers stay out of the game", "[turns][guest_turns]") {
  CHECK(rex::system::GuestTurnsPadAnswer(0, 0) == 0);  // not in turn: this PC's own answer
  CHECK(rex::system::GuestTurnsPadAnswer(0, kNotConnected) == kNotConnected);

  REQUIRE(rex::cvar::SetFlagByName("guest_threads_in_turn", "true"));
  turns::Start();
  REQUIRE(turns::On());
  Seen seen;
  turns::Thread* record = turns::AddThread(1, 0, turns::Lane::kGuest, false);
  std::thread guest([&] {
    turns::Enter(record);
    seen = Play();
    turns::End();
  });
  guest.join();

  // Work beside the others: another thread moves the clock on, the one beside doesn't see it until its next place in the order.
  std::atomic<bool> moved{false};
  uint64_t began = 0, meanwhile = 0, after = 0, again = 0;
  turns::Thread* worker_record = turns::AddThread(2, 0, turns::Lane::kGuest, false);
  turns::Thread* other_record = turns::AddThread(3, 0, turns::Lane::kGuest, false);
  std::thread worker([&] {
    turns::Enter(worker_record);
    began = turns::ReadClock();
    turns::BesideBegin(turns::kBesideJobs, true);
    while (!moved) std::this_thread::yield();
    meanwhile = turns::ReadClock();
    turns::InOrder(0x82000000);
    after = turns::ReadClock();
    turns::BesideAgain();
    again = turns::ReadClock();
    turns::BesideEnd();
    turns::BesideAgain();  // nothing: the work is done
    turns::End();
  });
  std::thread other([&] {
    turns::Enter(other_record);
    turns::Charge(3 * turns::kTicksPerMs);
    moved = true;
    turns::End();
  });
  worker.join();
  other.join();
  turns::LetGo();
  rex::cvar::SetFlagByName("guest_threads_in_turn", "false");

  CHECK(seen.on);
  CHECK(seen.turn);
  CHECK(seen.plain == 1);
  CHECK(seen.in_host == 0);
  CHECK(seen.host == 1);
  CHECK(seen.driver == 1);
  CHECK(seen.queue == 1);
  CHECK(seen.before == kNotConnected);
  CHECK(seen.there == 0);
  CHECK(seen.missing == kNotConnected);
  CHECK(meanwhile == began + 1);
  CHECK(after == began + 3 * turns::kTicksPerMs + 2);  // both of its reads are on the clock
  CHECK(again == after + 1);
}
