/**
 * @file        tests/unit/system/mixer_watch_test.cpp
 * @brief       The sound callback kept behind the title's own mixer, against a model of FMOD's ring and a slow processor
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 * @license     BSD 3-Clause License
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <deque>

#include <catch2/catch_test_macros.hpp>

#include <rex/audio/callback_pace.h>
#include <rex/system/mixer_watch.h>

namespace {

using rex::audio::CallbackPace;
using rex::system::MixerWatch;
using std::chrono::microseconds;
using std::chrono::milliseconds;
using Answer = MixerWatch::Answer;
using Clock = MixerWatch::Clock;

const Clock::time_point kStart{std::chrono::hours(1)};

// Sleeps of 1 ms until the thread is known, at `now`, which moves on.
void MakeKnown(MixerWatch& watch, MixerWatch::Row& row, Clock::time_point& now) {
  for (uint32_t i = 0; i < MixerWatch::kSleepsToKnow; ++i) {
    watch.Sleeps(row, now);
    now += milliseconds(1);
    watch.Woke(row);
  }
}

struct Result {
  uint32_t calls = 0;
  uint32_t old = 0;      // blocks of the ring played a second time (left out by RingRepeat)
  uint32_t lost = 0;     // mixed blocks that were never played
  uint32_t silent = 0;   // requests of the output (of 6000) that found too little sound
  uint32_t missing = 0;  // blocks of silence played instead (of 11250)
};

// A minute, after five seconds to settle: an output that takes 480 samples every 10 ms, the runtime's calls (0.4 ms each),
// and FMOD's thread: look, mix `mix_us` per block, sleep `sleep_us`. Every `stall_every_us` it stands still for `stall_us`.
// From `film_us` on (0: never) a film's sound lies over the ring's: every block is a new one, whatever the ring does.
Result Play(int64_t mix_us, int64_t sleep_us, bool follow, int64_t stall_us = 0, int64_t stall_every_us = 1,
            int64_t film_us = 0) {
  constexpr int64_t kStep = 20, kSettle = 5000000, kEnd = 65000000;
  Result result;
  CallbackPace pace;
  MixerWatch watch;
  MixerWatch::Row row;
  std::array<int64_t, 4> ring{-4, -3, -2, -1}, seen{-9, -9, -9, -9};
  std::deque<int64_t> queue;
  int64_t mixed = 0, last = -1, call_over = 0, mixer_next = 0;
  uint32_t tokens = 8, played = 0, fill = 0, target = 0;
  bool mixing = false, asleep = true, hurry = false, in_call = false;
  double in_stream = 0;
  for (int64_t us = 0; us < kEnd; us += kStep) {
    const auto now = kStart + microseconds(us);
    const bool count = us >= kSettle;

    // The title's mixer.
    const bool stalled = stall_us && us > kSettle && us % stall_every_us < stall_us;
    if (stalled) {
      mixer_next += kStep;
    } else if (us >= mixer_next || (asleep && hurry)) {
      hurry = false;
      if (asleep) {
        watch.Woke(row);
        target = played % 4;
        asleep = false;
      } else if (mixing) {
        ring[fill] = mixed++;
        fill = (fill + 1) % 4;
      }
      mixing = fill != target;
      if (mixing) {
        mixer_next = us + mix_us;
      } else {
        watch.Sleeps(row, now);
        asleep = true;
        mixer_next = us + sleep_us;
      }
    }

    // The runtime (AudioSystem::WaitForCall and SubmitFrame).
    if (in_call && us >= call_over) {
      watch.CallEnds();
      in_call = false;
    }
    if (!in_call && tokens) {
      const bool few = queue.size() < 4;
      if (few) watch.SoundIsShort(now);
      const Answer answer = follow ? watch.Ask(now) : Answer::kNoMixer;
      const bool due = pace.WaitFor(now) <= CallbackPace::Clock::duration::zero();
      if (answer == Answer::kWait) {
        hurry = few;
      } else if (due || (few && answer == Answer::kCall)) {
        due ? pace.Called(now) : pace.CalledEarly(now);
        watch.CallBegins();
        in_call = true;
        call_over = us + 400;
        const uint32_t place = played++ % 4;
        const int64_t block = ring[place];
        result.calls += count;
        if (film_us && us >= film_us) {
          queue.push_back(block);
          --tokens;
        } else if (seen[place] == block) {
          watch.OldSound(now);
          result.old += count;
        } else {
          seen[place] = block;
          if (count && last >= 0 && block > last + 1) result.lost += uint32_t(block - last - 1);
          last = std::max(last, block);
          queue.push_back(block);
          --tokens;
        }
      }
    }

    // The output.
    if (us && us % 10000 == 0) {
      bool silent = false;
      for (; in_stream < 480; in_stream += 256) {
        if (queue.empty()) {
          silent = true;
          result.missing += count;
          continue;
        }
        queue.pop_front();
        ++tokens;
      }
      in_stream -= 480;
      result.silent += count && silent;
    }
  }
  return result;
}

}  // namespace

TEST_CASE("MixerWatch: a thread that sleeps shortly again and again is the mixer", "[system]") {
  MixerWatch watch;
  MixerWatch::Row row;
  auto now = kStart;
  // Now and then: never.
  for (int i = 0; i < 1000; ++i) {
    CHECK_FALSE(watch.Sleeps(row, now));
    now += milliseconds(150);
  }
  CHECK_FALSE(watch.known());
  CHECK(watch.Ask(now) == Answer::kNoMixer);
  MakeKnown(watch, row, now);
  CHECK(watch.known());
  CHECK(watch.IsMixer(row));
}

TEST_CASE("MixerWatch: three calls after a look, no more", "[system]") {
  MixerWatch watch;
  MixerWatch::Row row;
  auto now = kStart;
  // Calls from before it was known don't count.
  for (int i = 0; i < 50; ++i) {
    watch.CallBegins();
    watch.CallEnds();
  }
  MakeKnown(watch, row, now);
  watch.Sleeps(row, now);
  // Nobody follows it before the ring has played old sound.
  CHECK(watch.Ask(now) == Answer::kNoMixer);
  watch.OldSound(now);
  for (int i = 0; i < 3; ++i) {
    CHECK(watch.Ask(now) == Answer::kCall);
    watch.CallBegins();
    watch.CallEnds();
  }
  CHECK(watch.Ask(now) == Answer::kWait);
  // The look alone isn't enough: it still has to mix.
  watch.Woke(row);
  CHECK(watch.Ask(now) == Answer::kWait);
  watch.Sleeps(row, now);
  CHECK(watch.Ask(now) == Answer::kCall);
  // A call that isn't over at the look may not have moved the playing on yet.
  watch.CallBegins();
  watch.Woke(row);
  watch.CallEnds();
  watch.Sleeps(row, now);
  for (int i = 0; i < 2; ++i) {
    CHECK(watch.Ask(now) == Answer::kCall);
    watch.CallBegins();
    watch.CallEnds();
  }
  CHECK(watch.Ask(now) == Answer::kWait);
  // A mixer that is stuck holds nobody up for long.
  CHECK(watch.Ask(now + milliseconds(39)) == Answer::kWait);
  CHECK(watch.Ask(now + milliseconds(41)) == Answer::kNoMixer);
  // Short of sound: still followed 10 s after the last old sound, not later. With enough sound it goes on.
  now += milliseconds(9990);
  watch.Sleeps(row, now);
  watch.SoundIsShort(now);
  CHECK(watch.Ask(now) == Answer::kWait);
  now += milliseconds(11);
  CHECK(watch.Ask(now) == Answer::kWait);
  watch.SoundIsShort(now);
  CHECK(watch.Ask(now) == Answer::kNoMixer);
  watch.OldSound(now);
  CHECK(watch.Ask(now) == Answer::kWait);
}

TEST_CASE("MixerWatch: two such threads, and a mixer that is made again", "[system]") {
  MixerWatch again;
  MixerWatch::Row first, second;
  auto now = kStart;
  MakeKnown(again, first, now);
  again.Sleeps(first, now);
  now += std::chrono::seconds(2);
  MakeKnown(again, second, now);
  CHECK_FALSE(again.two());
  CHECK(again.IsMixer(second));
  CHECK_FALSE(again.IsMixer(first));
  // Ended and made again at once: still one.
  MixerWatch::Row third;
  again.Sleeps(second, now);
  now += milliseconds(1);
  MakeKnown(again, third, now);
  CHECK_FALSE(again.two());
  CHECK(again.IsMixer(third));

  MixerWatch both;
  MixerWatch::Row a, b;
  MakeKnown(both, a, now);
  for (int i = 0; i < 300; ++i) {
    both.Sleeps(a, now);
    both.Sleeps(b, now);
    now += milliseconds(1);
    both.Woke(a);
    both.Woke(b);
  }
  CHECK(both.two());
  both.Sleeps(a, now);
  both.OldSound(now);
  CHECK(both.Ask(now) == Answer::kNoMixer);
}

TEST_CASE("MixerWatch: a mixer that keeps up sounds as before", "[system]") {
  for (int64_t mix_us : {300, 1200, 2500}) {
    CAPTURE(mix_us);
    const Result as_it_was = Play(mix_us, 1200, false), now = Play(mix_us, 1200, true);
    CHECK(as_it_was.old + as_it_was.lost + as_it_was.silent == 0);
    CHECK(now.old + now.lost + now.silent == 0);
    // The same number of calls: nothing is held back and nothing hurried.
    CHECK(now.calls + 2 >= as_it_was.calls);
    CHECK(now.calls <= as_it_was.calls + 2);
  }
}

TEST_CASE("MixerWatch: a mixer that is nearly too slow has no gaps any more", "[system]") {
  // Core of Light #275: 5870 and 6280 old blocks, 2096 and 1975 requests with silence a minute.
  struct Slow {
    int64_t mix_us, sleep_us;
  };
  for (const Slow slow : {Slow{3500, 5000}, Slow{4000, 4000}, Slow{4500, 3000}}) {
    CAPTURE(slow.mix_us);
    const Result as_it_was = Play(slow.mix_us, slow.sleep_us, false);
    CHECK(as_it_was.old > 4000);
    CHECK(as_it_was.missing > 1000);
    const Result now = Play(slow.mix_us, slow.sleep_us, true);
    // When the queue runs short after 10 s there is one lap, then it is followed again; a lap may cost a mixed block.
    CHECK(now.old <= 30);
    CHECK(now.lost <= 6);
    CHECK(now.silent < 60);
  }
}

// What can't be mixed in time stays missing. It is less than before, but spread out more evenly: at 6.5 ms a block a few more
// requests have a (shorter) gap than before.
TEST_CASE("MixerWatch: a mixer that is too slow leaves less silence", "[system]") {
  for (int64_t mix_us : {5500, 6500, 8000}) {
    CAPTURE(mix_us);
    const Result as_it_was = Play(mix_us, 1500, false), now = Play(mix_us, 1500, true);
    CHECK(now.old <= 30);
    CHECK(now.lost <= 6);
    CHECK(now.missing < as_it_was.missing);
  }
}

// Core of Light #275: the films were right there. Their sound isn't the mixer's, so it must not wait for it.
TEST_CASE("MixerWatch: a film's sound has no gaps, however slow the mixer is", "[system]") {
  for (int64_t mix_us : {1200, 4500, 5500, 8000}) {
    CAPTURE(mix_us);
    CHECK(Play(mix_us, 1500, true, 0, 1, 1).silent == 0);
    // Right after a slow level it waits for up to 10 s more (1000 of the 6000 requests), then no longer.
    CHECK(Play(mix_us, 1500, true, 0, 1, 5000000).silent <= 700);
    CHECK(Play(mix_us, 1500, true, 0, 1, 5000000).silent <= Play(mix_us, 1500, true).silent / 4);
  }
  CHECK(Play(1200, 1200, true, 30000, 125000, 1).silent == 0);
}

TEST_CASE("MixerWatch: a fast mixer that stands still now and then", "[system]") {
  // 25 ms three times a second: the queue covers it, as with the old blocks left out alone.
  const Result now = Play(1200, 1200, true, 25000, 333000);
  CHECK(now.silent == 0);
  CHECK(now.lost == 0);
  // 60 ms is more than the queue has.
  const Result as_it_was = Play(1200, 1200, false, 60000, 1000000), late = Play(1200, 1200, true, 60000, 1000000);
  CHECK(late.silent <= as_it_was.silent);
}
