/**
 * @file        rex/system/mixer_watch.h
 * @brief       Follows the thread a title mixes its sound on, so that nobody asks for more sound than it has mixed
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <atomic>
#include <chrono>
#include <cstdint>

namespace rex::system {

// FMOD's Xbox 360 output mixes into a ring of 4 blocks (rex/audio/ring_repeat.h). Its thread does the same for ever: look
// once which block plays now, mix until the ring is full up to there, sleep 1 ms. Every call of the title's sound callback
// moves the playing on by one block. Three calls after a look the ring is used up; the fourth plays old sound, and as the
// look is modulo 4 the thread may not notice that it lost a whole lap.
//
// A slow processor needs most of a block's 5.33 ms to mix one (Core of Light #275). The callback, called every 4 ms to fill
// the queue again, then ran away from the mixer: two of five blocks were old ones, although the mixer was nearly fast enough.
//
// So this counts the calls against the looks. The thread is known by what it does: it is time critical and sleeps 1 or 2 ms
// again and again. No other thread of the Skylanders games does both (FMOD's microphone thread would, only while a title
// records). Without such a thread, or with two of them, nothing is held back.
class MixerWatch {
 public:
  using Clock = std::chrono::steady_clock;

  // The ring's blocks less the one that plays: what may be asked for after a look.
  static constexpr uint64_t kBlocksPerLook = 3;
  // Short sleeps in a row that make a thread the mixer (about a third of a second), and the pause that breaks the row.
  static constexpr uint32_t kSleepsToKnow = 200;
  static constexpr std::chrono::milliseconds kRowBreak{100};
  // Another thread may take over from a mixer that hasn't slept for so long: the title ended it.
  static constexpr std::chrono::seconds kGone{1};
  // Nobody waits longer than this for the mixer: a film's sound doesn't come from it, and the queue (8 blocks, 43 ms) has to
  // last. After that the calls go on as without the watch.
  static constexpr std::chrono::milliseconds kLongestWait{40};

  // One per thread, used by that thread alone.
  struct Row {
    uint32_t sleeps = 0;
    Clock::time_point last{};
    uint32_t id = 0;  // given when it is taken for the mixer
  };

  // --- The title's threads: time critical ones call these around a sleep of 1 or 2 ms.

  // Before the sleep: what the last look asked for is mixed. True: this thread is the mixer.
  bool Sleeps(Row& row, Clock::time_point now) {
    if (IsMixer(row)) {
      allowed_.store(calls_at_look_ + kBlocksPerLook);
      mixed_at_.store(Ns(now));
      return true;
    }
    row.sleeps = now - row.last > kRowBreak ? 1 : row.sleeps + 1;
    row.last = now;
    if (row.sleeps < kSleepsToKnow) return false;
    if (mixer_.load() && Ns(now) - mixed_at_.load() < Ns(kGone)) {
      two_.store(true);
      row.sleeps = 0;
      return false;
    }
    // From the next look on; until then the calls aren't counted against anything.
    row.id = ++last_id_;
    mixer_.store(row.id);
    return true;
  }

  // After the sleep, right before the look: the calls that are over have moved the playing on already.
  void Woke(const Row& row) {
    if (IsMixer(row)) calls_at_look_ = calls_over_.load();
  }

  // --- The one who calls the title's sound callback.

  enum class Answer {
    kNoMixer,  // no thread to follow (or it is stuck): do as without this
    kCall,     // there is mixed sound for one more call
    kWait,     // the mixer has to mix first
  };

  Answer Ask(Clock::time_point now) const {
    const int64_t mixed_at = mixed_at_.load();
    if (!mixed_at || two_.load() || Ns(now) - mixed_at > Ns(kLongestWait)) return Answer::kNoMixer;
    return calls_begun_ < allowed_.load() ? Answer::kCall : Answer::kWait;
  }

  void CallBegins() { ++calls_begun_; }
  void CallEnds() { calls_over_.store(calls_begun_); }

  bool IsMixer(const Row& row) const { return row.id && row.id == mixer_.load(); }
  bool known() const { return mixer_.load() != 0; }
  bool two() const { return two_.load(); }

 private:
  static int64_t Ns(Clock::time_point t) { return Ns(t.time_since_epoch()); }
  static int64_t Ns(Clock::duration d) {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(d).count();
  }

  std::atomic<uint32_t> mixer_{0};        // the Row::id of the thread that is followed
  std::atomic<uint32_t> last_id_{0};
  std::atomic<bool> two_{false};
  std::atomic<int64_t> mixed_at_{0};      // when the mixer last went to sleep, 0: not since it is known
  std::atomic<uint64_t> allowed_{0};      // the calls there is mixed sound for
  std::atomic<uint64_t> calls_over_{0};
  uint64_t calls_begun_ = 0;              // the caller's
  uint64_t calls_at_look_ = 0;            // the mixer's
};

}  // namespace rex::system
