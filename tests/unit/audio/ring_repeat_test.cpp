/**
 * @file        tests/unit/audio/ring_repeat_test.cpp
 * @brief       The blocks a title's mix ring plays again, against a model of FMOD's ring and a mixer thread that comes late
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 * @license     BSD 3-Clause License
 */

#include <array>
#include <bit>
#include <cstdint>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <rex/audio/callback_pace.h>
#include <rex/audio/ring_repeat.h>

namespace {

using rex::audio::CallbackPace;
using rex::audio::RingRepeat;
using std::chrono::microseconds;

constexpr size_t kSamples = 256 * 6;
using Block = std::array<uint32_t, kSamples>;

// A block of big-endian floats, `value` in all of them but the first, which is a little louder.
Block Sound(float value) {
  Block block;
  const auto big_endian = [](float v) {
    const uint32_t bits = std::bit_cast<uint32_t>(v);
    return bits >> 24 | (bits >> 8 & 0xFF00) | (bits << 8 & 0xFF0000) | bits << 24;
  };
  block.fill(big_endian(value));
  block[0] = big_endian(value * 1.5f);
  return block;
}

bool Old(RingRepeat& ring, float value) {
  const Block block = Sound(value);
  return ring.Old(block.data(), sizeof(block));
}

struct Result {
  std::vector<int> heard;  // the numbers of the mixed blocks, in the order the output played them; -1: silence
  uint32_t repeated = 0;   // blocks heard that had been heard before
  uint32_t missing = 0;    // mixed blocks jumped over
  uint32_t silent = 0;
};

// A minute of sound: an output that takes 10 ms at a time, the runtime's paced calls, and FMOD's mixer loop as the title runs
// it (fill until the block to fill is the one that plays, modulo 4), looking every 1.2 ms except in the late moments: one of
// `late_us` every `every_us`.
Result Play(int64_t late_us, int64_t every_us, bool skip) {
  constexpr double kBlockUs = 256.0 * 1e6 / 48000.0;
  Result result;
  CallbackPace pace;
  RingRepeat ring;
  std::array<int, 4> slots{-1, -1, -1, -1};
  std::vector<int> queue;
  uint32_t tokens = 8, played = 0, fill = 0;
  int mixed = 0, last = -1;
  double wanted = 0;
  const CallbackPace::Clock::time_point start{std::chrono::hours(1)};
  for (int64_t us = 0; us < 60000000; us += 50) {
    const auto now = start + microseconds(us);
    if (us >= 100000 && us % 10000 == 0) {
      for (wanted += 10000; wanted > 0; wanted -= kBlockUs) {
        if (queue.empty()) {
          ++result.silent;
          continue;
        }
        const int block = queue.front();
        queue.erase(queue.begin());
        ++tokens;
        if (block < 0) continue;  // before the title's first sound
        if (block <= last) ++result.repeated;
        if (block > last + 1) result.missing += uint32_t(block - last - 1);
        last = std::max(last, block);
      }
    }
    if (tokens && pace.WaitFor(now) <= CallbackPace::Clock::duration::zero()) {
      pace.Called(now);
      const int block = slots[played++ % 4];
      const bool old = Old(ring, block < 0 ? 0.0f : 0.001f * float(block + 1));
      if (!old || !skip) {
        --tokens;
        queue.push_back(block);
      }
    }
    const bool late = us % every_us < late_us && us > every_us;
    if (us % 1200 == 0 && !late) {
      for (; fill != played % 4; fill = (fill + 1) % 4) slots[fill] = mixed++;
    }
  }
  return result;
}

}  // namespace

TEST_CASE("RingRepeat: only the ring's old sound counts", "[audio]") {
  RingRepeat ring;
  for (float v : {0.1f, 0.2f, 0.3f, 0.4f}) CHECK_FALSE(Old(ring, v));
  // The ring once more, twice over, and then the sound goes on.
  for (int lap = 0; lap < 2; ++lap) {
    for (float v : {0.1f, 0.2f, 0.3f, 0.4f}) CHECK(Old(ring, v));
  }
  for (float v : {0.5f, 0.6f, 0.7f, 0.8f, 0.9f}) CHECK_FALSE(Old(ring, v));
  // The same sound at another distance than the ring's is the title's own.
  CHECK_FALSE(Old(ring, 0.7f));
  ring.Reset();
  CHECK_FALSE(Old(ring, 0.7f));
}

TEST_CASE("RingRepeat: silence and a held level never count", "[audio]") {
  RingRepeat ring;
  for (int i = 0; i < 20; ++i) CHECK_FALSE(Old(ring, 0.0f));
  for (int i = 0; i < 20; ++i) CHECK_FALSE(Old(ring, 0.25f));
  // A filter's residue, far below hearing, that repeats by chance.
  for (int i = 0; i < 20; ++i) CHECK_FALSE(Old(ring, 1e-15f * float(1 + i % 4)));
}

TEST_CASE("RingRepeat: a mixer thread that comes up to 30 ms late isn't heard any more", "[audio]") {
  const Result right = Play(0, 1000000, true);
  CHECK(right.repeated == 0);
  CHECK(right.silent == 0);
  CHECK(right.missing == 0);
  // 25 and 30 ms late, three times a second.
  for (int64_t late_us : {25000, 30000}) {
    CAPTURE(late_us);
    const Result before = Play(late_us, 333000, false);
    CHECK(before.repeated > 400);
    const Result now = Play(late_us, 333000, true);
    CHECK(now.repeated == 0);
    CHECK(now.missing == 0);
    CHECK(now.silent == 0);
  }
}
