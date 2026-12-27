/**
 * @file        rex/audio/ring_repeat.h
 * @brief       Finds the blocks of sound a title's mix ring plays a second time
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

namespace rex::audio {

// FMOD's Xbox 360 output loops one voice over a ring of 4 blocks (256 samples each, 21.33 ms together). Its mixer thread
// looks which block plays now, modulo 4, and mixes until it has caught up with it. When that thread gets no processor time
// for 4 blocks, nothing seems to have happened: the ring's old blocks play once more, and only then the new sound goes on.
// CallbackPace (callback_pace.h) keeps the runtime from causing that itself; a slow or busy processor still does, and it
// sounds stretched and choppy although no queue ever runs empty.
//
// Such a block is bit for bit the one 4 before it, in what the title hands over. Real sound is not: in recordings of four
// games (2026-12-27) the matches above silence came as laps of 4 blocks, and with a lap left out the wave went on smoothly
// where it had jumped before. So the old blocks can go: the blocks already queued then cover the title's late moment.
class RingRepeat {
 public:
  static constexpr size_t kRingBlocks = 4;

  // Takes the next block the title hands over (big-endian floats). True: it is the ring's old sound once more. What repeats
  // by nature never counts: a block that equals the one right before it (a level that is held), and one below -120 dB
  // (silence; a filter's residue of 4e-15 repeats by chance).
  bool Old(const void* block, size_t bytes) {
    if (bytes != bytes_) {
      bytes_ = bytes;
      seen_ = 0;
      for (auto& kept : ring_) kept.resize(bytes);
    }
    auto& same_place = ring_[seen_ % kRingBlocks];
    const auto& before = ring_[(seen_ + kRingBlocks - 1) % kRingBlocks];
    const bool old = seen_ >= kRingBlocks && std::memcmp(same_place.data(), block, bytes) == 0 &&
                     std::memcmp(before.data(), block, bytes) != 0 && !Quiet(same_place);
    if (!old) std::memcpy(same_place.data(), block, bytes);
    ++seen_;
    return old;
  }

  void Reset() {
    bytes_ = 0;
    seen_ = 0;
  }

 private:
  static bool Quiet(const std::vector<uint8_t>& block) {
    constexpr uint32_t kFloor = 0x358637BD;  // 1e-6 as a float's bits; without the sign they sort like the numbers
    for (size_t i = 0; i + 4 <= block.size(); i += 4) {
      const uint32_t bits = uint32_t(block[i] & 0x7F) << 24 | uint32_t(block[i + 1]) << 16 | uint32_t(block[i + 2]) << 8 |
                            uint32_t(block[i + 3]);
      if (bits >= kFloor) return false;
    }
    return true;
  }

  std::array<std::vector<uint8_t>, kRingBlocks> ring_;
  size_t bytes_ = 0;
  uint64_t seen_ = 0;
};

}  // namespace rex::audio
