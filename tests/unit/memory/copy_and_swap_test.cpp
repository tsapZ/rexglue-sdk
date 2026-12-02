/**
 * @file        tests/unit/memory/copy_and_swap_test.cpp
 * @brief       Byte-swapping copies against a scalar reference, including SIMD tails.
 */

#include <cstdint>
#include <cstring>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include <rex/memory/utils.h>

namespace {

template <typename T>
T Swapped(T value) {
  T result = 0;
  for (size_t i = 0; i < sizeof(T); ++i) {
    result = T(result << 8) | T((value >> (8 * i)) & 0xFF);
  }
  return result;
}

// Copies `count` elements starting `offset` bytes into the buffers, so the unaligned
// variants see addresses that are not a multiple of the element or vector size.
template <typename T>
void CheckCopyAndSwap(void (*copy)(void*, const void*, size_t), size_t offset) {
  for (size_t count = 0; count <= 33; ++count) {
    std::vector<uint8_t> source(count * sizeof(T) + offset + 16);
    for (size_t i = 0; i < source.size(); ++i) {
      source[i] = uint8_t(i * 37 + 11);
    }
    std::vector<uint8_t> dest(source.size(), 0xCD);
    copy(dest.data() + offset, source.data() + offset, count);
    for (size_t i = 0; i < count; ++i) {
      T in;
      T out;
      std::memcpy(&in, source.data() + offset + i * sizeof(T), sizeof(T));
      std::memcpy(&out, dest.data() + offset + i * sizeof(T), sizeof(T));
      INFO("count " << count << ", element " << i << ", offset " << offset);
      CHECK(out == Swapped(in));
    }
    // Nothing past the last element is written.
    for (size_t i = offset + count * sizeof(T); i < dest.size(); ++i) {
      INFO("count " << count << ", byte " << i);
      CHECK(dest[i] == 0xCD);
    }
  }
}

}  // namespace

TEST_CASE("copy_and_swap matches a scalar swap for every tail length", "[memory]") {
  using namespace rex::memory;
  CheckCopyAndSwap<uint16_t>(copy_and_swap_16_aligned, 0);
  CheckCopyAndSwap<uint32_t>(copy_and_swap_32_aligned, 0);
  CheckCopyAndSwap<uint64_t>(copy_and_swap_64_aligned, 0);
  for (size_t offset : {0, 1, 2, 3, 5, 7}) {
    CheckCopyAndSwap<uint16_t>(copy_and_swap_16_unaligned, offset);
    CheckCopyAndSwap<uint32_t>(copy_and_swap_32_unaligned, offset);
    CheckCopyAndSwap<uint64_t>(copy_and_swap_64_unaligned, offset);
  }
}
