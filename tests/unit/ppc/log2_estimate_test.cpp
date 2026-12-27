/**
 * Tests for rex::ppc::Log2Estimate (vlogefp without the C library's log2f).
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

#include <catch2/catch_test_macros.hpp>

#include <rex/ppc/intrinsics.h>

namespace {

float FromBits(uint32_t bits) {
  float value;
  std::memcpy(&value, &bits, sizeof(value));
  return value;
}

int64_t Ordered(float value) {
  int32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  return bits < 0 ? int64_t(std::numeric_limits<int32_t>::min()) - bits : bits;
}

}  // namespace

TEST_CASE("Log2Estimate is right to the last bit of a float", "[ppc][log2]") {
  int64_t worst = 0;
  for (uint32_t bits = 0x00800000u; bits < 0x7F800000u; bits += 4099) {
    const float x = FromBits(bits);
    const float exact = float(std::log2(double(x)));
    worst = std::max<int64_t>(worst, std::llabs(Ordered(rex::ppc::Log2Estimate(x)) - Ordered(exact)));
  }
  // Every float around 1, where the result is close to zero.
  for (uint32_t bits = 0x3F7F0000u; bits < 0x3F810000u; ++bits) {
    const float x = FromBits(bits);
    const float exact = float(std::log2(double(x)));
    worst = std::max<int64_t>(worst, std::llabs(Ordered(rex::ppc::Log2Estimate(x)) - Ordered(exact)));
  }
  CHECK(worst <= 1);
}

TEST_CASE("Log2Estimate of powers of two is exact", "[ppc][log2]") {
  for (int exponent = -126; exponent <= 127; ++exponent) {
    CHECK(rex::ppc::Log2Estimate(std::ldexp(1.0f, exponent)) == float(exponent));
  }
}

TEST_CASE("Log2Estimate of what is no positive number", "[ppc][log2]") {
  const float infinity = std::numeric_limits<float>::infinity();
  CHECK(rex::ppc::Log2Estimate(0.0f) == -infinity);
  CHECK(rex::ppc::Log2Estimate(-0.0f) == -infinity);
  CHECK(rex::ppc::Log2Estimate(FromBits(0x007FFFFFu)) == -infinity);
  CHECK(rex::ppc::Log2Estimate(infinity) == infinity);
  CHECK(std::isnan(rex::ppc::Log2Estimate(-1.0f)));
  CHECK(std::isnan(rex::ppc::Log2Estimate(-infinity)));
  CHECK(std::isnan(rex::ppc::Log2Estimate(std::numeric_limits<float>::quiet_NaN())));
}
