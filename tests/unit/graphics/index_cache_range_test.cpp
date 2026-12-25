#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/primitive_processor.h>

using rex::graphics::PrimitiveProcessor;

// Which converted index lists a rewritten piece of memory makes invalid (PrimitiveProcessor::MemoryInvalidationCallback).
TEST_CASE("index list inside the rewritten memory is touched", "[index_cache]") {
  // The case that was missed: the list lies wholly inside, its end is not past the range's end.
  REQUIRE(PrimitiveProcessor::RangeTouches(0x41000, 0x600, 0x40000, 0x80000));
  REQUIRE(PrimitiveProcessor::RangeTouches(0x40000, 0x40000, 0x40000, 0x80000));
}

TEST_CASE("index list reaching over an edge is touched", "[index_cache]") {
  REQUIRE(PrimitiveProcessor::RangeTouches(0x7FF00, 0x200, 0x40000, 0x80000));
  REQUIRE(PrimitiveProcessor::RangeTouches(0x3FF00, 0x200, 0x40000, 0x80000));
  REQUIRE(PrimitiveProcessor::RangeTouches(0x3FF00, 0x50000, 0x40000, 0x80000));
}

TEST_CASE("index list beside the rewritten memory is left alone", "[index_cache]") {
  REQUIRE_FALSE(PrimitiveProcessor::RangeTouches(0x3FF00, 0x100, 0x40000, 0x80000));
  REQUIRE_FALSE(PrimitiveProcessor::RangeTouches(0x80000, 0x100, 0x40000, 0x80000));
  REQUIRE_FALSE(PrimitiveProcessor::RangeTouches(0x80000, 0, 0x40000, 0x90000));
  REQUIRE_FALSE(PrimitiveProcessor::RangeTouches(0x41000, 0x100, 0x41000, 0x41000));
}

TEST_CASE("index list at the end of the address space", "[index_cache]") {
  REQUIRE(PrimitiveProcessor::RangeTouches(0xFFFFFF00, 0x100, 0xFFFFFF80, 0xFFFFFFFF));
}
