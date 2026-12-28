/**
 * @file        tests/unit/graphics/copy_steps_test.cpp
 * @brief       Tests for the counts per copy step in a problem report
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <string>

#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/util/copy_steps.h>

using rex::graphics::CopyAttempt;
using rex::graphics::CopySkip;
using rex::graphics::CopyStep;
using rex::graphics::CopySteps;

namespace {

bool Has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

}  // namespace

TEST_CASE("Without a copy the text is one line of zeros", "[graphics][copy_steps]") {
  CopySteps steps;
  steps.Swap(5000);
  CHECK(steps.Text() ==
        "Copies in the last 1 s: game memory to card 0, memory to textures 0, drawn pictures to memory 0, "
        "drawn pictures back to the game 0, shader results back to the game 0\n");
}

TEST_CASE("Only steps that were left out get a line of their own, the most common reason first", "[graphics][copy_steps]") {
  CopySteps steps;
  steps.Swap(1000);
  steps.Done(CopyStep::kMemoryToCard, 4096);
  steps.Done(CopyStep::kMemoryToCard, 4096);
  for (int i = 0; i < 7; ++i) steps.Current(CopyStep::kMemoryToCard);
  steps.Done(CopyStep::kMemoryToTexture, uint64_t(3) << 19);
  steps.Skip(CopyStep::kMemoryToTexture, CopySkip::kNoRoom);
  for (int i = 0; i < 3; ++i) steps.Skip(CopyStep::kMemoryToTexture, CopySkip::kChanged);
  steps.Done(CopyStep::kPictureToMemory, uint64_t(5) << 29);
  steps.Swap(1500);
  CHECK(steps.Text() ==
        "Copies in the last 1 s: game memory to card 2 (8 KB) and 7 times nothing new, memory to textures 1 (1.5 MB), "
        "drawn pictures to memory 1 (2.5 GB), drawn pictures back to the game 0, shader results back to the game 0\n"
        "  Left out, memory to textures: 4 of 5 (changed again meanwhile: 3, no room on the card: 1)\n");
}

TEST_CASE("The sums are those of the last ten seconds", "[graphics][copy_steps]") {
  CopySteps steps;
  uint64_t now = 0;
  steps.Swap(now);
  // One copy every half second, for 20 seconds: a second is over with its second frame.
  for (int i = 0; i < 40; ++i) {
    steps.Done(CopyStep::kPictureToMemory, 1024);
    steps.Swap(now += 500);
  }
  CHECK(Has(steps.Text(), "Copies in the last 10 s: "));
  CHECK(Has(steps.Text(), "drawn pictures to memory 20 (20 KB)"));

  // The second that is just running counts too, and the ring still gives ten whole ones.
  steps.Done(CopyStep::kPictureToMemory, 1024);
  steps.Swap(now += 500);
  CHECK(Has(steps.Text(), "Copies in the last 11 s: "));
  CHECK(Has(steps.Text(), "drawn pictures to memory 21 (21 KB)"));

  // Eleven quiet seconds later nothing of it is left.
  for (int i = 0; i < 22; ++i) steps.Swap(now += 500);
  CHECK(Has(steps.Text(), "drawn pictures to memory 0,"));
}

TEST_CASE("A long gap without a frame is one long slot, and older ones don't count then", "[graphics][copy_steps]") {
  CopySteps steps;
  steps.Swap(0);
  steps.Skip(CopyStep::kMemoryToTexture, CopySkip::kNoShader);
  steps.Swap(1000);
  // A loading screen of 25 seconds.
  steps.Done(CopyStep::kMemoryToTexture, 100);
  steps.Swap(26000);
  CHECK(Has(steps.Text(), "Copies in the last 25 s: "));
  CHECK(Has(steps.Text(), "memory to textures 1 (1 KB)"));
  CHECK_FALSE(Has(steps.Text(), "Left out"));
}

TEST_CASE("An attempt counts once, with the reason it had at its end", "[graphics][copy_steps]") {
  CopySteps steps;
  steps.Swap(0);
  {
    CopyAttempt attempt(steps, CopyStep::kPictureToGame, CopySkip::kFailed);
    attempt.why = CopySkip::kSettings;
  }
  {
    CopyAttempt attempt(steps, CopyStep::kPictureToGame, CopySkip::kFailed);
    attempt.Done(2048);
    attempt.Done(2048);
  }
  {
    CopyAttempt attempt(steps, CopyStep::kPictureToGame, CopySkip::kFailed);
    attempt.Nothing();
    attempt.Done(2048);
  }
  const std::string text = steps.Text();
  CHECK(Has(text, "drawn pictures back to the game 1 (2 KB)"));
  CHECK(Has(text, "  Left out, drawn pictures back to the game: 1 of 2 (not wanted by the settings: 1)\n"));
}
