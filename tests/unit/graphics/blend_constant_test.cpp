/**
 * @file        tests/unit/graphics/blend_constant_test.cpp
 * @brief       Blending with the constant alpha
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <catch2/catch_test_macros.hpp>

#include <rex/graphics/registers.h>
#include <rex/graphics/util/draw.h>

using namespace rex::graphics;

namespace {

reg::RB_BLENDCONTROL Blend(xenos::BlendFactor src, xenos::BlendFactor dest,
                           xenos::BlendOp op = xenos::BlendOp::kAdd) {
  reg::RB_BLENDCONTROL blend = {};
  blend.color_srcblend = src;
  blend.color_comb_fcn = op;
  blend.color_destblend = dest;
  return blend;
}

}  // namespace

TEST_CASE("the blend constant is the alpha only for a constant alpha blend", "[blend_constant]") {
  const auto plain = Blend(xenos::BlendFactor::kOne, xenos::BlendFactor::kZero);
  reg::RB_BLENDCONTROL targets[xenos::kMaxColorRenderTargets] = {plain, plain, plain, plain};
  REQUIRE_FALSE(draw_util::IsBlendConstantAlphaReplicated(targets, 0xFFFF));

  targets[0] = Blend(xenos::BlendFactor::kConstantAlpha, xenos::BlendFactor::kOneMinusConstantAlpha);
  REQUIRE(draw_util::IsBlendConstantAlphaReplicated(targets, 0x000F));
  // Only the target's alpha is written: its color factors don't count.
  REQUIRE_FALSE(draw_util::IsBlendConstantAlphaReplicated(targets, 0x0008));
  // The target isn't written at all.
  REQUIRE_FALSE(draw_util::IsBlendConstantAlphaReplicated(targets, 0x00F0));

  // One constant for all targets: the color wins when another target needs it.
  targets[1] = Blend(xenos::BlendFactor::kConstantColor, xenos::BlendFactor::kZero);
  REQUIRE_FALSE(draw_util::IsBlendConstantAlphaReplicated(targets, 0x00FF));
  REQUIRE(draw_util::IsBlendConstantAlphaReplicated(targets, 0x000F));

  // Minimum and maximum take no factors.
  targets[0] = Blend(xenos::BlendFactor::kConstantAlpha, xenos::BlendFactor::kConstantAlpha,
                     xenos::BlendOp::kMax);
  REQUIRE_FALSE(draw_util::IsBlendConstantAlphaReplicated(targets, 0x000F));
}
