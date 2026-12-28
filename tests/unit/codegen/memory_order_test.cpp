/**
 * @file        codegen/memory_order_test.cpp
 * @brief       Tests for the code of the memory order instructions (sync, lwsync, eieio, lwarx/stwcx.)
 *
 * @copyright   Copyright (c) 2026 Tom Clay <tomc@tctechstuff.com>
 *              All rights reserved.
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <catch2/catch_test_macros.hpp>

#include <cstdint>
#include <initializer_list>
#include <string>
#include <string_view>
#include <vector>

#include <rex/codegen/codegen_context.h>
#include <rex/codegen/function_types.h>
#include <rex/codegen/test_support.h>

using namespace rex::codegen;

namespace {

constexpr uint32_t kBase = 0x82000000;

constexpr uint32_t kSync = 0x7C0004AC;
constexpr uint32_t kLwsync = 0x7C2004AC;
constexpr uint32_t kEieio = 0x7C0006AC;
constexpr uint32_t kStoreR3 = 0x90640000;  // stw r3,0(r4)
constexpr uint32_t kLoadR5 = 0x80A60000;   // lwz r5,0(r6)
constexpr uint32_t kLwarx = 0x7C602028;    // lwarx r3,0,r4
constexpr uint32_t kStwcx = 0x7CA0212D;    // stwcx. r5,0,r4
constexpr uint32_t kBlr = 0x4E800020;

constexpr std::string_view kFull = "std::atomic_thread_fence(std::memory_order_seq_cst);";
constexpr std::string_view kAcqRel = "std::atomic_thread_fence(std::memory_order_acq_rel);";

/// The C++ of one guest function made of these instructions.
std::string Emit(std::initializer_list<uint32_t> words) {
  std::vector<uint8_t> data;
  for (uint32_t word : words) {
    for (int shift = 24; shift >= 0; shift -= 8)
      data.push_back(static_cast<uint8_t>(word >> shift));
  }
  TestModule module;
  module.Load(kBase, data.data(), data.size());
  auto ctx = CodegenContext::Create(BinaryView::fromModule(module), RecompilerConfig{});
  AnalyzeTestBinary(ctx, "order", {{kBase, "test_order"}}, kBase, data.data(), data.size());
  const EmitContext emitCtx{ctx.binary(), ctx.Config(), ctx.graph};
  std::string code;
  for (const auto& [address, node] : ctx.graph.functions())
    code += node->emitCpp(emitCtx);
  return code;
}

size_t Count(std::string_view code, std::string_view what) {
  size_t n = 0;
  for (size_t at = code.find(what); at != code.npos; at = code.find(what, at + what.size()))
    n++;
  return n;
}

/// The fence stands once, between the store before it and the load after it.
void CheckBetween(const std::string& code, std::string_view fence) {
  CAPTURE(code);
  const size_t store = code.find("REX_STORE_U32");
  const size_t at = code.find(fence);
  const size_t load = code.find("REX_LOAD_U32");
  REQUIRE(store != code.npos);
  REQUIRE(at != code.npos);
  REQUIRE(load != code.npos);
  CHECK(store < at);
  CHECK(at < load);
  CHECK(Count(code, "atomic_thread_fence") == 1);
}

}  // namespace

TEST_CASE("sync is a full fence", "[codegen][memory_order]") {
  CheckBetween(Emit({kStoreR3, kSync, kLoadR5, kBlr}), kFull);
}

TEST_CASE("lwsync is an acquire-release fence", "[codegen][memory_order]") {
  CheckBetween(Emit({kStoreR3, kLwsync, kLoadR5, kBlr}), kAcqRel);
}

TEST_CASE("eieio is an acquire-release fence and marks the store before it as MMIO",
          "[codegen][memory_order]") {
  const std::string code = Emit({kStoreR3, kEieio, kLoadR5, kBlr});
  CAPTURE(code);
  const size_t store = code.find("REX_MM_STORE_U32");
  const size_t at = code.find(kAcqRel);
  REQUIRE(store != code.npos);
  REQUIRE(at != code.npos);
  CHECK(store < at);
  CHECK(Count(code, "atomic_thread_fence") == 1);
}

TEST_CASE("stwcx. is a compare-and-swap against what lwarx read", "[codegen][memory_order]") {
  const std::string code = Emit({kLwarx, kStwcx, kBlr});
  CAPTURE(code);
  CHECK(Count(code, "__sync_bool_compare_and_swap") == 1);
  CHECK(code.find("reserved.u32 = ") < code.find("__sync_bool_compare_and_swap"));
}
