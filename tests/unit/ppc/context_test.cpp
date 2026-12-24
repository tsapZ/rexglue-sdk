/**
 * What a new PPCContext starts with, in memory that was used before: every register 0.
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <utility>

#include <catch2/catch_test_macros.hpp>

#include <rex/hook.h>
#include <rex/ppc/context.h>
#include <rex/system/thread_state.h>

namespace {

// Memory full of 0xAA for one T, which is made there.
template <typename T>
class Used {
 public:
  template <typename... Args>
  explicit Used(Args&&... args) {
    std::memset(memory_, 0xAA, sizeof(memory_));
    object_ = new (memory_) T(std::forward<Args>(args)...);
  }
  ~Used() { object_->~T(); }
  Used(const Used&) = delete;
  Used& operator=(const Used&) = delete;
  T* operator->() { return object_; }

 private:
  alignas(T) std::byte memory_[sizeof(T)];
  T* object_;
};

struct Braced {
  PPCContext ctx{};
};

// The registers of one kind that aren't 0. They lie one after the other but for r1 to r3, which only
// changes who is who.
template <typename R>
int NotZero(const R& first, const R& last) {
  int found = 0;
  for (const R* r = &first; r <= &last; ++r) {
    static constexpr R kZero{};
    if (std::memcmp(r, &kZero, sizeof(R)) != 0) ++found;
  }
  return found;
}

void CheckRest(const PPCContext& ctx) {
  CHECK(NotZero(ctx.f0, ctx.f31) == 0);
  CHECK(NotZero(ctx.v0, ctx.v127) == 0);
  CHECK(ctx.lr == 0);
  CHECK(ctx.ctr.u64 == 0);
  CHECK(ctx.reserved.u64 == 0);
  CHECK((ctx.xer.so | ctx.xer.ov | ctx.xer.ca) == 0);
  for (const PPCCRRegister* cr = &ctx.cr0; cr <= &ctx.cr7; ++cr) {
    CHECK((cr->lt | cr->gt | cr->eq | cr->so) == 0);
  }
  CHECK(ctx.vscr_sat == 0);
  CHECK(ctx.last_indirect_target == 0);
  CHECK(ctx.msr == 0x200A000);
}

}  // namespace

TEST_CASE("PPCContext: {} clears whole registers", "[ppc][context]") {
  Used<Braced> used;
  CHECK(NotZero(used->ctx.r3, used->ctx.r31) == 0);  // r3 is the first of them, r31 the last
  CHECK(used->ctx.fpscr.csr == 0);
  CheckRest(used->ctx);
}

TEST_CASE("PPCContext: a new thread starts with r1 and r13 only", "[ppc][context]") {
  Used<rex::runtime::ThreadState> used(7u, 0x70180000u, 0x7F001000u, nullptr);
  PPCContext& ctx = *used->context();
  CHECK(used->thread_id() == 7);
  CHECK(ctx.r1.u64 == 0x70180000);
  CHECK(ctx.r13.u64 == 0x7F001000);
  CHECK(ctx.fpscr.csr == 0);  // XThread::Execute takes the host's then
  CheckRest(ctx);
  ctx.r1.u64 = ctx.r13.u64 = 0;
  CHECK(NotZero(ctx.r3, ctx.r31) == 0);
}

TEST_CASE("CallFrame: the callee finds the caller's stack and PCR, the rest is 0", "[ppc][context]") {
  PPCContext parent{};
  parent.r1.u64 = 0x70170000;
  parent.r13.u64 = 0x7F001000;
  parent.r3.u64 = parent.r31.u64 = parent.f14.u64 = 0x1122334455667788;
  parent.fpscr.csr = 0x1F80;
  {
    Used<rex::CallFrame> used(parent);
    CHECK(used->ctx.r1.u64 == 0x70170000);
    CHECK(used->ctx.r13.u64 == 0x7F001000);
    CHECK(used->ctx.fpscr.csr == 0x1F80);
    CheckRest(used->ctx);
    used->ctx.r1.u64 = used->ctx.r13.u64 = 0;
    CHECK(NotZero(used->ctx.r3, used->ctx.r31) == 0);
    used->ctx.fpscr.csr = 0x3F80;
  }
  CHECK(parent.fpscr.csr == 0x3F80);  // its rounding mode goes back
  CHECK(parent.r31.u64 == 0x1122334455667788);
}
