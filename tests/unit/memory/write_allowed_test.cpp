/**
 * @file        tests/unit/memory/write_allowed_test.cpp
 * @brief       QueryWriteAllowed says what QueryProtect says, and leaves the memory as it is.
 */

#include <atomic>
#include <cstdint>
#include <thread>

#include <catch2/catch_test_macros.hpp>

#include <rex/memory/utils.h>

namespace mem = rex::memory;

namespace {

struct Pages {
  size_t size = mem::page_size();
  uint8_t* bytes = static_cast<uint8_t*>(mem::AllocFixed(
      nullptr, 2 * size, mem::AllocationType::kReserveCommit, mem::PageAccess::kReadWrite));
  ~Pages() {
#if REX_PLATFORM_WIN32
    mem::DeallocFixed(bytes, 0, mem::DeallocationType::kRelease);
#else
    mem::DeallocFixed(bytes, 2 * size, mem::DeallocationType::kRelease);
#endif
  }
};

}  // namespace

TEST_CASE("QueryWriteAllowed follows the page's protection", "[memory]") {
  Pages pages;
  REQUIRE(pages.bytes);
  bool allowed = false;
  if (!mem::QueryWriteAllowed(pages.bytes, allowed)) {
    SUCCEED("no quick way on this system: QueryProtect is asked");
    return;
  }
  CHECK(allowed);  // also a page nobody has touched yet

  for (size_t i = 0; i < pages.size; ++i) pages.bytes[i] = uint8_t(i * 7 + 1);
  REQUIRE(mem::Protect(pages.bytes, pages.size, mem::PageAccess::kReadOnly));
  for (const size_t offset : {size_t(0), size_t(1), size_t(6), pages.size - 1}) {
    REQUIRE(mem::QueryWriteAllowed(pages.bytes + offset, allowed));
    CHECK_FALSE(allowed);
  }
  // The page behind it is still open.
  REQUIRE(mem::QueryWriteAllowed(pages.bytes + pages.size, allowed));
  CHECK(allowed);

  REQUIRE(mem::Protect(pages.bytes, pages.size, mem::PageAccess::kNoAccess));
  REQUIRE(mem::QueryWriteAllowed(pages.bytes, allowed));
  CHECK_FALSE(allowed);

  REQUIRE(mem::Protect(pages.bytes, pages.size, mem::PageAccess::kReadWrite));
  for (const size_t offset : {size_t(0), size_t(3), pages.size - 1}) {
    REQUIRE(mem::QueryWriteAllowed(pages.bytes + offset, allowed));
    CHECK(allowed);
  }
  size_t changed = 0;
  for (size_t i = 0; i < pages.size; ++i) changed += pages.bytes[i] != uint8_t(i * 7 + 1);
  CHECK(changed == 0);
}

TEST_CASE("QueryWriteAllowed loses no write of another thread", "[memory]") {
  Pages pages;
  REQUIRE(pages.bytes);
  bool allowed = false;
  if (!mem::QueryWriteAllowed(pages.bytes, allowed)) {
    SUCCEED("no quick way on this system");
    return;
  }
  auto* word = reinterpret_cast<volatile uint32_t*>(pages.bytes);
  std::atomic<bool> done{false};
  std::atomic<uint32_t> lost{0};
  std::thread writer([&] {
    for (uint32_t i = 1; i <= 2000000; ++i) {
      *word = i;  // a plain store, as the game does it
      if (*word != i) ++lost;
    }
    done = true;
  });
  bool always = true;
  while (!done) always = mem::QueryWriteAllowed(pages.bytes, allowed) && allowed && always;
  writer.join();
  CHECK(always);
  CHECK(lost == 0);
}
