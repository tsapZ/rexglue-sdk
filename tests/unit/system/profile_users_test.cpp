// Which local users the one profile is signed in for (rex/system/xam/profile_users.h).

#include <catch2/catch_test_macros.hpp>

#include <rex/system/xam/profile_users.h>

using rex::system::xam::ProfileUsers;

namespace {
constexpr uint16_t kStart = 0x0010;
constexpr uint16_t kA = 0x1000;
}  // namespace

TEST_CASE("Only the first controller has the profile until a game asks", "[profile_users]") {
  ProfileUsers users;
  users.Buttons(1, kStart);
  CHECK(users.mask() == 1);
  CHECK(users.SignedIn(0));
  CHECK_FALSE(users.SignedIn(1));
  CHECK_FALSE(users.SignedIn(4));
  CHECK_FALSE(users.SignedIn(0xFF));
}

TEST_CASE("The sign-in screen signs in the controller that pressed last", "[profile_users]") {
  ProfileUsers users;
  users.Buttons(0, kA);
  users.Buttons(0, 0);
  users.Buttons(1, kStart);
  users.Buttons(0, 0);
  CHECK(users.SignIn() == 1);
  CHECK(users.mask() == 0b0011);
  CHECK(users.SignedIn(0));
  CHECK(users.SignedIn(1));
  CHECK_FALSE(users.SignedIn(2));
}

TEST_CASE("A held button is no new press", "[profile_users]") {
  ProfileUsers users;
  users.Buttons(2, kA);
  users.Buttons(1, kStart);
  users.Buttons(2, kA);
  CHECK(users.SignIn() == 1);
}

TEST_CASE("With nobody or the first controller pressing, nothing changes", "[profile_users]") {
  ProfileUsers users;
  CHECK(users.SignIn() == 0);
  users.Buttons(7, kStart);
  users.Buttons(0, kStart);
  CHECK(users.SignIn() == 0);
  CHECK(users.mask() == 1);
}
