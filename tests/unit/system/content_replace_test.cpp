/**
 * @file        content_replace_test.cpp
 * @brief       A save the game writes anew and that can't be made: the old one has to be there again at once, in the same
 *              session, not only after the next start (ContentManager::RestoreReplaced).
 */

#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include <rex/system/xam/content_manager.h>

using rex::X_RESULT;  // the error macros name it without rex::
using namespace rex::system;
using namespace rex::system::xam;

namespace {

namespace fs = std::filesystem;

constexpr uint64_t kXuid = 0xB13EBABEBABEBABEull;

struct Root {
  Root() : path(fs::temp_directory_path() / "rex_content_replace_test") { fs::remove_all(path); }
  ~Root() {
    std::error_code ec;
    fs::remove_all(path, ec);
  }
  fs::path path;
};

XCONTENT_AGGREGATE_DATA Slot() {
  XCONTENT_AGGREGATE_DATA data{};
  data.device_id = 1;
  data.content_type = XContentType::kSavedGame;
  data.set_file_name("Slot 1");
  data.title_id = 0x12345678;
  data.xuid = kXuid;
  return data;
}

fs::path Package(const fs::path& root) {
  return root / "B13EBABEBABEBABE" / "12345678" / "00000001" / "Slot 1";
}

fs::path Header(const fs::path& root) {
  return root / "B13EBABEBABEBABE" / "12345678" / "Headers" / "00000001" / "Slot 1.header";
}

void Write(const fs::path& file, const std::string& text) {
  fs::create_directories(file.parent_path());
  std::ofstream(file, std::ios::binary) << text;
}

std::string Text(const fs::path& file) {
  std::ifstream in(file, std::ios::binary);
  return {std::istreambuf_iterator<char>(in), std::istreambuf_iterator<char>()};
}

}  // namespace

TEST_CASE("A save that can't be made anew leaves the old one in place", "[content_replace]") {
  Root root;
  Write(Package(root.path) / "save.dat", "old");
  Write(Header(root.path), "old header");

  // No game behind it: nothing here asks the kernel for the title or mounts a package.
  ContentManager manager(nullptr, root.path);
  const auto data = Slot();
  REQUIRE(manager.ContentExists(kXuid, data));
  REQUIRE(manager.ReplaceContent("save", kXuid, data) == X_ERROR_SUCCESS);
  REQUIRE_FALSE(manager.ContentExists(kXuid, data));

  SECTION("the old one comes back at once, with its header") {
    // Something else lies in the place: the new package can't be made.
    Write(Package(root.path), "in the way");
    REQUIRE(manager.CreateContent("save", kXuid, data) != X_ERROR_SUCCESS);
    manager.RestoreReplaced("save");
    CHECK(Text(Package(root.path) / "save.dat") == "old");
    CHECK(Text(Header(root.path)) == "old header");
    CHECK(fs::is_empty(root.path / "save-backup" / "pending"));
  }

  SECTION("only for the root name it was put aside for, and only once") {
    manager.RestoreReplaced("other");
    CHECK_FALSE(manager.ContentExists(kXuid, data));
    manager.RestoreReplaced("SAVE");
    CHECK(manager.ContentExists(kXuid, data));
    Write(Package(root.path) / "save.dat", "newer");
    manager.RestoreReplaced("save");
    CHECK(Text(Package(root.path) / "save.dat") == "newer");
  }

  SECTION("a game that stops instead gets it back at the next start") {
    Write(Package(root.path) / "save.dat", "half");
    ContentManager next(nullptr, root.path);
    CHECK(Text(Package(root.path) / "save.dat") == "old");
    CHECK(Text(Header(root.path)) == "old header");
  }
}

TEST_CASE("A folder that is not there is no save, not an unreadable one", "[content_replace]") {
  Root root;
  ContentManager manager(nullptr, root.path);
  bool unreadable = true;
  CHECK_FALSE(manager.ContentExists(kXuid, Slot(), &unreadable));
  CHECK_FALSE(unreadable);
}
