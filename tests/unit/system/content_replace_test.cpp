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
#include <catch2/generators/catch_generators.hpp>

#include <rex/system/xam/content_manager.h>
#include <rex/system/xam/save_counts.h>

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

TEST_CASE("A save that could not be written completely does not take the old one's place", "[content_replace]") {
  Root root;
  Write(Package(root.path) / "save.dat", "good");
  Write(Header(root.path), "good header");
  ContentManager manager(nullptr, root.path);
  const fs::path backup = root.path / "save-backup";
  const fs::path previous = backup / "previous" / "B13EBABEBABEBABE_12345678_00000001_Slot 1";

  for (int time = 0; time < 2; ++time) {  // the second one pushed the last good save out before
    REQUIRE(manager.ReplaceContent("save", kXuid, Slot()) == X_ERROR_SUCCESS);
    Write(Package(root.path) / "save.dat", "ha");
    manager.EndReplacement("save", false);
    CHECK(Text(Package(root.path) / "save.dat") == "good");
    CHECK(Text(Header(root.path)) == "good header");
    CHECK_FALSE(fs::exists(previous));
  }

  REQUIRE(manager.ReplaceContent("save", kXuid, Slot()) == X_ERROR_SUCCESS);
  Write(Package(root.path) / "save.dat", "newer");
  manager.EndReplacement("save", true);
  CHECK(Text(Package(root.path) / "save.dat") == "newer");
  CHECK(Text(previous / "package" / "save.dat") == "good");

  // The first save of a slot has nothing to go back to.
  fs::remove_all(Package(root.path));
  REQUIRE(manager.ReplaceContent("save", kXuid, Slot()) == X_ERROR_SUCCESS);
  Write(Package(root.path) / "save.dat", "first");
  manager.EndReplacement("save", false);
  CHECK(Text(Package(root.path) / "save.dat") == "first");
}

TEST_CASE("What a power cut leaves of a save never costs the last good one", "[content_replace]") {
  Root root;
  const fs::path backup = root.path / "save-backup";
  const std::string id = "B13EBABEBABEBABE_12345678_00000001_Slot 1";

  SECTION("a backup with an empty manifest goes back by its name") {
    Write(Package(root.path) / "save.dat", "half");
    Write(backup / "pending" / id / "package" / "save.dat", "good");
    Write(backup / "pending" / id / "header", "good header");
    Write(backup / "pending" / id / "manifest.txt", GENERATE(std::string(), std::string(40, '\0')));
    ContentManager manager(nullptr, root.path);
    CHECK(Text(Package(root.path) / "save.dat") == "good");
    CHECK(Text(Header(root.path)) == "good header");
    CHECK(fs::is_empty(backup / "pending"));
  }

  SECTION("one that nothing says the place of stays") {
    Write(backup / "pending" / "something else" / "package" / "save.dat", "good");
    ContentManager manager(nullptr, root.path);
    CHECK(Text(backup / "pending" / "something else" / "package" / "save.dat") == "good");
  }

  SECTION("a save of zeros does not push the good one before it out") {
    Write(Package(root.path) / "save.dat", std::string(9000, '\0'));
    Write(backup / "previous" / id / "package" / "save.dat", "good");
    ContentManager manager(nullptr, root.path);
    REQUIRE(manager.ReplaceContent("save", kXuid, Slot()) == X_ERROR_SUCCESS);
    Write(Package(root.path) / "save.dat", "new");
    manager.EndReplacement("save", true);
    CHECK(Text(Package(root.path) / "save.dat") == "new");
    CHECK(Text(backup / "previous" / id / "package" / "save.dat") == "good");
    CHECK(fs::is_empty(backup / "pending"));
  }
}

TEST_CASE("A replacement without an old package does not push the good copy out", "[content_replace]") {
  Root root;
  const fs::path previous = root.path / "save-backup" / "previous" / "B13EBABEBABEBABE_12345678_00000001_Slot 1";
  Write(previous / "package" / "save.dat", "good");
  ContentManager manager(nullptr, root.path);
  REQUIRE(manager.ReplaceContent("save", kXuid, Slot()) == X_ERROR_SUCCESS);  // nothing there to put aside
  Write(Package(root.path) / "save.dat", "new");
  manager.EndReplacement("save", true);
  CHECK(Text(Package(root.path) / "save.dat") == "new");
  CHECK(Text(previous / "package" / "save.dat") == "good");
}

TEST_CASE("A save that was not written completely stays counted when another one works", "[content_replace]") {
  Root root;
  ContentManager manager(nullptr, root.path);
  const SaveCounts before = save_counts();
  CountSave(X_ERROR_DISK_FULL);
  CHECK(save_counts().incomplete == before.incomplete + 1);
  CHECK(save_counts().failed_in_row == before.failed_in_row + 1);

  // The next slot is made and written whole.
  Write(Package(root.path) / "save.dat", "old");
  REQUIRE(manager.ReplaceContent("save", kXuid, Slot()) == X_ERROR_SUCCESS);
  Write(Package(root.path) / "save.dat", "new");
  CountSave(X_ERROR_SUCCESS);
  manager.EndReplacement("save", true);
  CHECK(save_counts().failed_in_row == 0);
  CHECK(save_counts().incomplete == before.incomplete + 1);

  // One that couldn't be made at all is no incomplete one: the old save is still there whole.
  CountSave(X_ERROR_ACCESS_DENIED);
  CHECK(save_counts().incomplete == before.incomplete + 1);
  CHECK(save_counts().failed_in_row == 1);
}

TEST_CASE("A folder that is not there is no save, not an unreadable one", "[content_replace]") {
  Root root;
  ContentManager manager(nullptr, root.path);
  bool unreadable = true;
  CHECK_FALSE(manager.ContentExists(kXuid, Slot(), &unreadable));
  CHECK_FALSE(unreadable);
}
