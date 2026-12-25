// The Native renderer's start guard: when a start goes without the renderer, and when it is tried
// again. Every guard below is one start of the program.

#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_test_macros.hpp>

#include <rex/system/gpu_start_guard.h>

using rex::system::GpuStartGuard;

namespace {

struct TempFile {
  std::filesystem::path path =
      std::filesystem::temp_directory_path() / "rex_gpu_start_guard_test" / "state.txt";
  TempFile() { std::filesystem::remove_all(path.parent_path()); }
  ~TempFile() { std::filesystem::remove_all(path.parent_path()); }
};

void FailedStart(const TempFile& file) {
  GpuStartGuard guard(file.path, "build 1");
  REQUIRE_FALSE(guard.ReasonToSkip());
  guard.Starting();
  guard.Failed("no device");
}

void StartWithout(const TempFile& file) {
  GpuStartGuard guard(file.path, "build 1");
  REQUIRE(guard.ReasonToSkip());
  guard.Skipped();
}

}  // namespace

TEST_CASE("start guard: a normal session leaves nothing behind", "[gpu_start_guard]") {
  TempFile file;
  GpuStartGuard guard(file.path, "build 1");
  CHECK_FALSE(guard.ReasonToSkip());
  CHECK_FALSE(std::filesystem::exists(file.path));
  guard.Starting();
  CHECK(std::filesystem::exists(file.path));
  guard.Running();
  guard.Closed();
  CHECK_FALSE(std::filesystem::exists(file.path));
}

TEST_CASE("start guard: one start without after a failure, then another try", "[gpu_start_guard]") {
  TempFile file;
  FailedStart(file);
  CHECK(GpuStartGuard(file.path, "build 1").ReasonToSkip() == std::string("no device"));
  // Asking alone (a launcher reading the settings) changes nothing.
  CHECK(GpuStartGuard(file.path, "build 1").ReasonToSkip());
  StartWithout(file);

  // Works again and ends in the normal way: the failure is forgotten.
  GpuStartGuard again(file.path, "build 1");
  CHECK_FALSE(again.ReasonToSkip());
  again.Starting();
  again.Running();
  again.Closed();
  FailedStart(file);
  StartWithout(file);
  CHECK_FALSE(GpuStartGuard(file.path, "build 1").ReasonToSkip());
}

TEST_CASE("start guard: two failures in a row last until the next build", "[gpu_start_guard]") {
  TempFile file;
  FailedStart(file);
  StartWithout(file);
  FailedStart(file);
  StartWithout(file);
  StartWithout(file);
  CHECK(GpuStartGuard(file.path, "build 1").ReasonToSkip());
  CHECK_FALSE(GpuStartGuard(file.path, "build 2").ReasonToSkip());
}

TEST_CASE("start guard: a start that ended without a word counts, a session doesn't",
          "[gpu_start_guard]") {
  TempFile file;
  GpuStartGuard(file.path, "build 1").Starting();
  CHECK(GpuStartGuard(file.path, "build 1").ReasonToSkip());
  StartWithout(file);

  {
    GpuStartGuard crashed_later(file.path, "build 1");
    crashed_later.Starting();
    crashed_later.Running();
  }
  CHECK_FALSE(GpuStartGuard(file.path, "build 1").ReasonToSkip());
}

TEST_CASE("start guard: a device lost while playing, a window closed early, a broken file",
          "[gpu_start_guard]") {
  TempFile file;
  {
    GpuStartGuard lost(file.path, "build 1");
    lost.Starting();
    lost.Running();
    lost.Failed("the graphics device was lost");
    lost.Closed();
  }
  CHECK(GpuStartGuard(file.path, "build 1").ReasonToSkip() ==
        std::string("the graphics device was lost"));
  StartWithout(file);
  {
    GpuStartGuard closed_early(file.path, "build 1");
    closed_early.Starting();
    closed_early.Closed();
  }
  CHECK_FALSE(GpuStartGuard(file.path, "build 1").ReasonToSkip());
  // The failure before it still counts.
  FailedStart(file);
  StartWithout(file);
  CHECK(GpuStartGuard(file.path, "build 1").ReasonToSkip());

  std::ofstream(file.path, std::ios::trunc) << "something else";
  CHECK_FALSE(GpuStartGuard(file.path, "build 1").ReasonToSkip());
}
