/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <string>

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>

#include <rex/cvar.h>
#include <rex/platform.h>
#include <rex/ui/flags.h>
#include <rex/ui/presenter.h>
#include <rex/ui/temporal_upscaler.h>

#if !REX_PLATFORM_WIN32
#include <sys/types.h>
#include <unistd.h>
#endif

namespace {

using GuestOutputPaintConfig = rex::ui::Presenter::GuestOutputPaintConfig;
using TemporalState = rex::ui::Presenter::GuestOutputRefreshContext::TemporalState;

// A unique scratch directory, removed on destruction.
class ScratchDirectory {
 public:
  ScratchDirectory() {
    static unsigned counter = 0;
    const std::filesystem::path base = std::filesystem::temp_directory_path();
    path_ = base / ("rex-temporal-upscaler-test-" + std::to_string(++counter));
    std::error_code error;
    std::filesystem::remove_all(path_, error);
    std::filesystem::create_directories(path_, error);
  }
  ~ScratchDirectory() {
    std::error_code error;
    std::filesystem::remove_all(path_, error);
  }

  const std::filesystem::path& path() const { return path_; }

 private:
  std::filesystem::path path_;
};

void WriteTruncatedLibrary(const std::filesystem::path& path) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file << "not a shared library";
}

class EnvironmentVariableGuard {
 public:
  EnvironmentVariableGuard(const char* name, const std::string& value) : name_(name) {
    const char* current = std::getenv(name);
    if (current) {
      had_value_ = true;
      old_value_ = current;
    }
    Set(value);
  }
  ~EnvironmentVariableGuard() {
    if (had_value_) {
      Set(old_value_);
    } else {
      Unset();
    }
  }

 private:
  void Set(const std::string& value) {
#if REX_PLATFORM_WIN32
    _putenv_s(name_, value.c_str());
#else
    if (value.empty()) {
      unsetenv(name_);
    } else {
      setenv(name_, value.c_str(), 1);
    }
#endif
  }
  void Unset() {
#if REX_PLATFORM_WIN32
    _putenv_s(name_, "");
#else
    unsetenv(name_);
#endif
  }

  const char* name_;
  bool had_value_ = false;
  std::string old_value_;
};

class CvarStringGuard {
 public:
  explicit CvarStringGuard(std::string value) : old_value_(REXCVAR_GET(present_upscaler_path)) {
    REXCVAR_SET(present_upscaler_path, std::move(value));
  }
  ~CvarStringGuard() { REXCVAR_SET(present_upscaler_path, old_value_); }

 private:
  std::string old_value_;
};

}  // namespace

TEST_CASE("present_effect parses every documented mode", "[ui][upscaler]") {
  REQUIRE(GuestOutputPaintConfig::ParseEffect("bilinear") ==
          GuestOutputPaintConfig::Effect::kBilinear);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("cas") == GuestOutputPaintConfig::Effect::kCas);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("fsr") == GuestOutputPaintConfig::Effect::kFsr);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("fsr2") == GuestOutputPaintConfig::Effect::kFsr2);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("fsr3") == GuestOutputPaintConfig::Effect::kFsr3);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("fsr4") == GuestOutputPaintConfig::Effect::kFsr4);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("dlss") == GuestOutputPaintConfig::Effect::kDlss);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("xess") == GuestOutputPaintConfig::Effect::kXess);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("sgsr2") == GuestOutputPaintConfig::Effect::kSgsr2);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("sgsr") == GuestOutputPaintConfig::Effect::kSgsr2);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("SGSR2") == GuestOutputPaintConfig::Effect::kSgsr2);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("auto") == GuestOutputPaintConfig::Effect::kAuto);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("off") == GuestOutputPaintConfig::Effect::kOff);

  // Case-insensitive, and unknown values keep the conservative bilinear path.
  REQUIRE(GuestOutputPaintConfig::ParseEffect("FSR4") == GuestOutputPaintConfig::Effect::kFsr4);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("Dlss") == GuestOutputPaintConfig::Effect::kDlss);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("none") == GuestOutputPaintConfig::Effect::kOff);
  REQUIRE(GuestOutputPaintConfig::ParseEffect("unknown") ==
          GuestOutputPaintConfig::Effect::kBilinear);

  // Stable lowercase names round-trip.
  const GuestOutputPaintConfig::Effect effects[] = {
      GuestOutputPaintConfig::Effect::kBilinear, GuestOutputPaintConfig::Effect::kCas,
      GuestOutputPaintConfig::Effect::kFsr,      GuestOutputPaintConfig::Effect::kFsr2,
      GuestOutputPaintConfig::Effect::kFsr3,     GuestOutputPaintConfig::Effect::kFsr4,
      GuestOutputPaintConfig::Effect::kDlss,     GuestOutputPaintConfig::Effect::kXess,
      GuestOutputPaintConfig::Effect::kSgsr2,    GuestOutputPaintConfig::Effect::kAuto,
      GuestOutputPaintConfig::Effect::kOff};
  for (const GuestOutputPaintConfig::Effect effect : effects) {
    const std::string name = GuestOutputPaintConfig::EffectName(effect);
    REQUIRE_FALSE(name.empty());
    REQUIRE(GuestOutputPaintConfig::ParseEffect(name) == effect);
  }

  REQUIRE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kFsr2));
  REQUIRE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kFsr3));
  REQUIRE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kFsr4));
  REQUIRE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kDlss));
  REQUIRE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kXess));
  REQUIRE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kSgsr2));
  REQUIRE_FALSE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kFsr));
  REQUIRE_FALSE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kAuto));
  REQUIRE_FALSE(GuestOutputPaintConfig::IsTemporalEffect(GuestOutputPaintConfig::Effect::kOff));

  REQUIRE(std::string(rex::ui::TemporalUpscalerKindName(rex::ui::TemporalUpscalerKind::kSgsr2)) ==
          "sgsr2");
  auto sgsr2 = rex::ui::CreateSgsr2TemporalUpscaler();
#if REX_HAS_VULKAN
  REQUIRE(sgsr2 != nullptr);
  REQUIRE(sgsr2->kind() == rex::ui::TemporalUpscalerKind::kSgsr2);
#else
  REQUIRE(sgsr2 == nullptr);
#endif
}

TEST_CASE("TemporalState has conservative defaults", "[ui][upscaler]") {
  const TemporalState state;
  REQUIRE_FALSE(state.depth_valid);
  REQUIRE_FALSE(state.motion_valid);
  REQUIRE_FALSE(state.reactive_valid);
  REQUIRE_FALSE(state.inverted_depth);
  REQUIRE_FALSE(state.depth_is_linear);
  REQUIRE(state.motion_scale_x == 0.0f);
  REQUIRE(state.motion_scale_y == 0.0f);
  REQUIRE(state.jitter_x == 0.0f);
  REQUIRE(state.jitter_y == 0.0f);
  REQUIRE(state.reset);
  REQUIRE(state.frame_time_delta_ms == Catch::Approx(16.666f));
  REQUIRE(state.pre_exposure == 1.0f);
  REQUIRE(state.camera_near == 0.1f);
  REQUIRE(state.camera_far == 1000.0f);
  REQUIRE(state.camera_fov_y == Catch::Approx(1.0472f));
  REQUIRE(state.view_space_to_meters == 1.0f);
}

TEST_CASE("temporal providers fail closed when no library is present", "[ui][upscaler]") {
  ScratchDirectory scratch;
  const std::string scratch_path = scratch.path().string();
  EnvironmentVariableGuard xdg_data_home("XDG_DATA_HOME", scratch_path);
  EnvironmentVariableGuard home("HOME", scratch_path);
  EnvironmentVariableGuard fsr4_asset_dir("FSR4_ASSET_DIR", "");
  CvarStringGuard upscaler_path(scratch_path);

  REQUIRE(rex::ui::CreateFsr4TemporalUpscaler() == nullptr);
  REQUIRE(rex::ui::CreateDlssTemporalUpscaler() == nullptr);
  REQUIRE(rex::ui::CreateXessTemporalUpscaler() == nullptr);
}

TEST_CASE("temporal providers reject truncated libraries", "[ui][upscaler]") {
  ScratchDirectory scratch;
  const std::filesystem::path scratch_path = scratch.path();
  WriteTruncatedLibrary(scratch_path / "libamd_fidelityfx_upscaler_vk.so");
  WriteTruncatedLibrary(scratch_path / "libnvidia-ngx-dlss.so");
  WriteTruncatedLibrary(scratch_path / "librex_xess_shim.so");

  const std::string scratch_string = scratch_path.string();
  EnvironmentVariableGuard xdg_data_home("XDG_DATA_HOME", scratch_string);
  EnvironmentVariableGuard home("HOME", scratch_string);
  EnvironmentVariableGuard fsr4_asset_dir("FSR4_ASSET_DIR", "");
  CvarStringGuard upscaler_path(scratch_string);

  REQUIRE(rex::ui::CreateFsr4TemporalUpscaler() == nullptr);
  REQUIRE(rex::ui::CreateDlssTemporalUpscaler() == nullptr);
  REQUIRE(rex::ui::CreateXessTemporalUpscaler() == nullptr);
}
