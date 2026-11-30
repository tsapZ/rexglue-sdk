// Tests for rexgpu-native units that need a Vulkan device: NativeTargetCache creates real
// ColorImages. They skip when no device can be created; CTest points them at Mesa's lavapipe
// when it is installed.

#include <catch2/catch_test_macros.hpp>

#include <bit>
#include <memory>
#include <vector>

#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/ui/vulkan/mem_alloc.h>
#include <rex/ui/vulkan/provider.h>

#include "target_cache.h"

using namespace rex;
using namespace rex::graphics;
using native::ColorImage;
using native::NativeTargetCache;

namespace {

constexpr uint32_t kTileCount = 2048;
// 1280 pixels: 16 EDRAM tiles per row at 1x 32bpp; the D3D9 4x-MSAA clear of such a target
// uses half the pitch (640) at 4x.
constexpr uint32_t kPitch = 1280;
constexpr uint32_t kPitch4x = 640;
constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat kDepth = VK_FORMAT_D32_SFLOAT_S8_UINT;
constexpr VkImageAspectFlags kDepthAspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

struct VulkanContext {
  std::unique_ptr<ui::vulkan::VulkanProvider> provider;
  VmaAllocator allocator = VK_NULL_HANDLE;

  VulkanContext() {
    provider = ui::vulkan::VulkanProvider::Create(true, false);
    if (provider && provider->vulkan_device()) {
      allocator = ui::vulkan::CreateVmaAllocator(provider->vulkan_device(), false);
    }
  }
  ~VulkanContext() {
    if (allocator != VK_NULL_HANDLE) {
      vmaDestroyAllocator(allocator);
    }
  }
  bool ok() const { return provider && provider->vulkan_device() && allocator != VK_NULL_HANDLE; }
  const ui::vulkan::VulkanDevice& device() const { return *provider->vulkan_device(); }
};

VulkanContext& Context() {
  static VulkanContext context;
  return context;
}

#define REQUIRE_VULKAN()                                     \
  do {                                                       \
    if (!Context().ok()) {                                   \
      SKIP("no Vulkan device (install Mesa lavapipe)");      \
    }                                                        \
  } while (false)

// What the target cache asked the command processor to queue, in order.
struct Queued {
  enum class Kind { kClear, kTransfer } kind;
  const ColorImage* target;  // Cleared image, or transfer destination.
  const ColorImage* source;  // Transfer source.
  size_t copies;
};

// A vertex shader object for the clear draws; the target cache only passes it on.
struct ClearShader {
  std::array<uint32_t, 3> ucode{};
  Shader shader{xenos::ShaderType::kVertex, 1, ucode.data(), ucode.size(), std::endian::native};
  const Shader::Translation* translation = shader.GetOrCreateTranslation(0);
};

struct Harness {
  native::SubmissionClock clock;
  std::vector<Queued> queued;
  std::shared_ptr<ColorImage> keep;
  ClearShader clear_shader;
  NativeTargetCache cache;

  Harness()
      : cache(Context().device(), Context().allocator, clock, 1, 1, false,
              [this](const native::DrawInput&, std::span<const uint32_t>,
                     const Shader::Translation&, const Shader::Translation*, uint32_t,
                     const std::shared_ptr<ColorImage>& image) {
                queued.push_back({Queued::Kind::kClear, image.get(), nullptr, 0});
              },
              [this](const std::shared_ptr<ColorImage>& source,
                     const std::shared_ptr<ColorImage>& destination,
                     std::vector<VkImageCopy> copies) {
                queued.push_back(
                    {Queued::Kind::kTransfer, destination.get(), source.get(), copies.size()});
              }) {}

  std::shared_ptr<ColorImage> Color(uint32_t tile, uint32_t used_height,
                                    xenos::MsaaSamples samples = xenos::MsaaSamples::k1X,
                                    uint32_t pitch = kPitch) {
    return cache.FindTarget(tile, pitch, samples, kColor, VK_IMAGE_ASPECT_COLOR_BIT, false,
                            kTileCount, keep, used_height, false);
  }
  std::shared_ptr<ColorImage> Depth(uint32_t tile, uint32_t used_height,
                                    xenos::MsaaSamples samples = xenos::MsaaSamples::k1X,
                                    uint32_t pitch = kPitch) {
    return cache.FindTarget(tile, pitch, samples, kDepth, kDepthAspects, false, kTileCount, keep,
                            used_height, false);
  }

  // A D3D9-style 4x-MSAA depth clear of `used_height_4x` rows at `tile`; `depth_write` and the
  // scissor height vary so that a newer clear does or does not cover an older one.
  std::shared_ptr<NativeTargetCache::PendingFastClear> DepthClear(uint32_t scissor_height,
                                                                  bool depth_write = true) {
    auto clear = std::make_shared<NativeTargetCache::PendingFastClear>();
    clear->input.depth_format = kDepth;
    clear->input.depth_stencil.depthTestEnable = VK_TRUE;
    clear->input.depth_stencil.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
    clear->input.depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    clear->input.viewport.xy_extent[0] = kPitch4x;
    clear->input.viewport.xy_extent[1] = 360;
    clear->input.scissor.extent[0] = kPitch4x;
    clear->input.scissor.extent[1] = scissor_height;
    clear->indices = {0, 1, 2};
    clear->vertex = clear_shader.translation;
    clear->depth_format = xenos::DepthRenderTargetFormat::kD24S8;
    return clear;
  }

  size_t Count(Queued::Kind kind, const ColorImage* target) const {
    size_t n = 0;
    for (const auto& q : queued) {
      n += q.kind == kind && q.target == target;
    }
    return n;
  }
};

constexpr uint32_t kPitchTiles4x = 16;  // GetSurfacePitchTiles(640, k4X, false)

}  // namespace

TEST_CASE("Native target cache test device and 4x pitch", "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  CHECK(xenos::GetSurfacePitchTiles(kPitch, xenos::MsaaSamples::k1X, false) == 16);
  CHECK(xenos::GetSurfacePitchTiles(kPitch4x, xenos::MsaaSamples::k4X, false) == kPitchTiles4x);
}

TEST_CASE("Native target cache copies tiles between same-format aliases",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  // A covers 720 rows from tile 0; B starts 10 tile rows lower and takes over 10 rows of them.
  auto a = h.Color(0, 720);
  REQUIRE(a);
  CHECK(h.queued.empty());
  auto b = h.Color(160, 160);
  REQUIRE(b);
  REQUIRE(h.queued.size() == 1);
  CHECK(h.queued[0].kind == Queued::Kind::kTransfer);
  CHECK(h.queued[0].source == a.get());
  CHECK(h.queued[0].target == b.get());
  // A takes its tiles back from B.
  h.queued.clear();
  CHECK(h.Color(0, 720) == a);
  REQUIRE(h.queued.size() == 1);
  CHECK(h.queued[0].source == b.get());
  CHECK(h.queued[0].target == a.get());
  // Unchanged ownership: nothing to copy.
  h.queued.clear();
  CHECK(h.Color(0, 720) == a);
  CHECK(h.queued.empty());
}

TEST_CASE("Native target cache skipped 4x clear releases its tiles", "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  // SuperChargers regression: the dummy 4x clear pass is skipped, so its tiles must stop
  // belonging to B; otherwise A copied B's older contents over the replayed clear.
  Harness h;
  auto a = h.Depth(0, 720);
  auto b = h.Depth(160, 160);
  REQUIRE(a);
  REQUIRE(b);
  h.queued.clear();
  // The clear covers all 720 rows of A (360 rows at 4x).
  h.cache.ReleaseTiles(0, kPitch4x, xenos::MsaaSamples::k4X, false, 360, kTileCount, false);
  h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), true);
  CHECK(h.queued.empty());
  CHECK(h.Depth(0, 720) == a);
  CHECK(h.Count(Queued::Kind::kTransfer, a.get()) == 0);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
}

TEST_CASE("Native target cache replays a deferred clear when the target is next used",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  auto a = h.Depth(0, 720);
  REQUIRE(a);
  h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
  CHECK(h.queued.empty());
  CHECK(h.Depth(0, 720) == a);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
  // Replayed once.
  CHECK(h.Depth(0, 720) == a);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
}

TEST_CASE("Native target cache drops a deferred clear only when a newer one covers it",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  SECTION("identical newer clear") {
    Harness h;
    auto a = h.Depth(0, 720);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
  }
  SECTION("newer clear writes a smaller area") {
    Harness h;
    auto a = h.Depth(0, 720);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(180), false);
    h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 2);
  }
  SECTION("newer clear does not write depth") {
    Harness h;
    auto a = h.Depth(0, 720);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360, false), false);
    h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 2);
  }
}

TEST_CASE("Native target cache flushes deferred clears after four", "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  auto a = h.Depth(0, 720);
  const std::array<uint32_t, 5> heights{360, 300, 240, 180, 120};
  for (uint32_t height : heights) {
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(height), false);
  }
  // The fifth clear found four queued: those replayed, the fifth waits for the next use.
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 4);
  h.Depth(0, 720);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 5);
}

TEST_CASE("Native target cache replays a deferred clear before copying tiles out",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  auto a = h.Depth(0, 720);
  h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
  // B takes over some of A's tiles before A is used again: A's clear lands first.
  auto b = h.Depth(160, 160);
  REQUIRE(h.queued.size() == 2);
  CHECK(h.queued[0].kind == Queued::Kind::kClear);
  CHECK(h.queued[0].target == a.get());
  CHECK(h.queued[1].kind == Queued::Kind::kTransfer);
  CHECK(h.queued[1].source == a.get());
  CHECK(h.queued[1].target == b.get());
}

TEST_CASE("Native target cache starts targets created after a clear cleared",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  SECTION("1x target") {
    Harness h;
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    auto a = h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
  }
  SECTION("4x target only when the 4x pass was skipped") {
    Harness h;
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    auto drawn_4x = h.Depth(0, 360, xenos::MsaaSamples::k4X, kPitch4x);
    CHECK(h.Count(Queued::Kind::kClear, drawn_4x.get()) == 0);
  }
  SECTION("4x target of a skipped pass") {
    Harness h;
    auto clear = h.DepthClear(360);
    clear->apply_to_4x = true;
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, clear, true);
    auto skipped_4x = h.Depth(0, 360, xenos::MsaaSamples::k4X, kPitch4x);
    CHECK(h.Count(Queued::Kind::kClear, skipped_4x.get()) == 1);
  }
}
