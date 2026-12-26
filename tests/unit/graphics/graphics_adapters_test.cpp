// Which of several graphics cards Vulkan takes (ui/graphics_adapters.h): the one the Direct3D 12
// provider takes, the first in Windows' high-performance order. Made-up lists.
#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <vector>

#include <rex/ui/graphics_adapters.h>

using rex::ui::GraphicsAdapter;
using rex::ui::kSoftwareDeviceKind;
using rex::ui::RankVulkanDevices;
using rex::ui::VulkanDeviceInfo;

namespace {

GraphicsAdapter Adapter(uint64_t luid, bool software = false) {
  GraphicsAdapter adapter;
  adapter.luid = luid;
  adapter.software = software;
  return adapter;
}

// The device taken first; among equals the loader's order.
size_t First(const std::vector<VulkanDeviceInfo>& devices,
             const std::vector<GraphicsAdapter>& adapters) {
  const std::vector<int> ranks = RankVulkanDevices(devices, adapters);
  return size_t(std::min_element(ranks.begin(), ranks.end()) - ranks.begin());
}

}  // namespace

TEST_CASE("Vulkan takes the card Direct3D 12 takes", "[graphics]") {
  // The monitor hangs on the processor's graphics, so the Vulkan loader lists them first.
  CHECK(First({{1, 20}, {0, 10}}, {Adapter(10), Adapter(20), Adapter(30, true)}) == 1);
  // Two cards of their own: Windows' order, not the monitor's.
  CHECK(First({{0, 20}, {0, 10}}, {Adapter(10), Adapter(20)}) == 1);
  // Even if Windows puts the processor's graphics first: the same card as Direct3D 12.
  CHECK(First({{0, 10}, {1, 20}}, {Adapter(20), Adapter(10)}) == 1);
  // A card listed twice, and Vulkan knows it by its second number.
  CHECK(First({{1, 20}, {0, 11}}, {Adapter(10), Adapter(11), Adapter(20)}) == 1);
}

TEST_CASE("Vulkan takes a software device last", "[graphics]") {
  // Also when it is on Windows' list.
  CHECK(First({{kSoftwareDeviceKind, 30}, {1, 20}}, {Adapter(30, true), Adapter(20)}) == 1);
  CHECK(First({{kSoftwareDeviceKind, {}}, {0, 10}}, {Adapter(10)}) == 1);
}

TEST_CASE("Vulkan goes by the kind of card without Windows' list", "[graphics]") {
  CHECK(First({{1, {}}, {0, {}}}, {}) == 1);
  CHECK(First({{1, 20}, {0, 10}}, {}) == 1);
  // A driver that doesn't say which card it is: then the order of the others says nothing either.
  CHECK(First({{1, 20}, {0, {}}}, {Adapter(20), Adapter(10)}) == 1);
  // Two drivers for one card: the loader's order.
  CHECK(First({{0, 10}, {0, 10}}, {Adapter(10)}) == 0);
}
