/**
 * @file        ui/graphics_adapters.h
 * @brief       The PC's graphics cards, and which one a renderer takes
 *
 * @remarks     One rule for all renderers: the first card in Windows' high-performance order. The
 *              Direct3D 12 provider walks that order itself. Vulkan's loader begins with the card
 *              the monitor hangs on, so its provider sorts by ListGraphicsAdapters. A card
 *              picked by hand (d3d12_adapter, vulkan_device) goes first. Elsewhere than on
 *              Windows there is no such order: the list is empty, and the kind of card decides.
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace rex::ui {

struct GraphicsAdapter {
  uint64_t luid = 0;    // Windows' number for it until the next restart, the same in Vulkan
  uint32_t vendor = 0;  // PCI numbers
  uint32_t device = 0;
  uint32_t subsystem = 0;
  uint32_t revision = 0;
  bool software = false;    // Windows' own renderer
  bool integrated = false;  // graphics inside a processor; false also when Windows can't tell
};

// In Windows' high-performance order. A card can be in it twice (programs with a virtual screen;
// the second one has a LUID of its own). Empty on other systems and before Windows 10 1803.
std::vector<GraphicsAdapter> ListGraphicsAdapters();

// For Vulkan's automatic pick.
inline constexpr int kSoftwareDeviceKind = 4;
struct VulkanDeviceInfo {
  int kind = 0;  // 0 a card of its own, 1 inside a processor, 2 virtual, 3 other, 4 software
  std::optional<uint64_t> luid;
};

// A number for each Vulkan device, the lowest is taken first: by its place among `adapters`, then
// by kind (two drivers can offer the same card). If a real device is not among them, its driver
// doesn't say which card it is: then only by kind. Software always last.
inline std::vector<int> RankVulkanDevices(std::span<const VulkanDeviceInfo> devices,
                                          std::span<const GraphicsAdapter> adapters) {
  const auto place = [&](const VulkanDeviceInfo& device) {
    const auto at =
        std::find_if(adapters.begin(), adapters.end(),
                     [&](const GraphicsAdapter& adapter) { return device.luid == adapter.luid; });
    return size_t(at - adapters.begin());
  };
  const bool all_known = std::all_of(devices.begin(), devices.end(), [&](const auto& device) {
    return device.kind == kSoftwareDeviceKind || place(device) < adapters.size();
  });
  std::vector<int> ranks;
  for (const VulkanDeviceInfo& device : devices) {
    size_t group = all_known ? place(device) : 0;
    if (device.kind == kSoftwareDeviceKind) {
      group = adapters.size();
    }
    ranks.push_back(int(group) * (kSoftwareDeviceKind + 1) + device.kind);
  }
  return ranks;
}

// From a program that chose the renderer because of this card: Vulkan's automatic pick takes a
// device with these PCI numbers or none, never another card. Before the renderer is loaded, on the
// UI thread.
struct RequiredCard {
  uint32_t vendor = 0;
  uint32_t device = 0;
};
void RequireVulkanCard(RequiredCard card);
std::optional<RequiredCard> GetRequiredVulkanCard();

}  // namespace rex::ui
