/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2025 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <optional>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/ui/graphics_adapters.h>
#include <rex/ui/vulkan/immediate_drawer.h>
#include <rex/ui/vulkan/presenter.h>
#include <rex/ui/vulkan/provider.h>
#include <rex/ui/vulkan/provider_ahead.h>

REXCVAR_DEFINE_BOOL(vulkan_validation_enabled, false, "UI/Vulkan",
                    "Enable Vulkan validation layers")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

REXCVAR_DEFINE_INT32(vulkan_device, -1, "Graphics", "Vulkan device index (-1 for auto selection)")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

REXCVAR_DEFINE_BOOL(vulkan_prefer_geometry_shader, true, "UI/Vulkan",
                    "Prefer physical devices supporting geometryShader when auto-selecting")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_BOOL(
    vulkan_prefer_fragment_stores_and_atomics, true, "UI/Vulkan",
    "Prefer physical devices supporting fragmentStoresAndAtomics when auto-selecting")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_BOOL(vulkan_prefer_vertex_pipeline_stores_and_atomics, true, "UI/Vulkan",
                    "Prefer physical devices supporting vertexPipelineStoresAndAtomics when "
                    "auto-selecting")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);
REXCVAR_DEFINE_BOOL(vulkan_prefer_fill_mode_non_solid, true, "UI/Vulkan",
                    "Prefer physical devices supporting fillModeNonSolid when auto-selecting")
    .lifecycle(rex::cvar::Lifecycle::kInitOnly);

namespace rex {
namespace ui {
namespace vulkan {

namespace {
// CreateProviderAhead's, until Create takes it. A plain pointer: left over (the plugin's file is
// broken), it must not be destroyed at exit, after the parts of the program it needs.
VulkanProvider* g_ahead = nullptr;

// What NativeCommandProcessor::SetupContext refuses to start without. Asked before the plugin is
// loaded: there it could only end the program, here the other renderer runs in the same start.
// Drivers below Vulkan 1.3 fail it.
bool HasWhatNativeNeeds(const VulkanProvider& provider) {
  const VulkanDevice* const device = provider.vulkan_device();
  if (!device || !device->properties().dynamicRendering ||
      !device->properties().shaderStorageImageExtendedFormats) {
    REXLOG_WARN("The Vulkan driver has no dynamic rendering or extended storage image formats");
    return false;
  }
  constexpr VkFormatFeatureFlags kDepthUse =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
  VkFormatProperties depth{};
  device->vulkan_instance()->functions().vkGetPhysicalDeviceFormatProperties(
      device->physical_device(), VK_FORMAT_D32_SFLOAT_S8_UINT, &depth);
  if ((depth.optimalTilingFeatures & kDepthUse) != kDepthUse) {
    REXLOG_WARN("The Vulkan driver can't sample D32_SFLOAT_S8_UINT");
    return false;
  }
  return true;
}
}  // namespace

bool CreateProviderAhead() {
  if (!g_ahead) {
    std::unique_ptr<VulkanProvider> provider = VulkanProvider::CreateNew(true, true);
    if (!provider || !HasWhatNativeNeeds(*provider)) {
      return false;
    }
    g_ahead = provider.release();
  }
  return g_ahead != nullptr;
}

std::unique_ptr<VulkanProvider> VulkanProvider::Create(const bool with_gpu_emulation,
                                                       const bool with_presentation) {
  if (g_ahead && with_gpu_emulation && with_presentation) {
    return std::unique_ptr<VulkanProvider>(std::exchange(g_ahead, nullptr));
  }
  return CreateNew(with_gpu_emulation, with_presentation);
}

std::unique_ptr<VulkanProvider> VulkanProvider::CreateNew(const bool with_gpu_emulation,
                                                          const bool with_presentation) {
  std::unique_ptr<VulkanProvider> provider(new VulkanProvider());

  provider->vulkan_instance_ =
      VulkanInstance::Create(with_presentation, REXCVAR_GET(vulkan_validation_enabled));
  if (!provider->vulkan_instance_) {
    return nullptr;
  }

  std::vector<VkPhysicalDevice> physical_devices;
  provider->vulkan_instance_->EnumeratePhysicalDevices(physical_devices);

  if (physical_devices.empty()) {
    REXLOG_WARN("No Vulkan physical devices available");
    return nullptr;
  }

  const VulkanInstance::Functions& ifn = provider->vulkan_instance_->functions();

  REXLOG_WARN(
      "Available Vulkan physical devices (use the 'vulkan_device' "
      "configuration variable to force a specific device):");
  // For the automatic pick below, the numbers of ui/graphics_adapters.h: a discrete card, then the
  // processor's own graphics, a virtual one, anything else, and a software rasterizer (llvmpipe,
  // lavapipe) last.
  const auto kind_rank = [](VkPhysicalDeviceType type) {
    switch (type) {
      case VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU:
        return 0;
      case VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU:
        return 1;
      case VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU:
        return 2;
      case VK_PHYSICAL_DEVICE_TYPE_CPU:
        return kSoftwareDeviceKind;
      default:
        return 3;
    }
  };
#if !defined(_WIN32)
  // A card the user picked for this process (DRI_PRIME, Mesa's device-select layer) comes first in
  // the loader's order: then that order stands.
  const bool user_picked = std::getenv("DRI_PRIME") || std::getenv("MESA_VK_DEVICE_SELECT");
#else
  const bool user_picked = false;
#endif
  // The card the program chose the renderer for: no other one below.
  const std::optional<RequiredCard> required = GetRequiredVulkanCard();
  std::vector<VkPhysicalDevice> right_devices;
  std::vector<VulkanDeviceInfo> device_infos;
  for (size_t physical_device_index = 0; physical_device_index < physical_devices.size();
       ++physical_device_index) {
    VkPhysicalDeviceProperties physical_device_properties;
    ifn.vkGetPhysicalDeviceProperties(physical_devices[physical_device_index],
                                      &physical_device_properties);
    REXLOG_WARN("* {}: {} ({:04X}:{:04X})", physical_device_index,
                physical_device_properties.deviceName, physical_device_properties.vendorID,
                physical_device_properties.deviceID);
    if (!required || (required->vendor == physical_device_properties.vendorID &&
                      required->device == physical_device_properties.deviceID)) {
      right_devices.push_back(physical_devices[physical_device_index]);
    }
    VulkanDeviceInfo& info = device_infos.emplace_back();
    info.kind = user_picked ? 0 : kind_rank(physical_device_properties.deviceType);
    if (provider->vulkan_instance_->extensions().ext_1_1_KHR_get_physical_device_properties2 &&
        physical_device_properties.apiVersion >= VK_MAKE_API_VERSION(0, 1, 1, 0)) {
      VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES};
      VkPhysicalDeviceProperties2 properties_2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
                                                  &id};
      ifn.vkGetPhysicalDeviceProperties2(physical_devices[physical_device_index], &properties_2);
      if (id.deviceLUIDValid) {
        // Windows' LUID as it lies in memory.
        static_assert(VK_LUID_SIZE == sizeof(uint64_t));
        std::memcpy(&info.luid.emplace(), id.deviceLUID, VK_LUID_SIZE);
      }
    }
  }
  // In the order the Direct3D 12 renderer goes through the cards, so that both take the same one.
  const std::vector<int> ranks =
      RankVulkanDevices(device_infos, physical_devices.size() > 1 ? ListGraphicsAdapters()
                                                                  : std::vector<GraphicsAdapter>());
  std::unordered_map<VkPhysicalDevice, int> device_rank;
  for (size_t i = 0; i < physical_devices.size(); ++i) {
    device_rank[physical_devices[i]] = ranks[i];
  }

  if (REXCVAR_GET(vulkan_device) >= 0 &&
      uint32_t(REXCVAR_GET(vulkan_device)) < physical_devices.size()) {
    provider->vulkan_device_ = VulkanDevice::CreateIfSupported(
        provider->vulkan_instance_.get(), physical_devices[REXCVAR_GET(vulkan_device)],
        with_gpu_emulation, with_presentation);
  }

  if (!provider->vulkan_device_) {
    // By device_rank above, in the loader's order among equals. The loader begins with the card
    // the monitor hangs on: on a laptop the integrated graphics, and D3D12 took exactly those once
    // (Core of Light #164: an Intel UHD 630 next to a GTX 1060). The feature score below only
    // orders devices of one rank: a discrete card without one preferred feature is still far
    // faster than integrated graphics with it.
    std::vector<VkPhysicalDevice> physical_devices_ordered = right_devices;
    if (required && right_devices.empty()) {
      REXLOG_WARN("The graphics card {:04X}:{:04X} is not among the Vulkan devices",
                  required->vendor, required->device);
    }
    std::stable_sort(physical_devices_ordered.begin(), physical_devices_ordered.end(),
                     [&device_rank](VkPhysicalDevice a, VkPhysicalDevice b) {
                       return device_rank.at(a) < device_rank.at(b);
                     });
    bool prefer_geometry_shader = REXCVAR_GET(vulkan_prefer_geometry_shader);
    bool prefer_fragment_stores = REXCVAR_GET(vulkan_prefer_fragment_stores_and_atomics);
    bool prefer_vertex_stores = REXCVAR_GET(vulkan_prefer_vertex_pipeline_stores_and_atomics);
    bool prefer_fill_mode_non_solid = REXCVAR_GET(vulkan_prefer_fill_mode_non_solid);
    if (with_gpu_emulation && physical_devices.size() > 1 &&
        (prefer_geometry_shader || prefer_fragment_stores || prefer_vertex_stores ||
         prefer_fill_mode_non_solid)) {
      struct PhysicalDeviceScore {
        VkPhysicalDevice physical_device;
        uint32_t score;
      };
      std::vector<PhysicalDeviceScore> scored_devices;
      scored_devices.reserve(physical_devices_ordered.size());
      for (const VkPhysicalDevice physical_device : physical_devices_ordered) {
        VkPhysicalDeviceFeatures supported_features = {};
        ifn.vkGetPhysicalDeviceFeatures(physical_device, &supported_features);
        uint32_t score = 0;
        if (prefer_geometry_shader && supported_features.geometryShader) {
          ++score;
        }
        if (prefer_fragment_stores && supported_features.fragmentStoresAndAtomics) {
          ++score;
        }
        if (prefer_vertex_stores && supported_features.vertexPipelineStoresAndAtomics) {
          ++score;
        }
        if (prefer_fill_mode_non_solid && supported_features.fillModeNonSolid) {
          ++score;
        }
        scored_devices.push_back({physical_device, score});
      }

      std::stable_sort(scored_devices.begin(), scored_devices.end(),
                       [&device_rank](const PhysicalDeviceScore& a, const PhysicalDeviceScore& b) {
                         const int rank_a = device_rank.at(a.physical_device);
                         const int rank_b = device_rank.at(b.physical_device);
                         return rank_a != rank_b ? rank_a < rank_b : a.score > b.score;
                       });

      // Taken as it is: with every score equal it is the rank order above (both sorts are
      // stable), and comparing only the first and last score would miss a difference between
      // two devices of one rank in the middle.
      physical_devices_ordered.clear();
      for (const PhysicalDeviceScore& scored_device : scored_devices) {
        physical_devices_ordered.push_back(scored_device.physical_device);
      }
    }

    for (const VkPhysicalDevice physical_device : physical_devices_ordered) {
      provider->vulkan_device_ = VulkanDevice::CreateIfSupported(
          provider->vulkan_instance_.get(), physical_device, with_gpu_emulation, with_presentation);
      if (provider->vulkan_device_) {
        break;
      }
    }

    if (!provider->vulkan_device_) {
      REXLOG_WARN(
          "Couldn't choose a compatible Vulkan physical device or initialize a "
          "Vulkan logical device");
      return nullptr;
    }
  }

  if (with_presentation) {
    provider->ui_samplers_ = UISamplers::Create(provider->vulkan_device_.get());
    if (!provider->ui_samplers_) {
      return nullptr;
    }
  }

  return provider;
}

std::unique_ptr<Presenter> VulkanProvider::CreatePresenter(
    Presenter::HostGpuLossCallback host_gpu_loss_callback) {
  return VulkanPresenter::Create(host_gpu_loss_callback, vulkan_device(), ui_samplers());
}

std::unique_ptr<ImmediateDrawer> VulkanProvider::CreateImmediateDrawer() {
  return VulkanImmediateDrawer::Create(vulkan_device(), ui_samplers());
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
