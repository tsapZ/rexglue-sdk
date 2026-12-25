/**
 * @file        ui/vulkan/provider_ahead.h
 * @brief       Whether a Vulkan device can be made, before a renderer is loaded
 *
 * @remarks     Apart from provider.h, whose headers a program built with the SDK doesn't have.
 */

#pragma once

namespace rex::ui::vulkan {

// Makes the provider for the GPU emulation with presentation before the graphics system asks for
// it, to find out whether one can be made; the next VulkanProvider::Create for the same takes it.
// From the UI thread, before any other use of Vulkan.
bool CreateProviderAhead();

}  // namespace rex::ui::vulkan
