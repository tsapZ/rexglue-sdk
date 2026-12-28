/**
 * @file        ui/d3d12/d3d12_provider_ahead.h
 * @brief       Whether a Direct3D 12 device can be made, before a renderer is loaded
 *
 * @remarks     Apart from d3d12_provider.h: a program built with the SDK needs none of its headers.
 */

#pragma once

namespace rex::ui::d3d12 {

// Makes the provider before the graphics system asks for it, to find out whether one can be made
// (D3D12Provider::Create ends the program when not); the next D3D12Provider::Create takes it. From
// the UI thread.
bool CreateProviderAhead();

}  // namespace rex::ui::d3d12
