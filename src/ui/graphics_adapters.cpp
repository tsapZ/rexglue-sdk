#include <rex/ui/graphics_adapters.h>

#include <rex/platform.h>

#if REX_PLATFORM_WIN32
#include <windows.h>

#include <dxcore_interface.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#endif

namespace rex::ui {

namespace {
std::optional<RequiredCard> g_required_card;
}  // namespace

void RequireVulkanCard(RequiredCard card) {
  g_required_card = card;
}

std::optional<RequiredCard> GetRequiredVulkanCard() {
  return g_required_card;
}

std::vector<GraphicsAdapter> ListGraphicsAdapters() {
  std::vector<GraphicsAdapter> adapters;
#if REX_PLATFORM_WIN32
  using Microsoft::WRL::ComPtr;
  ComPtr<IDXGIFactory6> factory;
  if (FAILED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
    return adapters;
  }
  // DXCore says which card is inside a processor, without making a device on it. The DXGI adapter's
  // own memory doesn't: a Ryzen's graphics have a part of the PC's memory set aside as theirs.
  // Windows 10 2004 and newer; it stays loaded.
  ComPtr<IDXCoreAdapterFactory> core_factory;
  if (const HMODULE dxcore = LoadLibraryExW(L"dxcore.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32)) {
    using CreateFactory = HRESULT(STDAPICALLTYPE*)(REFIID, void**);
    const auto create =
        reinterpret_cast<CreateFactory>(GetProcAddress(dxcore, "DXCoreCreateAdapterFactory"));
    if (create) {
      create(IID_PPV_ARGS(&core_factory));
    }
  }
  ComPtr<IDXGIAdapter1> adapter;
  for (UINT i = 0; SUCCEEDED(
           factory->EnumAdapterByGpuPreference(i, DXGI_GPU_PREFERENCE_HIGH_PERFORMANCE,
                                               IID_PPV_ARGS(adapter.ReleaseAndGetAddressOf())));
       ++i) {
    DXGI_ADAPTER_DESC1 desc = {};
    if (FAILED(adapter->GetDesc1(&desc))) {
      continue;
    }
    GraphicsAdapter& card = adapters.emplace_back();
    card.luid = uint64_t(uint32_t(desc.AdapterLuid.HighPart)) << 32 | desc.AdapterLuid.LowPart;
    card.vendor = desc.VendorId;
    card.device = desc.DeviceId;
    card.subsystem = desc.SubSysId;
    card.revision = desc.Revision;
    card.software = (desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) != 0;
    // Fails for the second entry of a card with a virtual screen (seen with an RX 6800 XT).
    ComPtr<IDXCoreAdapter> core_adapter;
    bool integrated = false;
    if (core_factory &&
        SUCCEEDED(core_factory->GetAdapterByLuid(desc.AdapterLuid, IID_PPV_ARGS(&core_adapter))) &&
        core_adapter->IsPropertySupported(DXCoreAdapterProperty::IsIntegrated) &&
        SUCCEEDED(core_adapter->GetProperty(DXCoreAdapterProperty::IsIntegrated, &integrated))) {
      card.integrated = integrated;
    }
  }
#endif
  return adapters;
}

}  // namespace rex::ui
