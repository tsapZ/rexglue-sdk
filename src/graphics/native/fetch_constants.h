#pragma once

#include <rex/graphics/flags.h>
#include <rex/graphics/xenos.h>

namespace rex::graphics::native {

// Whether a fetch constant is used as a vertex buffer or a texture. With
// gpu_allow_invalid_fetch_constants on, a constant of the "invalid" type of the same kind is used
// anyway, as the D3D12 and Vulkan Xenos backends do (their vertex buffer and texture cache
// checks). Games that fill a fetch constant's type bits wrongly but its address correctly were
// drawn there and lost their draws (vertices) or textures (zero fallback) here.
inline bool UsableVertexFetch(xenos::FetchConstantType type) {
  return type == xenos::FetchConstantType::kVertex ||
         (type == xenos::FetchConstantType::kInvalidVertex &&
          REXCVAR_GET(gpu_allow_invalid_fetch_constants));
}

inline bool UsableTextureFetch(xenos::FetchConstantType type) {
  return type == xenos::FetchConstantType::kTexture ||
         (type == xenos::FetchConstantType::kInvalidTexture &&
          REXCVAR_GET(gpu_allow_invalid_fetch_constants));
}

}  // namespace rex::graphics::native
