// Compile-time ABI proof for the clean-room XeSS Vulkan structs.
//
// build.sh compiles this with
//   -DREX_XESS_SDK_INC='"/path/to/inc/xess/xess_vk.h"'
// when the SDK headers are present. rex_xess_abi.h then static_asserts every
// size, offset and enum value against Intel's xess.h / xess_vk.h. A successful
// run means the bridge's hand-written contract still matches the user's SDK.
#include <cstdio>

#include "rex_xess_abi.h"

#ifndef REX_XESS_SDK_INC
#error "abi_check.cpp must be built with -DREX_XESS_SDK_INC='\"/path/to/inc/xess/xess_vk.h\"'"
#endif

int main() {
    std::printf("ABI OK: version=%zu 2d=%zu image_view=%zu execute=%zu init=%zu\n", sizeof(RexXessVersion),
                sizeof(RexXess2D), sizeof(RexXessImageView), sizeof(RexXessExecuteParams), sizeof(RexXessInitParams));
    return 0;
}
