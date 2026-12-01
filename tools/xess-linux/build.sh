#!/usr/bin/env bash
# Build the native Linux Vulkan XeSS bridge:
#   out/xess-linux/librex_xess_shim.so   (clang++ -shared, dlopen'd by the game)
#   out/xess-linux/xess_wine_helper.exe  (x86_64-w64-mingw32-g++, run under Wine)
#   out/xess-linux/test_xess_linux       (native RADV end-to-end test)
#   out/xess-linux/abi_check             (optional static_assert check vs the SDK)
#
# The user's libxess.dll is never copied into the repository. Override the
# Vulkan-Headers include root with VULKAN_HEADERS_INC and the SDK header
# directory with XESS_SDK_INC.
set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(git -C "$HERE/../.." rev-parse --show-toplevel)
OUT="$ROOT/out/xess-linux"
mkdir -p "$OUT"

for tool in clang++ x86_64-w64-mingw32-g++; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        echo "error: $tool is required" >&2
        exit 1
    fi
done

# Native and cross builds use different include roots. /usr/include is correct
# for the Linux ELF builds; the MinGW build only gets the Vulkan headers staged
# into a clean directory so it cannot pick up glibc headers by accident.
NATIVE_VK_INC="${VULKAN_HEADERS_INC:-}"
if [ -z "$NATIVE_VK_INC" ] || [ ! -f "$NATIVE_VK_INC/vulkan/vulkan.h" ]; then
    NATIVE_VK_INC=""
    for candidate in \
        "$ROOT/thirdparty/vulkan-headers/include" \
        "$HOME/.cache/xess-win/include" \
        /usr/include; do
        if [ -f "$candidate/vulkan/vulkan.h" ]; then
            NATIVE_VK_INC="$candidate"
            break
        fi
    done
fi
if [ -z "$NATIVE_VK_INC" ]; then
    echo "error: Vulkan headers not found; set VULKAN_HEADERS_INC" >&2
    exit 1
fi

MINGW_VK_INC="$OUT/vk-inc"
rm -rf "$MINGW_VK_INC"
mkdir -p "$MINGW_VK_INC"
cp -a "$NATIVE_VK_INC/vulkan" "$MINGW_VK_INC/"
if [ -d "$NATIVE_VK_INC/vk_video" ]; then
    cp -a "$NATIVE_VK_INC/vk_video" "$MINGW_VK_INC/"
fi

echo "Vulkan headers: $NATIVE_VK_INC"
echo "building librex_xess_shim.so"
clang++ -std=c++17 -O2 -fPIC -shared -fvisibility=hidden \
    -I"$NATIVE_VK_INC" -I"$HERE" \
    "$HERE/rex_xess_shim.cpp" -o "$OUT/librex_xess_shim.so" -ldl

echo "building xess_wine_helper.exe"
x86_64-w64-mingw32-g++ -std=c++17 -O2 -static \
    -I"$MINGW_VK_INC" -I"$HERE" \
    "$HERE/xess_wine_helper.cpp" -o "$OUT/xess_wine_helper.exe" -lws2_32

echo "building test_xess_linux"
clang++ -std=c++17 -O2 \
    -I"$NATIVE_VK_INC" -I"$HERE" \
    "$HERE/test_xess_linux.cpp" -o "$OUT/test_xess_linux" -lvulkan -ldl

SDK_INC="${XESS_SDK_INC:-}"
if [ -n "$SDK_INC" ] && [ -f "$SDK_INC/xess_vk.h" ]; then
    echo "building abi_check against $SDK_INC"
    clang++ -std=c++17 -O2 \
        -I"$NATIVE_VK_INC" -I"$HERE" -I"$SDK_INC" \
        -DREX_XESS_SDK_INC="\"$SDK_INC/xess_vk.h\"" \
        "$HERE/abi_check.cpp" -o "$OUT/abi_check"
    "$OUT/abi_check"
else
    echo "abi_check skipped: set XESS_SDK_INC to your xess headers (xess.h, xess_vk.h)"
fi

echo "built into $OUT"
echo "run: $OUT/test_xess_linux"
