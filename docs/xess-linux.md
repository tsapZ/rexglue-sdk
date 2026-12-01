# XeSS on native Linux (staging bridge)

This directory documents the Linux Vulkan bridge under `tools/xess-linux/`. It lets a
native Linux Vulkan application run Intel XeSS through the user's own, unmodified
Windows `libxess.dll` under Wine — without an Intel Linux port and without vendoring
any Intel code.

## Architecture

Three pieces cooperate:

- **`librex_xess_shim.so`** — native Linux ELF. The game `dlopen`s it, hands over its
  `VkInstance`/`VkPhysicalDevice`/`VkDevice`, and calls `rex_xess_shim_execute` once per
  frame. The shim stages the caller's `VkImage`s to host memory, writes them to shared
  memory, and copies the upscaled result back into the caller's output `VkImage`.
- **`xess_wine_helper.exe`** — Windows PE32+ built from this repository with MinGW. It
  runs under Wine, `LoadLibraryA`s the user's `libxess.dll`, creates its own Vulkan 1.3
  instance/device with the extensions and feature chain XeSS asks for, records
  `xessVKExecute`, and writes the result back to shared memory.
- **`/dev/shm` IPC** — pixel buffers. The shim creates two POSIX shared-memory objects:
  - input: `[color][depth][velocity]`, each `in_w * in_h * 4` bytes
  - output: `[color out]`, `out_w * out_h * 4` bytes

  Only object names and small control structs cross the wire. Control traffic is TCP on
  `127.0.0.1`: Wine 11.22's `ws2_32` does not implement `AF_UNIX`, so the shim binds an
  ephemeral loopback port and passes it to the helper on the command line.

### Per-frame flow

1. The shim copies the caller's color/depth/velocity images to a host-visible staging
   buffer and `pwrite`s them into the input shm object.
2. It sends an `EXECUTE` request (dimensions, formats, jitter, reset, quality) naming the
   shm objects.
3. The helper reads the input shm, uploads the planes into its own Vulkan images, calls
   `xessVKExecute`, and times the submit-to-fence of that command buffer.
4. The helper copies the upscaled image into the output shm.
5. The shim `pread`s the output shm and copies it into the caller's output `VkImage`.

The helper reports upload, execute, readback and total timings; the shim exposes them
through `RexXessShimExecuteDesc::out_*_us`.

### Failure behavior

- `rex_xess_shim_probe` validates the DLL as an AMD64 PE32+ DLL before Wine starts.
- Every socket operation has a deadline; a helper that dies or closes its socket tears the
  context down instead of hanging the game.
- A failed execute is terminal: the context is marked dead, the helper is reaped, the shm
  objects are unlinked, and later calls return `REX_XESS_IPC_ERROR_NO_CONTEXT`.
- `rex_xess_shim_destroy` is safe on a dead context.

## Clean-room boundary

- The repository contains **no Intel SDK headers, binaries, or code**. `rex_xess_abi.h`
  is a hand-written declaration of only the names, numeric values and field order that
  cross the DLL boundary.
- The user supplies their own unmodified `libxess.dll` at runtime. It is loaded, never
  copied, patched, or redistributed.
- When the user has Intel's headers locally, `abi_check.cpp` can be built against them to
  `static_assert` every size, offset and enum value in `rex_xess_abi.h`. The Intel headers
  are referenced only through the `XESS_SDK_INC` path and are never committed.
- No GPL code is used.

## Build

Requirements: `clang++`, `x86_64-w64-mingw32-g++`, Vulkan headers and loader, and Wine.

```sh
# Clean-room build (no Intel headers needed).
tools/xess-linux/build.sh

# Optional: prove the hand-written ABI against your SDK headers.
XESS_SDK_INC=/path/to/inc/xess tools/xess-linux/build.sh

# Optional: point at a specific Vulkan-Headers checkout.
VULKAN_HEADERS_INC=/path/to/vulkan-headers/include tools/xess-linux/build.sh
```

Outputs land in `out/xess-linux/` (git-ignored):

| File | Purpose |
| --- | --- |
| `librex_xess_shim.so` | Native Linux shim the game loads |
| `xess_wine_helper.exe` | Wine-hosted helper |
| `test_xess_linux` | End-to-end RADV test |
| `abi_check` | Optional ABI proof against local SDK headers |

## Runtime configuration

| Variable | Meaning | Default |
| --- | --- | --- |
| `REX_XESS_LIB` | Path to the user's `libxess.dll` (Unix path or `Z:\` path) | required |
| `REX_XESS_WINE` | Wine executable | `wine` |
| `REX_XESS_CREATE_TIMEOUT_MS` | Create/handshake deadline | `180000` |
| `REX_XESS_EXECUTE_TIMEOUT_MS` | Per-frame deadline | `60000` |

The create descriptor also accepts `dll_path`, `helper_path`, `wine_path`, and
`shm_prefix` overrides; by default the helper is found next to the `.so`.

### Game integration

1. `dlopen("librex_xess_shim.so")` and resolve the `rex_xess_shim_*` exports.
2. `rex_xess_shim_probe(path, &probe)` to validate the DLL.
3. `rex_xess_shim_create(&desc, &info)` with the game's Vulkan handles and formats.
4. Call `rex_xess_shim_execute` per frame with the input images and output image (or
   host pointers when `host_pointers` is set).
5. Call `rex_xess_shim_destroy` at shutdown.

### Running the test

```sh
REX_XESS_LIB=/path/to/libxess.dll out/xess-linux/test_xess_linux
# or
out/xess-linux/test_xess_linux /path/to/libxess.dll
```

The test allocates 1280x720 color/depth/velocity and a 2560x1440 output, runs five frames
with reset and varying jitter, and checks that the output is non-zero, high-entropy,
distinct per frame, and responsive to jitter.

## Linux staging limitations

This is a correctness and validation bridge, not a shipping render path:

- **Staging cost dominates.** Pixels round-trip through host memory and `/dev/shm` on both
  sides. On the tested RX 9070 XT the XeSS GPU execute itself is ~1.4–2.1 ms, while the
  whole request is tens of milliseconds — fine for tests, not for 60 fps.
- **Separate Vulkan devices.** The helper owns its own device; the game's device is used
  only for the shim's staging copies. There is no shared device or external memory.
- **Fixed formats.** Inputs must be `R8G8B8A8_UNORM` (or `A2B10G10R10_UNORM_PACK32`) color,
  `D32_SFLOAT` or `R32_SFLOAT` depth, and `R16G16_SFLOAT` velocity. The requested input resolution must
  match `xessGetInputResolution` for the chosen quality mode.
- **Wine transport.** Control traffic uses TCP loopback because Wine's `ws2_32` lacks
  `AF_UNIX`. One helper process is spawned per shim context.
- **Device selection.** The helper uses the first enumerated Vulkan physical device; there
  is no per-adapter selection.
- **Version reporting.** The tested 3.0.2 package reports `xessGetVersion = 2.0.2`; an
  Intel XeFX version of `0.0.0` indicates the DP4a-class path on RADV.
- RADV prints its usual "not a conformant Vulkan implementation" warning; this is expected.
