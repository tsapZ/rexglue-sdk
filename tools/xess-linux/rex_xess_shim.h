// Public C ABI of librex_xess_shim.so.
//
// A native Linux Vulkan application dlopens this library, creates a context
// with its own VkDevice, and calls execute per frame. The shim proxies the work
// to a Wine-hosted helper that runs the user's unmodified libxess.dll.
#pragma once

#include <stdint.h>

#include <vulkan/vulkan.h>

#include "rex_xess_abi.h"

#ifdef __cplusplus
extern "C" {
#endif

#define REX_XESS_SHIM_ABI_VERSION 1u
#define REX_XESS_SHIM_PATH_MAX 1024

#if defined(_WIN32)
#define REX_XESS_SHIM_API
#else
#define REX_XESS_SHIM_API __attribute__((visibility("default")))
#endif

typedef struct RexXessShimContext RexXessShimContext;

typedef struct RexXessShimProbe {
    uint32_t struct_size;
    int32_t ok;
    uint32_t pe_machine;
    uint32_t pe_image_size;
    char dll_path[REX_XESS_SHIM_PATH_MAX];
    char message[256];
} RexXessShimProbe;

typedef struct RexXessShimInfo {
    uint32_t struct_size;
    uint32_t abi_version;
    uint32_t xess_major;
    uint32_t xess_minor;
    uint32_t xess_patch;
    uint32_t intel_major;
    uint32_t intel_minor;
    uint32_t intel_patch;
    uint32_t input_w;
    uint32_t input_h;
    uint32_t output_w;
    uint32_t output_h;
    char dll_path[REX_XESS_SHIM_PATH_MAX];
} RexXessShimInfo;

typedef struct RexXessShimCreateDesc {
    uint32_t struct_size;
    VkInstance instance;
    VkPhysicalDevice physical_device;
    VkDevice device;
    PFN_vkGetInstanceProcAddr get_instance_proc_addr;  // optional
    PFN_vkGetDeviceProcAddr get_device_proc_addr;      // optional
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    VkFormat color_format;
    VkFormat depth_format;
    VkFormat mv_format;
    uint32_t quality_mode;   // REX_XESS_QUALITY_*
    uint32_t init_flags;     // REX_XESS_INIT_FLAG_*
    uint32_t inverted_depth;
    uint32_t host_pointers;  // 1: execute reads/writes host memory, no VkImages
    const char* dll_path;    // optional, otherwise REX_XESS_LIB / XDG data dir
    const char* helper_path; // optional, otherwise next to this .so
    const char* wine_path;   // optional, otherwise REX_XESS_WINE / "wine"
    const char* shm_prefix;  // optional, otherwise rex-xess-<pid>-<slot>
    uint32_t reserved[8];
} RexXessShimCreateDesc;

typedef struct RexXessShimExecuteDesc {
    uint32_t struct_size;
    VkImage color_image;
    VkImage depth_image;
    VkImage mv_image;
    VkImage output_image;
    VkImageLayout color_layout;
    VkImageLayout depth_layout;
    VkImageLayout mv_layout;
    VkImageLayout output_layout;
    const void* color_host;
    const void* depth_host;
    const void* mv_host;
    void* output_host;
    uint32_t in_w;  // 0: use create dimensions
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    float jitter_x;
    float jitter_y;
    float frame_ms;
    float pre_exposure;
    uint32_t reset;
    uint32_t depth_valid;
    uint32_t mv_valid;
    uint32_t quality_mode;
    uint32_t inverted_depth;
    uint32_t reserved0;
    uint32_t* out_execute_us;   // optional helper-reported GPU execute time
    uint32_t* out_upload_us;    // optional helper-reported upload time
    uint32_t* out_readback_us;  // optional helper-reported readback time
    uint32_t* out_total_us;     // optional helper-reported total time
    uint32_t reserved[4];
} RexXessShimExecuteDesc;

REX_XESS_SHIM_API uint32_t rex_xess_shim_abi_version(void);

// Resolves and validates the user-supplied libxess.dll (PE32+ x86-64 DLL) without
// starting Wine. Returns 1 when the file looks usable, 0 otherwise.
REX_XESS_SHIM_API int rex_xess_shim_probe(const char* dll_path, RexXessShimProbe* out);

// Starts the Wine helper and initialises XeSS. Returns NULL on failure; info is
// filled with the exact xessGetVersion when it succeeds.
REX_XESS_SHIM_API RexXessShimContext* rex_xess_shim_create(const RexXessShimCreateDesc* desc,
                                                          RexXessShimInfo* out_info);

// Runs one frame through the helper. Returns 0 on success, a negative XeSS
// result or a positive bridge error on failure. Failures are terminal: the
// context is torn down so a dead helper can never hang the game.
REX_XESS_SHIM_API int rex_xess_shim_execute(RexXessShimContext* context, const RexXessShimExecuteDesc* desc);

REX_XESS_SHIM_API void rex_xess_shim_destroy(RexXessShimContext* context);

#ifdef __cplusplus
}
#endif
