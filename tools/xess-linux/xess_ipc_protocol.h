// Shared framing for the native-Linux -> Wine XeSS helper bridge.
//
// Transport is TCP over 127.0.0.1. Wine 11.22's ws2_32 rejects AF_UNIX with
// WSAEAFNOSUPPORT (10047), so the shim binds an ephemeral loopback port and
// passes it to the helper on the command line. Pixels never travel through the
// socket: the shim creates two POSIX shared-memory objects in /dev/shm and only
// names travel over the wire.
//
//     in shm  : [ color ][ depth ][ velocity ]   (each in_w*in_h*4, 4 bytes/px)
//     out shm : [ color out ]                    (out_w*out_h*4, 4 bytes/px)
//
// Every integer is little-endian; both sides are x86-64. The structs are packed
// to 8 so the Linux and Windows compilers agree without -mms-bitfields games.
#pragma once

#include <stdint.h>

#define REX_XESS_IPC_MAGIC 0x53455858u  // 'XXES'
#define REX_XESS_IPC_VERSION 1u

#define REX_XESS_IPC_NAME_MAX 96
#define REX_XESS_IPC_PATH_MAX 512

// Commands. A command is sent as a bare uint32_t, followed by the matching
// request struct.
enum {
    REX_XESS_IPC_CMD_CREATE = 1,
    REX_XESS_IPC_CMD_EXECUTE = 2,
    REX_XESS_IPC_CMD_DESTROY = 3,
    REX_XESS_IPC_CMD_QUERY = 4,
};

// Positive status values are transport/bridge errors. Negative values are
// xess_result_t codes returned by the user's DLL, passed through verbatim.
enum {
    REX_XESS_IPC_OK = 0,
    REX_XESS_IPC_ERROR_BAD_MAGIC = 1,
    REX_XESS_IPC_ERROR_BAD_VERSION = 2,
    REX_XESS_IPC_ERROR_NO_CONTEXT = 3,
    REX_XESS_IPC_ERROR_IO = 4,
    REX_XESS_IPC_ERROR_UNSUPPORTED_FORMAT = 5,
    REX_XESS_IPC_ERROR_INPUT_RESOLUTION = 6,
    REX_XESS_IPC_ERROR_INIT = 7,
    REX_XESS_IPC_ERROR_EXECUTE = 8,
    REX_XESS_IPC_ERROR_SHM = 9,
    REX_XESS_IPC_ERROR_INVALID_ARGUMENT = 10,
    REX_XESS_IPC_ERROR_VULKAN = 11,
    REX_XESS_IPC_ERROR_DLL = 12,
};

#pragma pack(push, 8)

typedef struct RexXessIpcCreateRequest {
    uint32_t magic;
    uint32_t version;
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t color_format;  // VkFormat numeric
    uint32_t depth_format;  // VkFormat numeric
    uint32_t mv_format;     // VkFormat numeric
    uint32_t quality_mode;  // xess_quality_settings_t numeric
    uint32_t init_flags;    // xess_init_flags_t numeric
    uint32_t inverted_depth;
    char dll_path[REX_XESS_IPC_PATH_MAX];  // optional override, Unix or Z:\ path
} RexXessIpcCreateRequest;

typedef struct RexXessIpcCreateReply {
    uint32_t magic;
    uint32_t version;
    int32_t status;
    uint32_t xess_major;
    uint32_t xess_minor;
    uint32_t xess_patch;
    uint32_t xess_reserved;
    uint32_t intel_major;
    uint32_t intel_minor;
    uint32_t intel_patch;
    uint32_t input_w;  // actual input resolution required by this quality mode
    uint32_t input_h;
    uint32_t reserved[3];
} RexXessIpcCreateReply;

typedef struct RexXessIpcExecuteRequest {
    uint32_t magic;
    uint32_t version;
    uint32_t in_w;
    uint32_t in_h;
    uint32_t out_w;
    uint32_t out_h;
    uint32_t color_format;
    uint32_t depth_format;
    uint32_t mv_format;
    float jitter_x;
    float jitter_y;
    float frame_ms;
    float pre_exposure;
    uint32_t reset;
    uint32_t depth_valid;
    uint32_t mv_valid;
    uint32_t quality_mode;
    uint32_t inverted_depth;
    char in_shm_name[REX_XESS_IPC_NAME_MAX];   // basename under /dev/shm
    char out_shm_name[REX_XESS_IPC_NAME_MAX];  // basename under /dev/shm
} RexXessIpcExecuteRequest;

typedef struct RexXessIpcExecuteReply {
    uint32_t magic;
    uint32_t version;
    int32_t status;
    uint32_t execute_us;  // GPU execute command buffer, submit -> fence
    uint32_t upload_us;   // input upload command buffer
    uint32_t readback_us; // output readback command buffer
    uint32_t total_us;    // whole helper-side request
    uint32_t reserved[4];
} RexXessIpcExecuteReply;

typedef struct RexXessIpcQueryReply {
    uint32_t magic;
    uint32_t version;
    int32_t status;
    uint32_t xess_major;
    uint32_t xess_minor;
    uint32_t xess_patch;
    uint32_t intel_major;
    uint32_t intel_minor;
    uint32_t intel_patch;
    uint32_t reserved[3];
} RexXessIpcQueryReply;

#pragma pack(pop)

#if defined(__cplusplus)
static_assert(sizeof(RexXessIpcCreateRequest) == 4 * 12 + REX_XESS_IPC_PATH_MAX, "create request layout");
static_assert(sizeof(RexXessIpcCreateReply) == 4 * 15, "create reply layout");
static_assert(sizeof(RexXessIpcExecuteRequest) == 4 * 18 + 2 * REX_XESS_IPC_NAME_MAX, "execute request layout");
static_assert(sizeof(RexXessIpcExecuteReply) == 4 * 11, "execute reply layout");
static_assert(sizeof(RexXessIpcQueryReply) == 4 * 12, "query reply layout");
#endif
