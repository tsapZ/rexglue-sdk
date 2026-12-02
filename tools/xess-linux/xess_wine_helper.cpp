// xess_wine_helper.exe — Windows PE run under Wine.
//
// Hosts the user's unmodified Intel libxess.dll (loaded with LoadLibraryA, never
// copied, patched or disassembled) and serves upscale requests from the native
// Linux shim. The helper creates its own Vulkan 1.3 instance/device with the
// extensions and feature chain XeSS asks for, uploads pixels from /dev/shm,
// records xessVKExecute, and writes the result back to /dev/shm.
//
// Transport: TCP on 127.0.0.1. The shim binds an ephemeral port and passes it on
// the command line; Wine 11.22's ws2_32 does not implement AF_UNIX (socket()
// returns WSAEAFNOSUPPORT 10047), which is why loopback is used.
//
// Build (from tools/xess-linux/build.sh):
//   x86_64-w64-mingw32-g++ -std=c++17 -O2 -static
//       -I<vulkan headers> -I. xess_wine_helper.cpp -o xess_wine_helper.exe -lws2_32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>

#include <chrono>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "rex_xess_abi.h"
#include "xess_ipc_protocol.h"

namespace {

constexpr uint32_t kInvalid = UINT32_MAX;

struct Helper {
    HMODULE dll = nullptr;
    std::string dll_path;

    RexXessGetVersionFn get_version = nullptr;
    RexXessGetIntelXeFXVersionFn get_intel_version = nullptr;
    RexXessGetInputResolutionFn get_input_resolution = nullptr;
    RexXessVKGetRequiredInstanceExtensionsFn get_instance_extensions = nullptr;
    RexXessVKGetRequiredDeviceExtensionsFn get_device_extensions = nullptr;
    RexXessVKGetRequiredDeviceFeaturesFn get_device_features = nullptr;
    RexXessVKCreateContextFn create_context = nullptr;
    RexXessVKInitFn init = nullptr;
    RexXessVKExecuteFn execute = nullptr;
    RexXessDestroyContextFn destroy_context = nullptr;

    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = kInvalid;

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer upload_cb = VK_NULL_HANDLE;
    VkCommandBuffer execute_cb = VK_NULL_HANDLE;
    VkCommandBuffer readback_cb = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    VkImage color = VK_NULL_HANDLE;
    VkImage depth = VK_NULL_HANDLE;
    VkImage velocity = VK_NULL_HANDLE;
    VkImage output = VK_NULL_HANDLE;
    VkDeviceMemory color_mem = VK_NULL_HANDLE;
    VkDeviceMemory depth_mem = VK_NULL_HANDLE;
    VkDeviceMemory velocity_mem = VK_NULL_HANDLE;
    VkDeviceMemory output_mem = VK_NULL_HANDLE;
    VkImageView color_view = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    VkImageView velocity_view = VK_NULL_HANDLE;
    VkImageView output_view = VK_NULL_HANDLE;

    VkBuffer in_staging = VK_NULL_HANDLE;
    VkBuffer out_staging = VK_NULL_HANDLE;
    VkDeviceMemory in_staging_mem = VK_NULL_HANDLE;
    VkDeviceMemory out_staging_mem = VK_NULL_HANDLE;
    void* in_map = nullptr;
    void* out_map = nullptr;
    VkDeviceSize in_bytes = 0;
    VkDeviceSize out_bytes = 0;

    // Persistent mapped views of the shim's unlinked /dev/shm objects.
    HANDLE in_file = INVALID_HANDLE_VALUE;
    HANDLE out_file = INVALID_HANDLE_VALUE;
    HANDLE in_mapping = nullptr;
    HANDLE out_mapping = nullptr;
    void* in_view = nullptr;
    void* out_view = nullptr;

    RexXessContextHandle context = nullptr;
    uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat mv_format = VK_FORMAT_UNDEFINED;
    uint32_t quality = 0;
    uint32_t init_flags = 0;
    uint32_t inverted_depth = 0;
    bool first_frame = true;
};

Helper g;

PFN_vkGetInstanceProcAddr pGetInstanceProcAddr = nullptr;
PFN_vkGetDeviceProcAddr pGetDeviceProcAddr = nullptr;
PFN_vkCreateInstance pCreateInstance = nullptr;

// Device functions are resolved once after vkCreateDevice.
#define REX_DEVICE_FUNCS(X)            \
    X(vkGetDeviceQueue)                \
    X(vkCreateImage)                   \
    X(vkDestroyImage)                  \
    X(vkGetImageMemoryRequirements)    \
    X(vkCreateImageView)               \
    X(vkDestroyImageView)              \
    X(vkAllocateMemory)                \
    X(vkFreeMemory)                    \
    X(vkBindImageMemory)               \
    X(vkCreateBuffer)                  \
    X(vkDestroyBuffer)                 \
    X(vkGetBufferMemoryRequirements)   \
    X(vkBindBufferMemory)              \
    X(vkMapMemory)                     \
    X(vkUnmapMemory)                   \
    X(vkCreateCommandPool)             \
    X(vkDestroyCommandPool)            \
    X(vkAllocateCommandBuffers)        \
    X(vkFreeCommandBuffers)            \
    X(vkBeginCommandBuffer)            \
    X(vkEndCommandBuffer)              \
    X(vkResetFences)                   \
    X(vkCreateFence)                   \
    X(vkDestroyFence)                  \
    X(vkQueueSubmit)                   \
    X(vkWaitForFences)                 \
    X(vkDeviceWaitIdle)                \
    X(vkCmdPipelineBarrier)            \
    X(vkCmdCopyBufferToImage)          \
    X(vkCmdCopyImageToBuffer)

#define REX_DECLARE_DEVICE_FN(name) PFN_##name p##name = nullptr;
REX_DEVICE_FUNCS(REX_DECLARE_DEVICE_FN)
#undef REX_DECLARE_DEVICE_FN

void log(const char* format, ...) {
    va_list args;
    va_start(args, format);
    std::vfprintf(stderr, format, args);
    va_end(args);
    std::fflush(stderr);
}

// Reads the per-session token that the shim placed in the child environment,
// then removes it immediately so it cannot be inherited or observed later.
// Fails closed when the variable is absent, the wrong length, or not hex.
bool read_env_token(uint8_t token[REX_XESS_IPC_TOKEN_BYTES]) {
    char buffer[128] = {};
    const DWORD length =
        GetEnvironmentVariableA("REX_XESS_IPC_TOKEN", buffer, (DWORD)sizeof(buffer));
    SetEnvironmentVariableA("REX_XESS_IPC_TOKEN", nullptr);
    const bool ok = length == REX_XESS_IPC_TOKEN_HEX &&
                    rex_xess_ipc_hex_decode(buffer, (size_t)length, token);
    SecureZeroMemory(buffer, sizeof(buffer));
    return ok;
}

std::string unix_to_win(const std::string& path) {
    if (path.size() >= 2 && path[1] == ':') return path;  // already a drive path
    if (path.empty() || path[0] != '/') return path;
    std::string out = "Z:";
    for (char c : path) out += (c == '/') ? '\\' : c;
    return out;
}

std::string dirname_of(const std::string& path) {
    size_t slash = path.find_last_of("\\/");
    return slash == std::string::npos ? std::string() : path.substr(0, slash);
}

// Releases the persistent /dev/shm views. Safe to call repeatedly.
void release_shm_mappings() {
    if (g.in_view) {
        UnmapViewOfFile(g.in_view);
        g.in_view = nullptr;
    }
    if (g.out_view) {
        UnmapViewOfFile(g.out_view);
        g.out_view = nullptr;
    }
    if (g.in_mapping) {
        CloseHandle(g.in_mapping);
        g.in_mapping = nullptr;
    }
    if (g.out_mapping) {
        CloseHandle(g.out_mapping);
        g.out_mapping = nullptr;
    }
    if (g.in_file != INVALID_HANDLE_VALUE) {
        CloseHandle(g.in_file);
        g.in_file = INVALID_HANDLE_VALUE;
    }
    if (g.out_file != INVALID_HANDLE_VALUE) {
        CloseHandle(g.out_file);
        g.out_file = INVALID_HANDLE_VALUE;
    }
}

// A shm basename must not escape the shm directory.
bool valid_shm_name(const char* name, size_t capacity) {
    size_t length = 0;
    while (length < capacity && name[length]) {
        const char c = name[length];
        if (c == '/' || c == '\\' || c == ':') return false;
        length++;
    }
    return length > 0 && length < capacity;
}

bool map_shm_file(const std::string& win_path, VkDeviceSize expected, HANDLE* file, HANDLE* mapping,
                  void** view) {
    HANDLE handle = CreateFileA(win_path.c_str(), GENERIC_READ | GENERIC_WRITE,
                                FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr, OPEN_EXISTING,
                                FILE_ATTRIBUTE_NORMAL, nullptr);
    if (handle == INVALID_HANDLE_VALUE) {
        log("helper: cannot open %s (error %lu)\n", win_path.c_str(), GetLastError());
        return false;
    }
    LARGE_INTEGER size = {};
    if (!GetFileSizeEx(handle, &size) || (uint64_t)size.QuadPart != (uint64_t)expected) {
        log("helper: %s has unexpected size %lld (want %llu)\n", win_path.c_str(),
            (long long)size.QuadPart, (unsigned long long)expected);
        CloseHandle(handle);
        return false;
    }
    const DWORD high = (DWORD)((uint64_t)expected >> 32);
    const DWORD low = (DWORD)((uint64_t)expected & 0xFFFFFFFFull);
    HANDLE section = CreateFileMappingA(handle, nullptr, PAGE_READWRITE, high, low, nullptr);
    if (!section) {
        log("helper: CreateFileMappingA(%s) failed: %lu\n", win_path.c_str(), GetLastError());
        CloseHandle(handle);
        return false;
    }
    void* base = MapViewOfFile(section, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, (SIZE_T)expected);
    if (!base) {
        log("helper: MapViewOfFile(%s) failed: %lu\n", win_path.c_str(), GetLastError());
        CloseHandle(section);
        CloseHandle(handle);
        return false;
    }
    *file = handle;
    *mapping = section;
    *view = base;
    return true;
}

bool validate_pe(const std::string& win_path, uint32_t* machine, uint32_t* image_size, char* error,
                 size_t error_size) {
    HANDLE file = CreateFileA(win_path.c_str(), GENERIC_READ, FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                              OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) {
        std::snprintf(error, error_size, "cannot open (error %lu)", GetLastError());
        return false;
    }
    unsigned char header[4096] = {};
    DWORD got = 0;
    BOOL read_ok = ReadFile(file, header, sizeof(header), &got, nullptr);
    LARGE_INTEGER size = {};
    GetFileSizeEx(file, &size);
    CloseHandle(file);
    if (!read_ok || got < 64) {
        std::snprintf(error, error_size, "cannot read DOS header");
        return false;
    }
    const uint16_t mz = (uint16_t)(header[0] | (header[1] << 8));
    if (mz != 0x5A4D) {
        std::snprintf(error, error_size, "missing MZ signature");
        return false;
    }
    const int32_t pe_offset = (int32_t)(header[0x3C] | (header[0x3D] << 8) | (header[0x3E] << 16) |
                                        ((uint32_t)header[0x3F] << 24));
    if (pe_offset < 0 || (uint32_t)pe_offset + 24u + 60u > got) {
        std::snprintf(error, error_size, "bad e_lfanew");
        return false;
    }
    const unsigned char* pe = header + pe_offset;
    if (!(pe[0] == 'P' && pe[1] == 'E' && pe[2] == 0 && pe[3] == 0)) {
        std::snprintf(error, error_size, "missing PE signature");
        return false;
    }
    const uint16_t pe_machine = (uint16_t)(pe[4] | (pe[5] << 8));
    const uint16_t characteristics = (uint16_t)(pe[22] | (pe[23] << 8));
    const unsigned char* optional = pe + 24;
    const uint16_t magic = (uint16_t)(optional[0] | (optional[1] << 8));
    if (pe_machine != 0x8664) {
        std::snprintf(error, error_size, "machine 0x%x is not AMD64", pe_machine);
        return false;
    }
    if (magic != 0x20B) {
        std::snprintf(error, error_size, "optional header 0x%x is not PE32+", magic);
        return false;
    }
    if (!(characteristics & 0x2000)) {
        std::snprintf(error, error_size, "image is not a DLL");
        return false;
    }
    *machine = pe_machine;
    *image_size = (uint32_t)(optional[56] | (optional[57] << 8) | (optional[58] << 16) |
                             ((uint32_t)optional[59] << 24));
    log("helper: libxess PE ok machine=AMD64 image_size=%u file_size=%lld\n", *image_size,
        (long long)size.QuadPart);
    return true;
}

std::string resolve_dll_path(const std::string& arg) {
    if (!arg.empty()) return arg;
    if (const char* env = std::getenv("REX_XESS_LIB"); env && *env) return env;
    std::string base;
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) {
        base = xdg;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::string(home) + "/.local/share";
    }
    if (!base.empty()) return base + "/rexglue/upscalers/xess/libxess.dll";
    return {};
}

bool load_dll(const std::string& unix_path) {
    g.dll_path = unix_path;
    const std::string win_path = unix_to_win(unix_path);
    uint32_t machine = 0, image_size = 0;
    char error[256] = {};
    if (!validate_pe(win_path, &machine, &image_size, error, sizeof(error))) {
        log("helper: libxess.dll rejected: %s (%s)\n", error, win_path.c_str());
        return false;
    }
    g.dll = LoadLibraryA(win_path.c_str());
    if (!g.dll) {
        log("helper: LoadLibraryA(%s) failed: %lu\n", win_path.c_str(), GetLastError());
        return false;
    }
    g.get_version = (RexXessGetVersionFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_GET_VERSION);
    g.get_intel_version = (RexXessGetIntelXeFXVersionFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_GET_INTEL_VERSION);
    g.get_input_resolution = (RexXessGetInputResolutionFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_GET_INPUT_RESOLUTION);
    g.get_instance_extensions =
        (RexXessVKGetRequiredInstanceExtensionsFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_INSTANCE_EXTENSIONS);
    g.get_device_extensions =
        (RexXessVKGetRequiredDeviceExtensionsFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_DEVICE_EXTENSIONS);
    g.get_device_features =
        (RexXessVKGetRequiredDeviceFeaturesFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_DEVICE_FEATURES);
    g.create_context = (RexXessVKCreateContextFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_CREATE);
    g.init = (RexXessVKInitFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_INIT);
    g.execute = (RexXessVKExecuteFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_EXECUTE);
    g.destroy_context = (RexXessDestroyContextFn)(void*)GetProcAddress(g.dll, REX_XESS_SYM_DESTROY);
    if (!g.get_version || !g.get_instance_extensions || !g.get_device_extensions || !g.get_device_features ||
        !g.create_context || !g.init || !g.execute || !g.destroy_context) {
        log("helper: libxess.dll is missing required Vulkan entry points\n");
        return false;
    }
    RexXessVersion version = {};
    if (g.get_version(&version) >= 0) {
        log("helper: xessGetVersion=%u.%u.%u\n", version.major, version.minor, version.patch);
    }
    return true;
}

bool load_vulkan() {
    HMODULE vk = LoadLibraryA("vulkan-1.dll");
    if (!vk) {
        log("helper: vulkan-1.dll not found under Wine\n");
        return false;
    }
    pGetInstanceProcAddr = (PFN_vkGetInstanceProcAddr)GetProcAddress(vk, "vkGetInstanceProcAddr");
    pCreateInstance = (PFN_vkCreateInstance)GetProcAddress(vk, "vkCreateInstance");
    return pGetInstanceProcAddr && pCreateInstance;
}

template <typename T>
T instance_fn(VkInstance instance, const char* name) {
    return (T)pGetInstanceProcAddr(instance, name);
}

bool create_instance_and_device() {
    uint32_t extension_count = 0;
    const char* const* extensions = nullptr;
    uint32_t min_version = 0;
    int rc = g.get_instance_extensions(&extension_count, &extensions, &min_version);
    log("helper: required instance extensions rc=%d count=%u min_vk=%u.%u.%u\n", rc, extension_count,
        (min_version >> 22) & 0x3FF, (min_version >> 12) & 0x3FF, min_version & 0xFFF);
    if (rc < 0) return false;

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "rexglue-xess-wine-helper";
    app.apiVersion = min_version ? min_version : VK_API_VERSION_1_3;
    if (app.apiVersion < VK_API_VERSION_1_3) app.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    instance_info.enabledExtensionCount = extension_count;
    instance_info.ppEnabledExtensionNames = extensions;
    if (pCreateInstance(&instance_info, nullptr, &g.instance) != VK_SUCCESS) {
        log("helper: vkCreateInstance failed\n");
        return false;
    }

    auto enumerate = instance_fn<PFN_vkEnumeratePhysicalDevices>(g.instance, "vkEnumeratePhysicalDevices");
    auto get_properties =
        instance_fn<PFN_vkGetPhysicalDeviceProperties>(g.instance, "vkGetPhysicalDeviceProperties");
    auto get_queue_properties =
        instance_fn<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(g.instance,
                                                                  "vkGetPhysicalDeviceQueueFamilyProperties");
    auto get_memory_properties = instance_fn<PFN_vkGetPhysicalDeviceMemoryProperties>(
        g.instance, "vkGetPhysicalDeviceMemoryProperties");
    auto create_device = instance_fn<PFN_vkCreateDevice>(g.instance, "vkCreateDevice");
    auto destroy_instance = instance_fn<PFN_vkDestroyInstance>(g.instance, "vkDestroyInstance");
    auto get_device_proc = instance_fn<PFN_vkGetDeviceProcAddr>(g.instance, "vkGetDeviceProcAddr");
    if (!enumerate || !get_properties || !get_queue_properties || !get_memory_properties || !create_device ||
        !destroy_instance || !get_device_proc) {
        log("helper: instance functions missing\n");
        return false;
    }
    pGetDeviceProcAddr = get_device_proc;

    uint32_t device_count = 0;
    enumerate(g.instance, &device_count, nullptr);
    if (!device_count) {
        log("helper: no Vulkan physical device under Wine\n");
        return false;
    }
    VkPhysicalDevice devices[8] = {};
    if (device_count > 8) device_count = 8;
    enumerate(g.instance, &device_count, devices);
    g.physical = devices[0];
    VkPhysicalDeviceProperties properties = {};
    get_properties(g.physical, &properties);
    log("helper: Vulkan device=%s api=%u.%u.%u\n", properties.deviceName,
        VK_VERSION_MAJOR(properties.apiVersion), VK_VERSION_MINOR(properties.apiVersion),
        VK_VERSION_PATCH(properties.apiVersion));

    uint32_t queue_count = 0;
    get_queue_properties(g.physical, &queue_count, nullptr);
    VkQueueFamilyProperties queues[32] = {};
    if (queue_count > 32) queue_count = 32;
    get_queue_properties(g.physical, &queue_count, queues);
    for (uint32_t i = 0; i < queue_count; i++) {
        const VkQueueFlags required = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if (queues[i].queueCount && (queues[i].queueFlags & required) == required) {
            g.queue_family = i;
            break;
        }
    }
    if (g.queue_family == kInvalid) {
        log("helper: no graphics+compute queue family\n");
        return false;
    }

    uint32_t device_extension_count = 0;
    const char* const* device_extensions = nullptr;
    rc = g.get_device_extensions(g.instance, g.physical, &device_extension_count, &device_extensions);
    log("helper: required device extensions rc=%d count=%u\n", rc, device_extension_count);
    for (uint32_t i = 0; i < device_extension_count; i++) log("helper: device ext %s\n", device_extensions[i]);
    if (rc < 0) return false;

    void* features = nullptr;
    rc = g.get_device_features(g.instance, g.physical, &features);
    log("helper: required device features rc=%d chain=%p\n", rc, features);
    if (rc < 0) return false;

    float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = g.queue_family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;

    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    device_info.enabledExtensionCount = device_extension_count;
    device_info.ppEnabledExtensionNames = device_extensions;
    // Intel requires a null pEnabledFeatures; all features come through the
    // chain returned by xessVKGetRequiredDeviceFeatures.
    device_info.pEnabledFeatures = nullptr;
    device_info.pNext = features;
    if (create_device(g.physical, &device_info, nullptr, &g.device) != VK_SUCCESS) {
        log("helper: vkCreateDevice failed\n");
        return false;
    }

#define REX_LOAD_DEVICE_FN(name)                                                        \
    p##name = (PFN_##name)get_device_proc(g.device, #name);                             \
    if (!p##name) {                                                                     \
        log("helper: missing device function %s\n", #name);                             \
        return false;                                                                   \
    }
    REX_DEVICE_FUNCS(REX_LOAD_DEVICE_FN)
#undef REX_LOAD_DEVICE_FN

    pvkGetDeviceQueue(g.device, g.queue_family, 0, &g.queue);
    if (!g.queue) {
        log("helper: vkGetDeviceQueue returned null\n");
        return false;
    }
    return true;
}

// The command pool and its buffers must be created after xessVKInit. Creating
// them before init and then submitting through them crashes inside RADV/Wine
// (Exception 0xc0000005 in vkBeginCommandBuffer); the standalone harness that
// proved the XeSS path also creates its pool after init.
bool create_frame_commands() {
    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = g.queue_family;
    if (pvkCreateCommandPool(g.device, &pool_info, nullptr, &g.pool) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo allocate = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = g.pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 3;
    VkCommandBuffer buffers[3] = {};
    if (pvkAllocateCommandBuffers(g.device, &allocate, buffers) != VK_SUCCESS) return false;
    g.upload_cb = buffers[0];
    g.execute_cb = buffers[1];
    g.readback_cb = buffers[2];

    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    return pvkCreateFence(g.device, &fence_info, nullptr, &g.fence) == VK_SUCCESS;
}

uint32_t memory_type(uint32_t bits, VkMemoryPropertyFlags want) {
    auto get_memory_properties = instance_fn<PFN_vkGetPhysicalDeviceMemoryProperties>(
        g.instance, "vkGetPhysicalDeviceMemoryProperties");
    VkPhysicalDeviceMemoryProperties properties = {};
    get_memory_properties(g.physical, &properties);
    for (uint32_t i = 0; i < properties.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        if ((properties.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return kInvalid;
}

bool make_image(VkFormat format, uint32_t width, uint32_t height, VkImageUsageFlags usage,
                VkImageAspectFlags aspect, VkImage* image, VkDeviceMemory* memory, VkImageView* view) {
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (pvkCreateImage(g.device, &info, nullptr, image) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements = {};
    pvkGetImageMemoryRequirements(g.device, *image, &requirements);
    const uint32_t type = memory_type(requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == kInvalid) return false;
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (pvkAllocateMemory(g.device, &allocate, nullptr, memory) != VK_SUCCESS) return false;
    if (pvkBindImageMemory(g.device, *image, *memory, 0) != VK_SUCCESS) return false;
    VkImageViewCreateInfo view_info = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    view_info.image = *image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange = {aspect, 0, 1, 0, 1};
    return pvkCreateImageView(g.device, &view_info, nullptr, view) == VK_SUCCESS;
}

bool make_staging(VkDeviceSize size, VkBuffer* buffer, VkDeviceMemory* memory, void** mapped) {
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (pvkCreateBuffer(g.device, &info, nullptr, buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements = {};
    pvkGetBufferMemoryRequirements(g.device, *buffer, &requirements);
    const uint32_t type = memory_type(requirements.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == kInvalid) return false;
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (pvkAllocateMemory(g.device, &allocate, nullptr, memory) != VK_SUCCESS) return false;
    if (pvkBindBufferMemory(g.device, *buffer, *memory, 0) != VK_SUCCESS) return false;
    return pvkMapMemory(g.device, *memory, 0, VK_WHOLE_SIZE, 0, mapped) == VK_SUCCESS;
}

void image_barrier(VkCommandBuffer command, VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
                   VkImageLayout new_layout, VkAccessFlags src_access, VkAccessFlags dst_access,
                   VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange = {aspect, 0, 1, 0, 1};
    pvkCmdPipelineBarrier(command, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool submit_wait(VkCommandBuffer command, uint32_t* elapsed_us) {
    if (pvkEndCommandBuffer(command) != VK_SUCCESS) return false;
    pvkResetFences(g.device, 1, &g.fence);
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command;
    const auto start = std::chrono::steady_clock::now();
    if (pvkQueueSubmit(g.queue, 1, &submit, g.fence) != VK_SUCCESS) return false;
    if (pvkWaitForFences(g.device, 1, &g.fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
    const auto end = std::chrono::steady_clock::now();
    if (elapsed_us) {
        *elapsed_us =
            (uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
    }
    return true;
}

VkImageAspectFlags aspect_of(VkFormat format) {
    return format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
}

bool supported_color_format(VkFormat format) {
    return format == VK_FORMAT_R8G8B8A8_UNORM || format == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
}

void destroy_context() {
    if (g.context && g.destroy_context) {
        const int rc = g.destroy_context(g.context);
        log("helper: xessDestroyContext=%d\n", rc);
        g.context = nullptr;
    }
}

void destroy_frame_resources() {
    release_shm_mappings();
    if (g.device == VK_NULL_HANDLE || !pvkDestroyFence || !pvkFreeCommandBuffers) return;
    if (g.fence) pvkDestroyFence(g.device, g.fence, nullptr);
    if (g.upload_cb && g.pool) {
        VkCommandBuffer buffers[3] = {g.upload_cb, g.execute_cb, g.readback_cb};
        pvkFreeCommandBuffers(g.device, g.pool, 3, buffers);
    }
    if (g.pool) pvkDestroyCommandPool(g.device, g.pool, nullptr);
    if (g.color_view) pvkDestroyImageView(g.device, g.color_view, nullptr);
    if (g.depth_view) pvkDestroyImageView(g.device, g.depth_view, nullptr);
    if (g.velocity_view) pvkDestroyImageView(g.device, g.velocity_view, nullptr);
    if (g.output_view) pvkDestroyImageView(g.device, g.output_view, nullptr);
    if (g.color) pvkDestroyImage(g.device, g.color, nullptr);
    if (g.depth) pvkDestroyImage(g.device, g.depth, nullptr);
    if (g.velocity) pvkDestroyImage(g.device, g.velocity, nullptr);
    if (g.output) pvkDestroyImage(g.device, g.output, nullptr);
    if (g.in_staging) pvkDestroyBuffer(g.device, g.in_staging, nullptr);
    if (g.out_staging) pvkDestroyBuffer(g.device, g.out_staging, nullptr);
    if (g.color_mem) pvkFreeMemory(g.device, g.color_mem, nullptr);
    if (g.depth_mem) pvkFreeMemory(g.device, g.depth_mem, nullptr);
    if (g.velocity_mem) pvkFreeMemory(g.device, g.velocity_mem, nullptr);
    if (g.output_mem) pvkFreeMemory(g.device, g.output_mem, nullptr);
    if (g.in_staging_mem) pvkFreeMemory(g.device, g.in_staging_mem, nullptr);
    if (g.out_staging_mem) pvkFreeMemory(g.device, g.out_staging_mem, nullptr);
    g.fence = VK_NULL_HANDLE;
    g.pool = VK_NULL_HANDLE;
    g.upload_cb = g.execute_cb = g.readback_cb = VK_NULL_HANDLE;
    g.color = g.depth = g.velocity = g.output = VK_NULL_HANDLE;
    g.color_mem = g.depth_mem = g.velocity_mem = g.output_mem = VK_NULL_HANDLE;
    g.color_view = g.depth_view = g.velocity_view = g.output_view = VK_NULL_HANDLE;
    g.in_staging = g.out_staging = VK_NULL_HANDLE;
    g.in_staging_mem = g.out_staging_mem = VK_NULL_HANDLE;
    g.in_map = g.out_map = nullptr;
    g.in_bytes = g.out_bytes = 0;
}

void shutdown_helper() {
    destroy_context();
    if (g.device && pvkDeviceWaitIdle) pvkDeviceWaitIdle(g.device);
    destroy_frame_resources();
    if (g.device) {
        auto destroy_device =
            pGetDeviceProcAddr ? (PFN_vkDestroyDevice)pGetDeviceProcAddr(g.device, "vkDestroyDevice") : nullptr;
        if (destroy_device) destroy_device(g.device, nullptr);
        g.device = VK_NULL_HANDLE;
    }
    if (g.instance) {
        auto destroy_instance = instance_fn<PFN_vkDestroyInstance>(g.instance, "vkDestroyInstance");
        if (destroy_instance) destroy_instance(g.instance, nullptr);
        g.instance = VK_NULL_HANDLE;
    }
    if (g.dll) FreeLibrary(g.dll);
    g.dll = nullptr;
}

int32_t handle_create(const RexXessIpcCreateRequest& request, RexXessIpcCreateReply* reply) {
    reply->input_w = request.in_w;
    reply->input_h = request.in_h;
    if (request.magic != REX_XESS_IPC_MAGIC) return REX_XESS_IPC_ERROR_BAD_MAGIC;
    if (request.version != REX_XESS_IPC_VERSION) return REX_XESS_IPC_ERROR_BAD_VERSION;
    if (!request.in_w || !request.in_h || !request.out_w || !request.out_h) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    const VkFormat color = (VkFormat)request.color_format;
    const VkFormat depth = (VkFormat)request.depth_format;
    const VkFormat mv = (VkFormat)request.mv_format;
    // R32_SFLOAT (used by VulkanPresenter's colour-aspect depth attachment) and
    // D32_SFLOAT have identical float32 texels in /dev/shm; upload into a
    // D32_SFLOAT image inside the helper for XeSS.
    const bool depth_ok = (depth == VK_FORMAT_D32_SFLOAT || depth == VK_FORMAT_R32_SFLOAT);
    if (!supported_color_format(color) || !depth_ok || mv != VK_FORMAT_R16G16_SFLOAT) {
        log("helper: unsupported formats color=%d depth=%d mv=%d\n", (int)color, (int)depth, (int)mv);
        return REX_XESS_IPC_ERROR_UNSUPPORTED_FORMAT;
    }
    if (request.quality_mode < REX_XESS_QUALITY_ULTRA_PERFORMANCE ||
        request.quality_mode > REX_XESS_QUALITY_AA) {
        return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    }

    destroy_context();
    destroy_frame_resources();
    g.in_w = request.in_w;
    g.in_h = request.in_h;
    g.out_w = request.out_w;
    g.out_h = request.out_h;
    g.color_format = color;
    g.depth_format = VK_FORMAT_D32_SFLOAT;
    g.mv_format = mv;
    g.quality = request.quality_mode;
    g.init_flags = request.init_flags;
    g.inverted_depth = request.inverted_depth;
    g.first_frame = true;

    int rc = g.create_context(g.instance, g.physical, g.device, &g.context);
    log("helper: xessVKCreateContext=%d\n", rc);
    if (rc < 0 || !g.context) return rc < 0 ? rc : REX_XESS_IPC_ERROR_INIT;

    uint32_t chosen_quality = request.quality_mode;
    if (g.get_input_resolution) {
        RexXess2D output_resolution = {request.out_w, request.out_h};
        RexXess2D input_resolution = {request.in_w, request.in_h};
        const int input_rc =
            g.get_input_resolution(g.context, &output_resolution, (int)chosen_quality, &input_resolution);
        log("helper: xessGetInputResolution=%d %ux%u (requested %ux%u, quality=%u)\n", input_rc,
            input_resolution.x, input_resolution.y, request.in_w, request.in_h, chosen_quality);
        if (input_rc >= 0 && (input_resolution.x != request.in_w || input_resolution.y != request.in_h)) {
            // Search XeSS quality presets for one whose optimal resolution matches (or best
            // covers) the caller's fixed guest render resolution.
            uint32_t best_quality = chosen_quality;
            uint64_t best_dist = UINT64_MAX;
            for (uint32_t q = REX_XESS_QUALITY_ULTRA_PERFORMANCE; q <= REX_XESS_QUALITY_AA; ++q) {
                RexXess2D cand = {};
                if (g.get_input_resolution(g.context, &output_resolution, (int)q, &cand) < 0) continue;
                const int64_t dx = (int64_t)cand.x - (int64_t)request.in_w;
                const int64_t dy = (int64_t)cand.y - (int64_t)request.in_h;
                const uint64_t dist = (uint64_t)(dx * dx + dy * dy);
                if (dist < best_dist) {
                    best_dist = dist;
                    best_quality = q;
                    input_resolution = cand;
                }
            }
            if (best_quality != chosen_quality) {
                log("helper: adjusted quality %u -> %u (optimal %ux%u for requested %ux%u)\n",
                    chosen_quality, best_quality, input_resolution.x, input_resolution.y,
                    request.in_w, request.in_h);
                chosen_quality = best_quality;
            }
        }
        reply->input_w = request.in_w;
        reply->input_h = request.in_h;
    }
    g.quality = chosen_quality;

    RexXessInitParams init = {};
    init.outputResolution = {request.out_w, request.out_h};
    init.qualitySetting = (int)chosen_quality;
    init.initFlags = request.init_flags;
    if (request.inverted_depth) init.initFlags |= REX_XESS_INIT_FLAG_INVERTED_DEPTH;
    init.creationNodeMask = 1;
    init.visibleNodeMask = 1;
    rc = g.init(g.context, &init);
    log("helper: xessVKInit=%d flags=0x%x\n", rc, init.initFlags);
    if (rc < 0) {
        destroy_context();
        return rc;
    }

    if (g.get_intel_version) {
        RexXessVersion intel = {};
        const int intel_rc = g.get_intel_version(g.context, &intel);
        reply->intel_major = intel.major;
        reply->intel_minor = intel.minor;
        reply->intel_patch = intel.patch;
        log("helper: xessGetIntelXeFXVersion=%d %u.%u.%u (0.0.0 means DP4a-class path)\n", intel_rc,
            intel.major, intel.minor, intel.patch);
    }

    const VkImageUsageFlags input_usage =
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    const VkImageUsageFlags output_usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                           VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!make_image(g.color_format, g.in_w, g.in_h, input_usage, VK_IMAGE_ASPECT_COLOR_BIT, &g.color,
                    &g.color_mem, &g.color_view) ||
        !make_image(g.depth_format, g.in_w, g.in_h, input_usage, VK_IMAGE_ASPECT_DEPTH_BIT, &g.depth,
                    &g.depth_mem, &g.depth_view) ||
        !make_image(g.mv_format, g.in_w, g.in_h, input_usage, VK_IMAGE_ASPECT_COLOR_BIT, &g.velocity,
                    &g.velocity_mem, &g.velocity_view) ||
        !make_image(g.color_format, g.out_w, g.out_h, output_usage, VK_IMAGE_ASPECT_COLOR_BIT, &g.output,
                    &g.output_mem, &g.output_view)) {
        log("helper: image creation failed\n");
        destroy_context();
        destroy_frame_resources();
        return REX_XESS_IPC_ERROR_VULKAN;
    }

    g.in_bytes = (VkDeviceSize)g.in_w * g.in_h * 4;
    g.out_bytes = (VkDeviceSize)g.out_w * g.out_h * 4;
    if (!make_staging(g.in_bytes * 3, &g.in_staging, &g.in_staging_mem, &g.in_map) ||
        !make_staging(g.out_bytes, &g.out_staging, &g.out_staging_mem, &g.out_map)) {
        log("helper: staging creation failed\n");
        destroy_context();
        destroy_frame_resources();
        return REX_XESS_IPC_ERROR_VULKAN;
    }

    if (!create_frame_commands()) {
        log("helper: command pool creation failed\n");
        destroy_context();
        destroy_frame_resources();
        return REX_XESS_IPC_ERROR_VULKAN;
    }

    log("helper: ready %ux%u -> %ux%u color=%d quality=%u\n", g.in_w, g.in_h, g.out_w, g.out_h,
        (int)g.color_format, g.quality);
    return REX_XESS_IPC_OK;
}

int32_t handle_attach_shm(const RexXessIpcAttachShmRequest& request, const std::string& shm_dir,
                          RexXessIpcAttachShmReply* reply) {
    if (request.magic != REX_XESS_IPC_MAGIC) return REX_XESS_IPC_ERROR_BAD_MAGIC;
    if (request.version != REX_XESS_IPC_VERSION) return REX_XESS_IPC_ERROR_BAD_VERSION;
    if (!g.context) return REX_XESS_IPC_ERROR_NO_CONTEXT;
    if (!valid_shm_name(request.in_shm_name, sizeof(request.in_shm_name)) ||
        !valid_shm_name(request.out_shm_name, sizeof(request.out_shm_name))) {
        return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    }
    const uint64_t expected_in = (uint64_t)g.in_bytes * 3;
    const uint64_t expected_out = (uint64_t)g.out_bytes;
    if (request.in_bytes != expected_in || request.out_bytes != expected_out) {
        log("helper: attach size mismatch in=%llu/%llu out=%llu/%llu\n",
            (unsigned long long)request.in_bytes, (unsigned long long)expected_in,
            (unsigned long long)request.out_bytes, (unsigned long long)expected_out);
        return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    }

    release_shm_mappings();
    const std::string in_path = shm_dir + "\\" + request.in_shm_name;
    const std::string out_path = shm_dir + "\\" + request.out_shm_name;
    if (!map_shm_file(in_path, (VkDeviceSize)expected_in, &g.in_file, &g.in_mapping, &g.in_view)) {
        release_shm_mappings();
        return REX_XESS_IPC_ERROR_SHM;
    }
    if (!map_shm_file(out_path, (VkDeviceSize)expected_out, &g.out_file, &g.out_mapping, &g.out_view)) {
        release_shm_mappings();
        return REX_XESS_IPC_ERROR_SHM;
    }
    log("helper: attached shm in=%llu out=%llu\n", (unsigned long long)request.in_bytes,
        (unsigned long long)request.out_bytes);
    return REX_XESS_IPC_OK;
}

int32_t handle_execute(const RexXessIpcExecuteRequest& request, RexXessIpcExecuteReply* reply) {
    const auto total_start = std::chrono::steady_clock::now();
    if (request.magic != REX_XESS_IPC_MAGIC) return REX_XESS_IPC_ERROR_BAD_MAGIC;
    if (request.version != REX_XESS_IPC_VERSION) return REX_XESS_IPC_ERROR_BAD_VERSION;
    if (!g.context) return REX_XESS_IPC_ERROR_NO_CONTEXT;
    if (request.in_w != g.in_w || request.in_h != g.in_h || request.out_w != g.out_w ||
        request.out_h != g.out_h) {
        return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    }
    const VkFormat req_depth = (VkFormat)request.depth_format;
    const bool depth_match = (req_depth == g.depth_format || req_depth == VK_FORMAT_R32_SFLOAT);
    if ((VkFormat)request.color_format != g.color_format || !depth_match ||
        (VkFormat)request.mv_format != g.mv_format) {
        log("helper: execute format mismatch color=%d/%d depth=%d/%d mv=%d/%d\n",
            (int)request.color_format, (int)g.color_format, (int)req_depth, (int)g.depth_format,
            (int)request.mv_format, (int)g.mv_format);
        return REX_XESS_IPC_ERROR_UNSUPPORTED_FORMAT;
    }
    if (request.inverted_depth != g.inverted_depth) {
        return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    }

    if (!g.in_view || !g.out_view) return REX_XESS_IPC_ERROR_SHM;
    std::memcpy(g.in_map, g.in_view, (size_t)g.in_bytes * 3);

    // On first frame, initialize neutral depth (1.0f) and zero velocity if the
    // caller did not provide them (e.g. 2D title/menu screens) so every image
    // bound to xessVKExecute is initialized and in SHADER_READ_ONLY_OPTIMAL.
    if (g.first_frame && !request.depth_valid) {
        float* depth_dst = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(g.in_map) + g.in_bytes);
        const size_t pixels = (size_t)g.in_w * g.in_h;
        for (size_t i = 0; i < pixels; ++i) depth_dst[i] = 1.0f;
    }
    if (g.first_frame && !request.mv_valid) {
        std::memset(reinterpret_cast<uint8_t*>(g.in_map) + g.in_bytes * 2, 0, (size_t)g.in_bytes);
    }

    // Upload color/depth/velocity into the helper's own Vulkan device.
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (pvkBeginCommandBuffer(g.upload_cb, &begin) != VK_SUCCESS) return REX_XESS_IPC_ERROR_VULKAN;

    struct Upload {
        VkImage image;
        VkFormat format;
        VkImageAspectFlags aspect;
        VkDeviceSize offset;
        bool valid;
    } uploads[3] = {
        {g.color, g.color_format, VK_IMAGE_ASPECT_COLOR_BIT, 0, true},
        {g.depth, g.depth_format, VK_IMAGE_ASPECT_DEPTH_BIT, g.in_bytes,
         request.depth_valid != 0 || g.first_frame},
        {g.velocity, g.mv_format, VK_IMAGE_ASPECT_COLOR_BIT, g.in_bytes * 2,
         request.mv_valid != 0 || g.first_frame},
    };
    for (const Upload& upload : uploads) {
        if (!upload.valid) continue;
        image_barrier(g.upload_cb, upload.image, upload.aspect, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy = {};
        copy.bufferOffset = upload.offset;
        copy.imageSubresource = {upload.aspect, 0, 0, 1};
        copy.imageExtent = {g.in_w, g.in_h, 1};
        pvkCmdCopyBufferToImage(g.upload_cb, g.in_staging, upload.image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        image_barrier(g.upload_cb, upload.image, upload.aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                      VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (g.first_frame) {
        image_barrier(g.upload_cb, g.output, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_GENERAL, 0, VK_ACCESS_SHADER_WRITE_BIT,
                      VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
    if (!submit_wait(g.upload_cb, &reply->upload_us)) return REX_XESS_IPC_ERROR_VULKAN;

    // Record and time only the XeSS execute command buffer.
    if (pvkBeginCommandBuffer(g.execute_cb, &begin) != VK_SUCCESS) return REX_XESS_IPC_ERROR_VULKAN;
    RexXessExecuteParams params = {};
    params.colorTexture.imageView = g.color_view;
    params.colorTexture.image = g.color;
    params.colorTexture.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    params.colorTexture.format = g.color_format;
    params.colorTexture.width = g.in_w;
    params.colorTexture.height = g.in_h;
    params.velocityTexture.imageView = g.velocity_view;
    params.velocityTexture.image = g.velocity;
    params.velocityTexture.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    params.velocityTexture.format = g.mv_format;
    params.velocityTexture.width = g.in_w;
    params.velocityTexture.height = g.in_h;
    params.depthTexture.imageView = g.depth_view;
    params.depthTexture.image = g.depth;
    params.depthTexture.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
    params.depthTexture.format = g.depth_format;
    params.depthTexture.width = g.in_w;
    params.depthTexture.height = g.in_h;
    params.outputTexture.imageView = g.output_view;
    params.outputTexture.image = g.output;
    params.outputTexture.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    params.outputTexture.format = g.color_format;
    params.outputTexture.width = g.out_w;
    params.outputTexture.height = g.out_h;
    params.jitterOffsetX = request.jitter_x;
    params.jitterOffsetY = request.jitter_y;
    params.exposureScale = request.pre_exposure > 0.0f ? request.pre_exposure : 1.0f;
    params.resetHistory = request.reset ? 1u : 0u;
    params.inputWidth = g.in_w;
    params.inputHeight = g.in_h;

    const int execute_rc = g.execute(g.context, g.execute_cb, &params);
    if (execute_rc < 0) {
        log("helper: xessVKExecute=%d\n", execute_rc);
        return execute_rc;
    }
    if (!submit_wait(g.execute_cb, &reply->execute_us)) return REX_XESS_IPC_ERROR_VULKAN;
    g.first_frame = false;

    // Copy the upscaled image back into the helper's staging buffer.
    if (pvkBeginCommandBuffer(g.readback_cb, &begin) != VK_SUCCESS) return REX_XESS_IPC_ERROR_VULKAN;
    image_barrier(g.readback_cb, g.output, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
                  VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                  VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy read = {};
    read.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    read.imageExtent = {g.out_w, g.out_h, 1};
    pvkCmdCopyImageToBuffer(g.readback_cb, g.output, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, g.out_staging, 1,
                            &read);
    image_barrier(g.readback_cb, g.output, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    if (!submit_wait(g.readback_cb, &reply->readback_us)) return REX_XESS_IPC_ERROR_VULKAN;

    std::memcpy(g.out_view, g.out_map, (size_t)g.out_bytes);

    const auto total_end = std::chrono::steady_clock::now();
    reply->total_us =
        (uint32_t)std::chrono::duration_cast<std::chrono::microseconds>(total_end - total_start).count();
    return REX_XESS_IPC_OK;
}

bool send_all(SOCKET socket, const void* data, size_t bytes) {
    const char* cursor = (const char*)data;
    while (bytes) {
        const int sent = send(socket, cursor, (int)bytes, 0);
        if (sent <= 0) return false;
        cursor += sent;
        bytes -= (size_t)sent;
    }
    return true;
}

bool recv_all(SOCKET socket, void* data, size_t bytes) {
    char* cursor = (char*)data;
    while (bytes) {
        const int got = recv(socket, cursor, (int)bytes, 0);
        if (got <= 0) return false;
        cursor += got;
        bytes -= (size_t)got;
    }
    return true;
}

SOCKET connect_to_shim(int port) {
    for (int attempt = 0; attempt < 200; attempt++) {
        SOCKET socket_handle = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
        if (socket_handle == INVALID_SOCKET) return INVALID_SOCKET;
        sockaddr_in address = {};
        address.sin_family = AF_INET;
        address.sin_port = htons((u_short)port);
        address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        if (connect(socket_handle, (sockaddr*)&address, sizeof(address)) == 0) return socket_handle;
        closesocket(socket_handle);
        Sleep(100);
    }
    return INVALID_SOCKET;
}

// First message on every connection: prove we hold the shim's per-session token.
bool authenticate(SOCKET shim, const uint8_t token[REX_XESS_IPC_TOKEN_BYTES]) {
    const uint32_t command = REX_XESS_IPC_CMD_HELLO;
    RexXessIpcHelloRequest request = {};
    request.magic = REX_XESS_IPC_MAGIC;
    request.version = REX_XESS_IPC_VERSION;
    std::memcpy(request.token, token, sizeof(request.token));
    RexXessIpcHelloReply reply = {};
    if (!send_all(shim, &command, sizeof(command)) || !send_all(shim, &request, sizeof(request)) ||
        !recv_all(shim, &reply, sizeof(reply))) {
        return false;
    }
    return reply.magic == REX_XESS_IPC_MAGIC && reply.version == REX_XESS_IPC_VERSION &&
           reply.status == REX_XESS_IPC_OK;
}

}  // namespace

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    int port = 0;
    std::string dll_arg;
    std::string shm_dir = "Z:\\dev\\shm";
    for (int i = 1; i < argc; i++) {
        if (!std::strcmp(argv[i], "--port") && i + 1 < argc) {
            port = std::atoi(argv[++i]);
        } else if (!std::strcmp(argv[i], "--dll") && i + 1 < argc) {
            dll_arg = argv[++i];
        } else if (!std::strcmp(argv[i], "--shm-dir") && i + 1 < argc) {
            shm_dir = unix_to_win(argv[++i]);
        }
    }
    if (!port) {
        log("helper: --port is required\n");
        return 2;
    }

    uint8_t token[REX_XESS_IPC_TOKEN_BYTES] = {};
    if (!read_env_token(token)) {
        log("helper: missing or invalid REX_XESS_IPC_TOKEN\n");
        return 2;
    }

    WSADATA winsock = {};
    if (WSAStartup(MAKEWORD(2, 2), &winsock) != 0) {
        log("helper: WSAStartup failed\n");
        return 2;
    }

    const std::string dll_path = resolve_dll_path(dll_arg);
    if (dll_path.empty()) {
        log("helper: no libxess.dll path (use --dll or REX_XESS_LIB)\n");
        return 2;
    }
    log("helper: libxess path %s\n", unix_to_win(dll_path).c_str());
    if (!load_dll(dll_path)) return 2;
    if (!load_vulkan()) return 2;
    if (!create_instance_and_device()) {
        shutdown_helper();
        return 3;
    }

    SOCKET shim = connect_to_shim(port);
    if (shim == INVALID_SOCKET) {
        log("helper: cannot connect to shim on 127.0.0.1:%d (error %d)\n", port, WSAGetLastError());
        shutdown_helper();
        return 4;
    }
    log("helper: connected to shim on 127.0.0.1:%d\n", port);
    if (!authenticate(shim, token)) {
        log("helper: handshake rejected (wrong or missing token)\n");
        shutdown_helper();
        closesocket(shim);
        WSACleanup();
        return 4;
    }
    SecureZeroMemory(token, sizeof(token));

    int exit_code = 0;
    for (;;) {
        uint32_t command = 0;
        if (!recv_all(shim, &command, sizeof(command))) break;
        if (command == REX_XESS_IPC_CMD_CREATE) {
            RexXessIpcCreateRequest request = {};
            if (!recv_all(shim, &request, sizeof(request))) break;
            RexXessIpcCreateReply reply = {};
            reply.magic = REX_XESS_IPC_MAGIC;
            reply.version = REX_XESS_IPC_VERSION;
            RexXessVersion version = {};
            if (g.get_version && g.get_version(&version) >= 0) {
                reply.xess_major = version.major;
                reply.xess_minor = version.minor;
                reply.xess_patch = version.patch;
                reply.xess_reserved = version.reserved;
            }
            reply.status = handle_create(request, &reply);
            if (reply.status != REX_XESS_IPC_OK) log("helper: CREATE failed status=%d\n", reply.status);
            if (!send_all(shim, &reply, sizeof(reply))) break;
        } else if (command == REX_XESS_IPC_CMD_ATTACH_SHM) {
            RexXessIpcAttachShmRequest request = {};
            if (!recv_all(shim, &request, sizeof(request))) break;
            RexXessIpcAttachShmReply reply = {};
            reply.magic = REX_XESS_IPC_MAGIC;
            reply.version = REX_XESS_IPC_VERSION;
            reply.status = handle_attach_shm(request, shm_dir, &reply);
            if (reply.status != REX_XESS_IPC_OK) log("helper: ATTACH_SHM failed status=%d\n", reply.status);
            if (!send_all(shim, &reply, sizeof(reply))) break;
        } else if (command == REX_XESS_IPC_CMD_EXECUTE) {
            RexXessIpcExecuteRequest request = {};
            if (!recv_all(shim, &request, sizeof(request))) break;
            RexXessIpcExecuteReply reply = {};
            reply.magic = REX_XESS_IPC_MAGIC;
            reply.version = REX_XESS_IPC_VERSION;
            reply.status = handle_execute(request, &reply);
            if (reply.status != REX_XESS_IPC_OK) log("helper: EXECUTE failed status=%d\n", reply.status);
            if (!send_all(shim, &reply, sizeof(reply))) break;
        } else if (command == REX_XESS_IPC_CMD_QUERY) {
            RexXessIpcQueryReply reply = {};
            reply.magic = REX_XESS_IPC_MAGIC;
            reply.version = REX_XESS_IPC_VERSION;
            RexXessVersion version = {};
            if (g.get_version && g.get_version(&version) >= 0) {
                reply.xess_major = version.major;
                reply.xess_minor = version.minor;
                reply.xess_patch = version.patch;
            }
            if (g.context && g.get_intel_version) {
                RexXessVersion intel = {};
                if (g.get_intel_version(g.context, &intel) >= 0) {
                    reply.intel_major = intel.major;
                    reply.intel_minor = intel.minor;
                    reply.intel_patch = intel.patch;
                }
            }
            reply.status = REX_XESS_IPC_OK;
            if (!send_all(shim, &reply, sizeof(reply))) break;
        } else if (command == REX_XESS_IPC_CMD_DESTROY) {
            uint32_t status = REX_XESS_IPC_OK;
            destroy_context();
            send_all(shim, &status, sizeof(status));
            break;
        } else {
            log("helper: unknown command %u\n", command);
            exit_code = 5;
            break;
        }
    }

    shutdown_helper();
    closesocket(shim);
    WSACleanup();
    log("helper: exiting\n");
    return exit_code;
}
