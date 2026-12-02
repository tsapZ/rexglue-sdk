// librex_xess_shim.so — native Linux Vulkan XeSS bridge.
//
// A native Linux Vulkan game dlopens this library, hands over its VkDevice and
// per-frame VkImages, and gets 1280x720 -> 2560x1440 XeSS upscaling without any
// Intel Linux port: the work is proxied to xess_wine_helper.exe, which loads the
// user's unmodified libxess.dll under Wine and runs xessVKExecute on RADV.
//
// Pixels never cross the TCP socket. The shim stages the caller's VkImages into
// POSIX shared memory under /dev/shm, names those objects to the helper, and on
// the way back copies the upscaled pixels into the caller's output VkImage.
// Every socket operation has a deadline, and any helper death or EOF tears the
// context down, so a missing helper can never hang the game.
#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <arpa/inet.h>
#include <dlfcn.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <signal.h>
#include <sys/mman.h>
#include <sys/prctl.h>
#include <sys/random.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include "rex_xess_shim.h"
#include "xess_ipc_protocol.h"

namespace {

// ---------------------------------------------------------------------------
// small utilities
// ---------------------------------------------------------------------------

int64_t now_ms() {
    timespec ts = {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

int env_timeout_ms(const char* name, int fallback) {
    const char* value = std::getenv(name);
    if (!value || !*value) return fallback;
    const long parsed = std::strtol(value, nullptr, 10);
    return parsed > 0 && parsed < 3600000 ? (int)parsed : fallback;
}

// Fills the buffer from getrandom(), falling back to /dev/urandom. Returns false
// when no kernel entropy can be read, which every caller treats as fatal.
bool random_bytes(void* buffer, size_t bytes) {
    size_t remaining = bytes;
    uint8_t* cursor = (uint8_t*)buffer;
    while (remaining) {
        const ssize_t got = getrandom(cursor, remaining, 0);
        if (got < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (got == 0) break;
        cursor += (size_t)got;
        remaining -= (size_t)got;
    }
    if (remaining == 0) return true;

    const int fd = open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (fd < 0) return false;
    cursor = (uint8_t*)buffer;
    remaining = bytes;
    while (remaining) {
        const ssize_t got = read(fd, cursor, remaining);
        if (got < 0) {
            if (errno == EINTR) continue;
            close(fd);
            return false;
        }
        if (got == 0) {
            close(fd);
            return false;
        }
        cursor += (size_t)got;
        remaining -= (size_t)got;
    }
    close(fd);
    return true;
}

std::string random_shm_name(const char* direction) {
    uint8_t bytes[16] = {};
    if (!random_bytes(bytes, sizeof(bytes))) return {};
    char hex[33] = {};
    const char* digits = "0123456789abcdef";
    for (int i = 0; i < 16; i++) {
        hex[i * 2] = digits[(bytes[i] >> 4) & 0x0F];
        hex[i * 2 + 1] = digits[bytes[i] & 0x0F];
    }
    return std::string("rex-xess-") + direction + "-" + hex;
}

bool wait_fd(int fd, short events, int64_t deadline) {
    for (;;) {
        const int64_t remaining = deadline - now_ms();
        if (remaining <= 0) return false;
        pollfd descriptor = {fd, events, 0};
        const int rc = poll(&descriptor, 1, (int)std::min<int64_t>(remaining, 1000));
        if (rc > 0) return true;
        if (rc < 0 && errno != EINTR) return false;
    }
}

bool send_all(int fd, const void* data, size_t bytes, int64_t deadline) {
    const char* cursor = (const char*)data;
    while (bytes) {
        if (!wait_fd(fd, POLLOUT, deadline)) return false;
        const ssize_t sent = send(fd, cursor, bytes, MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return false;
        cursor += sent;
        bytes -= (size_t)sent;
    }
    return true;
}

bool recv_all(int fd, void* data, size_t bytes, int64_t deadline) {
    char* cursor = (char*)data;
    while (bytes) {
        if (!wait_fd(fd, POLLIN, deadline)) return false;
        const ssize_t got = recv(fd, cursor, bytes, 0);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        cursor += got;
        bytes -= (size_t)got;
    }
    return true;
}

bool pread_all(int fd, void* data, size_t bytes, off_t offset) {
    char* cursor = (char*)data;
    while (bytes) {
        const ssize_t got = pread(fd, cursor, bytes, offset);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        cursor += got;
        bytes -= (size_t)got;
        offset += got;
    }
    return true;
}

bool pwrite_all(int fd, const void* data, size_t bytes, off_t offset) {
    const char* cursor = (const char*)data;
    while (bytes) {
        const ssize_t put = pwrite(fd, cursor, bytes, offset);
        if (put < 0 && errno == EINTR) continue;
        if (put <= 0) return false;
        cursor += put;
        bytes -= (size_t)put;
        offset += put;
    }
    return true;
}

std::string this_library_dir() {
    Dl_info info = {};
    if (!dladdr((void*)&rex_xess_shim_abi_version, &info) || !info.dli_fname) return {};
    const std::string path = info.dli_fname;
    const size_t slash = path.find_last_of('/');
    return slash == std::string::npos ? std::string() : path.substr(0, slash + 1);
}

std::string resolve_dll_path(const char* path) {
    if (path && *path) return path;
    if (const char* env = std::getenv("REX_XESS_LIB"); env && *env) return env;
    const std::string beside = this_library_dir() + "libxess.dll";
    if (!beside.empty() && beside != "libxess.dll" && access(beside.c_str(), R_OK) == 0) return beside;
    std::string base;
    if (const char* xdg = std::getenv("XDG_DATA_HOME"); xdg && *xdg) {
        base = xdg;
    } else if (const char* home = std::getenv("HOME"); home && *home) {
        base = std::string(home) + "/.local/share";
    }
    if (!base.empty()) return base + "/rexglue/upscalers/xess/libxess.dll";
    return {};
}

bool read_pe_header(const std::string& path, RexXessShimProbe* out) {
    const int fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        std::snprintf(out->message, sizeof(out->message), "cannot open: %s", std::strerror(errno));
        return false;
    }
    unsigned char header[4096] = {};
    const ssize_t got = read(fd, header, sizeof(header));
    close(fd);
    if (got < 64) {
        std::snprintf(out->message, sizeof(out->message), "cannot read DOS header");
        return false;
    }
    const uint16_t mz = (uint16_t)(header[0] | (header[1] << 8));
    if (mz != 0x5A4D) {
        std::snprintf(out->message, sizeof(out->message), "missing MZ signature");
        return false;
    }
    const int32_t pe_offset = (int32_t)(header[0x3C] | (header[0x3D] << 8) | (header[0x3E] << 16) |
                                        ((uint32_t)header[0x3F] << 24));
    if (pe_offset < 0 || (size_t)pe_offset + 24u + 60u > (size_t)got) {
        std::snprintf(out->message, sizeof(out->message), "bad e_lfanew");
        return false;
    }
    const unsigned char* pe = header + pe_offset;
    if (!(pe[0] == 'P' && pe[1] == 'E' && pe[2] == 0 && pe[3] == 0)) {
        std::snprintf(out->message, sizeof(out->message), "missing PE signature");
        return false;
    }
    const uint16_t machine = (uint16_t)(pe[4] | (pe[5] << 8));
    const uint16_t characteristics = (uint16_t)(pe[22] | (pe[23] << 8));
    const unsigned char* optional = pe + 24;
    const uint16_t magic = (uint16_t)(optional[0] | (optional[1] << 8));
    if (machine != 0x8664) {
        std::snprintf(out->message, sizeof(out->message), "machine 0x%x is not AMD64", machine);
        return false;
    }
    if (magic != 0x20B) {
        std::snprintf(out->message, sizeof(out->message), "optional header 0x%x is not PE32+", magic);
        return false;
    }
    if (!(characteristics & 0x2000)) {
        std::snprintf(out->message, sizeof(out->message), "image is not a DLL");
        return false;
    }
    out->pe_machine = machine;
    out->pe_image_size = (uint32_t)(optional[56] | (optional[57] << 8) | (optional[58] << 16) |
                                    ((uint32_t)optional[59] << 24));
    std::snprintf(out->message, sizeof(out->message), "PE32+ AMD64 DLL, image_size=%u", out->pe_image_size);
    return true;
}

// ---------------------------------------------------------------------------
// Vulkan entry points
// ---------------------------------------------------------------------------

struct Api {
    PFN_vkGetPhysicalDeviceQueueFamilyProperties get_queue_family_properties = nullptr;
    PFN_vkGetPhysicalDeviceMemoryProperties get_memory_properties = nullptr;

    PFN_vkGetDeviceQueue get_device_queue = nullptr;
    PFN_vkCreateCommandPool create_command_pool = nullptr;
    PFN_vkDestroyCommandPool destroy_command_pool = nullptr;
    PFN_vkAllocateCommandBuffers allocate_command_buffers = nullptr;
    PFN_vkFreeCommandBuffers free_command_buffers = nullptr;
    PFN_vkBeginCommandBuffer begin_command_buffer = nullptr;
    PFN_vkEndCommandBuffer end_command_buffer = nullptr;
    PFN_vkResetCommandBuffer reset_command_buffer = nullptr;
    PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
    PFN_vkCmdCopyImageToBuffer cmd_copy_image_to_buffer = nullptr;
    PFN_vkCmdCopyBufferToImage cmd_copy_buffer_to_image = nullptr;
    PFN_vkCreateFence create_fence = nullptr;
    PFN_vkDestroyFence destroy_fence = nullptr;
    PFN_vkResetFences reset_fences = nullptr;
    PFN_vkQueueSubmit queue_submit = nullptr;
    PFN_vkWaitForFences wait_for_fences = nullptr;
    PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
    PFN_vkCreateBuffer create_buffer = nullptr;
    PFN_vkDestroyBuffer destroy_buffer = nullptr;
    PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
    PFN_vkAllocateMemory allocate_memory = nullptr;
    PFN_vkFreeMemory free_memory = nullptr;
    PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
    PFN_vkMapMemory map_memory = nullptr;
    PFN_vkUnmapMemory unmap_memory = nullptr;
};

PFN_vkGetInstanceProcAddr loader_get_instance_proc_addr() {
    static PFN_vkGetInstanceProcAddr cached = nullptr;
    static bool tried = false;
    if (!tried) {
        tried = true;
        void* handle = dlopen("libvulkan.so.1", RTLD_NOW | RTLD_LOCAL);
        if (!handle) handle = dlopen("libvulkan.so", RTLD_NOW | RTLD_LOCAL);
        if (handle) cached = (PFN_vkGetInstanceProcAddr)dlsym(handle, "vkGetInstanceProcAddr");
    }
    return cached;
}

bool load_api(Api* api, const RexXessShimCreateDesc* desc) {
    PFN_vkGetInstanceProcAddr gipa = desc->get_instance_proc_addr;
    if (!gipa) gipa = loader_get_instance_proc_addr();
    if (!gipa) return false;
    PFN_vkGetDeviceProcAddr gdpa = desc->get_device_proc_addr;
    if (!gdpa) gdpa = (PFN_vkGetDeviceProcAddr)gipa(desc->instance, "vkGetDeviceProcAddr");
    if (!gdpa) return false;

#define REX_LOAD_INSTANCE(vk_name, member)                        \
    api->member = (PFN_##vk_name)gipa(desc->instance, #vk_name);  \
    if (!api->member) return false
#define REX_LOAD_DEVICE(vk_name, member)                          \
    api->member = (PFN_##vk_name)gdpa(desc->device, #vk_name);    \
    if (!api->member) return false

    REX_LOAD_INSTANCE(vkGetPhysicalDeviceQueueFamilyProperties, get_queue_family_properties);
    REX_LOAD_INSTANCE(vkGetPhysicalDeviceMemoryProperties, get_memory_properties);
    REX_LOAD_DEVICE(vkGetDeviceQueue, get_device_queue);
    REX_LOAD_DEVICE(vkCreateCommandPool, create_command_pool);
    REX_LOAD_DEVICE(vkDestroyCommandPool, destroy_command_pool);
    REX_LOAD_DEVICE(vkAllocateCommandBuffers, allocate_command_buffers);
    REX_LOAD_DEVICE(vkFreeCommandBuffers, free_command_buffers);
    REX_LOAD_DEVICE(vkBeginCommandBuffer, begin_command_buffer);
    REX_LOAD_DEVICE(vkEndCommandBuffer, end_command_buffer);
    REX_LOAD_DEVICE(vkResetCommandBuffer, reset_command_buffer);
    REX_LOAD_DEVICE(vkCmdPipelineBarrier, cmd_pipeline_barrier);
    REX_LOAD_DEVICE(vkCmdCopyImageToBuffer, cmd_copy_image_to_buffer);
    REX_LOAD_DEVICE(vkCmdCopyBufferToImage, cmd_copy_buffer_to_image);
    REX_LOAD_DEVICE(vkCreateFence, create_fence);
    REX_LOAD_DEVICE(vkDestroyFence, destroy_fence);
    REX_LOAD_DEVICE(vkResetFences, reset_fences);
    REX_LOAD_DEVICE(vkQueueSubmit, queue_submit);
    REX_LOAD_DEVICE(vkWaitForFences, wait_for_fences);
    REX_LOAD_DEVICE(vkDeviceWaitIdle, device_wait_idle);
    REX_LOAD_DEVICE(vkCreateBuffer, create_buffer);
    REX_LOAD_DEVICE(vkDestroyBuffer, destroy_buffer);
    REX_LOAD_DEVICE(vkGetBufferMemoryRequirements, get_buffer_memory_requirements);
    REX_LOAD_DEVICE(vkAllocateMemory, allocate_memory);
    REX_LOAD_DEVICE(vkFreeMemory, free_memory);
    REX_LOAD_DEVICE(vkBindBufferMemory, bind_buffer_memory);
    REX_LOAD_DEVICE(vkMapMemory, map_memory);
    REX_LOAD_DEVICE(vkUnmapMemory, unmap_memory);
#undef REX_LOAD_DEVICE
#undef REX_LOAD_INSTANCE
    return true;
}

// ---------------------------------------------------------------------------
// context
// ---------------------------------------------------------------------------

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    Api api;

    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkBuffer staging = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    void* staging_map = nullptr;
    VkDeviceSize staging_size = 0;

    int socket_fd = -1;
    pid_t helper_pid = -1;
    bool helper_reaped = false;
    bool dead = false;

    std::string input_shm_name;
    std::string output_shm_name;
    int input_fd = -1;
    int output_fd = -1;

    uint32_t in_w = 0, in_h = 0, out_w = 0, out_h = 0;
    VkFormat color_format = VK_FORMAT_UNDEFINED;
    VkFormat depth_format = VK_FORMAT_UNDEFINED;
    VkFormat mv_format = VK_FORMAT_UNDEFINED;
    uint32_t quality = 0;
    uint32_t init_flags = 0;
    uint32_t inverted_depth = 0;
    bool host_pointers = false;
    std::string dll_path;
};

VkDeviceSize in_bytes(const Context* ctx) {
    return (VkDeviceSize)ctx->in_w * ctx->in_h * 4;
}

VkDeviceSize out_bytes(const Context* ctx) {
    return (VkDeviceSize)ctx->out_w * ctx->out_h * 4;
}

void release_vulkan(Context* ctx) {
    if (!ctx->device) return;
    if (ctx->staging_map) {
        ctx->api.unmap_memory(ctx->device, ctx->staging_memory);
        ctx->staging_map = nullptr;
    }
    if (ctx->staging) {
        ctx->api.destroy_buffer(ctx->device, ctx->staging, nullptr);
        ctx->staging = VK_NULL_HANDLE;
    }
    if (ctx->staging_memory) {
        ctx->api.free_memory(ctx->device, ctx->staging_memory, nullptr);
        ctx->staging_memory = VK_NULL_HANDLE;
    }
    if (ctx->fence) {
        ctx->api.destroy_fence(ctx->device, ctx->fence, nullptr);
        ctx->fence = VK_NULL_HANDLE;
    }
    if (ctx->command) {
        ctx->api.free_command_buffers(ctx->device, ctx->pool, 1, &ctx->command);
        ctx->command = VK_NULL_HANDLE;
    }
    if (ctx->pool) {
        ctx->api.destroy_command_pool(ctx->device, ctx->pool, nullptr);
        ctx->pool = VK_NULL_HANDLE;
    }
    ctx->staging_size = 0;
}

void stop_helper(Context* ctx) {
    if (ctx->socket_fd >= 0) {
        close(ctx->socket_fd);
        ctx->socket_fd = -1;
    }
    if (ctx->helper_pid > 0 && !ctx->helper_reaped) {
        kill(ctx->helper_pid, SIGTERM);
        bool reaped = false;
        for (int attempt = 0; attempt < 50; attempt++) {
            int status = 0;
            const pid_t rc = waitpid(ctx->helper_pid, &status, WNOHANG);
            if (rc == ctx->helper_pid) {
                reaped = true;
                break;
            }
            if (rc < 0 && errno != EINTR) break;
            usleep(100 * 1000);
        }
        if (!reaped) {
            kill(ctx->helper_pid, SIGKILL);
            int status = 0;
            while (waitpid(ctx->helper_pid, &status, 0) < 0 && errno == EINTR) {
            }
        }
    }
    ctx->helper_pid = -1;
    ctx->helper_reaped = true;
}

void unlink_shm_names(Context* ctx) {
    if (!ctx->input_shm_name.empty()) {
        shm_unlink(("/" + ctx->input_shm_name).c_str());
        ctx->input_shm_name.clear();
    }
    if (!ctx->output_shm_name.empty()) {
        shm_unlink(("/" + ctx->output_shm_name).c_str());
        ctx->output_shm_name.clear();
    }
}

void unlink_shm(Context* ctx) {
    unlink_shm_names(ctx);
    if (ctx->input_fd >= 0) {
        close(ctx->input_fd);
        ctx->input_fd = -1;
    }
    if (ctx->output_fd >= 0) {
        close(ctx->output_fd);
        ctx->output_fd = -1;
    }
}

// Terminal failure: tear the helper down but keep the Context allocated so the
// caller's matching rex_xess_shim_destroy() stays safe.
void mark_dead(Context* ctx) {
    if (ctx->dead) return;
    stop_helper(ctx);
    unlink_shm(ctx);
    release_vulkan(ctx);
    ctx->dead = true;
}

// ---------------------------------------------------------------------------
// shared memory
// ---------------------------------------------------------------------------

bool create_shm_object(std::string* name_out, int* fd_out, VkDeviceSize bytes, const char* direction) {
    for (unsigned attempt = 0; attempt < 16; attempt++) {
        const std::string name = random_shm_name(direction);
        if (name.empty() || name.size() >= REX_XESS_IPC_NAME_MAX) return false;
        const std::string path = "/" + name;
        const int fd = shm_open(path.c_str(), O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) {
            if (errno == EEXIST) continue;
            return false;
        }
        if (fchmod(fd, 0600) != 0 || ftruncate(fd, (off_t)bytes) != 0) {
            close(fd);
            shm_unlink(path.c_str());
            continue;
        }
        *name_out = name;
        *fd_out = fd;
        return true;
    }
    return false;
}

// ---------------------------------------------------------------------------
// Vulkan helpers
// ---------------------------------------------------------------------------

bool submit_and_wait(Context* ctx) {
    if (ctx->api.end_command_buffer(ctx->command) != VK_SUCCESS) return false;
    ctx->api.reset_fences(ctx->device, 1, &ctx->fence);
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &ctx->command;
    if (ctx->api.queue_submit(ctx->queue, 1, &submit, ctx->fence) != VK_SUCCESS) return false;
    const uint64_t timeout_ns = 30ull * 1000ull * 1000ull * 1000ull;
    return ctx->api.wait_for_fences(ctx->device, 1, &ctx->fence, VK_TRUE, timeout_ns) == VK_SUCCESS;
}

void image_barrier(Context* ctx, VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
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
    ctx->api.cmd_pipeline_barrier(ctx->command, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

bool create_staging(Context* ctx) {
    const VkDeviceSize input_total = in_bytes(ctx) * 3;
    const VkDeviceSize needed = std::max(input_total, out_bytes(ctx));
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = needed;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (ctx->api.create_buffer(ctx->device, &info, nullptr, &ctx->staging) != VK_SUCCESS) return false;

    VkMemoryRequirements requirements = {};
    ctx->api.get_buffer_memory_requirements(ctx->device, ctx->staging, &requirements);
    VkPhysicalDeviceMemoryProperties properties = {};
    ctx->api.get_memory_properties(ctx->physical, &properties);
    uint32_t type = UINT32_MAX;
    for (uint32_t i = 0; i < properties.memoryTypeCount; i++) {
        if (!(requirements.memoryTypeBits & (1u << i))) continue;
        const VkMemoryPropertyFlags flags = properties.memoryTypes[i].propertyFlags;
        if ((flags & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) ==
            (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            type = i;
            break;
        }
    }
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (ctx->api.allocate_memory(ctx->device, &allocate, nullptr, &ctx->staging_memory) != VK_SUCCESS) return false;
    if (ctx->api.bind_buffer_memory(ctx->device, ctx->staging, ctx->staging_memory, 0) != VK_SUCCESS) return false;
    if (ctx->api.map_memory(ctx->device, ctx->staging_memory, 0, VK_WHOLE_SIZE, 0, &ctx->staging_map) != VK_SUCCESS) {
        return false;
    }
    ctx->staging_size = needed;
    return true;
}

bool create_vulkan_objects(Context* ctx, const RexXessShimCreateDesc* desc) {
    if (!load_api(&ctx->api, desc)) {
        std::fprintf(stderr, "rex_xess_shim: cannot resolve Vulkan entry points\n");
        return false;
    }

    uint32_t family_count = 0;
    ctx->api.get_queue_family_properties(ctx->physical, &family_count, nullptr);
    if (!family_count) return false;
    std::vector<VkQueueFamilyProperties> families(family_count);
    ctx->api.get_queue_family_properties(ctx->physical, &family_count, families.data());
    uint32_t family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; i++) {
        const VkQueueFlags needs = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if (families[i].queueCount && (families[i].queueFlags & needs) == needs) {
            family = i;
            break;
        }
    }
    if (family == UINT32_MAX) return false;
    ctx->queue_family = family;
    ctx->api.get_device_queue(ctx->device, family, 0, &ctx->queue);
    if (!ctx->queue) return false;

    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = family;
    if (ctx->api.create_command_pool(ctx->device, &pool_info, nullptr, &ctx->pool) != VK_SUCCESS) return false;

    VkCommandBufferAllocateInfo allocate = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = ctx->pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    if (ctx->api.allocate_command_buffers(ctx->device, &allocate, &ctx->command) != VK_SUCCESS) return false;

    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (ctx->api.create_fence(ctx->device, &fence_info, nullptr, &ctx->fence) != VK_SUCCESS) return false;
    return create_staging(ctx);
}

// ---------------------------------------------------------------------------
// process spawn + handshake
// ---------------------------------------------------------------------------

int bind_loopback(uint16_t* port_out) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    if (bind(fd, (sockaddr*)&address, sizeof(address)) != 0) {
        close(fd);
        return -1;
    }
    socklen_t length = sizeof(address);
    if (getsockname(fd, (sockaddr*)&address, &length) != 0) {
        close(fd);
        return -1;
    }
    if (listen(fd, 1) != 0) {
        close(fd);
        return -1;
    }
    *port_out = ntohs(address.sin_port);
    return fd;
}

pid_t spawn_helper(const std::string& wine, const std::string& helper, const std::string& dll, uint16_t port,
                   const char* token_hex, bool* reaped_out) {
    std::string port_text = std::to_string((unsigned)port);
    std::string shm_dir = "/dev/shm";
    const pid_t pid = fork();
    if (pid != 0) return pid;
    prctl(PR_SET_PDEATHSIG, SIGTERM);
    const long max_fd = sysconf(_SC_OPEN_MAX);
    const int limit = max_fd > 0 && max_fd < 8192 ? (int)max_fd : 8192;
    for (int fd = 3; fd < limit; fd++) close(fd);
    if (setenv("REX_XESS_IPC_TOKEN", token_hex, 1) != 0) {
        std::fprintf(stderr, "rex_xess_shim: cannot set REX_XESS_IPC_TOKEN: %s\n", std::strerror(errno));
        _exit(126);
    }
    std::string argv_storage[10];
    argv_storage[0] = wine;
    argv_storage[1] = helper;
    argv_storage[2] = "--port";
    argv_storage[3] = port_text;
    argv_storage[4] = "--shm-dir";
    argv_storage[5] = shm_dir;
    int count = 6;
    if (!dll.empty()) {
        argv_storage[6] = "--dll";
        argv_storage[7] = dll;
        count = 8;
    }
    char* argv[10] = {};
    for (int i = 0; i < count; i++) argv[i] = const_cast<char*>(argv_storage[i].c_str());
    argv[count] = nullptr;
    execvp(wine.c_str(), argv);
    std::fprintf(stderr, "rex_xess_shim: exec %s failed: %s\n", wine.c_str(), std::strerror(errno));
    _exit(127);
    (void)reaped_out;
    return -1;
}

bool authenticate_client(int client, const uint8_t token[REX_XESS_IPC_TOKEN_BYTES], int64_t deadline) {
    uint32_t command = 0;
    RexXessIpcHelloRequest request = {};
    const bool received = recv_all(client, &command, sizeof(command), deadline) &&
                          command == REX_XESS_IPC_CMD_HELLO &&
                          recv_all(client, &request, sizeof(request), deadline);
    const bool ok = received && request.magic == REX_XESS_IPC_MAGIC &&
                    request.version == REX_XESS_IPC_VERSION &&
                    rex_xess_ipc_token_equal(request.token, token);
    RexXessIpcHelloReply reply = {};
    reply.magic = REX_XESS_IPC_MAGIC;
    reply.version = REX_XESS_IPC_VERSION;
    reply.status = ok ? REX_XESS_IPC_OK : REX_XESS_IPC_ERROR_UNAUTHORIZED;
    // Best effort: a rogue peer may already have gone away.
    send_all(client, &reply, sizeof(reply), now_ms() + 250);
    return ok;
}

int accept_with_deadline(int listen_fd, pid_t pid, bool* reaped, int64_t deadline,
                         const uint8_t token[REX_XESS_IPC_TOKEN_BYTES]) {
    const int auth_timeout_ms = env_timeout_ms("REX_XESS_AUTH_TIMEOUT_MS", 1000);
    int rejected = 0;
    for (;;) {
        const int64_t remaining = deadline - now_ms();
        if (remaining <= 0) return -1;
        pollfd descriptor = {listen_fd, POLLIN, 0};
        const int rc = poll(&descriptor, 1, (int)std::min<int64_t>(remaining, 200));
        if (rc > 0) {
            const int client = accept(listen_fd, nullptr, nullptr);
            if (client >= 0) {
                const int64_t auth_deadline = std::min<int64_t>(deadline, now_ms() + auth_timeout_ms);
                if (authenticate_client(client, token, auth_deadline)) return client;
                close(client);
                if (++rejected >= 32) {
                    std::fprintf(stderr, "rex_xess_shim: rejected %d unauthenticated peers, giving up\n",
                                 rejected);
                    return -1;
                }
                std::fprintf(stderr, "rex_xess_shim: rejected unauthenticated peer (%d)\n", rejected);
            }
        } else if (rc < 0 && errno != EINTR) {
            return -1;
        }
        int status = 0;
        const pid_t child = waitpid(pid, &status, WNOHANG);
        if (child == pid) {
            *reaped = true;
            std::fprintf(stderr, "rex_xess_shim: helper exited before connecting (status %d)\n", status);
            return -1;
        }
    }
}

bool send_command(Context* ctx, uint32_t command, const void* request, size_t request_bytes, void* reply,
                  size_t reply_bytes, int64_t deadline) {
    if (!send_all(ctx->socket_fd, &command, sizeof(command), deadline)) return false;
    if (request && request_bytes && !send_all(ctx->socket_fd, request, request_bytes, deadline)) return false;
    if (reply && reply_bytes && !recv_all(ctx->socket_fd, reply, reply_bytes, deadline)) return false;
    return true;
}

bool attach_shm(Context* ctx, int64_t deadline) {
    RexXessIpcAttachShmRequest request = {};
    request.magic = REX_XESS_IPC_MAGIC;
    request.version = REX_XESS_IPC_VERSION;
    request.in_bytes = (uint64_t)(in_bytes(ctx) * 3);
    request.out_bytes = (uint64_t)out_bytes(ctx);
    std::snprintf(request.in_shm_name, sizeof(request.in_shm_name), "%s", ctx->input_shm_name.c_str());
    std::snprintf(request.out_shm_name, sizeof(request.out_shm_name), "%s", ctx->output_shm_name.c_str());

    RexXessIpcAttachShmReply reply = {};
    if (!send_command(ctx, REX_XESS_IPC_CMD_ATTACH_SHM, &request, sizeof(request), &reply, sizeof(reply),
                      deadline) ||
        reply.magic != REX_XESS_IPC_MAGIC || reply.version != REX_XESS_IPC_VERSION) {
        return false;
    }
    return reply.status == REX_XESS_IPC_OK;
}

}  // namespace

// ---------------------------------------------------------------------------
// public ABI
// ---------------------------------------------------------------------------

REX_XESS_SHIM_API uint32_t rex_xess_shim_abi_version(void) {
    return REX_XESS_SHIM_ABI_VERSION;
}

REX_XESS_SHIM_API int rex_xess_shim_probe(const char* dll_path, RexXessShimProbe* out) {
    RexXessShimProbe local = {};
    local.struct_size = sizeof(local);
    RexXessShimProbe* probe = out ? out : &local;
    const uint32_t struct_size = probe->struct_size;
    std::memset(probe, 0, sizeof(*probe));
    probe->struct_size = struct_size ? struct_size : sizeof(*probe);

    const std::string path = resolve_dll_path(dll_path);
    if (path.empty()) {
        std::snprintf(probe->message, sizeof(probe->message), "no libxess.dll path (set REX_XESS_LIB)");
        return 0;
    }
    std::snprintf(probe->dll_path, sizeof(probe->dll_path), "%s", path.c_str());
    const bool ok = read_pe_header(path, probe);
    probe->ok = ok ? 1 : 0;
    return ok ? 1 : 0;
}

REX_XESS_SHIM_API RexXessShimContext* rex_xess_shim_create(const RexXessShimCreateDesc* desc,
                                                          RexXessShimInfo* out_info) {
    if (out_info) std::memset(out_info, 0, sizeof(*out_info));
    if (!desc || !desc->instance || !desc->device || !desc->physical_device || !desc->in_w || !desc->in_h ||
        !desc->out_w || !desc->out_h) {
        std::fprintf(stderr, "rex_xess_shim: invalid create descriptor\n");
        return nullptr;
    }

    RexXessShimProbe probe = {};
    probe.struct_size = sizeof(probe);
    const std::string dll_path = resolve_dll_path(desc->dll_path);
    if (!rex_xess_shim_probe(dll_path.c_str(), &probe)) {
        std::fprintf(stderr, "rex_xess_shim: %s\n", probe.message);
        return nullptr;
    }

    std::string helper_path;
    if (desc->helper_path && *desc->helper_path) {
        helper_path = desc->helper_path;
    } else {
        helper_path = this_library_dir() + "xess_wine_helper.exe";
        if (access(helper_path.c_str(), R_OK) != 0) helper_path = "xess_wine_helper.exe";
    }
    if (access(helper_path.c_str(), R_OK) != 0) {
        std::fprintf(stderr, "rex_xess_shim: helper not found: %s\n", helper_path.c_str());
        return nullptr;
    }
    const std::string wine =
        desc->wine_path && *desc->wine_path
            ? desc->wine_path
            : (std::getenv("REX_XESS_WINE") && *std::getenv("REX_XESS_WINE") ? std::getenv("REX_XESS_WINE") : "wine");

    Context* ctx = new Context();
    ctx->instance = desc->instance;
    ctx->physical = desc->physical_device;
    ctx->device = desc->device;
    ctx->color_format = desc->color_format;
    ctx->depth_format = desc->depth_format;
    ctx->mv_format = desc->mv_format;
    ctx->quality = desc->quality_mode;
    ctx->init_flags = desc->init_flags;
    ctx->inverted_depth = desc->inverted_depth;
    ctx->host_pointers = desc->host_pointers != 0;
    ctx->dll_path = dll_path;
    ctx->in_w = desc->in_w;
    ctx->in_h = desc->in_h;
    ctx->out_w = desc->out_w;
    ctx->out_h = desc->out_h;

    uint16_t port = 0;
    const int listen_fd = bind_loopback(&port);
    if (listen_fd < 0) {
        std::fprintf(stderr, "rex_xess_shim: cannot bind loopback: %s\n", std::strerror(errno));
        delete ctx;
        return nullptr;
    }

    uint8_t token[REX_XESS_IPC_TOKEN_BYTES] = {};
    if (!random_bytes(token, sizeof(token))) {
        std::fprintf(stderr, "rex_xess_shim: cannot read entropy for IPC token\n");
        close(listen_fd);
        delete ctx;
        return nullptr;
    }
    char token_hex[REX_XESS_IPC_TOKEN_HEX + 1] = {};
    rex_xess_ipc_hex_encode(token, token_hex);

    ctx->helper_pid = spawn_helper(wine, helper_path, dll_path, port, token_hex, &ctx->helper_reaped);
    if (ctx->helper_pid < 0) {
        close(listen_fd);
        delete ctx;
        return nullptr;
    }

    const int64_t handshake_deadline =
        now_ms() + env_timeout_ms("REX_XESS_CREATE_TIMEOUT_MS", 180000);
    ctx->socket_fd =
        accept_with_deadline(listen_fd, ctx->helper_pid, &ctx->helper_reaped, handshake_deadline, token);
    close(listen_fd);
    if (ctx->socket_fd < 0) {
        mark_dead(ctx);
        delete ctx;
        return nullptr;
    }

    RexXessIpcCreateRequest request = {};
    request.magic = REX_XESS_IPC_MAGIC;
    request.version = REX_XESS_IPC_VERSION;
    request.in_w = ctx->in_w;
    request.in_h = ctx->in_h;
    request.out_w = ctx->out_w;
    request.out_h = ctx->out_h;
    request.color_format = (uint32_t)ctx->color_format;
    request.depth_format = (uint32_t)ctx->depth_format;
    request.mv_format = (uint32_t)ctx->mv_format;
    request.quality_mode = ctx->quality;
    request.init_flags = ctx->init_flags;
    request.inverted_depth = ctx->inverted_depth;
    std::snprintf(request.dll_path, sizeof(request.dll_path), "%s", dll_path.c_str());

    RexXessIpcCreateReply reply = {};
    if (!send_command(ctx, REX_XESS_IPC_CMD_CREATE, &request, sizeof(request), &reply, sizeof(reply),
                      handshake_deadline) ||
        reply.magic != REX_XESS_IPC_MAGIC || reply.version != REX_XESS_IPC_VERSION) {
        std::fprintf(stderr, "rex_xess_shim: helper handshake failed\n");
        mark_dead(ctx);
        delete ctx;
        return nullptr;
    }
    if (reply.status != REX_XESS_IPC_OK) {
        std::fprintf(stderr, "rex_xess_shim: helper create failed status=%d\n", reply.status);
        mark_dead(ctx);
        delete ctx;
        return nullptr;
    }
    if (reply.input_w) ctx->in_w = reply.input_w;
    if (reply.input_h) ctx->in_h = reply.input_h;

    if (!create_shm_object(&ctx->input_shm_name, &ctx->input_fd, in_bytes(ctx) * 3, "in") ||
        !create_shm_object(&ctx->output_shm_name, &ctx->output_fd, out_bytes(ctx), "out")) {
        std::fprintf(stderr, "rex_xess_shim: cannot create /dev/shm objects: %s\n", std::strerror(errno));
        mark_dead(ctx);
        delete ctx;
        return nullptr;
    }

    if (!attach_shm(ctx, now_ms() + env_timeout_ms("REX_XESS_CREATE_TIMEOUT_MS", 180000))) {
        std::fprintf(stderr, "rex_xess_shim: helper could not map /dev/shm objects\n");
        mark_dead(ctx);
        delete ctx;
        return nullptr;
    }
    // The helper holds mapped views from here on; leaving names in /dev/shm
    // would expose the frames to every local process for the lifetime of the
    // context. Drop both links before any frame is rendered.
    unlink_shm_names(ctx);

    if (!ctx->host_pointers && !create_vulkan_objects(ctx, desc)) {
        std::fprintf(stderr, "rex_xess_shim: Vulkan setup failed\n");
        mark_dead(ctx);
        delete ctx;
        return nullptr;
    }

    if (out_info) {
        out_info->struct_size = sizeof(*out_info);
        out_info->abi_version = REX_XESS_SHIM_ABI_VERSION;
        out_info->xess_major = reply.xess_major;
        out_info->xess_minor = reply.xess_minor;
        out_info->xess_patch = reply.xess_patch;
        out_info->intel_major = reply.intel_major;
        out_info->intel_minor = reply.intel_minor;
        out_info->intel_patch = reply.intel_patch;
        out_info->input_w = ctx->in_w;
        out_info->input_h = ctx->in_h;
        out_info->output_w = ctx->out_w;
        out_info->output_h = ctx->out_h;
        std::snprintf(out_info->dll_path, sizeof(out_info->dll_path), "%s", dll_path.c_str());
    }
    std::fprintf(stderr, "rex_xess_shim: ready %ux%u -> %ux%u, xess %u.%u.%u\n", ctx->in_w, ctx->in_h,
                 ctx->out_w, ctx->out_h, reply.xess_major, reply.xess_minor, reply.xess_patch);
    return (RexXessShimContext*)ctx;
}

REX_XESS_SHIM_API int rex_xess_shim_execute(RexXessShimContext* handle, const RexXessShimExecuteDesc* desc) {
    Context* ctx = (Context*)handle;
    if (!ctx || !desc) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    if (ctx->dead) return REX_XESS_IPC_ERROR_NO_CONTEXT;
    if (desc->in_w && desc->in_w != ctx->in_w) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    if (desc->in_h && desc->in_h != ctx->in_h) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    if (desc->out_w && desc->out_w != ctx->out_w) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    if (desc->out_h && desc->out_h != ctx->out_h) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;

    RexXessIpcExecuteRequest request = {};
    request.magic = REX_XESS_IPC_MAGIC;
    request.version = REX_XESS_IPC_VERSION;
    request.in_w = ctx->in_w;
    request.in_h = ctx->in_h;
    request.out_w = ctx->out_w;
    request.out_h = ctx->out_h;
    request.color_format = (uint32_t)ctx->color_format;
    request.depth_format = (uint32_t)ctx->depth_format;
    request.mv_format = (uint32_t)ctx->mv_format;
    request.jitter_x = desc->jitter_x;
    request.jitter_y = desc->jitter_y;
    request.frame_ms = desc->frame_ms;
    request.pre_exposure = desc->pre_exposure;
    request.reset = desc->reset ? 1u : 0u;
    request.quality_mode = ctx->quality;
    request.inverted_depth = ctx->inverted_depth;
    std::snprintf(request.in_shm_name, sizeof(request.in_shm_name), "%s", ctx->input_shm_name.c_str());
    std::snprintf(request.out_shm_name, sizeof(request.out_shm_name), "%s", ctx->output_shm_name.c_str());

    const VkDeviceSize input_plane = in_bytes(ctx);
    const VkDeviceSize output_total = out_bytes(ctx);

    if (ctx->host_pointers) {
        if (desc->color_host) {
            if (!pwrite_all(ctx->input_fd, desc->color_host, input_plane, 0)) return REX_XESS_IPC_ERROR_SHM;
        }
        if (desc->depth_host) {
            request.depth_valid = 1;
            if (!pwrite_all(ctx->input_fd, desc->depth_host, input_plane, (off_t)input_plane)) {
                return REX_XESS_IPC_ERROR_SHM;
            }
        }
        if (desc->mv_host) {
            request.mv_valid = 1;
            if (!pwrite_all(ctx->input_fd, desc->mv_host, input_plane, (off_t)(input_plane * 2))) {
                return REX_XESS_IPC_ERROR_SHM;
            }
        }
        if (!desc->color_host) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    } else {
        struct Plane {
            VkImage image;
            VkFormat format;
            VkImageAspectFlags aspect;
            VkImageLayout layout;
            VkDeviceSize offset;
            bool valid;
        };
        const VkImageAspectFlags depth_aspect =
            ctx->depth_format == VK_FORMAT_D32_SFLOAT ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        Plane planes[3] = {
            {desc->color_image, ctx->color_format, VK_IMAGE_ASPECT_COLOR_BIT, desc->color_layout, 0, true},
            {desc->depth_image, ctx->depth_format, depth_aspect, desc->depth_layout, input_plane,
             desc->depth_image != VK_NULL_HANDLE},
            {desc->mv_image, ctx->mv_format, VK_IMAGE_ASPECT_COLOR_BIT, desc->mv_layout, input_plane * 2,
             desc->mv_image != VK_NULL_HANDLE},
        };
        if (desc->color_image == VK_NULL_HANDLE) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
        if (!ctx->staging || ctx->staging_size < input_plane * 3) return REX_XESS_IPC_ERROR_VULKAN;

        ctx->api.reset_command_buffer(ctx->command, 0);
        VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (ctx->api.begin_command_buffer(ctx->command, &begin) != VK_SUCCESS) {
            mark_dead(ctx);
            return REX_XESS_IPC_ERROR_VULKAN;
        }
        for (const Plane& plane : planes) {
            if (!plane.valid) continue;
            const bool undefined = plane.layout == VK_IMAGE_LAYOUT_UNDEFINED;
            image_barrier(ctx, plane.image, plane.aspect, plane.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          undefined ? 0 : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                          undefined ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT);
            VkBufferImageCopy copy = {};
            copy.bufferOffset = plane.offset;
            copy.imageSubresource = {plane.aspect, 0, 0, 1};
            copy.imageExtent = {ctx->in_w, ctx->in_h, 1};
            ctx->api.cmd_copy_image_to_buffer(ctx->command, plane.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                              ctx->staging, 1, &copy);
            const VkImageLayout target =
                undefined ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : plane.layout;
            image_barrier(ctx, plane.image, plane.aspect, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, target,
                          VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        }
        if (!submit_and_wait(ctx)) {
            mark_dead(ctx);
            return REX_XESS_IPC_ERROR_VULKAN;
        }
        request.depth_valid = planes[1].valid ? 1u : 0u;
        request.mv_valid = planes[2].valid ? 1u : 0u;
        if (!pwrite_all(ctx->input_fd, ctx->staging_map, (size_t)(input_plane * 3), 0)) {
            return REX_XESS_IPC_ERROR_SHM;
        }
    }

    const int64_t execute_deadline = now_ms() + env_timeout_ms("REX_XESS_EXECUTE_TIMEOUT_MS", 60000);
    RexXessIpcExecuteReply reply = {};
    const bool exchanged =
        send_command(ctx, REX_XESS_IPC_CMD_EXECUTE, &request, sizeof(request), &reply, sizeof(reply), execute_deadline);
    if (!exchanged || reply.magic != REX_XESS_IPC_MAGIC || reply.version != REX_XESS_IPC_VERSION) {
        std::fprintf(stderr, "rex_xess_shim: helper died or timed out during execute\n");
        mark_dead(ctx);
        return REX_XESS_IPC_ERROR_IO;
    }
    if (desc->out_execute_us) *desc->out_execute_us = reply.execute_us;
    if (desc->out_upload_us) *desc->out_upload_us = reply.upload_us;
    if (desc->out_readback_us) *desc->out_readback_us = reply.readback_us;
    if (desc->out_total_us) *desc->out_total_us = reply.total_us;
    if (reply.status != REX_XESS_IPC_OK) {
        std::fprintf(stderr, "rex_xess_shim: helper execute failed status=%d\n", reply.status);
        mark_dead(ctx);
        return reply.status;
    }

    if (ctx->host_pointers) {
        if (!desc->output_host) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
        if (!pread_all(ctx->output_fd, desc->output_host, (size_t)output_total, 0)) {
            mark_dead(ctx);
            return REX_XESS_IPC_ERROR_SHM;
        }
        return REX_XESS_IPC_OK;
    }

    if (desc->output_image == VK_NULL_HANDLE) return REX_XESS_IPC_ERROR_INVALID_ARGUMENT;
    if (!ctx->staging || ctx->staging_size < output_total) return REX_XESS_IPC_ERROR_VULKAN;
    if (!pread_all(ctx->output_fd, ctx->staging_map, (size_t)output_total, 0)) {
        mark_dead(ctx);
        return REX_XESS_IPC_ERROR_SHM;
    }

    ctx->api.reset_command_buffer(ctx->command, 0);
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (ctx->api.begin_command_buffer(ctx->command, &begin) != VK_SUCCESS) {
        mark_dead(ctx);
        return REX_XESS_IPC_ERROR_VULKAN;
    }
    const bool undefined = desc->output_layout == VK_IMAGE_LAYOUT_UNDEFINED;
    const VkImageLayout target =
        undefined ? VK_IMAGE_LAYOUT_GENERAL : desc->output_layout;
    image_barrier(ctx, desc->output_image, VK_IMAGE_ASPECT_COLOR_BIT, desc->output_layout,
                  VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  undefined ? 0 : VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  undefined ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy = {};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {ctx->out_w, ctx->out_h, 1};
    ctx->api.cmd_copy_buffer_to_image(ctx->command, ctx->staging, desc->output_image,
                                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    image_barrier(ctx, desc->output_image, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  target, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                  VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    if (!submit_and_wait(ctx)) {
        mark_dead(ctx);
        return REX_XESS_IPC_ERROR_VULKAN;
    }
    return REX_XESS_IPC_OK;
}

REX_XESS_SHIM_API void rex_xess_shim_destroy(RexXessShimContext* handle) {
    Context* ctx = (Context*)handle;
    if (!ctx) return;
    if (!ctx->dead && ctx->socket_fd >= 0) {
        const int64_t deadline = now_ms() + 5000;
        uint32_t command = REX_XESS_IPC_CMD_DESTROY;
        uint32_t status = REX_XESS_IPC_OK;
        send_all(ctx->socket_fd, &command, sizeof(command), deadline);
        recv_all(ctx->socket_fd, &status, sizeof(status), deadline);
    }
    mark_dead(ctx);
    delete ctx;
}
