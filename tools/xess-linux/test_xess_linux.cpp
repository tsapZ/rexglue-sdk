// Native Linux end-to-end test for the XeSS Vulkan bridge.
//
// Creates a real RADV VkDevice, allocates 1280x720 color/depth/motion images and
// a 2560x1440 output image, dlopens librex_xess_shim.so, runs five frames
// (reset + four jittered/shifted frames) against the user's unmodified
// libxess.dll (run under Wine by the helper), and verifies the upscaled pixels.
// The DLL is never copied into the repository.
//
// Build: see build.sh. Run from anywhere:
//   REX_XESS_LIB=/path/to/libxess.dll out/xess-linux/test_xess_linux
// The path may also be passed as argv[1]. No DLL path is compiled in.
#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <dlfcn.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#include <vulkan/vulkan.h>

#include "rex_xess_shim.h"
#include "xess_ipc_protocol.h"

namespace {

constexpr uint32_t kInputW = 1280;
constexpr uint32_t kInputH = 720;
constexpr uint32_t kOutputW = 2560;
constexpr uint32_t kOutputH = 1440;
constexpr uint32_t kFrameCount = 5;
constexpr const char* kExpectedXessVersion = "2.0.2";  // xessGetVersion of the 3.0.2 SDK

#define VK_CHECK(expr)                                                    \
    do {                                                                  \
        const VkResult result_ = (expr);                                  \
        if (result_ != VK_SUCCESS) {                                      \
            std::printf("FAIL: %s returned %d\n", #expr, (int)result_);   \
            return 1;                                                     \
        }                                                                 \
    } while (0)

struct DeviceState {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t family = 0;
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer command = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkPhysicalDeviceMemoryProperties memory = {};
};

bool create_device(DeviceState* state) {
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "rex-xess-linux-test";
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo instance_info = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    instance_info.pApplicationInfo = &app;
    if (vkCreateInstance(&instance_info, nullptr, &state->instance) != VK_SUCCESS) return false;

    uint32_t count = 0;
    vkEnumeratePhysicalDevices(state->instance, &count, nullptr);
    if (!count) return false;
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(state->instance, &count, devices.data());

    VkPhysicalDevice chosen = VK_NULL_HANDLE;
    for (VkPhysicalDevice device : devices) {
        VkPhysicalDeviceProperties properties = {};
        vkGetPhysicalDeviceProperties(device, &properties);
        if (properties.vendorID == 0x1002 && properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            chosen = device;
            break;
        }
    }
    if (!chosen) {
        for (VkPhysicalDevice device : devices) {
            VkPhysicalDeviceProperties properties = {};
            vkGetPhysicalDeviceProperties(device, &properties);
            if (properties.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
                chosen = device;
                break;
            }
        }
    }
    if (!chosen) chosen = devices[0];
    state->physical = chosen;

    VkPhysicalDeviceProperties properties = {};
    vkGetPhysicalDeviceProperties(chosen, &properties);
    std::printf("device: %s (vendor 0x%04x, api %u.%u.%u)\n", properties.deviceName, properties.vendorID,
                VK_VERSION_MAJOR(properties.apiVersion), VK_VERSION_MINOR(properties.apiVersion),
                VK_VERSION_PATCH(properties.apiVersion));

    uint32_t family_count = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &family_count, nullptr);
    std::vector<VkQueueFamilyProperties> families(family_count);
    vkGetPhysicalDeviceQueueFamilyProperties(chosen, &family_count, families.data());
    state->family = UINT32_MAX;
    for (uint32_t i = 0; i < family_count; i++) {
        const VkQueueFlags needs = VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT;
        if (families[i].queueCount && (families[i].queueFlags & needs) == needs) {
            state->family = i;
            break;
        }
    }
    if (state->family == UINT32_MAX) return false;

    const float priority = 1.0f;
    VkDeviceQueueCreateInfo queue_info = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    queue_info.queueFamilyIndex = state->family;
    queue_info.queueCount = 1;
    queue_info.pQueuePriorities = &priority;
    VkDeviceCreateInfo device_info = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    device_info.queueCreateInfoCount = 1;
    device_info.pQueueCreateInfos = &queue_info;
    if (vkCreateDevice(chosen, &device_info, nullptr, &state->device) != VK_SUCCESS) return false;
    vkGetDeviceQueue(state->device, state->family, 0, &state->queue);
    vkGetPhysicalDeviceMemoryProperties(chosen, &state->memory);

    VkCommandPoolCreateInfo pool_info = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pool_info.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_info.queueFamilyIndex = state->family;
    if (vkCreateCommandPool(state->device, &pool_info, nullptr, &state->pool) != VK_SUCCESS) return false;
    VkCommandBufferAllocateInfo allocate = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    allocate.commandPool = state->pool;
    allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    allocate.commandBufferCount = 1;
    if (vkAllocateCommandBuffers(state->device, &allocate, &state->command) != VK_SUCCESS) return false;
    VkFenceCreateInfo fence_info = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    return vkCreateFence(state->device, &fence_info, nullptr, &state->fence) == VK_SUCCESS;
}

uint32_t memory_type(const DeviceState& state, uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < state.memory.memoryTypeCount; i++) {
        if (!(bits & (1u << i))) continue;
        if ((state.memory.memoryTypes[i].propertyFlags & want) == want) return i;
    }
    return UINT32_MAX;
}

bool make_image(const DeviceState& state, VkFormat format, uint32_t width, uint32_t height,
                VkImageUsageFlags usage, VkImage* image, VkDeviceMemory* memory) {
    VkImageCreateInfo info = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    info.imageType = VK_IMAGE_TYPE_2D;
    info.format = format;
    info.extent = {width, height, 1};
    info.mipLevels = 1;
    info.arrayLayers = 1;
    info.samples = VK_SAMPLE_COUNT_1_BIT;
    info.tiling = VK_IMAGE_TILING_OPTIMAL;
    info.usage = usage;
    info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vkCreateImage(state.device, &info, nullptr, image) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements = {};
    vkGetImageMemoryRequirements(state.device, *image, &requirements);
    const uint32_t type = memory_type(state, requirements.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vkAllocateMemory(state.device, &allocate, nullptr, memory) != VK_SUCCESS) return false;
    return vkBindImageMemory(state.device, *image, *memory, 0) == VK_SUCCESS;
}

bool make_staging(const DeviceState& state, VkDeviceSize size, VkBuffer* buffer, VkDeviceMemory* memory,
                  void** mapped) {
    VkBufferCreateInfo info = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    info.size = size;
    info.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vkCreateBuffer(state.device, &info, nullptr, buffer) != VK_SUCCESS) return false;
    VkMemoryRequirements requirements = {};
    vkGetBufferMemoryRequirements(state.device, *buffer, &requirements);
    const uint32_t type = memory_type(state, requirements.memoryTypeBits,
                                      VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (type == UINT32_MAX) return false;
    VkMemoryAllocateInfo allocate = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    allocate.allocationSize = requirements.size;
    allocate.memoryTypeIndex = type;
    if (vkAllocateMemory(state.device, &allocate, nullptr, memory) != VK_SUCCESS) return false;
    if (vkBindBufferMemory(state.device, *buffer, *memory, 0) != VK_SUCCESS) return false;
    return vkMapMemory(state.device, *memory, 0, VK_WHOLE_SIZE, 0, mapped) == VK_SUCCESS;
}

bool begin_command(const DeviceState& state) {
    VkCommandBufferBeginInfo begin = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    return vkBeginCommandBuffer(state.command, &begin) == VK_SUCCESS;
}

bool end_submit_wait(const DeviceState& state) {
    if (vkEndCommandBuffer(state.command) != VK_SUCCESS) return false;
    vkResetFences(state.device, 1, &state.fence);
    VkSubmitInfo submit = {VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &state.command;
    if (vkQueueSubmit(state.queue, 1, &submit, state.fence) != VK_SUCCESS) return false;
    return vkWaitForFences(state.device, 1, &state.fence, VK_TRUE, 30ull * 1000ull * 1000ull * 1000ull) ==
           VK_SUCCESS;
}

void barrier(const DeviceState& state, VkImage image, VkImageAspectFlags aspect, VkImageLayout old_layout,
             VkImageLayout new_layout, VkAccessFlags src_access, VkAccessFlags dst_access,
             VkPipelineStageFlags src_stage, VkPipelineStageFlags dst_stage) {
    VkImageMemoryBarrier image_barrier = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    image_barrier.srcAccessMask = src_access;
    image_barrier.dstAccessMask = dst_access;
    image_barrier.oldLayout = old_layout;
    image_barrier.newLayout = new_layout;
    image_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    image_barrier.image = image;
    image_barrier.subresourceRange = {aspect, 0, 1, 0, 1};
    vkCmdPipelineBarrier(state.command, src_stage, dst_stage, 0, 0, nullptr, 0, nullptr, 1, &image_barrier);
}

uint16_t float_to_half(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const int32_t exponent = (int32_t)((bits >> 23) & 0xFF) - 127 + 15;
    const uint32_t mantissa = bits & 0x7FFFFFu;
    if (exponent <= 0) return (uint16_t)sign;
    if (exponent >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exponent << 10) | (mantissa >> 13));
}

void fill_inputs(uint8_t* staging, uint32_t frame, uint32_t in_w, uint32_t in_h) {
    uint8_t* color = staging;
    float* depth = (float*)(staging + (VkDeviceSize)in_w * in_h * 4);
    uint16_t* motion = (uint16_t*)(staging + (VkDeviceSize)in_w * in_h * 8);
    const uint32_t shift = frame * 24;
    for (uint32_t y = 0; y < in_h; y++) {
        for (uint32_t x = 0; x < in_w; x++) {
            const uint32_t sx = (x + shift) % in_w;
            uint8_t* pixel = color + ((VkDeviceSize)y * in_w + x) * 4;
            pixel[0] = (uint8_t)((sx * 255) / (in_w - 1));
            pixel[1] = (uint8_t)((y * 255) / (in_h - 1));
            pixel[2] = (((sx / 32 + y / 32) & 1) ? 220 : 40);
            pixel[3] = 255;
            depth[(VkDeviceSize)y * in_w + x] = 0.05f + 0.90f * (float)y / (float)(in_h - 1);
            const uint32_t mv = ((VkDeviceSize)y * in_w + x) * 2;
            motion[mv + 0] = float_to_half((float)shift);
            motion[mv + 1] = float_to_half(0.0f);
        }
    }
}

bool upload_inputs(const DeviceState& state, VkBuffer staging_buffer, VkImage color, VkImage depth,
                   VkImage motion, uint32_t in_w, uint32_t in_h, bool first_frame) {
    if (!begin_command(state)) return false;
    struct Upload {
        VkImage image;
        VkImageAspectFlags aspect;
        VkDeviceSize offset;
    } uploads[3] = {
        {color, VK_IMAGE_ASPECT_COLOR_BIT, 0},
        {depth, VK_IMAGE_ASPECT_DEPTH_BIT, (VkDeviceSize)in_w * in_h * 4},
        {motion, VK_IMAGE_ASPECT_COLOR_BIT, (VkDeviceSize)in_w * in_h * 8},
    };
    for (const Upload& upload : uploads) {
        barrier(state, upload.image, upload.aspect,
                first_frame ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, first_frame ? 0 : VK_ACCESS_SHADER_READ_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT,
                first_frame ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkBufferImageCopy copy = {};
        copy.bufferOffset = upload.offset;
        copy.imageSubresource = {upload.aspect, 0, 0, 1};
        copy.imageExtent = {in_w, in_h, 1};
        vkCmdCopyBufferToImage(state.command, staging_buffer, upload.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               1, &copy);
        barrier(state, upload.image, upload.aspect, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    }
    return end_submit_wait(state);
}

bool readback_output(const DeviceState& state, VkBuffer staging_buffer, VkImage output, uint32_t out_w,
                     uint32_t out_h) {
    if (!begin_command(state)) return false;
    barrier(state, output, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_GENERAL,
            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy copy = {};
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {out_w, out_h, 1};
    vkCmdCopyImageToBuffer(state.command, output, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, staging_buffer, 1, &copy);
    barrier(state, output, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
            VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
    return end_submit_wait(state);
}

struct FrameStats {
    double nonzero_fraction = 0.0;
    int distinct_bytes = 0;
    int min_byte = 255;
    int max_byte = 0;
    double edge_fraction = 0.0;
    double diff_fraction = 0.0;
    uint64_t hash = 0;
};

FrameStats analyze(const uint8_t* pixels, uint32_t width, uint32_t height, const uint8_t* previous) {
    FrameStats stats;
    const VkDeviceSize bytes = (VkDeviceSize)width * height * 4;
    bool seen[256] = {};
    VkDeviceSize nonzero = 0;
    uint64_t hash = 1469598103934665603ull;
    for (VkDeviceSize i = 0; i < bytes; i++) {
        const uint8_t value = pixels[i];
        if (value) nonzero++;
        seen[value] = true;
        stats.min_byte = std::min(stats.min_byte, (int)value);
        stats.max_byte = std::max(stats.max_byte, (int)value);
        hash ^= value;
        hash *= 1099511628211ull;
    }
    for (bool present : seen) stats.distinct_bytes += present ? 1 : 0;
    stats.nonzero_fraction = (double)nonzero / (double)bytes;
    stats.hash = hash;

    VkDeviceSize edges = 0;
    for (uint32_t y = 0; y < height; y++) {
        const uint8_t* row = pixels + (VkDeviceSize)y * width * 4;
        for (uint32_t x = 1; x < width; x++) {
            int delta = 0;
            for (int channel = 0; channel < 3; channel++) {
                delta += std::abs((int)row[x * 4 + channel] - (int)row[(x - 1) * 4 + channel]);
            }
            if (delta > 24) edges++;
        }
    }
    stats.edge_fraction = (double)edges / (double)((VkDeviceSize)width * height);

    if (previous) {
        VkDeviceSize differing = 0;
        for (VkDeviceSize pixel = 0; pixel < (VkDeviceSize)width * height; pixel++) {
            if (std::memcmp(pixels + pixel * 4, previous + pixel * 4, 4) != 0) differing++;
        }
        stats.diff_fraction = (double)differing / (double)((VkDeviceSize)width * height);
    }
    return stats;
}

std::string executable_dir() {
    char path[4096] = {};
    const ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (length <= 0) return ".";
    const std::string full(path, (size_t)length);
    const size_t slash = full.find_last_of('/');
    return slash == std::string::npos ? std::string(".") : full.substr(0, slash);
}

// ---------------------------------------------------------------------------
// security self-test helpers
// ---------------------------------------------------------------------------

int64_t monotonic_ms() {
    timespec ts = {};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

bool wait_for_fd(int fd, short events, int64_t deadline) {
    for (;;) {
        const int64_t remaining = deadline - monotonic_ms();
        if (remaining <= 0) return false;
        pollfd descriptor = {fd, events, 0};
        const int rc = poll(&descriptor, 1, (int)std::min<int64_t>(remaining, 1000));
        if (rc > 0) return true;
        if (rc < 0 && errno != EINTR) return false;
    }
}

bool socket_send_all(int fd, const void* data, size_t bytes, int64_t deadline) {
    const char* cursor = (const char*)data;
    while (bytes) {
        if (!wait_for_fd(fd, POLLOUT, deadline)) return false;
        const ssize_t sent = send(fd, cursor, bytes, MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) return false;
        cursor += sent;
        bytes -= (size_t)sent;
    }
    return true;
}

bool socket_recv_all(int fd, void* data, size_t bytes, int64_t deadline) {
    char* cursor = (char*)data;
    while (bytes) {
        if (!wait_for_fd(fd, POLLIN, deadline)) return false;
        const ssize_t got = recv(fd, cursor, bytes, 0);
        if (got < 0 && errno == EINTR) continue;
        if (got <= 0) return false;
        cursor += got;
        bytes -= (size_t)got;
    }
    return true;
}

int count_rex_xess_shm_entries() {
    DIR* directory = opendir("/dev/shm");
    if (!directory) return -1;
    int count = 0;
    while (const dirent* entry = readdir(directory)) {
        if (std::strncmp(entry->d_name, "rex-xess-", 9) == 0) count++;
    }
    closedir(directory);
    return count;
}

int connect_loopback(uint16_t port) {
    const int fd = socket(AF_INET, SOCK_STREAM, 0);
    if (fd < 0) return -1;
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_port = htons(port);
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (sockaddr*)&address, sizeof(address)) != 0) {
        close(fd);
        return -1;
    }
    return fd;
}

// Mock shim-side accept loop. It uses the same token comparison the real shim
// uses, rejects every peer that does not present the token, and exits 0 only
// after one peer authenticates.
int run_mock_server(int listen_fd, const uint8_t token[REX_XESS_IPC_TOKEN_BYTES]) {
    for (;;) {
        pollfd descriptor = {listen_fd, POLLIN, 0};
        const int rc = poll(&descriptor, 1, 5000);
        if (rc <= 0) return 20;
        const int client = accept(listen_fd, nullptr, nullptr);
        if (client < 0) return 21;

        uint32_t command = 0;
        RexXessIpcHelloRequest hello = {};
        const int64_t deadline = monotonic_ms() + 300;
        const bool received = socket_recv_all(client, &command, sizeof(command), deadline) &&
                              command == REX_XESS_IPC_CMD_HELLO &&
                              socket_recv_all(client, &hello, sizeof(hello), deadline);
        const bool authenticated = received && hello.magic == REX_XESS_IPC_MAGIC &&
                                   hello.version == REX_XESS_IPC_VERSION &&
                                   rex_xess_ipc_token_equal(hello.token, token);

        RexXessIpcHelloReply reply = {};
        reply.magic = REX_XESS_IPC_MAGIC;
        reply.version = REX_XESS_IPC_VERSION;
        reply.status = authenticated ? REX_XESS_IPC_OK : REX_XESS_IPC_ERROR_UNAUTHORIZED;
        socket_send_all(client, &reply, sizeof(reply), monotonic_ms() + 300);

        if (authenticated) {
            close(client);
            close(listen_fd);
            return 0;
        }
        close(client);
    }
}

bool expect_rejected(uint16_t port, bool send_hello, const RexXessIpcHelloRequest* hello, const char* label) {
    const int client = connect_loopback(port);
    if (client < 0) {
        std::printf("FAIL: %s: cannot connect\n", label);
        return false;
    }
    const int64_t deadline = monotonic_ms() + 4000;
    if (send_hello && hello) {
        const uint32_t command = REX_XESS_IPC_CMD_HELLO;
        if (!socket_send_all(client, &command, sizeof(command), deadline) ||
            !socket_send_all(client, hello, sizeof(*hello), deadline)) {
            std::printf("FAIL: %s: cannot send HELLO\n", label);
            close(client);
            return false;
        }
    }
    RexXessIpcHelloReply reply = {};
    const bool received = socket_recv_all(client, &reply, sizeof(reply), deadline);
    char trailing = 0;
    const bool closed = !socket_recv_all(client, &trailing, sizeof(trailing), monotonic_ms() + 1000);
    close(client);
    if (!received || reply.magic != REX_XESS_IPC_MAGIC || reply.version != REX_XESS_IPC_VERSION ||
        reply.status != REX_XESS_IPC_ERROR_UNAUTHORIZED) {
        std::printf("FAIL: %s: expected UNAUTHORIZED reply\n", label);
        return false;
    }
    if (!closed) {
        std::printf("FAIL: %s: rogue socket was not closed\n", label);
        return false;
    }
    std::printf("PASS: %s rejected with UNAUTHORIZED\n", label);
    return true;
}

bool expect_authenticated(uint16_t port, const uint8_t token[REX_XESS_IPC_TOKEN_BYTES], const char* label) {
    const int client = connect_loopback(port);
    if (client < 0) {
        std::printf("FAIL: %s: cannot connect\n", label);
        return false;
    }
    const int64_t deadline = monotonic_ms() + 4000;
    const uint32_t command = REX_XESS_IPC_CMD_HELLO;
    RexXessIpcHelloRequest hello = {};
    hello.magic = REX_XESS_IPC_MAGIC;
    hello.version = REX_XESS_IPC_VERSION;
    std::memcpy(hello.token, token, sizeof(hello.token));
    RexXessIpcHelloReply reply = {};
    const bool sent = socket_send_all(client, &command, sizeof(command), deadline) &&
                      socket_send_all(client, &hello, sizeof(hello), deadline);
    const bool received = sent && socket_recv_all(client, &reply, sizeof(reply), deadline);
    close(client);
    if (!received || reply.magic != REX_XESS_IPC_MAGIC || reply.version != REX_XESS_IPC_VERSION ||
        reply.status != REX_XESS_IPC_OK) {
        std::printf("FAIL: %s: authenticated peer was not accepted\n", label);
        return false;
    }
    std::printf("PASS: %s authenticated\n", label);
    return true;
}

struct ShimApi {
    void* library = nullptr;
    uint32_t (*abi_version)(void) = nullptr;
    int (*probe)(const char*, RexXessShimProbe*) = nullptr;
    RexXessShimContext* (*create)(const RexXessShimCreateDesc*, RexXessShimInfo*) = nullptr;
    int (*execute)(RexXessShimContext*, const RexXessShimExecuteDesc*) = nullptr;
    void (*destroy)(RexXessShimContext*) = nullptr;
};

bool load_shim_api(ShimApi* api) {
    const std::string shim_path = executable_dir() + "/librex_xess_shim.so";
    api->library = dlopen(shim_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!api->library) {
        std::printf("FAIL: dlopen %s: %s\n", shim_path.c_str(), dlerror());
        return false;
    }
    api->abi_version = (uint32_t(*)(void))dlsym(api->library, "rex_xess_shim_abi_version");
    api->probe = (int (*)(const char*, RexXessShimProbe*))dlsym(api->library, "rex_xess_shim_probe");
    api->create = (RexXessShimContext * (*)(const RexXessShimCreateDesc*, RexXessShimInfo*))
        dlsym(api->library, "rex_xess_shim_create");
    api->execute = (int (*)(RexXessShimContext*, const RexXessShimExecuteDesc*))
        dlsym(api->library, "rex_xess_shim_execute");
    api->destroy = (void (*)(RexXessShimContext*))dlsym(api->library, "rex_xess_shim_destroy");
    if (!api->abi_version || !api->probe || !api->create || !api->execute || !api->destroy) {
        std::printf("FAIL: shim exports missing\n");
        return false;
    }
    return true;
}

bool check_live_shm(const char* dll_path) {
    const int before = count_rex_xess_shm_entries();
    if (before < 0) {
        std::printf("FAIL: cannot scan /dev/shm\n");
        return false;
    }
    if (before != 0) {
        std::printf("FAIL: %d stale rex-xess-* entries in /dev/shm before create\n", before);
        return false;
    }

    DeviceState state;
    if (!create_device(&state)) {
        std::printf("SKIP: live /dev/shm check (no Vulkan device)\n");
        return true;
    }

    ShimApi api;
    if (!load_shim_api(&api)) {
        vkDestroyDevice(state.device, nullptr);
        vkDestroyInstance(state.instance, nullptr);
        return false;
    }

    RexXessShimCreateDesc desc = {};
    desc.struct_size = sizeof(desc);
    desc.instance = state.instance;
    desc.physical_device = state.physical;
    desc.device = state.device;
    desc.get_instance_proc_addr = vkGetInstanceProcAddr;
    desc.get_device_proc_addr = vkGetDeviceProcAddr;
    desc.in_w = kInputW;
    desc.in_h = kInputH;
    desc.out_w = kOutputW;
    desc.out_h = kOutputH;
    desc.color_format = VK_FORMAT_R8G8B8A8_UNORM;
    desc.depth_format = VK_FORMAT_D32_SFLOAT;
    desc.mv_format = VK_FORMAT_R16G16_SFLOAT;
    desc.quality_mode = REX_XESS_QUALITY_BALANCED;
    desc.init_flags = REX_XESS_INIT_FLAG_LDR_INPUT_COLOR;
    desc.host_pointers = 1;
    desc.dll_path = dll_path;

    RexXessShimInfo info = {};
    RexXessShimContext* context = api.create(&desc, &info);
    if (!context) {
        std::printf("FAIL: live /dev/shm check: rex_xess_shim_create failed\n");
        vkDestroyDevice(state.device, nullptr);
        vkDestroyInstance(state.instance, nullptr);
        return false;
    }

    bool ok = true;
    const int active = count_rex_xess_shm_entries();
    if (active != 0) {
        std::printf("FAIL: %d rex-xess-* entries remain in /dev/shm while the context is active\n", active);
        ok = false;
    } else {
        std::printf("PASS: no rex-xess-* entries in /dev/shm while the context is active\n");
    }

    api.destroy(context);
    const int after = count_rex_xess_shm_entries();
    if (after != 0) {
        std::printf("FAIL: %d rex-xess-* entries remain in /dev/shm after destroy\n", after);
        ok = false;
    } else {
        std::printf("PASS: no rex-xess-* entries in /dev/shm after destroy\n");
    }

    vkDestroyDevice(state.device, nullptr);
    vkDestroyInstance(state.instance, nullptr);
    return ok;
}

int run_security_self_test(const char* dll_path) {
    const int listen_fd = socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd < 0) {
        std::printf("FAIL: cannot create mock listener socket\n");
        return 1;
    }
    int one = 1;
    setsockopt(listen_fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
    sockaddr_in address = {};
    address.sin_family = AF_INET;
    address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    address.sin_port = 0;
    if (bind(listen_fd, (sockaddr*)&address, sizeof(address)) != 0 || listen(listen_fd, 8) != 0) {
        std::printf("FAIL: cannot bind mock listener\n");
        close(listen_fd);
        return 1;
    }
    socklen_t length = sizeof(address);
    if (getsockname(listen_fd, (sockaddr*)&address, &length) != 0) {
        std::printf("FAIL: cannot read mock listener port\n");
        close(listen_fd);
        return 1;
    }
    const uint16_t port = ntohs(address.sin_port);

    uint8_t token[REX_XESS_IPC_TOKEN_BYTES] = {};
    for (int i = 0; i < REX_XESS_IPC_TOKEN_BYTES; i++) token[i] = (uint8_t)(i * 7 + 11);

    const pid_t server = fork();
    if (server == 0) _exit(run_mock_server(listen_fd, token));
    if (server < 0) {
        std::printf("FAIL: cannot fork mock server\n");
        close(listen_fd);
        return 1;
    }
    close(listen_fd);

    bool ok = true;

    ok = expect_rejected(port, false, nullptr, "silent peer (auth timeout)") && ok;

    RexXessIpcHelloRequest wrong = {};
    wrong.magic = REX_XESS_IPC_MAGIC;
    wrong.version = REX_XESS_IPC_VERSION;
    std::memcpy(wrong.token, token, sizeof(wrong.token));
    wrong.token[0] ^= 0xFF;
    ok = expect_rejected(port, true, &wrong, "peer with wrong token") && ok;

    RexXessIpcHelloRequest bad_version = wrong;
    bad_version.version = REX_XESS_IPC_VERSION + 1;
    std::memcpy(bad_version.token, token, sizeof(bad_version.token));
    ok = expect_rejected(port, true, &bad_version, "peer with bad version") && ok;

    ok = expect_authenticated(port, token, "peer with correct token") && ok;

    int status = 0;
    while (waitpid(server, &status, 0) < 0 && errno == EINTR) {
    }
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::printf("FAIL: mock server did not finish cleanly (status %d)\n", status);
        ok = false;
    }

    if (dll_path && *dll_path && access(dll_path, R_OK) == 0) {
        ok = check_live_shm(dll_path) && ok;
    } else {
        std::printf("SKIP: live /dev/shm check (no libxess.dll available)\n");
    }

    if (ok) {
        std::printf("\nPASS: XeSS IPC security self-test\n");
        return 0;
    }
    std::printf("\nFAIL: XeSS IPC security self-test\n");
    return 1;
}

}  // namespace

int main(int argc, char** argv) {
    if (!std::getenv("WINEDEBUG")) setenv("WINEDEBUG", "-all", 1);

    const char* dll_path = nullptr;
    bool security_self_test = false;
    for (int i = 1; i < argc; i++) {
        if (std::strcmp(argv[i], "--security-self-test") == 0) {
            security_self_test = true;
        } else if (!dll_path) {
            dll_path = argv[i];
        }
    }
    if (!dll_path || !*dll_path) dll_path = std::getenv("REX_XESS_LIB");
    if (security_self_test) return run_security_self_test(dll_path);
    if (!dll_path || !*dll_path) {
        std::printf("FAIL: no libxess.dll path; pass it as argv[1] or set REX_XESS_LIB\n");
        return 1;
    }

    ShimApi api;
    if (!load_shim_api(&api)) return 1;
    std::printf("PASS: dlopen librex_xess_shim.so (Linux ELF), ABI %u\n", api.abi_version());

    RexXessShimProbe probe_result = {};
    probe_result.struct_size = sizeof(probe_result);
    if (!api.probe(dll_path, &probe_result)) {
        std::printf("FAIL: probe %s: %s\n", dll_path, probe_result.message);
        return 1;
    }
    std::printf("PASS: libxess.dll probe: %s (%s)\n", probe_result.message, dll_path);

    DeviceState state;
    if (!create_device(&state)) {
        std::printf("FAIL: Vulkan device setup\n");
        return 1;
    }

    VkImage color = VK_NULL_HANDLE, depth = VK_NULL_HANDLE, motion = VK_NULL_HANDLE, output = VK_NULL_HANDLE;
    VkDeviceMemory color_memory = VK_NULL_HANDLE, depth_memory = VK_NULL_HANDLE,
                   motion_memory = VK_NULL_HANDLE, output_memory = VK_NULL_HANDLE;
    VkBuffer staging_buffer = VK_NULL_HANDLE;
    VkDeviceMemory staging_memory = VK_NULL_HANDLE;
    void* staging_map = nullptr;
    const VkDeviceSize input_plane = (VkDeviceSize)kInputW * kInputH * 4;
    const VkDeviceSize output_bytes = (VkDeviceSize)kOutputW * kOutputH * 4;

    const int setup_ok =
        make_image(state, VK_FORMAT_R8G8B8A8_UNORM, kInputW, kInputH,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &color, &color_memory) &&
        make_image(state, VK_FORMAT_D32_SFLOAT, kInputW, kInputH,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &depth, &depth_memory) &&
        make_image(state, VK_FORMAT_R16G16_SFLOAT, kInputW, kInputH,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &motion, &motion_memory) &&
        make_image(state, VK_FORMAT_R8G8B8A8_UNORM, kOutputW, kOutputH,
                   VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                       VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &output, &output_memory) &&
        make_staging(state, std::max(input_plane * 3, output_bytes), &staging_buffer, &staging_memory,
                     &staging_map);
    if (!setup_ok) {
        std::printf("FAIL: Vulkan image/buffer setup\n");
        return 1;
    }

    RexXessShimCreateDesc create_desc = {};
    create_desc.struct_size = sizeof(create_desc);
    create_desc.instance = state.instance;
    create_desc.physical_device = state.physical;
    create_desc.device = state.device;
    create_desc.get_instance_proc_addr = vkGetInstanceProcAddr;
    create_desc.get_device_proc_addr = vkGetDeviceProcAddr;
    create_desc.in_w = kInputW;
    create_desc.in_h = kInputH;
    create_desc.out_w = kOutputW;
    create_desc.out_h = kOutputH;
    create_desc.color_format = VK_FORMAT_R8G8B8A8_UNORM;
    create_desc.depth_format = VK_FORMAT_D32_SFLOAT;
    create_desc.mv_format = VK_FORMAT_R16G16_SFLOAT;
    create_desc.quality_mode = REX_XESS_QUALITY_BALANCED;
    create_desc.init_flags = REX_XESS_INIT_FLAG_LDR_INPUT_COLOR;
    create_desc.dll_path = dll_path;

    RexXessShimInfo info = {};
    RexXessShimContext* context = api.create(&create_desc, &info);
    if (!context) {
        std::printf("FAIL: rex_xess_shim_create\n");
        return 1;
    }
    const std::string version = std::to_string(info.xess_major) + "." + std::to_string(info.xess_minor) + "." +
                                std::to_string(info.xess_patch);
    std::printf("PASS: create: xessGetVersion=%s intel=%u.%u.%u input=%ux%u output=%ux%u\n", version.c_str(),
                info.intel_major, info.intel_minor, info.intel_patch, info.input_w, info.input_h, info.output_w,
                info.output_h);

    bool ok = true;
    const int active_shm = count_rex_xess_shm_entries();
    if (active_shm != 0) {
        std::printf("FAIL: %d rex-xess-* entries remain in /dev/shm while the context is active\n", active_shm);
        ok = false;
    } else {
        std::printf("PASS: no rex-xess-* entries in /dev/shm while the context is active\n");
    }
    if (version != kExpectedXessVersion) {
        std::printf("FAIL: expected xessGetVersion %s, got %s\n", kExpectedXessVersion, version.c_str());
        ok = false;
    }
    if (info.input_w != kInputW || info.input_h != kInputH || info.output_w != kOutputW ||
        info.output_h != kOutputH) {
        std::printf("FAIL: unexpected bridge dimensions\n");
        ok = false;
    }
    if (probe_result.pe_machine != 0x8664) {
        std::printf("FAIL: probe machine 0x%x is not AMD64\n", probe_result.pe_machine);
        ok = false;
    }

    std::vector<uint8_t> previous(output_bytes);
    std::vector<uint8_t> frame_bytes(output_bytes);
    std::vector<uint64_t> hashes;
    bool have_previous = false;
    const float jitter[kFrameCount][2] = {
        {0.0f, 0.0f}, {0.25f, 0.25f}, {-0.25f, 0.25f}, {0.25f, -0.25f}, {-0.25f, -0.25f}};

    for (uint32_t frame = 0; frame < kFrameCount && ok; frame++) {
        fill_inputs((uint8_t*)staging_map, frame, kInputW, kInputH);
        if (!upload_inputs(state, staging_buffer, color, depth, motion, kInputW, kInputH, frame == 0)) {
            std::printf("FAIL: input upload frame %u\n", frame);
            ok = false;
            break;
        }

        RexXessShimExecuteDesc exec = {};
        exec.struct_size = sizeof(exec);
        exec.color_image = color;
        exec.depth_image = depth;
        exec.mv_image = motion;
        exec.output_image = output;
        exec.color_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        exec.depth_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        exec.mv_layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        exec.output_layout = frame == 0 ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_GENERAL;
        exec.jitter_x = jitter[frame][0];
        exec.jitter_y = jitter[frame][1];
        exec.frame_ms = 16.666f;
        exec.pre_exposure = 1.0f;
        exec.reset = frame == 0 ? 1u : 0u;
        uint32_t execute_us = 0, upload_us = 0, readback_us = 0, helper_total_us = 0;
        exec.out_execute_us = &execute_us;
        exec.out_upload_us = &upload_us;
        exec.out_readback_us = &readback_us;
        exec.out_total_us = &helper_total_us;

        const auto started = std::chrono::steady_clock::now();
        const int rc = api.execute(context, &exec);
        const auto finished = std::chrono::steady_clock::now();
        const double elapsed =
            std::chrono::duration_cast<std::chrono::microseconds>(finished - started).count() / 1000.0;
        if (rc != 0) {
            std::printf("FAIL: execute frame %u returned %d\n", frame, rc);
            ok = false;
            break;
        }
        if (!readback_output(state, staging_buffer, output, kOutputW, kOutputH)) {
            std::printf("FAIL: output readback frame %u\n", frame);
            ok = false;
            break;
        }
        std::memcpy(frame_bytes.data(), staging_map, (size_t)output_bytes);
        const FrameStats stats = analyze(frame_bytes.data(), kOutputW, kOutputH,
                                         have_previous ? previous.data() : nullptr);
        std::printf(
            "frame %u: xess_gpu=%.3f ms upload=%.3f readback=%.3f helper_total=%.3f round_trip=%.3f ms\n",
            frame, execute_us / 1000.0, upload_us / 1000.0, readback_us / 1000.0, helper_total_us / 1000.0,
            (double)elapsed);
        std::printf(
            "         nonzero=%.2f%% distinct_bytes=%d range=%d..%d edges=%.2f%% diff_vs_prev=%.2f%% hash=%016llx\n",
            stats.nonzero_fraction * 100.0, stats.distinct_bytes, stats.min_byte, stats.max_byte,
            stats.edge_fraction * 100.0, stats.diff_fraction * 100.0, (unsigned long long)stats.hash);

        if (stats.nonzero_fraction < 0.50 || stats.distinct_bytes < 32 || stats.max_byte - stats.min_byte < 64 ||
            stats.edge_fraction < 0.01) {
            std::printf("FAIL: frame %u output is degenerate\n", frame);
            ok = false;
        }
        if (frame > 0 && stats.diff_fraction < 0.01) {
            std::printf("FAIL: frame %u is not distinct from frame %u\n", frame, frame - 1);
            ok = false;
        }
        if (std::find(hashes.begin(), hashes.end(), stats.hash) != hashes.end()) {
            std::printf("FAIL: frame %u output hash collides with an earlier frame\n", frame);
            ok = false;
        }
        hashes.push_back(stats.hash);
        previous.swap(frame_bytes);
        have_previous = true;
    }

    if (hashes.size() != kFrameCount) ok = false;

    api.destroy(context);
    const int after_shm = count_rex_xess_shm_entries();
    if (after_shm != 0) {
        std::printf("FAIL: %d rex-xess-* entries remain in /dev/shm after destroy\n", after_shm);
        ok = false;
    } else {
        std::printf("PASS: no rex-xess-* entries in /dev/shm after destroy\n");
    }
    vkUnmapMemory(state.device, staging_memory);
    vkDestroyBuffer(state.device, staging_buffer, nullptr);
    vkFreeMemory(state.device, staging_memory, nullptr);
    vkDestroyImage(state.device, output, nullptr);
    vkDestroyImage(state.device, motion, nullptr);
    vkDestroyImage(state.device, depth, nullptr);
    vkDestroyImage(state.device, color, nullptr);
    vkFreeMemory(state.device, output_memory, nullptr);
    vkFreeMemory(state.device, motion_memory, nullptr);
    vkFreeMemory(state.device, depth_memory, nullptr);
    vkFreeMemory(state.device, color_memory, nullptr);
    vkDestroyFence(state.device, state.fence, nullptr);
    vkDestroyCommandPool(state.device, state.pool, nullptr);
    vkDestroyDevice(state.device, nullptr);
    vkDestroyInstance(state.instance, nullptr);

    if (ok) {
        std::printf("\nPASS: RX 9070 XT ran %u XeSS frames %ux%u -> %ux%u natively on RADV via Wine\n",
                    kFrameCount, kInputW, kInputH, kOutputW, kOutputH);
        return 0;
    }
    std::printf("\nFAIL: XeSS Linux bridge test\n");
    return 1;
}
