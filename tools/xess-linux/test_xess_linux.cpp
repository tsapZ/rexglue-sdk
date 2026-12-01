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

#include <dlfcn.h>
#include <unistd.h>

#include <vulkan/vulkan.h>

#include "rex_xess_shim.h"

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

}  // namespace

int main(int argc, char** argv) {
    if (!std::getenv("WINEDEBUG")) setenv("WINEDEBUG", "-all", 1);

    const char* dll_path = argc > 1 ? argv[1] : std::getenv("REX_XESS_LIB");
    if (!dll_path || !*dll_path) {
        std::printf("FAIL: no libxess.dll path; pass it as argv[1] or set REX_XESS_LIB\n");
        return 1;
    }

    const std::string shim_path = executable_dir() + "/librex_xess_shim.so";
    void* library = dlopen(shim_path.c_str(), RTLD_NOW | RTLD_LOCAL);
    if (!library) {
        std::printf("FAIL: dlopen %s: %s\n", shim_path.c_str(), dlerror());
        return 1;
    }
    auto abi_version = (uint32_t(*)(void))dlsym(library, "rex_xess_shim_abi_version");
    auto probe = (int (*)(const char*, RexXessShimProbe*))dlsym(library, "rex_xess_shim_probe");
    auto create = (RexXessShimContext * (*)(const RexXessShimCreateDesc*, RexXessShimInfo*))
        dlsym(library, "rex_xess_shim_create");
    auto execute = (int (*)(RexXessShimContext*, const RexXessShimExecuteDesc*))
        dlsym(library, "rex_xess_shim_execute");
    auto destroy = (void (*)(RexXessShimContext*))dlsym(library, "rex_xess_shim_destroy");
    if (!abi_version || !probe || !create || !execute || !destroy) {
        std::printf("FAIL: shim exports missing\n");
        return 1;
    }
    std::printf("PASS: dlopen librex_xess_shim.so (Linux ELF), ABI %u\n", abi_version());

    RexXessShimProbe probe_result = {};
    probe_result.struct_size = sizeof(probe_result);
    if (!probe(dll_path, &probe_result)) {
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
    RexXessShimContext* context = create(&create_desc, &info);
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
        const int rc = execute(context, &exec);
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

    destroy(context);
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
