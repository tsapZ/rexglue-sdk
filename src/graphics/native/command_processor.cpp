#include "command_processor.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <numeric>
#include <optional>
#include <thread>

#include <xxhash.h>

#include <rex/cvar.h>
#include <rex/graphics/edram_layout.h>
#include <rex/graphics/flags.h>
#include <rex/graphics/pipeline/texture/util.h>
#include <rex/graphics/register_file.h>
#include <rex/graphics/video_mode_util.h>
#include <rex/logging.h>
#include <rex/system/gpu_start_guard.h>
#include <rex/system/xmemory.h>
#include <rex/thread/wait_stats.h>
#include <rex/ui/vulkan/instance.h>
#include <rex/ui/vulkan/presenter.h>
#include <rex/ui/vulkan/provider.h>
#include <rex/ui/vulkan/util.h>

#include "draw_input.h"
#include "fetch_constants.h"
#include "graphics_system.h"
#include "resolve_guest_memory.h"

REXCVAR_DEFINE_STRING(native_frame_timing_path, "", "GPU/Native",
                      "Optional CSV for native Vulkan guest-output frame timing");
REXCVAR_DEFINE_INT32(native_pipeline_creation_threads, -1, "GPU/Native",
                     "Threads creating graphics pipelines while draws are queued (-1 for auto: "
                     "half the logical processors, at most 8; 0 creates them synchronously)")
    .range(-1, 32)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
// Measured with empty caches in Spyro's Adventure (2026-12-25): an RX 6800 XT needs a fifth less
// driver time and leaves a third fewer draws out with it. Intel's driver ignores the flag: the good
// pipeline then came out of its cache at once, so the quick one had been compiled in full.
REXCVAR_DEFINE_INT32(native_quick_pipelines, -1, "GPU/Native",
                     "Create a pipeline a draw waits for without the driver's optimisations first "
                     "and replace it by the optimised one made in the background: fewer objects "
                     "are missing at a first start, which has no stored pipelines (-1 for auto: "
                     "on AMD cards; 0 off, 1 on)")
    .range(-1, 1)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(pipeline_wait_budget_ms, 4, "GPU",
                     "With async shader compilation: how long per frame draws may wait for a "
                     "pipeline still being created before they are skipped (0 = skip at once)")
    .range(0, 50)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// The same statistics at the debug log level cost far more than they measure: with debug logging
// every register write is looked up by name and the bulk register paths are off.
REXCVAR_DEFINE_BOOL(native_frame_stats, false, "GPU/Native",
                    "Log the native renderer's statistics every 300 frames, with the time each "
                    "part of a draw takes")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// The whole frame is recorded at the swap, on the thread that also parses the guest's commands, and
// in levels with thousands of draws that thread is the limit. The draws inside a render pass depend
// on nothing the rest of the frame decides, so they can be recorded while it goes on. Off until it
// has been measured; the picture must not change with it.
REXCVAR_DEFINE_BOOL(native_threaded_recording, false, "GPU/Native",
                    "Record the draws of long render passes on a second thread while the frame is "
                    "still being issued")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// Games rewrite whole blocks of constants before a draw with the values they already have; each
// such write made the draw upload the constant buffer again. The default backend skips them too.
REXCVAR_DEFINE_BOOL(native_skip_unchanged_constants, false, "GPU/Native",
                    "Don't upload shader constants again when a write changed none of them")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// The constants and the indices decoded for one draw are read by the card straight from the upload
// pages. Those are in the first memory the processor can write, which on AMD's Windows driver is
// system memory: every constant a shader wave loads comes over PCI Express. With resizable BAR the
// processor can write them into video memory. Nothing reads them back on the processor.
REXCVAR_DEFINE_BOOL(native_uploads_in_video_memory, false, "GPU/Native",
                    "Write shader constants and indices straight into video memory where the "
                    "processor can write all of it (resizable BAR)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
// A frame draws the same materials over and over, and every draw looked up each of its textures,
// samplers and descriptor sets again. The default backend only does that for a fetch constant that
// was written.
REXCVAR_DEFINE_BOOL(native_keep_draw_textures, false, "GPU/Native",
                    "Give a draw the textures of an earlier one in the frame that had the same "
                    "shaders and texture constants")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// Every texture fetch carried a second sample for signed data and the conversions of all four
// signs, though the games' textures are unsigned or gamma: four times the blocks, which some
// drivers (Intel) compile for seconds. At most three variants a shader.
REXCVAR_DEFINE_BOOL(
    native_texture_sign_variants, true, "GPU/Native",
    "Translate a shader for the signs its textures really have, so that it is a lot "
    "smaller")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// Nearly every draw has vertex buffers of its own, so nearly every draw uploaded all 96 pairs of
// fetch constant dwords, though its shaders read a handful of them.
REXCVAR_DEFINE_BOOL(native_used_fetch_constants, false, "GPU/Native",
                    "Upload only the fetch constants a draw's shaders read, and only when one of "
                    "those was written")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// The table in front of the pipeline map had 64 slots, and what missed it went through the map.
REXCVAR_DEFINE_BOOL(native_fast_pipeline_lookup, false, "GPU/Native",
                    "Look for a draw's pipeline at the draw before it first, and in a larger table")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// Each frame in flight kept its passes until the GPU was done with it, though only a pass with
// resources of its own is of any use once it is recorded. In a level with 9000 draws that is
// several megabytes per frame, so every new pass was written to memory that had left the caches.
REXCVAR_DEFINE_BOOL(native_reuse_pass_memory, false, "GPU/Native",
                    "Use the same memory for the draws of every frame when nothing of the last one "
                    "is needed any more")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// Spyro's Adventure reads a 1280x704 depth resolve every frame. Packing and tiling its 900000
// texels was done on the command processor thread, in the middle of the frame, though the copy is
// there long before the frame it belongs to asks for it.
REXCVAR_DEFINE_BOOL(native_threaded_resolve_store, false, "GPU/Native",
                    "Convert the resolves the game's CPU reads on a second thread as soon as the "
                    "GPU is done with them")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// The default backend keeps the viewport the same way.
REXCVAR_DEFINE_BOOL(native_keep_viewport, false, "GPU/Native",
                    "Compute the host viewport only when a register it depends on changed")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
// For testing the options that keep state from one draw to the next. Slow.
REXCVAR_DEFINE_BOOL(native_check_kept_state, false, "GPU/Native",
                    "Debugging: build the state a draw keeps from the one before it anyway, and "
                    "log where the two differ")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);
REXCVAR_DECLARE(bool, present_use_actual_aspect);
REXCVAR_DECLARE(bool, readback_memexport_fast);
REXCVAR_DECLARE(std::string, readback_resolve_addresses);
REXCVAR_DECLARE(std::string, resolution);

namespace rex::graphics::native {
namespace {

void PurgeDrawBindingsViews(void* context, std::span<const VkImageView> views) {
  auto* cache = static_cast<DrawBindingCache*>(context);
  for (auto& [key, bindings] : *cache) {
    bindings->PurgeImageViews(views);
  }
}

void PurgeDrawBindingsSampler(void* context, VkSampler sampler) {
  auto* cache = static_cast<DrawBindingCache*>(context);
  for (auto& [key, bindings] : *cache) {
    bindings->PurgeSampler(sampler);
  }
}

}  // namespace
namespace {

using Translator = SpirvShaderTranslator;

// Vertex fetches read the shared vertex buffer; vertex and pixel shader memexports write it.
constexpr VkPipelineStageFlags kSharedMemoryShaderStages =
    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;

std::optional<VkPrimitiveTopology> GetTopology(xenos::PrimitiveType type) {
  switch (type) {
    case xenos::PrimitiveType::kTriangleList:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    case xenos::PrimitiveType::kPointList:
    case xenos::PrimitiveType::kRectangleList:
    case xenos::PrimitiveType::kTriangleStrip:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case xenos::PrimitiveType::kTriangleFan:
      return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case xenos::PrimitiveType::kLineList:
      return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case xenos::PrimitiveType::kLineStrip:
      return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    default:
      return std::nullopt;
  }
}

std::optional<VkPipelineColorBlendAttachmentState> GetBlend(const RegisterFile& regs,
                                                            uint32_t target, uint32_t mask) {
  const auto guest =
      regs.Get<reg::RB_BLENDCONTROL>(reg::RB_BLENDCONTROL::rt_register_indices[target]);
  constexpr VkBlendFactor invalid = VK_BLEND_FACTOR_MAX_ENUM;
  constexpr std::array factors{VK_BLEND_FACTOR_ZERO,
                               VK_BLEND_FACTOR_ONE,
                               invalid,
                               invalid,
                               VK_BLEND_FACTOR_SRC_COLOR,
                               VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR,
                               VK_BLEND_FACTOR_SRC_ALPHA,
                               VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
                               VK_BLEND_FACTOR_DST_COLOR,
                               VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR,
                               VK_BLEND_FACTOR_DST_ALPHA,
                               VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA,
                               VK_BLEND_FACTOR_CONSTANT_COLOR,
                               VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR,
                               VK_BLEND_FACTOR_CONSTANT_ALPHA,
                               VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA,
                               VK_BLEND_FACTOR_SRC_ALPHA_SATURATE};
  constexpr std::array operations{VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT, VK_BLEND_OP_MIN,
                                  VK_BLEND_OP_MAX, VK_BLEND_OP_REVERSE_SUBTRACT};
  const auto factor = [&](xenos::BlendFactor f) {
    return uint32_t(f) < factors.size() ? factors[uint32_t(f)] : invalid;
  };
  const auto op = [&](xenos::BlendOp value) {
    return uint32_t(value) < operations.size() ? operations[uint32_t(value)] : VK_BLEND_OP_MAX_ENUM;
  };
  VkPipelineColorBlendAttachmentState blend{};
  blend.srcColorBlendFactor = factor(guest.color_srcblend);
  blend.dstColorBlendFactor = factor(guest.color_destblend);
  blend.colorBlendOp = op(guest.color_comb_fcn);
  blend.srcAlphaBlendFactor = factor(guest.alpha_srcblend);
  blend.dstAlphaBlendFactor = factor(guest.alpha_destblend);
  blend.alphaBlendOp = op(guest.alpha_comb_fcn);
  if (blend.srcColorBlendFactor == invalid || blend.dstColorBlendFactor == invalid ||
      blend.srcAlphaBlendFactor == invalid || blend.dstAlphaBlendFactor == invalid ||
      blend.colorBlendOp == VK_BLEND_OP_MAX_ENUM || blend.alphaBlendOp == VK_BLEND_OP_MAX_ENUM) {
    return std::nullopt;
  }
  blend.blendEnable = (guest.value & 0x1FFF1FFF) != 0x00010001;
  blend.colorWriteMask = mask;
  return blend;
}

VkFormat ColorTargetFormat(xenos::ColorRenderTargetFormat format) {
  switch (format) {
    case xenos::ColorRenderTargetFormat::k_8_8_8_8:
    case xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA:
      return ColorImage::kFormat;
    case xenos::ColorRenderTargetFormat::k_2_10_10_10:
      return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case xenos::ColorRenderTargetFormat::k_16_16_FLOAT:
      return VK_FORMAT_R16G16_SFLOAT;
    case xenos::ColorRenderTargetFormat::k_16_16_16_16_FLOAT:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
    case xenos::ColorRenderTargetFormat::k_32_FLOAT:
      return VK_FORMAT_R32_SFLOAT;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

VkFormat CopyColorFormat(xenos::ColorFormat format) {
  switch (format) {
    case xenos::ColorFormat::k_8_8_8_8:
    case xenos::ColorFormat::k_8_8_8_8_A:
      return ColorImage::kFormat;
    case xenos::ColorFormat::k_8:
      return VK_FORMAT_R8_UNORM;
    case xenos::ColorFormat::k_8_8:
      return VK_FORMAT_R8G8_UNORM;
    case xenos::ColorFormat::k_2_10_10_10:
      return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case xenos::ColorFormat::k_16_16_FLOAT:
      return VK_FORMAT_R16G16_SFLOAT;
    case xenos::ColorFormat::k_16_16_16_16_FLOAT:
      return VK_FORMAT_R16G16B16A16_SFLOAT;
    case xenos::ColorFormat::k_32_FLOAT:
      return VK_FORMAT_R32_SFLOAT;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

bool SupportsResolveFormatBlit(const ui::vulkan::VulkanDevice& device, VkFormat source,
                               VkFormat destination) {
  const auto& ifn = device.vulkan_instance()->functions();
  VkFormatProperties source_properties{};
  VkFormatProperties destination_properties{};
  ifn.vkGetPhysicalDeviceFormatProperties(device.physical_device(), source, &source_properties);
  ifn.vkGetPhysicalDeviceFormatProperties(device.physical_device(), destination,
                                          &destination_properties);
  return (source_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_SRC_BIT) != 0 &&
         (destination_properties.optimalTilingFeatures & VK_FORMAT_FEATURE_BLIT_DST_BIT) != 0;
}

}  // namespace

NativeCommandProcessor::NativeCommandProcessor(NativeGraphicsSystem* graphics_system,
                                               system::KernelState* kernel_state)
    : CommandProcessor(graphics_system, kernel_state) {}

NativeCommandProcessor::~NativeCommandProcessor() = default;

bool NativeCommandProcessor::SetupContext() {
  auto* provider = static_cast<ui::vulkan::VulkanProvider*>(graphics_system_->provider());
  if (!provider || !(vulkan_device_ = provider->vulkan_device()) ||
      !vulkan_device_->properties().dynamicRendering ||
      !vulkan_device_->properties().shaderStorageImageExtendedFormats) {
    REXLOG_ERROR("Native Vulkan requires dynamic rendering and extended storage image formats");
    return false;
  }

  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  const auto& instance = vulkan_device_->vulkan_instance()->functions();
  cmd_resolve_image_ = reinterpret_cast<PFN_vkCmdResolveImage>(
      instance.vkGetDeviceProcAddr(device, "vkCmdResolveImage"));
  cmd_blit_image_ =
      reinterpret_cast<PFN_vkCmdBlitImage>(instance.vkGetDeviceProcAddr(device, "vkCmdBlitImage"));
  cmd_execute_commands_ = reinterpret_cast<PFN_vkCmdExecuteCommands>(
      instance.vkGetDeviceProcAddr(device, "vkCmdExecuteCommands"));
  if (cmd_blit_image_) {
    r8_resolve_blit_ =
        SupportsResolveFormatBlit(*vulkan_device_, ColorImage::kFormat, VK_FORMAT_R8_UNORM);
    rg8_resolve_blit_ =
        SupportsResolveFormatBlit(*vulkan_device_, ColorImage::kFormat, VK_FORMAT_R8G8_UNORM);
  }
  constexpr VkFormatFeatureFlags kUsedDepthFormatFeatures =
      VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT;
  VkFormatProperties depth_unorm24_properties{};
  instance.vkGetPhysicalDeviceFormatProperties(vulkan_device_->physical_device(),
                                               VK_FORMAT_D24_UNORM_S8_UINT,
                                               &depth_unorm24_properties);
  const bool depth_unorm24_supported = (depth_unorm24_properties.optimalTilingFeatures &
                                         kUsedDepthFormatFeatures) == kUsedDepthFormatFeatures;
  // D32_SFLOAT_S8_UINT backs kD24FS8 and is the fallback for kD24S8, so it must work.
  VkFormatProperties depth_float32_properties{};
  instance.vkGetPhysicalDeviceFormatProperties(vulkan_device_->physical_device(),
                                               VK_FORMAT_D32_SFLOAT_S8_UINT,
                                               &depth_float32_properties);
  if ((depth_float32_properties.optimalTilingFeatures & kUsedDepthFormatFeatures) !=
      kUsedDepthFormatFeatures) {
    REXLOG_ERROR("Native Vulkan requires sampled D32_SFLOAT_S8_UINT depth/stencil attachments");
    return false;
  }
  {
    const auto& limits = vulkan_device_->properties();
    msaa_2x_supported_ = (limits.framebufferColorSampleCounts & limits.framebufferDepthSampleCounts &
                          limits.framebufferStencilSampleCounts &
                          limits.sampledImageColorSampleCounts &
                          limits.sampledImageDepthSampleCounts & VK_SAMPLE_COUNT_2_BIT) != 0;
  }
  RefreshDebugStatsEnabled();
  color_format_blendable_ = {
      QueryColorFormatBlendable(VK_FORMAT_R8G8B8A8_UNORM),
      QueryColorFormatBlendable(VK_FORMAT_A2B10G10R10_UNORM_PACK32),
      QueryColorFormatBlendable(VK_FORMAT_R16G16_SFLOAT),
      QueryColorFormatBlendable(VK_FORMAT_R16G16B16A16_SFLOAT),
      QueryColorFormatBlendable(VK_FORMAT_R32_SFLOAT)};
  // Images are sub-allocated; without VMA they fall back to dedicated allocations.
  vma_allocator_ = ui::vulkan::CreateVmaAllocator(vulkan_device_, true);
  get_pipeline_cache_data_ = reinterpret_cast<PFN_vkGetPipelineCacheData>(
      instance.vkGetDeviceProcAddr(device, "vkGetPipelineCacheData"));
  merge_pipeline_caches_ = reinterpret_cast<PFN_vkMergePipelineCaches>(
      instance.vkGetDeviceProcAddr(device, "vkMergePipelineCaches"));
  VkCommandPoolCreateInfo pool{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pool.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  pool.queueFamilyIndex = vulkan_device_->queue_family_graphics_compute();
  if (pool.queueFamilyIndex == UINT32_MAX) {
    ShutdownContext();
    return false;
  }
  for (auto& frame : frames_) {
    VkCommandBufferAllocateInfo buffer{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    buffer.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    buffer.commandBufferCount = 1;
    const VkFenceCreateInfo fence{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    const VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    if (vk.vkCreateCommandPool(device, &pool, nullptr, &frame.command_pool) != VK_SUCCESS ||
        vk.vkCreateSemaphore(device, &semaphore, nullptr, &frame.sparse_bind_semaphore) !=
            VK_SUCCESS ||
        (buffer.commandPool = frame.command_pool,
         vk.vkAllocateCommandBuffers(device, &buffer, &frame.command_buffer) != VK_SUCCESS) ||
        vk.vkCreateFence(device, &fence, nullptr, &frame.fence) != VK_SUCCESS) {
      ShutdownContext();
      return false;
    }
  }
  current_frame_ = last_submitted_frame_ = 0;

  graphics::GetConfigDrawResolutionScale(draw_resolution_scale_x_, draw_resolution_scale_y_);
  const uint32_t max_w = std::min(vulkan_device_->properties().maxImageDimension2D,
                                  vulkan_device_->properties().maxFramebufferWidth);
  const uint32_t max_h = std::min(vulkan_device_->properties().maxImageDimension2D,
                                  vulkan_device_->properties().maxFramebufferHeight);
  uint32_t guest_w = 1280;
  uint32_t guest_h = 720;
  int32_t configured_w = 0;
  int32_t configured_h = 0;
  if (video_mode_util::TryParseResolutionPreset(REXCVAR_GET(resolution), configured_w,
                                                configured_h) &&
      configured_w > 0 && configured_h > 0) {
    guest_w = std::clamp(uint32_t(configured_w), 1280u, 1920u);
    guest_h = std::clamp(uint32_t(configured_h), 720u, 1080u);
  }
  draw_resolution_scale_x_ = ClampResolutionScaleAxis(draw_resolution_scale_x_, guest_w, max_w);
  draw_resolution_scale_y_ = ClampResolutionScaleAxis(draw_resolution_scale_y_, guest_h, max_h);
  // Guest 2x is drawn into real 2x targets (or, without them, not at all), never into 4x ones, so
  // alpha to mask has to write the host samples of a 2x target. The other two flags are for the
  // EDRAM in fragment shader interlock, which this renderer does not use.
  translator_ =
      std::make_unique<Translator>(Translator::Features(vulkan_device_), msaa_2x_supported_, false,
                                   false, draw_resolution_scale_x_, draw_resolution_scale_y_);
  VkPipelineCacheCreateInfo pipeline_cache{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  uint32_t pipeline_creation_thread_count = 0;
  if (REXCVAR_GET(native_pipeline_creation_threads) != 0) {
    const uint32_t logical_processors =
        std::max(rex::thread::logical_processor_count(), uint32_t(1));
    pipeline_creation_thread_count =
        REXCVAR_GET(native_pipeline_creation_threads) < 0
            ? std::min(std::max(logical_processors / 2, uint32_t(1)), uint32_t(8))
            : std::min(uint32_t(REXCVAR_GET(native_pipeline_creation_threads)),
                       logical_processors);
  }
  const int32_t quick_setting = REXCVAR_GET(native_quick_pipelines);
  const bool quick_first =
      quick_setting < 0 ? vulkan_device_->properties().vendorID ==
                              uint32_t(ui::GraphicsProvider::GpuVendorID::kAMD)
                        : quick_setting != 0;
  quick_pipelines_.log_slow.store(REXCVAR_GET(native_frame_stats), std::memory_order_relaxed);
  if (pipeline_creation_thread_count) {
    // The jobs use the device and the cache mutex, both of which outlive the queue: the queue is
    // reset in ShutdownContext before the device is cleared, and is declared after the mutex.
    const auto* device = vulkan_device_;
    auto* cache_mutex = &pipeline_cache_mutex_;
    auto queue = std::make_unique<PipelineCreationQueue>(
        pipeline_creation_thread_count,
        [device, cache_mutex, counters = &quick_pipelines_](PendingPipeline& job) {
          CreatePendingPipelineJob(*device, job, cache_mutex, counters);
        },
        quick_first);
    pipeline_creation_thread_count = uint32_t(queue->thread_count());
    if (pipeline_creation_thread_count) {
      pipeline_creation_ = std::move(queue);
      REXGPU_INFO("Native Vulkan: {} graphics pipeline creation threads{}",
                  pipeline_creation_thread_count,
                  quick_first ? ", unoptimised pipelines first" : "");
    }
  }
  draw_uploads_ = std::make_unique<ui::vulkan::VulkanUploadBufferPool>(
      vulkan_device_, kDrawUploadUsage, kDrawUploadPageSize,
      REXCVAR_GET(native_uploads_in_video_memory));
  output_gamma_ = std::make_unique<OutputGamma>(*vulkan_device_);
  depth_resolve_ = std::make_unique<DepthResolve>(*vulkan_device_);
  color_resolve_ = std::make_unique<ColorResolve>(*vulkan_device_);
  if (!output_gamma_->Initialize() || !depth_resolve_->Initialize() ||
      !color_resolve_->Initialize() ||
      vk.vkCreatePipelineCache(device, &pipeline_cache, nullptr, &pipeline_cache_) != VK_SUCCESS) {
    ShutdownContext();
    return false;
  }
  const auto& timing_path = REXCVAR_GET(native_frame_timing_path);
  if (!timing_path.empty()) {
    frame_timing_.open(timing_path);
    if (!frame_timing_) {
      REXLOG_ERROR("Native Vulkan: could not open frame timing file {}", timing_path);
      ShutdownContext();
      return false;
    }
    frame_timing_ << "swap,address,width,height,ready_ns,result\n";
  }
  const uint32_t shared_segment_size =
      kPhysicalMemorySize >> translator_->GetSharedMemoryStorageBufferCountLog2();
  if (vulkan_device_->properties().maxStorageBufferRange >= shared_segment_size) {
    shared_vertex_ = std::make_unique<SharedVertexMemory>(*vulkan_device_);
    if (!shared_vertex_->Initialize(REXCVAR_GET(vulkan_sparse_shared_memory))) {
      shared_vertex_.reset();
    }
  }
  auto watch_cb = [this](uint32_t start, uint32_t length) { WatchPhysicalRange(start, length); };
  index_cache_ = std::make_unique<NativeIndexCache>(*vulkan_device_, vma_allocator_, *memory_,
                                                    clock_, watch_cb);
  if (!index_cache_->Initialize(shared_vertex_ != nullptr)) {
    ShutdownContext();
    return false;
  }
  {
    const VkDeviceSize quad_bytes =
        VkDeviceSize(kMaxBuiltinQuadCount * 5 - 1) * sizeof(uint32_t);
    VkBufferCreateInfo quad_info{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    quad_info.size = quad_bytes;
    quad_info.usage = VK_BUFFER_USAGE_INDEX_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    quad_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    bool quad_ok = false;
    if (vma_allocator_ != VK_NULL_HANDLE) {
      VmaAllocationCreateInfo alloc_info{};
      alloc_info.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
      quad_ok = vmaCreateBuffer(vma_allocator_, &quad_info, &alloc_info, &builtin_quad_indices_,
                                &builtin_quad_indices_allocation_, nullptr) == VK_SUCCESS;
    } else {
      quad_ok = ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device_, quad_bytes, quad_info.usage,
          ui::vulkan::util::MemoryPurpose::kDeviceLocal, builtin_quad_indices_,
          builtin_quad_indices_memory_);
    }
    if (!quad_ok) {
      builtin_quad_indices_ = VK_NULL_HANDLE;
      builtin_quad_indices_memory_ = VK_NULL_HANDLE;
      builtin_quad_indices_allocation_ = VK_NULL_HANDLE;
    }
    builtin_quad_indices_uploaded_ = false;
  }
  view_purger_ = {&draw_bindings_, &PurgeDrawBindingsViews, &PurgeDrawBindingsSampler};
  texture_cache_ = std::make_unique<NativeTextureCache>(*vulkan_device_, vma_allocator_, *memory_,
                                                        *register_file_,
                                                        clock_, draw_resolution_scale_x_,
                                                        draw_resolution_scale_y_, watch_cb);
  texture_cache_->set_view_purger(&view_purger_);
  texture_cache_->set_copy_steps(&copy_steps_);
  target_cache_ = std::make_unique<NativeTargetCache>(
      *vulkan_device_, vma_allocator_, clock_, draw_resolution_scale_x_, draw_resolution_scale_y_,
      depth_unorm24_supported,
      [this](const DrawInput& input, std::span<const uint32_t> indices,
             const Shader::Translation& vertex, const Shader::Translation* pixel,
             uint32_t rt_index, const std::shared_ptr<ColorImage>& image) {
        QueueReplayDraw(input, indices, vertex, pixel, rt_index, image);
      },
      [this](const std::shared_ptr<ColorImage>& source,
             const std::shared_ptr<ColorImage>& destination, std::vector<VkImageCopy> copies) {
        pending_.emplace_back(QueuedTileTransfer{source, destination, std::move(copies)});
        ResetCurrentRunVertexReads();
      });
  target_cache_->set_view_purger(&view_purger_);
  target_cache_->set_keep_alive(
      [this](const std::shared_ptr<ColorImage>& img) { KeepAliveImage(img); });
  texture_cache_->set_keep_alive_texture(
      [this](const std::shared_ptr<CachedTexture>& tex) { KeepAliveTexture(tex); });
  texture_cache_->set_keep_alive_image(
      [this](const std::shared_ptr<ColorImage>& img) { KeepAliveImage(img); });
  shader_pages_.assign((kSharedVertexPageCount + 63) / 64, 0);
  shader_volatile_pages_.assign((kSharedVertexPageCount + 63) / 64, 0);
  watched_pages_.assign((kSharedVertexPageCount + 63) / 64, 0);
  current_run_vertex_read_pages_.assign((kSharedVertexPageCount + 63) / 64, 0);
  if (!texture_cache_->Initialize(shared_vertex_ != nullptr)) {
    ShutdownContext();
    return false;
  }
  memory_invalidation_handle_ =
      memory_->RegisterPhysicalMemoryInvalidationCallback(MemoryInvalidationCallbackThunk, this);
  if (!memory_invalidation_handle_) {
    ShutdownContext();
    return false;
  }
  SetActiveEdramLayout(RequestedEdramLayout());
  REXLOG_INFO("Native Vulkan: command processor initialized ({}x{} scale)", draw_resolution_scale_x_,
              draw_resolution_scale_y_);
  return true;
}

void NativeCommandProcessor::WaitForPipelineJobs() {
  if (pipeline_creation_) {
    pipeline_creation_->WaitAll();
  }
}

void NativeCommandProcessor::TakePipelineStats() {
  // Visits only the jobs that have not reported yet; once the cache is warm the list is empty.
  std::erase_if(pipelines_.unreported, [this](PendingPipeline* pipeline) {
    uint64_t creation_ns = 0;
    bool created = false;
    if (!pipeline->TakeStats(creation_ns, created)) {
      return false;  // Still queued or running.
    }
    stats_.pipeline_job_us += creation_ns / 1000;
    if (created) {
      left_out_.new_pipelines += pipeline->from_list ? 0 : 1;
      ++stats_.pipelines_created;
      // A quick one is not in the cache that is saved, the good one after it counts below.
      if (!pipeline->IsQuick()) {
        last_pipeline_created_swap_ = guest_frame_count();
        pipeline_count_.fetch_add(1, std::memory_order_release);
      }
    }
    return true;
  });
  const auto take = [](std::atomic<uint64_t>& counter) {
    return counter.load(std::memory_order_relaxed)
               ? counter.exchange(0, std::memory_order_relaxed)
               : 0;
  };
  stats_.pipelines_cached += take(quick_pipelines_.cached);
  stats_.pipelines_quick += take(quick_pipelines_.quick);
  stats_.pipeline_quick_us += take(quick_pipelines_.quick_us);
  stats_.pipeline_improved_us += take(quick_pipelines_.improved_us);
  if (const uint64_t improved = take(quick_pipelines_.improved)) {
    stats_.pipelines_improved += improved;
    last_pipeline_created_swap_ = guest_frame_count();
    pipeline_count_.fetch_add(size_t(improved), std::memory_order_release);
  }
}

void NativeCommandProcessor::FrameStats::Add(const FrameStats& other) {
  render_passes += other.render_passes;
  recorded_draws += other.recorded_draws;
  inline_resolves += other.inline_resolves;
  separate_resolves += other.separate_resolves;
  compute_color_resolves += other.compute_color_resolves;
  depth_resolves += other.depth_resolves;
  dont_care_color += other.dont_care_color;
  dont_care_depth += other.dont_care_depth;
  load_clear_folded += other.load_clear_folded;
  hoist_blocked += other.hoist_blocked;
  memexport_fast += other.memexport_fast;
  memexport_full += other.memexport_full;
  fence_blocks += other.fence_blocks;
  fence_wait_us += other.fence_wait_us;
  resolve_captures += other.resolve_captures;
  draw_ns += other.draw_ns;
  record_us += other.record_us;
  swap_us += other.swap_us;
  watch_faults += other.watch_faults;
  watch_fault_pages += other.watch_fault_pages;
  watch_arms += other.watch_arms;
  watch_arm_pages += other.watch_arm_pages;
  pipelines_created += other.pipelines_created;
  pipelines_cached += other.pipelines_cached;
  pipelines_quick += other.pipelines_quick;
  pipeline_quick_us += other.pipeline_quick_us;
  pipelines_improved += other.pipelines_improved;
  pipeline_improved_us += other.pipeline_improved_us;
  pipeline_us += other.pipeline_us;
  pipeline_max_us = std::max(pipeline_max_us, other.pipeline_max_us);
  pipeline_job_us += other.pipeline_job_us;
  draws_dropped += other.draws_dropped;
  draws_deferred += other.draws_deferred;
  frames += other.frames;
  frame_ns += other.frame_ns;
  issued_draws += other.issued_draws;
  for (size_t i = 0; i < section_ticks.size(); ++i) {
    section_ticks[i] += other.section_ticks[i];
  }
  copy_ticks += other.copy_ticks;
  threaded_draws += other.threaded_draws;
  threaded_chunks += other.threaded_chunks;
  threaded_ns += other.threaded_ns;
  threaded_wait_ns += other.threaded_wait_ns;
  threaded_fallbacks += other.threaded_fallbacks;
  texture_decodes += other.texture_decodes;
  texture_decode_ns += other.texture_decode_ns;
  kept_textures += other.kept_textures;
  index_cached += other.index_cached;
  index_streamed += other.index_streamed;
  index_streamed_count += other.index_streamed_count;
  vertex_uploads += other.vertex_uploads;
  vertex_upload_bytes += other.vertex_upload_bytes;
  for (size_t i = 0; i < constant_uploads.size(); ++i) {
    constant_uploads[i] += other.constant_uploads[i];
  }
  constant_bytes += other.constant_bytes;
  sampled_vertex += other.sampled_vertex;
  sampled_vertex_shader_only += other.sampled_vertex_shader_only;
  sampled_vertex_same += other.sampled_vertex_same;
  sampled_vertex_registers += other.sampled_vertex_registers;
  sampled_vertex_registers_changed += other.sampled_vertex_registers_changed;
  sampled_fetch += other.sampled_fetch;
  sampled_fetch_changed += other.sampled_fetch_changed;
  register_writes += other.register_writes;
  registers_written += other.registers_written;
  copies += other.copies;
  resolve_store_ticks += other.resolve_store_ticks;
  resolves_converted += other.resolves_converted;
  watch_arm_ticks += other.watch_arm_ticks;
  submit_ns += other.submit_ns;
  guest_waits.ring_ns += other.guest_waits.ring_ns;
  guest_waits.ring_count += other.guest_waits.ring_count;
  guest_waits.packet_ns += other.guest_waits.packet_ns;
  guest_waits.packet_count += other.guest_waits.packet_count;
  pipelines_repeated += other.pipelines_repeated;
  pipeline_map_lookups += other.pipeline_map_lookups;
  texture_set_map_lookups += other.texture_set_map_lookups;
  gpu.Add(other.gpu);
}

void NativeCommandProcessor::RefreshDebugStatsEnabled() {
  auto* gpu_log = ::rex::GetLoggerRaw(::rex::log::gpu());
  debug_stats_enabled_ = REXCVAR_GET(native_frame_stats) ||
                         (gpu_log && gpu_log->should_log(spdlog::level::debug));
  measure_guest_waits_ = debug_stats_enabled_;
  if (debug_stats_enabled_ && !profile_start_ticks_) {
    profile_start_ = std::chrono::steady_clock::now();
    profile_start_ticks_ = ProfileTicks();
  }
}

void NativeCommandProcessor::AddWindowStatsToTotal() {
  stats_.watch_faults = stat_watch_faults_.exchange(0, std::memory_order_relaxed);
  stats_.watch_fault_pages = stat_watch_fault_pages_.exchange(0, std::memory_order_relaxed);
  if (texture_cache_) {
    const auto decodes = texture_cache_->TakeDecodeStats();
    stats_.texture_decodes = decodes.count;
    stats_.texture_decode_ns = decodes.ns;
  }
  stats_.guest_waits = std::exchange(guest_waits_, {});
  stats_.pipelines_repeated = std::exchange(pipelines_.repeated_lookups, 0);
  stats_.pipeline_map_lookups = std::exchange(pipelines_.map_lookups, 0);
  for (auto& [key, bindings] : draw_bindings_) {
    stats_.texture_set_map_lookups += std::exchange(bindings->texture_set_map_lookups, 0);
  }
  total_stats_.Add(stats_);
}

void NativeCommandProcessor::LogFrameStats(const FrameStats& stats, uint64_t frame) const {
  const auto gpu_ms = [&stats](GpuPass pass) {
    return stats.gpu.pass_ns[size_t(pass)] / 1000000;
  };
  // One text for both levels.
  std::string text = fmt::format(
      "Native Vulkan stats (frame {}): passes={} draws={} inline_res={} sep_res={} "
      "compute_color_res={} depth_res={} dont_care_color={} dont_care_depth={} "
      "load_clear_fold={} hoist_blocked={} memexport_fast={} memexport_full={} "
      "fence_blocks={} fence_wait_ms={} record_ms={} resolve_captures={} "
      "draw_ms={} swap_ms={} watch_faults={} watch_fault_pages={} watch_arms={} "
      "watch_arm_pages={} pipelines_new={} pipeline_ms={} pipeline_max_ms={} "
      "pipeline_jobs_ms={} draws_dropped={} draws_deferred={} gpu_ms={} gpu_color_ms={} "
      "gpu_depth_ms={} gpu_color_res_ms={} gpu_depth_res_ms={} gpu_present_ms={} "
      "gpu_untimed_passes={}",
      frame, stats.render_passes, stats.recorded_draws, stats.inline_resolves,
      stats.separate_resolves, stats.compute_color_resolves, stats.depth_resolves,
      stats.dont_care_color, stats.dont_care_depth, stats.load_clear_folded, stats.hoist_blocked,
      stats.memexport_fast, stats.memexport_full, stats.fence_blocks, stats.fence_wait_us / 1000,
      stats.record_us / 1000, stats.resolve_captures,
      stats.draw_ns / 1000000, stats.swap_us / 1000, stats.watch_faults, stats.watch_fault_pages,
      stats.watch_arms, stats.watch_arm_pages, stats.pipelines_created, stats.pipeline_us / 1000,
      stats.pipeline_max_us / 1000, stats.pipeline_job_us / 1000, stats.draws_dropped,
      stats.draws_deferred, stats.gpu.total_ns / 1000000, gpu_ms(GpuPass::kColor),
      gpu_ms(GpuPass::kDepth), gpu_ms(GpuPass::kColorResolve), gpu_ms(GpuPass::kDepthResolve),
      gpu_ms(GpuPass::kPresent), stats.gpu.untimed_passes);
  if (!REXCVAR_GET(native_frame_stats)) {
    REXGPU_DEBUG("{}", text);
    return;
  }
  REXGPU_INFO("{}", text);
  if (stats.pipelines_created || stats.pipelines_improved) {
    // How many different shaders the pipelines have: what could be shared between them.
    std::unordered_set<const void*> vertex_shaders, pixel_shaders;
    for (const auto& entry : pipelines_) {
      vertex_shaders.insert(entry.first.vertex);
      pixel_shaders.insert(entry.first.pixel);
    }
    REXGPU_INFO(
        "Native Vulkan pipelines (frame {}): {} so far with {} vertex and {} pixel shaders; {} new, "
        "{} ms in all; quick first: {} in {} ms, {} not needed (in the cache), {} improved in {} "
        "ms, {} to improve",
        frame, pipelines_.size(), vertex_shaders.size(), pixel_shaders.size(),
        stats.pipelines_created, stats.pipeline_job_us / 1000, stats.pipelines_quick,
        stats.pipeline_quick_us / 1000, stats.pipelines_cached, stats.pipelines_improved,
        stats.pipeline_improved_us / 1000,
        pipeline_creation_ ? pipeline_creation_->ImprovementsLeft() : 0);
  }
  LogDrawCost(stats, frame);
}

void NativeCommandProcessor::LogDrawCost(const FrameStats& stats, uint64_t frame) const {
  const uint64_t ticks = ProfileTicks() - profile_start_ticks_;
  if (!stats.frames || !stats.issued_draws || !profile_start_ticks_ || !ticks) {
    return;
  }
  const double ns_per_tick = std::chrono::duration<double, std::nano>(
                                 std::chrono::steady_clock::now() - profile_start_)
                                 .count() /
                             double(ticks);
  const double frames = double(stats.frames);
  const double draws = double(stats.issued_draws);
  const auto section = [&](DrawSection which) {
    return double(stats.section_ticks[size_t(which)]) * ns_per_tick / draws;
  };
  uint64_t section_ticks = 0;
  for (const uint64_t part : stats.section_ticks) {
    section_ticks += part;
  }
  const double frame_ms = double(stats.frame_ns) / 1e6 / frames;
  const double issue_ms = double(section_ticks) * ns_per_tick / 1e6 / frames;
  const double copy_ms = double(stats.copy_ticks) * ns_per_tick / 1e6 / frames;
  const double record_ms = double(stats.record_us) / 1e3 / frames;
  const double fence_ms = double(stats.fence_wait_us) / 1e3 / frames;
  // The swap holds the recording and, normally, the fence wait.
  const double swap_ms = double(stats.swap_us) / 1e3 / frames;
  const double submit_ms = double(stats.submit_ns) / 1e6 / frames;
  // Waiting for commands or for a value the guest or the display writes: this thread has nothing
  // to do. What is left is the PM4 parsing with its register writes.
  const double ring_ms = double(stats.guest_waits.ring_ns) / 1e6 / frames;
  const double packet_ms = double(stats.guest_waits.packet_ns) / 1e6 / frames;
  const double parse_ms =
      frame_ms - double(stats.draw_ns) / 1e6 / frames - swap_ms - ring_ms - packet_ms;
  REXGPU_INFO(
      "Native Vulkan cost (frame {}): {:.2f} ms per frame = draws {:.2f} + copies {:.2f} + swap "
      "{:.2f} (recording {:.2f}, submit {:.2f}, fence {:.2f}) + packets {:.2f} + waiting for "
      "commands {:.2f} + waiting in packets {:.2f}; {:.0f} draws per frame, "
      "ns per draw: shaders {:.0f}, state {:.0f}, textures {:.0f}, viewport {:.0f}, indices {:.0f}, "
      "vertices {:.0f}, targets {:.0f}, constants {:.0f}, pass {:.0f}, texture sets {:.0f}, "
      "pipeline {:.0f}, queue {:.0f}, recording {:.0f}",
      frame, frame_ms, issue_ms, copy_ms, swap_ms, record_ms, submit_ms, fence_ms, parse_ms,
      ring_ms, packet_ms, draws / frames,
      section(DrawSection::kShaders), section(DrawSection::kState), section(DrawSection::kTextures),
      section(DrawSection::kViewport), section(DrawSection::kIndices),
      section(DrawSection::kVertices), section(DrawSection::kTargets),
      section(DrawSection::kConstants), section(DrawSection::kPass),
      section(DrawSection::kTextureSets), section(DrawSection::kPipeline),
      section(DrawSection::kQueue), double(stats.record_us) * 1e3 / draws);
  REXGPU_INFO(
      "Native Vulkan packets (frame {}), per frame: {:.0f} register writes with {:.0f} registers, "
      "{:.1f} waits for commands, {:.1f} waits in packets, {:.1f} copies, {:.3f} ms writing "
      "resolves to guest memory ({:.1f} converted ahead), {:.3f} ms setting write watches; per 100 draws: {:.0f} "
      "with the pipeline of the draw before, {:.0f} pipelines and {:.0f} texture sets not in the "
      "small table; {} bytes per pass, {} per command",
      frame, double(stats.register_writes) / frames, double(stats.registers_written) / frames,
      double(stats.guest_waits.ring_count) / frames,
      double(stats.guest_waits.packet_count) / frames, double(stats.copies) / frames,
      double(stats.resolve_store_ticks) * ns_per_tick / 1e6 / frames,
      double(stats.resolves_converted) / frames,
      double(stats.watch_arm_ticks) * ns_per_tick / 1e6 / frames,
      double(stats.pipelines_repeated) * 100.0 / draws,
      double(stats.pipeline_map_lookups) * 100.0 / draws,
      double(stats.texture_set_map_lookups) * 100.0 / draws, sizeof(DrawPass),
      sizeof(FrameCommand));
  const double sampled_vertex = double(std::max<uint64_t>(stats.sampled_vertex, 1));
  REXGPU_INFO(
      "Native Vulkan constants (frame {}): {:.0f} bytes uploaded per draw; of 100 uploads of vertex "
      "constants {:.0f} only selected other registers and {:.0f} changed nothing, {:.0f} registers "
      "each, {:.0f} of them new; of 100 uploads of fetch constants {:.0f} changed one the shaders "
      "read",
      frame, double(stats.constant_bytes) / draws,
      double(stats.sampled_vertex_shader_only) * 100.0 / sampled_vertex,
      double(stats.sampled_vertex_same) * 100.0 / sampled_vertex,
      double(stats.sampled_vertex_registers) / sampled_vertex,
      double(stats.sampled_vertex_registers_changed) / sampled_vertex,
      double(stats.sampled_fetch_changed) * 100.0 /
          double(std::max<uint64_t>(stats.sampled_fetch, 1)));
  if (stats.threaded_chunks || stats.threaded_fallbacks) {
    REXGPU_INFO(
        "Native Vulkan recording thread (frame {}), per frame: {:.0f} draws in {:.1f} chunks, "
        "{:.2f} ms, waited for {:.3f} ms; {:.2f} runs recorded again",
        frame, double(stats.threaded_draws) / frames, double(stats.threaded_chunks) / frames,
        double(stats.threaded_ns) / 1e6 / frames, double(stats.threaded_wait_ns) / 1e6 / frames,
        double(stats.threaded_fallbacks) / frames);
  }
  if (kept_state_checks_) {
    REXGPU_INFO("Native Vulkan kept state (frame {}): {} comparisons so far, {} differences", frame,
                kept_state_checks_, kept_state_errors_);
  }
  REXGPU_INFO(
      "Native Vulkan misses (frame {}), per frame: {:.1f} textures decoded ({:.3f} ms), {:.1f} "
      "index buffers cached, {:.1f} decoded for one draw ({:.0f} indices), {:.1f} vertex copies "
      "({:.0f} KiB), {:.1f} write faults; per 100 draws: {:.0f} with kept textures, uploads of "
      "system constants {:.0f}, vertex "
      "{:.0f}, pixel {:.0f}, bool/loop {:.0f}, fetch {:.0f}",
      frame, double(stats.texture_decodes) / frames,
      double(stats.texture_decode_ns) / 1e6 / frames, double(stats.index_cached) / frames,
      double(stats.index_streamed) / frames, double(stats.index_streamed_count) / frames,
      double(stats.vertex_uploads) / frames, double(stats.vertex_upload_bytes) / 1024.0 / frames,
      double(stats.watch_faults) / frames, double(stats.kept_textures) * 100.0 / draws,
      double(stats.constant_uploads[Translator::kConstantBufferSystem]) * 100.0 / draws,
      double(stats.constant_uploads[Translator::kConstantBufferFloatVertex]) * 100.0 / draws,
      double(stats.constant_uploads[Translator::kConstantBufferFloatPixel]) * 100.0 / draws,
      double(stats.constant_uploads[Translator::kConstantBufferBoolLoop]) * 100.0 / draws,
      double(stats.constant_uploads[Translator::kConstantBufferFetch]) * 100.0 / draws);
}

void NativeCommandProcessor::DestroyCachedPipelines() {
  if (pipeline_creation_) {
    // Nobody will draw with the stored pipelines that are not made yet.
    pipeline_creation_->DropPreloads();
  }
  preload_start_.reset();
  // A creation thread reads the pipeline cache and the layouts of the bindings through its job;
  // let every accepted job finish before any of that is destroyed. The queue itself stays alive
  // (this is not a shutdown), so pipelines can be created again for the next title or after a
  // cache clear.
  WaitForPipelineJobs();
  // Count what finished since the last swap before the entries go.
  TakePipelineStats();
  if (vulkan_device_) {
    const auto& vk = vulkan_device_->functions();
    const VkDevice device = vulkan_device_->device();
    for (const auto& entry : pipelines_) {
      for (const VkPipeline pipeline :
           {entry.second->pipeline_handle(), entry.second->improved_handle()}) {
        if (pipeline != VK_NULL_HANDLE) {
          vk.vkDestroyPipeline(device, pipeline, nullptr);
        }
      }
    }
  }
  pipelines_.clear();
  pipeline_count_.store(0, std::memory_order_release);
  saved_pipeline_count_.store(0, std::memory_order_release);
  last_pipeline_save_attempt_swap_.reset();
}

void NativeCommandProcessor::ShutdownContext() {
  if (memory_invalidation_handle_) {
    memory_->UnregisterPhysicalMemoryInvalidationCallback(memory_invalidation_handle_);
    memory_invalidation_handle_ = nullptr;
  }
  {
    std::lock_guard<std::mutex> lock(invalidation_mutex_);
    pending_invalidations_.clear();
    has_pending_invalidations_.store(false, std::memory_order_relaxed);
  }
  if (!vulkan_device_) {
    return;
  }
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  WaitForAllSubmissions();
  DestroyMemexportReadbacks();
  resolve_converter_.reset();
  resolve_converter_failed_ = false;
  if (frame_timing_.is_open()) {
    frame_timing_.close();
  }
  DiscardRecordedChunks();
  if (draw_recorder_) {
    for (auto& frame : frames_) {
      draw_recorder_->Destroy(frame.recorded);
    }
    draw_recorder_.reset();
  }
  draw_recorder_failed_ = false;
  pending_.clear();
  pending_passes_.clear();
  deferred_clears_.clear();
  ResetCurrentRunVertexReads();
  ReleaseTextureOps(pending_texture_ops_);
  pending_kept_textures_.clear();
  pending_kept_images_.clear();
  scratch_input_.Clear();
  // Pending and in-flight draws have released their shared textures by now.
  draw_uploads_.reset();
  if (builtin_quad_indices_ != VK_NULL_HANDLE) {
    if (builtin_quad_indices_allocation_ != VK_NULL_HANDLE) {
      vmaDestroyBuffer(vma_allocator_, builtin_quad_indices_, builtin_quad_indices_allocation_);
    } else {
      vk.vkDestroyBuffer(device, builtin_quad_indices_, nullptr);
      vk.vkFreeMemory(device, builtin_quad_indices_memory_, nullptr);
    }
    builtin_quad_indices_ = VK_NULL_HANDLE;
    builtin_quad_indices_memory_ = VK_NULL_HANDLE;
    builtin_quad_indices_allocation_ = VK_NULL_HANDLE;
    builtin_quad_indices_uploaded_ = false;
  }
  index_cache_.reset();
  shared_vertex_.reset();
  view_purger_.context = nullptr;
  // Creation threads read the pipelines' cache, the layouts and the shader storage below.
  DestroyCachedPipelines();
  pipeline_creation_.reset();
  draw_bindings_.clear();
  kept_textures_.clear();
  presented_.reset();
  target_cache_.reset();
  texture_cache_.reset();
  SavePipelineCache();
  pipeline_storage_.Close();
  {
    std::lock_guard<std::shared_timed_mutex> lock(pipeline_cache_mutex_);
    pipeline_cache_path_.clear();
    has_pipeline_cache_path_.store(false, std::memory_order_release);
    vk.vkDestroyPipelineCache(device, pipeline_cache_, nullptr);
    pipeline_cache_ = VK_NULL_HANDLE;
  }
  pipeline_count_ = 0;
  saved_pipeline_count_ = 0;
  pipeline_wait_used_us_ = 0;
  pipeline_wait_budget_frame_ = 0;
  last_pipeline_save_attempt_swap_.reset();
  color_resolve_.reset();
  depth_resolve_.reset();
  fxaa_source_.reset();
  output_fxaa_.reset();
  fxaa_failed_ = false;
  output_gamma_.reset();
  translator_.reset();
  active_vertex_shader_ = active_pixel_shader_ = nullptr;
  // Fold the current window into the lifetime totals so the shutdown line reports the whole run.
  AddWindowStatsToTotal();
  LogFrameStats(total_stats_, guest_frame_count());
  total_stats_ = {};
  stats_ = {};
  last_shader_.fill(nullptr);
  last_shader_addr_key_.fill(0);
  ++fast_shader_epoch_;
  shader_addr_cache_.clear();
  for (auto& bucket : shader_buckets_) {
    bucket.clear();
  }
  shader_pages_.clear();
  current_run_vertex_read_pages_.clear();
  current_run_vertex_read_dirty_words_.clear();
  shaders_.clear();
  InvalidateConstantState();
  if (vma_allocator_ != VK_NULL_HANDLE) {
    // Every image is gone: frames, caches, targets and resolves are released.
    vmaDestroyAllocator(vma_allocator_);
    vma_allocator_ = VK_NULL_HANDLE;
  }
  gpu_pass_timer_.Shutdown();
  for (auto& frame : frames_) {
    vk.vkDestroyFence(device, frame.fence, nullptr);
    vk.vkDestroySemaphore(device, frame.sparse_bind_semaphore, nullptr);
    vk.vkDestroyCommandPool(device, frame.command_pool, nullptr);
    frame = {};
  }
  command_buffer_ = VK_NULL_HANDLE;
  vulkan_device_ = nullptr;
}

namespace {

std::array<uint8_t, VK_UUID_SIZE> GetPipelineCacheUuid(const ui::vulkan::VulkanDevice& device) {
  VkPhysicalDeviceProperties properties{};
  device.vulkan_instance()->functions().vkGetPhysicalDeviceProperties(device.physical_device(),
                                                                      &properties);
  std::array<uint8_t, VK_UUID_SIZE> uuid;
  std::memcpy(uuid.data(), properties.pipelineCacheUUID, uuid.size());
  return uuid;
}

}  // namespace

void NativeCommandProcessor::InitializeShaderStorage(const std::filesystem::path& cache_root,
                                                     uint32_t title_id, bool blocking) {
  CommandProcessor::InitializeShaderStorage(cache_root, title_id, blocking);
  if (!vulkan_device_ || pipeline_cache_ == VK_NULL_HANDLE || !merge_pipeline_caches_ ||
      !get_pipeline_cache_data_) {
    return;
  }
  // A new title: keep what the previous one built before switching files.
  SavePipelineCache();
  // A merge's destination needs external synchronization and the jobs read the cache, the
  // layouts and the shader binaries. This thread is the only producer of jobs and is here, so
  // waiting once is enough; the exclusive lock then keeps FlushShaderStorage's data read and the
  // merge from overlapping.
  WaitForPipelineJobs();
  LoadPipelineCache(cache_root, title_id);
  // With the cache loaded, most of these only have to be looked up in it.
  PreloadStoredPipelines(cache_root, title_id);
}

void NativeCommandProcessor::LoadPipelineCache(const std::filesystem::path& cache_root,
                                               uint32_t title_id) {
  // The path is read by FlushShaderStorage on the UI thread, and the merge target is the cache
  // pipeline creation uses, so both change under the cache mutex.
  std::lock_guard<std::shared_timed_mutex> lock(pipeline_cache_mutex_);
  const auto directory = cache_root / "shaders" / "local";
  std::error_code error;
  std::filesystem::create_directories(directory, error);
  if (error) {
    REXLOG_WARN("Native Vulkan: pipeline cache disabled, could not create {}: {}",
                directory.string(), error.message());
    pipeline_cache_path_.clear();
    has_pipeline_cache_path_.store(false, std::memory_order_release);
    return;
  }
  pipeline_cache_path_ = directory / fmt::format("{:08X}.native.vk.pcache", title_id);
  has_pipeline_cache_path_.store(true, std::memory_order_release);
  // Temporary files of writes a crash interrupted.
  const auto temporary_prefix = pipeline_cache_path_.filename().string() + ".";
  for (const auto& entry : std::filesystem::directory_iterator(directory, error)) {
    const auto name = entry.path().filename().string();
    if (name.starts_with(temporary_prefix) && name.ends_with(".tmp")) {
      std::filesystem::remove(entry.path(), error);
    }
  }
  std::ifstream file(pipeline_cache_path_, std::ios::binary);
  if (!file) {
    return;
  }
  const std::vector<uint8_t> bytes{std::istreambuf_iterator<char>(file),
                                   std::istreambuf_iterator<char>()};
  const auto& properties = vulkan_device_->properties();
  const auto uuid = GetPipelineCacheUuid(*vulkan_device_);
  const auto state =
      CheckPipelineCacheFile(bytes, properties.vendorID, properties.deviceID, uuid);
  if (state != PipelineCacheFileState::kUsable) {
    // The list of stored pipelines is a file of its own and does not depend on the driver.
    REXLOG_WARN("Native Vulkan: the pipeline cache is {}, starting a new one: {}",
                state == PipelineCacheFileState::kOtherDriver ? "from another driver version"
                : state == PipelineCacheFileState::kOtherCard ? "from another graphics card"
                                                              : "damaged",
                pipeline_cache_path_.string());
    return;
  }
  const auto data =
      GetPipelineCacheFileData(bytes, properties.vendorID, properties.deviceID, uuid);
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  VkPipelineCacheCreateInfo info{VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
  info.initialDataSize = data.size();
  info.pInitialData = data.data();
  VkPipelineCache stored = VK_NULL_HANDLE;
  if (vk.vkCreatePipelineCache(device, &info, nullptr, &stored) != VK_SUCCESS) {
    return;
  }
  const bool merged =
      merge_pipeline_caches_(device, pipeline_cache_, 1, &stored) == VK_SUCCESS;
  if (merged) {
    REXLOG_INFO("Native Vulkan: loaded {} bytes of pipeline cache from {}", data.size(),
                pipeline_cache_path_.string());
  }
  vk.vkDestroyPipelineCache(device, stored, nullptr);
}

void NativeCommandProcessor::PreloadStoredPipelines(const std::filesystem::path& cache_root,
                                                    uint32_t title_id) {
  const auto start = std::chrono::steady_clock::now();
  const auto& properties = vulkan_device_->properties();
  PipelineStorage::Contents stored;
  pipeline_storage_.Open(cache_root, title_id,
                         {SpirvShaderTranslator::Modification::kVersion, properties.vendorID,
                          properties.deviceID},
                         stored);
  if (stored.pipelines.empty()) {
    REXGPU_INFO("Native Vulkan: no stored pipelines, each is made when something is drawn with it");
    return;
  }
  // Without creation threads this thread would make them all before the game starts.
  if (!pipeline_creation_) {
    return;
  }
  std::unordered_map<uint64_t, SpirvShader*> shaders;
  for (const StoredShader& shader : stored.shaders) {
    shaders.emplace(shader.hash, FindOrCreateShader(shader.type, shader.hash, shader.ucode.data(),
                                                    uint32_t(shader.ucode.size())));
  }
  string::StringBuffer disassembly;
  uint32_t translated = 0;
  const auto translate = [&](uint64_t hash, uint64_t modification) -> const Shader::Translation* {
    const auto found = shaders.find(hash);
    if (found == shaders.end()) {
      return nullptr;
    }
    SpirvShader& shader = *found->second;
    if (!shader.is_ucode_analyzed()) {
      shader.AnalyzeUcode(disassembly);
    }
    auto* translation = shader.GetOrCreateTranslation(modification);
    if (!translation->is_translated()) {
      ++translated;
      translator_->TranslateAnalyzedShader(*translation);
    }
    return translation->is_valid() ? translation : nullptr;
  };
  const uint32_t shared_count = uint32_t(1) << translator_->GetSharedMemoryStorageBufferCountLog2();
  size_t queued = 0;
  for (const StoredPipeline& pipeline : stored.pipelines) {
    if (!IsStoredPipelineUsable(pipeline.state0, shared_count, msaa_2x_supported_)) {
      continue;
    }
    const auto* vertex = translate(pipeline.vertex_hash, pipeline.vertex_modification);
    const auto* pixel = pipeline.pixel_hash
                            ? translate(pipeline.pixel_hash, pipeline.pixel_modification)
                            : nullptr;
    if (!vertex || (pipeline.pixel_hash && !pixel)) {
      continue;
    }
    // The layout is the one a draw with these shaders asks for.
    std::array<uint32_t, 4> binding_counts{};
    const auto& vertex_shader = static_cast<const SpirvShader&>(vertex->shader());
    binding_counts[0] = uint32_t(vertex_shader.GetTextureBindingsAfterTranslation().size());
    binding_counts[1] = uint32_t(vertex_shader.GetSamplerBindingsAfterTranslation().size());
    if (pixel) {
      const auto& pixel_shader = static_cast<const SpirvShader&>(pixel->shader());
      binding_counts[2] = uint32_t(pixel_shader.GetTextureBindingsAfterTranslation().size());
      binding_counts[3] = uint32_t(pixel_shader.GetSamplerBindingsAfterTranslation().size());
    }
    if (binding_counts != pipeline.binding_counts) {
      continue;
    }
    const DrawPipelineKey key{vertex, pixel, pipeline.state0, pipeline.state1, pipeline.colors};
    if (pipelines_.FindOrNull(key)) {
      continue;
    }
    DrawBindings* const bindings =
        GetOrCreateDrawBindings(*vulkan_device_, draw_bindings_,
                                {shared_count, binding_counts[0], binding_counts[1],
                                 binding_counts[2], binding_counts[3]});
    if (!bindings) {
      continue;
    }
    auto job = std::make_shared<PendingPipeline>(key);
    job->device = vulkan_device_->device();
    job->pipeline_cache = pipeline_cache_;
    job->layout = bindings->pipeline_layout;
    job->stage_count = pixel ? 2 : 1;
    job->pipeline.stageCount = job->stage_count;
    job->pipeline.layout = job->layout;
    if (!CopyShaderBinary(*vertex, job->vs_code) ||
        (pixel && !CopyShaderBinary(*pixel, job->ps_code))) {
      continue;
    }
    job->SetStateFromKey();
    job->preloaded = true;
    job->from_list = true;
    pipelines_.Insert(key, job);
    pipeline_creation_->PushPreload(std::move(job));
    ++queued;
  }
  if (queued) {
    preload_start_ = std::chrono::steady_clock::now();
  }
  REXGPU_INFO(
      "Native Vulkan: creating {} of {} stored pipelines ahead of the draws, {} shaders translated "
      "in {} ms",
      queued, stored.pipelines.size(), translated,
      std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() -
                                                            start)
          .count());
}

void NativeCommandProcessor::StorePipeline(const DrawPipelineKey& key, const DrawInput& input,
                                           const Shader::Translation& vertex,
                                           const Shader::Translation* pixel) {
  StoredPipeline stored;
  stored.vertex_hash = vertex.shader().ucode_data_hash();
  stored.vertex_modification = vertex.modification();
  if (pixel) {
    stored.pixel_hash = pixel->shader().ucode_data_hash();
    stored.pixel_modification = pixel->modification();
  }
  stored.state0 = key.state0;
  stored.state1 = key.state1;
  stored.colors = key.colors;
  stored.binding_counts = {uint32_t(input.vertex_texture_bindings.size()),
                           uint32_t(input.vertex_samplers.size()),
                           uint32_t(input.texture_bindings.size()),
                           uint32_t(input.samplers.size())};
  const auto get_ucode = [](const Shader& shader) {
    return PipelineStorage::ShaderUcode{shader.type(), shader.ucode_data_hash(),
                                        std::span(shader.ucode_data())};
  };
  if (pixel) {
    const auto pixel_ucode = get_ucode(pixel->shader());
    pipeline_storage_.Add(stored, get_ucode(vertex.shader()), &pixel_ucode);
  } else {
    pipeline_storage_.Add(stored, get_ucode(vertex.shader()), nullptr);
  }
}

namespace {

// Written next to the cache and renamed over it, so a crash never leaves a half-written file.
bool WritePipelineCacheFile(const std::filesystem::path& path,
                            const std::filesystem::path& temporary,
                            const std::vector<uint8_t>& bytes) {
  {
    std::ofstream file(temporary, std::ios::binary | std::ios::trunc);
    file.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    if (!file) {
      REXLOG_WARN("Native Vulkan: could not write pipeline cache {}", temporary.string());
      return false;
    }
  }
  std::error_code error;
  std::filesystem::rename(temporary, path, error);
  if (error) {
    REXLOG_WARN("Native Vulkan: could not replace pipeline cache {}: {}", path.string(),
                error.message());
    std::filesystem::remove(temporary, error);
    return false;
  }
  return true;
}

// Reads the pipeline cache straight into a file buffer: the header sits in front of the data
// Vulkan writes, so the payload is never copied a second time.
std::vector<uint8_t> ReadPipelineCacheFile(VkDevice device, VkPipelineCache pipeline_cache,
                                           PFN_vkGetPipelineCacheData get_pipeline_cache_data,
                                           uint32_t vendor_id, uint32_t device_id,
                                           const std::array<uint8_t, VK_UUID_SIZE>& cache_uuid) {
  size_t size = 0;
  if (get_pipeline_cache_data(device, pipeline_cache, &size, nullptr) != VK_SUCCESS || !size) {
    return {};
  }
  std::vector<uint8_t> bytes(sizeof(PipelineCacheFileHeader) + size);
  if (get_pipeline_cache_data(device, pipeline_cache, &size,
                              bytes.data() + sizeof(PipelineCacheFileHeader)) != VK_SUCCESS ||
      !size) {
    return {};
  }
  bytes.resize(sizeof(PipelineCacheFileHeader) + size);
  const auto header = MakePipelineCacheFileHeader(
      vendor_id, device_id, cache_uuid,
      std::span<const uint8_t>(bytes.data() + sizeof(PipelineCacheFileHeader), size));
  std::memcpy(bytes.data(), &header, sizeof(header));
  return bytes;
}

}  // namespace

void NativeCommandProcessor::WritePipelineCacheLocked(
    std::unique_lock<std::shared_timed_mutex>& cache_lock, bool check_saved) {
  if (!vulkan_device_ || pipeline_cache_path_.empty() || pipeline_cache_ == VK_NULL_HANDLE ||
      !get_pipeline_cache_data_) {
    return;
  }
  // Taken first: pipelines created while the data is read are saved next time.
  const size_t pipeline_count = pipeline_count_.load(std::memory_order_acquire);
  if (check_saved && pipeline_count <= saved_pipeline_count_.load(std::memory_order_acquire)) {
    return;
  }
  const auto& properties = vulkan_device_->properties();
  auto bytes = ReadPipelineCacheFile(vulkan_device_->device(), pipeline_cache_,
                                     get_pipeline_cache_data_, properties.vendorID,
                                     properties.deviceID, GetPipelineCacheUuid(*vulkan_device_));
  if (bytes.empty()) {
    return;
  }
  const auto path = pipeline_cache_path_;
  // A file name per write: a background write and a later one never share a temporary file.
  auto temporary = path;
  temporary += fmt::format(".{}.tmp", pipeline_cache_write_count_++);
  // Writes finish in the order their data was taken: a write that finds a newer one done skips.
  // The cache lock is released first so creation never waits for the disk.
  const uint64_t sequence = ++pipeline_cache_data_sequence_;
  cache_lock.unlock();
  std::lock_guard<std::mutex> file_lock(pipeline_cache_file_mutex_);
  if (sequence <= pipeline_cache_written_sequence_) {
    return;
  }
  if (WritePipelineCacheFile(path, temporary, bytes)) {
    pipeline_cache_written_sequence_ = sequence;
    saved_pipeline_count_.store(pipeline_count, std::memory_order_release);
  }
}

void NativeCommandProcessor::SavePipelineCache(bool background) {
  // A background write takes the cache mutex itself, so join it before taking that mutex. The
  // writer mutex is never taken by the task, so waiting on it cannot deadlock with the task.
  std::unique_lock<std::mutex> writer_lock(pipeline_cache_writer_mutex_);
  if (pipeline_cache_writer_.valid()) {
    if (background &&
        pipeline_cache_writer_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      return;
    }
    pipeline_cache_writer_.get();
  }
  if (background) {
    // Only the GPU worker calls the background path and updates these handles, so skip launching
    // a thread when no shader storage file is configured. The path itself is owned by the UI
    // thread under pipeline_cache_mutex_, so check the atomic mirror instead of reading it here.
    if (!vulkan_device_ || !has_pipeline_cache_path_.load(std::memory_order_acquire) ||
        pipeline_cache_ == VK_NULL_HANDLE || !get_pipeline_cache_data_) {
      return;
    }
    // The read, header and file write all run on another thread, so the GPU worker returns
    // immediately. A pipeline creation holding the cache makes the task skip this swap instead
    // of making the worker or the creation wait. If the runtime cannot start a thread (resource
    // exhaustion), the swap must still complete; the next attempt is backed off by IssueSwap.
    try {
      pipeline_cache_writer_ = std::async(std::launch::async, [this] {
        pipeline_storage_.Flush();
        std::unique_lock<std::shared_timed_mutex> cache_lock(pipeline_cache_mutex_,
                                                             std::try_to_lock);
        if (!cache_lock.owns_lock()) {
          return;
        }
        WritePipelineCacheLocked(cache_lock, true);
      });
    } catch (const std::exception& error) {
      REXGPU_WARN("Native Vulkan: could not start the pipeline cache writer: {}", error.what());
    }
    return;
  }
  pipeline_storage_.Flush();
  // Synchronous: the background write is joined, so the data can be read and written here.
  std::unique_lock<std::shared_timed_mutex> cache_lock(pipeline_cache_mutex_);
  WritePipelineCacheLocked(cache_lock, false);
}

void NativeCommandProcessor::WriteStoredPipelines() {
  if (!pipeline_storage_.HasPending()) {
    return;
  }
  std::lock_guard<std::mutex> writer_lock(pipeline_cache_writer_mutex_);
  if (pipeline_cache_writer_.valid()) {
    if (pipeline_cache_writer_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
      return;
    }
    pipeline_cache_writer_.get();
  }
  // As in SavePipelineCache: without a thread, a later attempt writes them.
  try {
    pipeline_cache_writer_ =
        std::async(std::launch::async, [this] { pipeline_storage_.Flush(); });
  } catch (const std::exception& error) {
    REXGPU_WARN("Native Vulkan: could not start the stored pipelines' writer: {}", error.what());
  }
}

void NativeCommandProcessor::FlushShaderStorage() {
  // Called before std::_Exit, which skips ShutdownContext: an in-flight background write must be
  // joined here or it could be killed mid-file. The task takes pipeline_cache_mutex_ itself and
  // never pipeline_cache_writer_mutex_, so holding the writer mutex across the join is safe.
  // The stored pipelines not made yet are dropped first: their creation would keep the cache lock
  // from the write below, and the next start creates them anyway.
  if (pipeline_creation_) {
    pipeline_creation_->DropPreloads();
  }
  std::lock_guard<std::mutex> writer_lock(pipeline_cache_writer_mutex_);
  if (pipeline_cache_writer_.valid()) {
    pipeline_cache_writer_.get();
  }
  pipeline_storage_.Flush();
  std::unique_lock<std::shared_timed_mutex> cache_lock(pipeline_cache_mutex_,
                                                       std::chrono::milliseconds(250));
  if (!cache_lock.owns_lock()) {
    return;
  }
  WritePipelineCacheLocked(cache_lock, true);
}

void NativeCommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  ++stats_.register_writes;
  ++stats_.registers_written;
  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X && index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31 &&
      register_file_->values[index] == value && REXCVAR_GET(native_skip_unchanged_constants)) {
    // Float, fetch, bool and loop constants are only stored. Vertex and texture data rewritten in
    // place under the same fetch constant is found through the page watches.
    return;
  }
  CommandProcessor::WriteRegister(index, value);
  if (index >= XE_GPU_REG_SHADER_CONSTANT_000_X && index <= XE_GPU_REG_SHADER_CONSTANT_255_W) {
    const uint32_t vec4 = (index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
    if (!has_last_float_bitmaps_ ||
        BitmapTest(last_vs_float_bitmap_, vec4)) {
      dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFloatVertex;
    }
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_256_X &&
             index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    const uint32_t vec4 = (index - XE_GPU_REG_SHADER_CONSTANT_256_X) >> 2;
    if (!has_last_float_bitmaps_ ||
        BitmapTest(last_ps_float_bitmap_, vec4)) {
      dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFloatPixel;
    }
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferBoolLoop;
  } else if (index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
             index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    const uint32_t pair = (index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) >> 1;
    if (OverlapsFetchPairs(uploaded_fetch_pairs_, pair, pair)) {
      dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFetch;
    }
  }
}

inline void CopyAndSwap32Fast(uint32_t* dst, const uint32_t* src, uint32_t count) {
  if (count <= 8) {
    for (uint32_t i = 0; i < count; ++i) {
      uint32_t v;
      std::memcpy(&v, src + i, sizeof(v));
      dst[i] = rex::byte_swap(v);
    }
    return;
  }
  memory::copy_and_swap(dst, src, count);
}

void NativeCommandProcessor::WriteRegistersFromMem(uint32_t start_index, uint32_t* base,
                                                   uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  const uint32_t end_index = start_index + num_registers - 1;
  if (!log_unknown_register_writes() && start_index >= 0x2000 && end_index <= 0x3FFF) {
    ++stats_.register_writes;
    stats_.registers_written += num_registers;
    CopyAndSwap32Fast(register_file_->values + start_index, base, num_registers);
    return;
  }
  // Returns whether the write can matter to a constant buffer.
  const auto store_constants = [&]() {
    ++stats_.register_writes;
    stats_.registers_written += num_registers;
    if (REXCVAR_GET(native_skip_unchanged_constants)) {
      return CopyAndSwap32Changed(register_file_->values + start_index, base, num_registers);
    }
    CopyAndSwap32Fast(register_file_->values + start_index, base, num_registers);
    return true;
  };
  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_000_X &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_511_W) {
    if (!store_constants()) {
      return;
    }
    if (start_index <= XE_GPU_REG_SHADER_CONSTANT_255_W) {
      const uint32_t vs_first = (start_index - XE_GPU_REG_SHADER_CONSTANT_000_X) >> 2;
      const uint32_t vs_last =
          (std::min(end_index, uint32_t(XE_GPU_REG_SHADER_CONSTANT_255_W)) -
           XE_GPU_REG_SHADER_CONSTANT_000_X) >>
          2;
      if (!has_last_float_bitmaps_ ||
          BitmapOverlapsVec4Range(last_vs_float_bitmap_, vs_first, vs_last + 1)) {
        dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFloatVertex;
      }
    }
    if (end_index >= XE_GPU_REG_SHADER_CONSTANT_256_X) {
      const uint32_t ps_first =
          (std::max(start_index, uint32_t(XE_GPU_REG_SHADER_CONSTANT_256_X)) -
           XE_GPU_REG_SHADER_CONSTANT_256_X) >>
          2;
      const uint32_t ps_last = (end_index - XE_GPU_REG_SHADER_CONSTANT_256_X) >> 2;
      if (!has_last_float_bitmaps_ ||
          BitmapOverlapsVec4Range(last_ps_float_bitmap_, ps_first, ps_last + 1)) {
        dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFloatPixel;
      }
    }
    return;
  }
  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031 &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_LOOP_31) {
    if (store_constants()) {
      dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferBoolLoop;
    }
    return;
  }
  if (start_index >= XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 &&
      end_index <= XE_GPU_REG_SHADER_CONSTANT_FETCH_31_5) {
    if (store_constants() &&
        OverlapsFetchPairs(uploaded_fetch_pairs_,
                           (start_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) >> 1,
                           (end_index - XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0) >> 1)) {
      dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFetch;
    }
    return;
  }
  CommandProcessor::WriteRegistersFromMem(start_index, base, num_registers);
}

Shader* NativeCommandProcessor::LoadShader(xenos::ShaderType shader_type,
                                           uint32_t guest_address, const uint32_t* host_address,
                                           uint32_t dword_count) {
  if (!host_address || !dword_count) {
    return nullptr;
  }
  // Guest writes queued since the last draw may have replaced the microcode at this address (a
  // new level loading its shaders where the old ones were); drain them so the address caches
  // below do not return the old shader. Returns at once when nothing is queued.
  DrainMemoryInvalidations();
  const size_t stage = shader_type == xenos::ShaderType::kPixel ? 1 : 0;
  const uint64_t fast_hash =
      (uint64_t(uintptr_t(host_address)) * 0x9E3779B97F4A7C15ull) ^
      (uint64_t(dword_count) * 0xBF58476D1CE4E5B9ull) ^ uint64_t(stage);
  const size_t fast_idx = size_t((fast_hash ^ (fast_hash >> 32)) & (kFastShaderCacheSize - 1));
  auto& fast_slot = fast_shader_cache_[fast_idx];
  if (fast_slot.epoch == fast_shader_epoch_ && fast_slot.host_address == host_address &&
      fast_slot.guest_address == guest_address && fast_slot.dword_count == dword_count &&
      fast_slot.type == shader_type) {
    return fast_slot.shader;
  }
  const uint32_t byte_count = dword_count * uint32_t(sizeof(uint32_t));
  uint32_t resolved_guest_addr = guest_address;
  bool cacheable_addr =
      resolved_guest_addr != 0 && IsPhysicalRange(resolved_guest_addr, byte_count) &&
      memory_->TranslatePhysical(resolved_guest_addr) ==
          reinterpret_cast<const uint8_t*>(host_address);
  if (!cacheable_addr && memory_) {
    const uint8_t* phys_base = memory_->TranslatePhysical(0);
    const auto* host_bytes = reinterpret_cast<const uint8_t*>(host_address);
    if (phys_base && host_bytes >= phys_base) {
      const ptrdiff_t offset = host_bytes - phys_base;
      if (offset > 0 && offset <= ptrdiff_t(kPhysicalMemorySize)) {
        const uint32_t candidate = uint32_t(offset);
        if (IsPhysicalRange(candidate, byte_count) &&
            memory_->TranslatePhysical(candidate) == host_bytes) {
          resolved_guest_addr = candidate;
          cacheable_addr = true;
        }
      }
    }
  }
  if (cacheable_addr && !shader_volatile_pages_.empty()) {
    const auto [first_page, page_count] = GetPhysicalPageRange(resolved_guest_addr, byte_count);
    if (HasAnyPageBitSet(shader_volatile_pages_, first_page, page_count)) {
      cacheable_addr = false;
    }
  }
  const uint64_t addr_key = (uint64_t(resolved_guest_addr) << 32) | dword_count;
  auto register_cached_shader = [&](SpirvShader* shader_ptr) {
    const auto [first_page, page_count] = GetPhysicalPageRange(resolved_guest_addr, byte_count);
    AtomicSetPageRangeBits(shader_pages_, first_page, page_count);
    WatchPhysicalRange(resolved_guest_addr, byte_count);
    auto [it, inserted] = shader_addr_cache_.emplace(addr_key, shader_ptr);
    if (inserted && page_count) {
      const size_t first_bucket = first_page >> 6;
      const size_t last_bucket =
          std::min((first_page + page_count - 1) >> 6, uint32_t(kShaderBucketCount - 1));
      for (size_t b = first_bucket; b <= last_bucket; ++b) {
        shader_buckets_[b].push_back(addr_key);
      }
    } else if (!inserted) {
      it->second = shader_ptr;
    }
    last_shader_addr_key_[stage] = addr_key;
    last_shader_[stage] = shader_ptr;
    fast_slot = {fast_shader_epoch_, host_address, guest_address, dword_count, shader_type,
                 shader_ptr};
  };
  if (cacheable_addr) {
    if (last_shader_[stage] && last_shader_addr_key_[stage] == addr_key &&
        last_shader_[stage]->type() == shader_type) {
      fast_slot = {fast_shader_epoch_, host_address, guest_address, dword_count, shader_type,
                   last_shader_[stage]};
      return last_shader_[stage];
    }
    if (auto found = shader_addr_cache_.find(addr_key);
        found != shader_addr_cache_.end() && found->second->type() == shader_type) {
      last_shader_addr_key_[stage] = addr_key;
      last_shader_[stage] = found->second;
      fast_slot = {fast_shader_epoch_, host_address, guest_address, dword_count, shader_type,
                   found->second};
      return last_shader_[stage];
    }
  }
  auto* ptr = FindOrCreateShader(shader_type, XXH3_64bits(host_address, byte_count), host_address,
                                 dword_count);
  if (cacheable_addr) {
    register_cached_shader(ptr);
  }
  return ptr;
}

SpirvShader* NativeCommandProcessor::FindOrCreateShader(xenos::ShaderType type, uint64_t hash,
                                                        const uint32_t* ucode,
                                                        uint32_t dword_count) {
  const auto [first, last] = shaders_.equal_range(hash);
  for (auto it = first; it != last; ++it) {
    auto& shader = *it->second;
    if (shader.type() == type && shader.ucode_dword_count() == dword_count &&
        std::equal(shader.ucode_data().begin(), shader.ucode_data().end(), ucode,
                   [](uint32_t cached, uint32_t guest) {
                     if constexpr (std::endian::native == std::endian::little) {
                       return cached == rex::byte_swap(guest);
                     }
                     return cached == guest;
                   })) {
      return &shader;
    }
  }
  return shaders_.emplace(hash, std::make_unique<SpirvShader>(type, hash, ucode, dword_count))
      ->second.get();
}

std::span<const uint8_t> NativeCommandProcessor::ReadPhysical(uint32_t address, size_t size) {
  return ReadGuestPhysical(*memory_, address, size);
}

void NativeCommandProcessor::DrainMemoryInvalidations() {
  if (!has_pending_invalidations_.load(std::memory_order_acquire)) {
    return;
  }
  std::vector<SequencedRange>& writes = invalidation_drain_scratch_;
  {
    std::lock_guard<std::mutex> lock(invalidation_mutex_);
    writes.swap(pending_invalidations_);
    has_pending_invalidations_.store(false, std::memory_order_release);
  }
  if (writes.empty()) return;
  std::vector<PhysicalRange>& invalidations = invalidation_ranges_scratch_;
  invalidations.clear();
  invalidations.reserve(writes.size());
  for (const auto& write : writes) {
    invalidations.emplace_back(write.start, write.length);
  }
  // Coalescing first lets every invalidated cache walk the union of the written
  // bytes once per batch instead of once per write.
  CoalescePhysicalRanges(invalidations);
  for (const auto& [start, length] : invalidations) {
    if (index_cache_) {
      index_cache_->Invalidate(start, length);
    }
    if (!shader_pages_.empty()) {
      const auto [first_page, page_count] = GetPhysicalPageRange(start, length);
      if (page_count && AtomicHasAnyPageBitSet(shader_pages_, first_page, page_count)) {
        const size_t first_bucket = first_page >> 6;
        const size_t last_bucket =
            std::min((first_page + page_count - 1) >> 6, uint32_t(kShaderBucketCount - 1));
        auto recompute_bucket_word = [&](size_t bucket_idx) {
          const auto& bucket = shader_buckets_[bucket_idx];
          uint64_t new_word = 0;
          const uint32_t bucket_first_page = uint32_t(bucket_idx) << 6;
          for (uint64_t key : bucket) {
            const uint32_t s_addr = uint32_t(key >> 32);
            const uint32_t s_len = uint32_t(key) * uint32_t(sizeof(uint32_t));
            const auto [s_first_page, s_page_count] = GetPhysicalPageRange(s_addr, s_len);
            const uint32_t s_end_page = s_first_page + s_page_count;
            const uint32_t lo = std::max(s_first_page, bucket_first_page);
            const uint32_t hi = std::min(s_end_page, bucket_first_page + 64);
            for (uint32_t p = lo; p < hi; ++p) {
              new_word |= UINT64_C(1) << (p & 63);
            }
          }
          std::atomic_ref<uint64_t>(shader_pages_[bucket_idx])
              .store(new_word, std::memory_order_relaxed);
        };
        for (size_t b = first_bucket; b <= last_bucket; ++b) {
          auto& bucket = shader_buckets_[b];
          if (bucket.empty()) {
            std::atomic_ref<uint64_t>(shader_pages_[b]).store(0, std::memory_order_relaxed);
            continue;
          }
          for (size_t i = 0; i < bucket.size();) {
            const uint64_t key = bucket[i];
            const uint32_t s_addr = uint32_t(key >> 32);
            const uint32_t s_len = uint32_t(key) * uint32_t(sizeof(uint32_t));
            const bool already_erased = shader_addr_cache_.find(key) == shader_addr_cache_.end();
            if (already_erased || RangesOverlap(start, length, s_addr, s_len)) {
              if (!already_erased) {
                for (size_t st = 0; st < 2; ++st) {
                  if (last_shader_addr_key_[st] == key) {
                    last_shader_[st] = nullptr;
                    last_shader_addr_key_[st] = 0;
                  }
                }
                shader_addr_cache_.erase(key);
                ++fast_shader_epoch_;
                const auto [s_first_page, s_page_count] = GetPhysicalPageRange(s_addr, s_len);
                if (!shader_volatile_pages_.empty()) {
                  SetPageRangeBits(shader_volatile_pages_, s_first_page, s_page_count);
                }
                if (s_page_count) {
                  const size_t sb_first = s_first_page >> 6;
                  const size_t sb_last = std::min((s_first_page + s_page_count - 1) >> 6,
                                                  uint32_t(kShaderBucketCount - 1));
                  if (sb_first != sb_last) {
                    for (size_t sb = sb_first; sb <= sb_last; ++sb) {
                      if (sb >= first_bucket && sb <= last_bucket) {
                        continue;
                      }
                      auto& sibling = shader_buckets_[sb];
                      bool removed = false;
                      for (size_t j = 0; j < sibling.size();) {
                        if (sibling[j] == key) {
                          sibling[j] = sibling.back();
                          sibling.pop_back();
                          removed = true;
                        } else {
                          ++j;
                        }
                      }
                      if (removed) {
                        recompute_bucket_word(sb);
                      }
                    }
                  }
                }
              }
              bucket[i] = bucket.back();
              bucket.pop_back();
            } else {
              ++i;
            }
          }
          recompute_bucket_word(b);
        }
      }
    }
    InvalidateSharedVertices(start, length);
  }
  // The texture cache keeps the per-write sequence numbers so a write that was
  // armed before a resolve cannot erase it; only the ranges were coalesced.
  texture_cache_->InvalidateWrittenRanges(invalidations, writes);
  // Keep the scratch capacity, but drop the drained entries before it is swapped into the pending
  // list again.
  writes.clear();
}

void NativeCommandProcessor::InvalidateGpuMemory() {
  // The caches are dropped only once nothing on the GPU still reads what they own: the fallback
  // textures are cleared again by the next commands from an undefined layout, and the textures
  // evicted here may be sampled by frames that are still in flight. ClearCachesKeepingPipelines
  // already waited, so this is a no-op there.
  if (vulkan_device_) {
    WaitForAllSubmissions();
  }
  if (texture_cache_) {
    texture_cache_->InvalidateAll();
  }
  if (index_cache_) {
    index_cache_->InvalidateAll();
  }
  last_shader_.fill(nullptr);
  last_shader_addr_key_.fill(0);
  ++fast_shader_epoch_;
  shader_addr_cache_.clear();
  for (auto& bucket : shader_buckets_) {
    bucket.clear();
  }
  for (auto& w : shader_pages_) {
    std::atomic_ref<uint64_t>(w).store(0, std::memory_order_relaxed);
  }
  if (shared_vertex_) {
    shared_vertex_->InvalidateAll();
  }
  InvalidateConstantState();
}

void NativeCommandProcessor::WatchPhysicalRange(uint32_t address, uint32_t length) {
  const auto [first_page, page_count] = GetPhysicalPageRange(address, length);
  if (!page_count) {
    return;
  }
  if (watched_pages_.empty()) {
    memory_->EnablePhysicalMemoryAccessCallbacks(address, length, true, false);
    return;
  }
  uint32_t cursor = first_page;
  const uint32_t end_page = first_page + page_count;
  uint32_t run_first = 0;
  uint32_t run_count = 0;
  while (AtomicFindNextUnsetPageRun(watched_pages_, cursor, end_page, run_first, run_count)) {
    // Set bits before arming PhysicalHeap so a concurrent invalidation clearing a
    // bit between arm and return is never overwritten.
    AtomicSetPageRangeBits(watched_pages_, run_first, run_count);
    ++stats_.watch_arms;
    stats_.watch_arm_pages += run_count;
    const uint32_t run_addr = run_first << kSharedVertexPageShift;
    const uint32_t run_len =
        std::min(run_count << kSharedVertexPageShift, kPhysicalMemorySize - run_addr);
    const uint64_t arm_start = debug_stats_enabled_ ? ProfileTicks() : 0;
    memory_->EnablePhysicalMemoryAccessCallbacks(run_addr, run_len, true, false);
    if (debug_stats_enabled_) {
      stats_.watch_arm_ticks += ProfileTicks() - arm_start;
    }
  }
}

void NativeCommandProcessor::ClearCaches() { ClearCachesKeepingPipelines(false); }

void NativeCommandProcessor::ClearCachesKeepingPipelines(bool keep_pipelines) {
  CommandProcessor::ClearCaches();
  if (!vulkan_device_) {
    return;
  }
  if (!pending_.empty() && BeginCommands()) {
    RecordPending();
    SubmitCommands();
  }
  WaitForAllSubmissions();
  DestroyMemexportReadbacks();
  FreeResolveDescriptors(pending_);
  DiscardRecordedChunks();
  pending_.clear();
  pending_passes_.clear();
  deferred_clears_.clear();
  ResetCurrentRunVertexReads();
  ReleaseTextureOps(pending_texture_ops_);
  pending_kept_textures_.clear();
  pending_kept_images_.clear();
  presented_.reset();
  InvalidateGpuMemory();
  view_purger_.context = nullptr;
  if (keep_pipelines) {
    // A pipeline outlives the draw binding layouts it was created with: the bindings made next
    // are defined identically, so they stay compatible. Creation jobs still read those layouts,
    // so they finish before the bindings are cleared below. Not the stored ones nobody draws with
    // yet: waiting for the whole list could take seconds, and a draw that needs one asks again.
    if (pipeline_creation_) {
      pipeline_creation_->DropPreloads();
    }
    WaitForPipelineJobs();
  } else {
    // Waits for the creation jobs, then destroys the pipelines; the creation threads stay for the
    // pipelines of the next title.
    DestroyCachedPipelines();
  }
  draw_bindings_.clear();
  // Their descriptor sets are gone.
  kept_textures_.clear();
  texture_cache_->ClearSamplers();
  target_cache_->Clear();
  view_purger_.context = &draw_bindings_;
  InvalidateConstantState();
  pipeline_wait_used_us_ = 0;
  pipeline_wait_budget_frame_ = 0;
}

bool NativeCommandProcessor::EnsureSharedVertexRange(uint32_t address, uint32_t size) {
  if (!size) {
    return false;
  }
  if (shared_vertex_->ArePagesValid(address, size)) {
    copy_steps_.Current(CopyStep::kMemoryToCard);
    return true;
  }
  if (ReadPhysical(address, size).empty()) {
    copy_steps_.Skip(CopyStep::kMemoryToCard, CopySkip::kNothing);
    return false;
  }
  const bool ensured = shared_vertex_->EnsureRange(
      address, size, uint32_t(kDrawUploadPageSize), [&](uint32_t chunk_addr, uint32_t chunk_size) {
        const auto bytes = ReadPhysical(chunk_addr, chunk_size);
        if (bytes.empty()) {
          return false;
        }
        VkBuffer src_buffer = VK_NULL_HANDLE;
        VkDeviceSize src_offset = 0;
        uint8_t* dst = draw_uploads_->Request(clock_.next, chunk_size, 16, src_buffer, src_offset);
        if (!dst) {
          return false;
        }
        // Watch the guest pages before reading them so any write after the copy
        // invalidates them before a later draw reads stale vertices.
        WatchPhysicalRange(chunk_addr, chunk_size);
        std::memcpy(dst, bytes.data(), chunk_size);
        ++stats_.vertex_uploads;
        stats_.vertex_upload_bytes += chunk_size;
        copy_steps_.Done(CopyStep::kMemoryToCard, chunk_size);
        // A refill that needs memexport output restored stays in order with the restore.
        const bool memexport_newer = memexport_gpu_newer_.Overlaps(chunk_addr, chunk_size);
        const bool hoist_safe =
            !OverlapsCurrentRunVertexReads(chunk_addr, chunk_size) && !memexport_newer;
        if (!hoist_safe) {
          ++stats_.hoist_blocked;
        }
        pending_.emplace_back(
            QueuedBufferUpload{src_buffer, src_offset, chunk_addr, chunk_size, hoist_safe});
        if (!hoist_safe) {
          ClearCurrentRunVertexReadPages();
        }
        if (!memexport_newer) {
          return true;
        }
        // Guest RAM is older than the GPU's memexport output in these bytes: put the output
        // back over the refill from the slot that holds it.
        // Bytes the guest CPU wrote after the output (guest differs from the shadow) are the
        // CPU's: the refill already has them, and they stop being tracked.
        std::unordered_map<VkBuffer, std::vector<VkBufferCopy>> restores;
        for (const auto& segment : memexport_gpu_newer_.CopyOverlaps(chunk_addr, chunk_size)) {
          const auto it = memexport_readbacks_.find(segment.source.key);
          if (it == memexport_readbacks_.end() ||
              segment.source.slot >= it->second.slots.size()) {
            continue;
          }
          auto& slot = it->second.slots[segment.source.slot];
          if (slot.buffer == VK_NULL_HANDLE ||
              segment.source.offset + segment.length > slot.size) {
            continue;
          }
          ForEachGuestWriteRun(
              bytes.data() + (segment.start - chunk_addr), segment.shadow.data(), segment.length,
              [&](uint32_t run_offset, uint32_t run_length, bool cpu_written) {
                if (cpu_written) {
                  memexport_gpu_newer_.Erase(segment.start + run_offset, run_length);
                  return;
                }
                slot.last_read = clock_.next;
                restores[slot.buffer].push_back({segment.source.offset + run_offset,
                                                 VkDeviceSize(segment.start + run_offset),
                                                 run_length});
              });
        }
        for (auto& [buffer, regions] : restores) {
          pending_.emplace_back(QueuedSharedVertexRestore{buffer, std::move(regions)});
        }
        return true;
      });
  if (!ensured) {
    copy_steps_.Skip(CopyStep::kMemoryToCard, CopySkip::kNoRoom);
  }
  return ensured;
}

std::pair<uint32_t, uint32_t> NativeCommandProcessor::MemoryInvalidationCallbackThunk(
    void* context_ptr, uint32_t physical_address_start, uint32_t length, bool exact_range) {
  return reinterpret_cast<NativeCommandProcessor*>(context_ptr)
      ->MemoryInvalidationCallback(physical_address_start, length, exact_range);
}

std::pair<uint32_t, uint32_t> NativeCommandProcessor::MemoryInvalidationCallback(
    uint32_t physical_address_start, uint32_t length, bool exact_range) {
  if (!length || physical_address_start >= kPhysicalMemorySize) {
    return {0, UINT32_MAX};
  }
  length = std::min(length, kPhysicalMemorySize - physical_address_start);
  {
    // Only the tiny pending list is touched here; this runs on a guest thread
    // while the global critical region is held.
    if (!exact_range) {
      // Only GPU-resolved pages cannot be re-uploaded from guest RAM, so
      // widen up to 256 KiB stopping only at resolved_pages_ (matching Xenos
      // SharedMemory) to avoid 4 KiB access-violation storms on dynamic pools.
      const uint32_t max_blocks = uint32_t((kSharedVertexPageCount + 63) / 64);
      const auto [w_start, w_len] = WidenInvalidationPageRangeWithMask(
          [this](uint32_t b) { return texture_cache_ ? texture_cache_->ResolvedPagesWord(b) : 0; },
          max_blocks, physical_address_start, length);
      if (w_len) {
        physical_address_start = w_start;
        length = w_len;
      }
    }
    if (!watched_pages_.empty()) {
      const auto [w_first, w_count] = GetPhysicalPageRange(physical_address_start, length);
      AtomicClearPageRangeBits(watched_pages_, w_first, w_count);
      stat_watch_fault_pages_.fetch_add(w_count, std::memory_order_relaxed);
    }
    stat_watch_faults_.fetch_add(1, std::memory_order_relaxed);
    std::lock_guard<std::mutex> lock(invalidation_mutex_);
    pending_invalidations_.push_back(
        {physical_address_start, length,
         invalidation_seq_.fetch_add(1, std::memory_order_acq_rel) + 1});
    has_pending_invalidations_.store(true, std::memory_order_release);
  }
  return {physical_address_start, length};
}

void NativeCommandProcessor::GetViewport(uint32_t scale_x, uint32_t scale_y,
                                         reg::RB_DEPTHCONTROL depth_control, bool float_depth,
                                         bool writes_depth, draw_util::ViewportInfo& out) {
  const RegisterFile& regs = *register_file_;
  const auto compute = [&](draw_util::ViewportInfo& viewport) {
    const auto& limits = vulkan_device_->properties().maxViewportDimensions;
    draw_util::GetHostViewportInfo(regs, scale_x, scale_y, false, limits[0], limits[1], true,
                                   depth_control, float_depth, true, writes_depth, viewport);
  };
  if (!REXCVAR_GET(native_keep_viewport)) {
    last_viewport_key_.reset();
    compute(out);
    return;
  }
  ViewportKey key;
  key.clip_cntl = regs.values[XE_GPU_REG_PA_CL_CLIP_CNTL];
  key.vte_cntl = regs.values[XE_GPU_REG_PA_CL_VTE_CNTL];
  key.mode_cntl = regs.values[XE_GPU_REG_PA_SU_SC_MODE_CNTL];
  key.vtx_cntl = regs.values[XE_GPU_REG_PA_SU_VTX_CNTL];
  key.window_offset = regs.values[XE_GPU_REG_PA_SC_WINDOW_OFFSET];
  key.depth_control = depth_control.value;
  std::memcpy(key.viewport.data(), &regs.values[XE_GPU_REG_PA_CL_VPORT_XSCALE],
              sizeof(key.viewport));
  key.flags = uint32_t(float_depth) | (uint32_t(writes_depth) << 1) |
              (uint32_t(REXCVAR_GET(half_pixel_offset)) << 2) | (scale_x << 8) | (scale_y << 16);
  if (last_viewport_key_ == key) {
    if (REXCVAR_GET(native_check_kept_state)) {
      draw_util::ViewportInfo fresh{};
      compute(fresh);
      if (!CheckKeptState(std::ranges::equal(fresh.xy_offset, last_viewport_.xy_offset) &&
                              std::ranges::equal(fresh.xy_extent, last_viewport_.xy_extent) &&
                              fresh.z_min == last_viewport_.z_min &&
                              fresh.z_max == last_viewport_.z_max &&
                              std::ranges::equal(fresh.ndc_scale, last_viewport_.ndc_scale) &&
                              std::ranges::equal(fresh.ndc_offset, last_viewport_.ndc_offset),
                          "viewport")) {
        last_viewport_ = fresh;
      }
    }
    out = last_viewport_;
    return;
  }
  compute(out);
  last_viewport_key_ = key;
  // The draw may change its own copy afterwards.
  last_viewport_ = out;
}

bool NativeCommandProcessor::CheckKeptState(bool same, std::string_view what) {
  ++kept_state_checks_;
  if (same) {
    return true;
  }
  constexpr uint64_t kLoggedErrors = 50;
  if (++kept_state_errors_ <= kLoggedErrors) {
    REXGPU_ERROR("Native Vulkan: kept state differs at frame {} (command {}): {}",
                 guest_frame_count(), pending_.size(), what);
  }
  return false;
}

void NativeCommandProcessor::SampleConstants(const SpirvShader& vs, const SpirvShader* ps,
                                             uint32_t upload_mask) {
  const uint32_t* const floats = &register_file_->values[XE_GPU_REG_SHADER_CONSTANT_000_X];
  const uint32_t* const fetch = &register_file_->values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0];
  const auto& vs_map = vs.constant_register_map();
  ConstantSample& before = constant_sample_;
  constant_sample_draw_ = (constant_sample_draw_ + 1) % kConstantSampleDraws;
  if (constant_sample_draw_ == kConstantSampleDraws - 1) {
    std::ranges::copy(vs_map.float_bitmap, before.vertex_bitmap.begin());
    std::memcpy(before.vertex.data(), floats, sizeof(before.vertex));
    std::memcpy(before.fetch.data(), fetch, sizeof(before.fetch));
    before.valid = true;
    return;
  }
  if (constant_sample_draw_ || !before.valid) {
    return;
  }
  before.valid = false;
  if ((upload_mask & (UINT32_C(1) << Translator::kConstantBufferFloatVertex)) &&
      vs_map.float_count) {
    uint32_t changed = 0;
    for (uint32_t i = 0; i < 256; ++i) {
      changed += ((vs_map.float_bitmap[i >> 6] >> (i & 63)) & 1) &&
                 std::memcmp(floats + i * 4, before.vertex.data() + i * 4, 16) != 0;
    }
    ++stats_.sampled_vertex;
    stats_.sampled_vertex_registers += vs_map.float_count;
    stats_.sampled_vertex_registers_changed += changed;
    if (!changed) {
      ++(std::ranges::equal(vs_map.float_bitmap, before.vertex_bitmap)
             ? stats_.sampled_vertex_same
             : stats_.sampled_vertex_shader_only);
    }
  }
  if (upload_mask & (UINT32_C(1) << Translator::kConstantBufferFetch)) {
    bool changed = false;
    for (uint32_t pair = 0; pair < 96 && !changed; ++pair) {
      const uint32_t used =
          vs_map.fetch_pair_bitmap[pair >> 5] |
          (ps ? ps->constant_register_map().fetch_pair_bitmap[pair >> 5] : 0);
      changed = ((used >> (pair & 31)) & 1) &&
                std::memcmp(fetch + pair * 2, before.fetch.data() + pair * 2, 8) != 0;
    }
    ++stats_.sampled_fetch;
    stats_.sampled_fetch_changed += changed;
  }
}

bool NativeCommandProcessor::PreparePreuploadedConstants(const DrawInput& input,
                                                         const SpirvShader& vs,
                                                         const SpirvShader* ps,
                                                         bool use_shared_vertices,
                                                         PreuploadedConstants& out) {
  const RegisterFile& regs = *register_file_;
  const auto& vs_map = vs.constant_register_map();
  for (uint32_t i = 0; i < 4; ++i) {
    if (last_vs_float_bitmap_[i] != vs_map.float_bitmap[i]) {
      last_vs_float_bitmap_[i] = vs_map.float_bitmap[i];
      if (vs_map.float_count) {
        dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFloatVertex;
      }
    }
  }
  if (ps) {
    const auto& ps_map = ps->constant_register_map();
    for (uint32_t i = 0; i < 4; ++i) {
      if (last_ps_float_bitmap_[i] != ps_map.float_bitmap[i]) {
        last_ps_float_bitmap_[i] = ps_map.float_bitmap[i];
        if (ps_map.float_count) {
          dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFloatPixel;
        }
      }
    }
  }
  has_last_float_bitmaps_ = true;
  if (!has_last_system_constants_ ||
      std::memcmp(&last_system_constants_, &input.system, sizeof(input.system)) != 0) {
    dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferSystem;
  }
  // The draws with vertex data of their own have their own fetch constants too: all of them go in.
  FetchPairs needed_fetch_pairs = kAllFetchPairs;
  if (use_shared_vertices && REXCVAR_GET(native_used_fetch_constants)) {
    for (size_t i = 0; i < needed_fetch_pairs.size(); ++i) {
      needed_fetch_pairs[i] =
          vs_map.fetch_pair_bitmap[i] | (ps ? ps->constant_register_map().fetch_pair_bitmap[i] : 0);
    }
  }
  if (!use_shared_vertices || !CoversFetchPairs(uploaded_fetch_pairs_, needed_fetch_pairs)) {
    dirty_constants_ |= UINT32_C(1) << Translator::kConstantBufferFetch;
  }

  uint32_t upload_mask = dirty_constants_ & kAllConstantBuffersMask;
  if (last_constant_buffer_ == VK_NULL_HANDLE) {
    upload_mask = kAllConstantBuffersMask;
  } else {
    for (uint32_t i = 0; i < Translator::kConstantBufferCount; ++i) {
      if (!(upload_mask & (UINT32_C(1) << i)) &&
          uint64_t(last_constant_offsets_[i]) + kDynamicConstantBufferRanges[i] >
              kDrawUploadPageSize) {
        upload_mask = kAllConstantBuffersMask;
        break;
      }
    }
  }

  const auto constant_bytes = [&](uint32_t i) -> VkDeviceSize {
    switch (i) {
      case Translator::kConstantBufferSystem:
        return sizeof(input.system);
      case Translator::kConstantBufferFloatVertex:
        return std::max<VkDeviceSize>(16, VkDeviceSize(vs_map.float_count) * 16);
      case Translator::kConstantBufferFloatPixel:
        return std::max<VkDeviceSize>(
            16, VkDeviceSize(ps ? ps->constant_register_map().float_count : 0) * 16);
      case Translator::kConstantBufferBoolLoop:
        return sizeof(input.bool_loop);
      case Translator::kConstantBufferFetch:
        return sizeof(input.fetch);
      default:
        return 16;
    }
  };
  const auto write_constants = [&](uint32_t i, uint8_t* dst) {
    switch (i) {
      case Translator::kConstantBufferSystem:
        std::memcpy(dst, &input.system, sizeof(input.system));
        break;
      case Translator::kConstantBufferFloatVertex:
        if (vs_map.float_count == 0) {
          std::memset(dst, 0, 16);
        } else {
          CopyFloatConstantBitmap(dst, &regs.values[XE_GPU_REG_SHADER_CONSTANT_000_X],
                                  vs_map.float_bitmap);
        }
        break;
      case Translator::kConstantBufferFloatPixel:
        if (!ps || ps->constant_register_map().float_count == 0) {
          std::memset(dst, 0, 16);
        } else {
          CopyFloatConstantBitmap(dst, &regs.values[XE_GPU_REG_SHADER_CONSTANT_256_X],
                                  ps->constant_register_map().float_bitmap);
        }
        break;
      case Translator::kConstantBufferBoolLoop:
        std::memcpy(dst, &regs.values[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031],
                    sizeof(input.bool_loop));
        break;
      case Translator::kConstantBufferFetch: {
        const uint32_t* const fetch = use_shared_vertices
                                          ? &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0]
                                          : input.fetch.data();
        if (needed_fetch_pairs == kAllFetchPairs) {
          std::memcpy(dst, fetch, sizeof(input.fetch));
        } else {
          CopyFetchPairs(dst, fetch, needed_fetch_pairs);
        }
      } break;
    }
  };

  const bool check_kept = REXCVAR_GET(native_check_kept_state);
  if (check_kept) {
    static constexpr std::array<const char*, Translator::kConstantBufferCount> kNames{
        "system constants", "vertex float constants", "pixel float constants",
        "bool and loop constants", "fetch constants"};
    for (uint32_t i = 0; i < Translator::kConstantBufferCount; ++i) {
      // A shader without float constants does not read the buffer, whatever is still bound.
      const bool unused = (i == Translator::kConstantBufferFloatVertex && !vs_map.float_count) ||
                          (i == Translator::kConstantBufferFloatPixel &&
                           (!ps || !ps->constant_register_map().float_count));
      if ((upload_mask & (UINT32_C(1) << i)) || unused || kept_constants_[i].empty()) {
        continue;
      }
      if (i == Translator::kConstantBufferFetch) {
        // Only what the shaders read has to be right, and only that would be written.
        kept_constants_scratch_ = kept_constants_[i];
      }
      kept_constants_scratch_.resize(size_t(constant_bytes(i)));
      write_constants(i, kept_constants_scratch_.data());
      if (!CheckKeptState(kept_constants_[i] == kept_constants_scratch_, kNames[i])) {
        upload_mask |= UINT32_C(1) << i;
      }
    }
  }

  if (debug_stats_enabled_) {
    SampleConstants(vs, ps, upload_mask);
  }

  const VkDeviceSize align = vulkan_device_->properties().minUniformBufferOffsetAlignment;
  auto compute_dirty_layout = [&](uint32_t mask,
                                  std::array<VkDeviceSize, Translator::kConstantBufferCount>& rel,
                                  VkDeviceSize& max_dynamic_end) {
    VkDeviceSize sz = 0;
    max_dynamic_end = 0;
    for (uint32_t i = 0; i < Translator::kConstantBufferCount; ++i) {
      if (!(mask & (UINT32_C(1) << i))) {
        continue;
      }
      sz = rex::align(sz, align);
      rel[i] = sz;
      max_dynamic_end = std::max<VkDeviceSize>(max_dynamic_end, sz + kDynamicConstantBufferRanges[i]);
      sz += constant_bytes(i);
    }
    return sz;
  };

  if (upload_mask == 0) {
    out.buffer = last_constant_buffer_;
    out.dynamic_offsets = last_constant_offsets_;
    return true;
  }

  std::array<VkDeviceSize, Translator::kConstantBufferCount> rel_offsets{};
  VkDeviceSize max_dynamic_end = 0;
  VkDeviceSize req_size = compute_dirty_layout(upload_mask, rel_offsets, max_dynamic_end);
  VkBuffer buf = VK_NULL_HANDLE;
  VkDeviceSize buf_off = 0;
  uint8_t* mapped = draw_uploads_->Request(clock_.next, req_size, align, buf, buf_off);
  if (!mapped) {
    return false;
  }
  if (buf_off + max_dynamic_end > kDrawUploadPageSize) {
    // Near page end: force a fresh page so dynamic UBO ranges stay within kDrawUploadPageSize.
    mapped = draw_uploads_->Request(clock_.next, max_dynamic_end, align, buf, buf_off);
    if (!mapped) {
      return false;
    }
  }
  if (buf != last_constant_buffer_ && upload_mask != kAllConstantBuffersMask) {
    upload_mask = kAllConstantBuffersMask;
    req_size = compute_dirty_layout(upload_mask, rel_offsets, max_dynamic_end);
    mapped = draw_uploads_->Request(clock_.next, req_size, align, buf, buf_off);
    if (!mapped) {
      return false;
    }
    if (buf_off + max_dynamic_end > kDrawUploadPageSize) {
      mapped = draw_uploads_->Request(clock_.next, max_dynamic_end, align, buf, buf_off);
      if (!mapped) {
        return false;
      }
    }
  }

  for (uint32_t i = 0; i < Translator::kConstantBufferCount; ++i) {
    if (!(upload_mask & (UINT32_C(1) << i))) {
      continue;
    }
    ++stats_.constant_uploads[i];
    if (i == Translator::kConstantBufferFetch) {
      uploaded_fetch_pairs_ = needed_fetch_pairs;
      for (const uint32_t word : needed_fetch_pairs) {
        stats_.constant_bytes += uint32_t(std::popcount(word)) * 8;
      }
    } else {
      stats_.constant_bytes += constant_bytes(i);
    }
    write_constants(i, mapped + rel_offsets[i]);
    if (i == Translator::kConstantBufferSystem) {
      last_system_constants_ = input.system;
      has_last_system_constants_ = true;
    }
    if (check_kept) {
      // Written again: the upload memory is not meant to be read back.
      kept_constants_[i].resize(size_t(constant_bytes(i)));
      write_constants(i, kept_constants_[i].data());
    } else {
      kept_constants_[i].clear();
    }
    last_constant_offsets_[i] = uint32_t(buf_off + rel_offsets[i]);
  }
  last_constant_buffer_ = buf;
  dirty_constants_ = use_shared_vertices ? 0u : (UINT32_C(1) << Translator::kConstantBufferFetch);
  if (!ps && (upload_mask & (UINT32_C(1) << Translator::kConstantBufferFloatPixel))) {
    // Without a pixel shader there was nothing to put into its buffer. The next pixel shader's
    // constants have to go in even if it uses the same ones as the last did and none was written.
    last_ps_float_bitmap_.fill(0);
  }
  out.buffer = last_constant_buffer_;
  out.dynamic_offsets = last_constant_offsets_;
  return true;
}

bool NativeCommandProcessor::IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                                       IndexBufferInfo* index_buffer_info,
                                       bool /*major_mode_explicit*/) {
  struct DrawTimer {
    uint64_t* total_ns;
    std::chrono::steady_clock::time_point start{};
    DrawTimer(uint64_t& total, bool enabled) : total_ns(enabled ? &total : nullptr) {
      if (enabled) {
        start = std::chrono::steady_clock::now();
      }
    }
    ~DrawTimer() {
      if (total_ns) {
        *total_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - start)
                                  .count());
      }
    }
  } draw_timer{stats_.draw_ns, debug_stats_enabled_};
  const RegisterFile& regs = *register_file_;
  const auto mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  if (mode == xenos::EdramMode::kCopy) {
    StartResolveConversions();
    if (!debug_stats_enabled_) {
      return IssueCopy();
    }
    const uint64_t copy_start = ProfileTicks();
    const bool copied = IssueCopy();
    stats_.copy_ticks += ProfileTicks() - copy_start;
    ++stats_.copies;
    return copied;
  }
  if (!active_vertex_shader_) {
    return false;
  }
  DrawSectionTimer section(debug_stats_enabled_ ? &stats_.section_ticks : nullptr,
                           DrawSection::kShaders);
  ++stats_.issued_draws;
  auto& candidate_vs = *static_cast<SpirvShader*>(active_vertex_shader_);
  if (!candidate_vs.is_ucode_analyzed()) {
    string::StringBuffer disassembly;
    candidate_vs.AnalyzeUcode(disassembly);
  }
  const auto dimensions = regs.Get<reg::RB_SURFACE_INFO>();
  const uint32_t color_mask = regs.values[XE_GPU_REG_RB_COLOR_MASK] & 0xFFFF;
  if ((!dimensions.surface_pitch || !color_mask) && !candidate_vs.memexport_eM_written() &&
      !regs.Get<reg::RB_DEPTHCONTROL>().z_write_enable &&
      !regs.Get<reg::RB_DEPTHCONTROL>().stencil_enable) {
    return true;
  }
  const bool rectangle = prim_type == xenos::PrimitiveType::kRectangleList;
  const bool point = prim_type == xenos::PrimitiveType::kPointList;
  const bool expanded = rectangle || point;
  if (rectangle && index_count < 3) {
    return true;
  }
  const auto topology = GetTopology(prim_type);
  const auto depth_control = draw_util::GetNormalizedDepthControl(regs);
  // Without a surface pitch nothing is rasterized; a vertex shader may still memexport.
  const bool has_pitch = dimensions.surface_pitch != 0;
  const bool use_depth = has_pitch && (depth_control.z_enable || depth_control.stencil_enable);
  const bool use_color = has_pitch && mode == xenos::EdramMode::kColorDepth && color_mask;
  const auto depth_info = regs.Get<reg::RB_DEPTH_INFO>();
  const bool float_depth = depth_info.depth_format == xenos::DepthRenderTargetFormat::kD24FS8;
  if (!use_color && !use_depth && !candidate_vs.memexport_eM_written()) {
    return true;
  }
  if (!topology || !index_count || dimensions.msaa_samples > xenos::MsaaSamples::k4X ||
      (use_color && !active_pixel_shader_)) {
    return false;
  }

  if (!FlushPendingIfFull()) {
    return false;
  }

  auto& vs = *static_cast<SpirvShader*>(active_vertex_shader_);
  auto* ps = mode == xenos::EdramMode::kColorDepth ? static_cast<SpirvShader*>(active_pixel_shader_)
                                                   : nullptr;
  if (ps && !ps->is_ucode_analyzed()) {
    string::StringBuffer disassembly;
    ps->AnalyzeUcode(disassembly);
  }
  const bool raw_has_ps = ps != nullptr;
  // A 4x-MSAA draw shaped like a D3D9 fast clear keeps a copy of its vertices so the clear can be
  // replayed later. A memexport draw is never one: its output goes to the shared vertex buffer.
  const bool may_memexport =
      vs.memexport_eM_written() != 0 || (ps && ps->memexport_eM_written() != 0);
  const bool may_snapshot_fast_clear =
      !may_memexport && dimensions.msaa_samples == xenos::MsaaSamples::k4X &&
      ((!use_color && use_depth && !raw_has_ps) || rectangle);
  const bool use_shared_vertices = shared_vertex_ && !may_snapshot_fast_clear;
  // Expanded draws on the shared path load their indices from the shared vertex buffer too.
  const IndexBufferInfo* guest_indices =
      expanded && use_shared_vertices ? nullptr : index_buffer_info;
  if (!SyncMemexportForDraw(vs, ps, !use_shared_vertices, guest_indices)) {
    return false;
  }
  if (ps && !draw_util::IsPixelShaderNeededWithRasterization(*ps, regs)) {
    ps = nullptr;
  }
  const auto& properties = vulkan_device_->properties();
  const bool vs_memexport = vs.memexport_eM_written() != 0;
  const bool ps_memexport = ps && ps->memexport_eM_written() != 0;
  const bool memexport = vs_memexport || ps_memexport;
  if ((vs_memexport && !properties.vertexPipelineStoresAndAtomics) ||
      (ps_memexport && !properties.fragmentStoresAndAtomics) || (memexport && !shared_vertex_)) {
    REXGPU_DEBUG("Native Vulkan: memexport draw unsupported on this device");
    return false;
  }

  const auto program = regs.Get<reg::SQ_PROGRAM_CNTL>();
  uint32_t param_gen = UINT32_MAX;
  const auto interpolators =
      ps ? vs.writes_interpolators() &
               ps->GetInterpolatorInputMask(program, regs.Get<reg::SQ_CONTEXT_MISC>(), param_gen)
         : 0;
  auto host_vertex_type = Shader::HostVertexShaderType::kVertex;
  if (rectangle) {
    host_vertex_type = Shader::HostVertexShaderType::kRectangleListAsTriangleStrip;
  } else if (point) {
    host_vertex_type = Shader::HostVertexShaderType::kPointListAsTriangleStrip;
  }
  const auto clip_cntl = regs.Get<reg::PA_CL_CLIP_CNTL>();
  const auto ucp = GetUserClipPlaneConfig(clip_cntl, properties.shaderClipDistance,
                                          properties.shaderCullDistance);
  using TextureSigns = Translator::Modification::TextureSigns;
  const auto texture_signs = [&](const Shader& shader) {
    if (!REXCVAR_GET(native_texture_sign_variants)) {
      return TextureSigns::kAny;
    }
    uint32_t all = 0;
    for (const auto& binding : shader.texture_bindings()) {
      const uint32_t signs =
          texture_util::SwizzleSigns(regs.GetTextureFetch(binding.fetch_constant));
      // Unsigned is 00 and gamma 11.
      if ((signs ^ (signs >> 1)) & 0b01010101) {
        return TextureSigns::kAny;
      }
      all |= signs;
    }
    return all ? TextureSigns::kUnsignedOrGamma : TextureSigns::kUnsigned;
  };
  Translator::Modification vertex_modification(translator_->GetDefaultVertexShaderModification(
      vs.GetDynamicAddressableRegisterCount(program.vs_num_reg), host_vertex_type));
  vertex_modification.vertex.texture_signs = texture_signs(vs);
  vertex_modification.vertex.interpolator_mask = interpolators;
  vertex_modification.vertex.user_clip_plane_count = ucp.count;
  vertex_modification.vertex.user_clip_plane_cull = ucp.cull_only ? 1u : 0u;
  vertex_modification.vertex.point_ps_ucp_mode = clip_cntl.ps_ucp_mode;
  vertex_modification.vertex.output_point_parameters =
      point && param_gen < xenos::kMaxInterpolators;
  const bool draw_native_1x = IsDrawScaleNativeForPitch(
      dimensions.surface_pitch, dimensions.msaa_samples, REXCVAR_GET(draw_resolution_scale_threshold),
      draw_resolution_scale_x_, draw_resolution_scale_y_);
  const uint32_t sx = draw_native_1x ? 1u : draw_resolution_scale_x_;
  const uint32_t sy = draw_native_1x ? 1u : draw_resolution_scale_y_;
  const bool draw_scaled =
      !draw_native_1x && (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1);
  Shader::Translation* pixel = nullptr;
  if (ps) {
    Translator::Modification pixel_modification(translator_->GetDefaultPixelShaderModification(
        ps->GetDynamicAddressableRegisterCount(program.ps_num_reg)));
    pixel_modification.pixel.interpolator_mask = interpolators;
    pixel_modification.pixel.interpolators_centroid =
        interpolators & ~xenos::GetInterpolatorSamplingPattern(
                            dimensions.msaa_samples,
                            regs.Get<reg::SQ_CONTEXT_MISC>().sc_sample_cntl,
                            regs.Get<reg::SQ_INTERPOLATOR_CNTL>().sampling_pattern);
    if (param_gen < xenos::kMaxInterpolators) {
      pixel_modification.pixel.param_gen_enable = 1;
      pixel_modification.pixel.param_gen_interpolator = param_gen;
      pixel_modification.pixel.param_gen_point = point;
    }
    pixel_modification.pixel.resolution_scale_native = draw_native_1x ? 1u : 0u;
    pixel_modification.pixel.texture_signs = texture_signs(*ps);
    pixel_modification.pixel.depth_stencil_mode = SelectPixelDepthStencilMode(
        ps->implicit_early_z_write_allowed(), ps->writes_color_target(0),
        draw_util::DoesCoverageDependOnAlpha(regs.Get<reg::RB_COLORCONTROL>()));
    pixel = ps->GetOrCreateTranslation(pixel_modification.value);
  }
  auto& vertex = *vs.GetOrCreateTranslation(vertex_modification.value);
  if ((!vertex.is_translated() && !translator_->TranslateAnalyzedShader(vertex)) ||
      (pixel && ((!pixel->is_translated() && !translator_->TranslateAnalyzedShader(*pixel)) ||
                 !pixel->is_valid())) ||
      !vertex.is_valid()) {
    return false;
  }

  section.Next(DrawSection::kState);
  scratch_input_.Clear();
  DrawInput& input = scratch_input_;
  struct ScratchInputGuard {
    DrawInput& input;
    ~ScratchInputGuard() { input.textures.clear(); }
  } scratch_guard{scratch_input_};
  input.topology = *topology;
  const bool multi_prim_restart = index_buffer_info &&
                                  regs.Get<reg::PA_SU_SC_MODE_CNTL>().multi_prim_ib_ena &&
                                  (prim_type == xenos::PrimitiveType::kTriangleStrip ||
                                   prim_type == xenos::PrimitiveType::kTriangleFan ||
                                   prim_type == xenos::PrimitiveType::kLineStrip);
  input.primitive_restart = multi_prim_restart || expanded;
  const uint32_t restart_reset =
      multi_prim_restart
          ? (regs.Get<reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx &
             (index_buffer_info->format == xenos::IndexFormat::kInt16 ? uint32_t(UINT16_MAX)
                                                                      : xenos::kVertexIndexMask))
          : 0u;
  input.samples = VkSampleCountFlagBits(1u << uint32_t(dimensions.msaa_samples));
  input.depth_format = use_depth ? target_cache_->GetDepthFormat(depth_info.depth_format) : VK_FORMAT_UNDEFINED;
  auto& depth = input.depth_stencil;
  depth.depthTestEnable = depth_control.z_enable;
  depth.depthWriteEnable = depth_control.z_enable && depth_control.z_write_enable;
  depth.depthCompareOp = VkCompareOp(depth_control.zfunc);
  depth.stencilTestEnable = depth_control.stencil_enable;
  const auto front = regs.Get<reg::RB_STENCILREFMASK>();
  const auto back = regs.Get<reg::RB_STENCILREFMASK>(XE_GPU_REG_RB_STENCILREFMASK_BF);
  depth.front = {VkStencilOp(depth_control.stencilfail),
                 VkStencilOp(depth_control.stencilzpass),
                 VkStencilOp(depth_control.stencilzfail),
                 VkCompareOp(depth_control.stencilfunc),
                 front.stencilmask,
                 front.stencilwritemask,
                 front.stencilref};
  depth.back = depth_control.backface_enable
                   ? VkStencilOpState{VkStencilOp(depth_control.stencilfail_bf),
                                      VkStencilOp(depth_control.stencilzpass_bf),
                                      VkStencilOp(depth_control.stencilzfail_bf),
                                      VkCompareOp(depth_control.stencilfunc_bf),
                                      back.stencilmask,
                                      back.stencilwritemask,
                                      back.stencilref}
                   : depth.front;
  const auto raster = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  const bool primitive_polygonal = draw_util::IsPrimitivePolygonal(regs);
  const auto cull = GetCullFaces(primitive_polygonal, raster.cull_front, raster.cull_back);
  input.cull = (cull.front ? VK_CULL_MODE_FRONT_BIT : 0) | (cull.back ? VK_CULL_MODE_BACK_BIT : 0);
  if (point) {
    input.cull = VK_CULL_MODE_NONE;
  }
  if (!properties.separateStencilMaskRef && primitive_polygonal && depth_control.backface_enable) {
    if (cull.front && !cull.back) {
      depth.front = depth.back;
    } else {
      depth.back = depth.front;
    }
  }
  input.front_face = raster.face ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE;
  input.depth_clamp_enable = GetDepthClampEnable(properties.depthClamp, clip_cntl.clip_disable);
  input.depth_bias =
      use_depth ? ComputeHostDepthBias(regs, primitive_polygonal, depth_info.depth_format, sx, sy)
                : DepthBias{};
  if (ucp.enabled_mask) {
    uint32_t ucp_remaining = ucp.enabled_mask;
    uint32_t out_index = 0;
    uint32_t plane_index = 0;
    while (rex::bit_scan_forward(ucp_remaining, &plane_index)) {
      ucp_remaining &= ~(UINT32_C(1) << plane_index);
      std::memcpy(input.system.user_clip_planes[out_index++],
                  &regs[XE_GPU_REG_PA_CL_UCP_0_X + plane_index * 4], 4 * sizeof(float));
    }
  }
  for (size_t channel = 0; channel < input.blend_constants.size(); ++channel) {
    input.blend_constants[channel] = regs.Get<float>(XE_GPU_REG_RB_BLEND_RED + uint32_t(channel));
  }
  section.Next(DrawSection::kTextures);
  DrainMemoryInvalidations();
  KeptDrawTextures* kept_textures = nullptr;
  bool use_kept_textures = false;
  bool check_kept_textures = false;
  // The draws that may be clears look at the textures themselves below.
  if (REXCVAR_GET(native_keep_draw_textures) && use_shared_vertices && !may_memexport) {
    kept_textures = FindKeptTextures(vs, ps, use_kept_textures);
    if (use_kept_textures && REXCVAR_GET(native_check_kept_state)) {
      check_kept_textures = true;
      use_kept_textures = false;
    }
  }
  if (use_kept_textures) {
    ++stats_.kept_textures;
    // DrawPass and the pipeline storage only ask for the sizes.
    input.vertex_texture_bindings.resize(kept_textures->binding_counts[0]);
    input.vertex_samplers.resize(kept_textures->binding_counts[1]);
    input.texture_bindings.resize(kept_textures->binding_counts[2]);
    input.samplers.resize(kept_textures->binding_counts[3]);
    input.system.textures_resolution_scaled = kept_textures->textures_resolution_scaled;
    std::ranges::copy(kept_textures->texture_swizzled_signs, input.system.texture_swizzled_signs);
    std::ranges::copy(kept_textures->texture_swizzles, input.system.texture_swizzles);
  } else if (!texture_cache_->ReadTextures(vs, true, input, draw_uploads_.get(), clock_.next) ||
             (ps && !texture_cache_->ReadTextures(*ps, false, input, draw_uploads_.get(),
                                                  clock_.next))) {
    return false;
  }
  input.memexport = memexport;
  input.clip_disable = clip_cntl.clip_disable != 0;
  input.is_point = point;
  input.rasterizer_discard = !use_color && !use_depth;
  section.Next(DrawSection::kViewport);
  GetViewport(sx, sy, depth_control, float_depth, ps && ps->writes_depth(), input.viewport);
  draw_util::GetScissor(regs, input.scissor);
  input.scissor.offset[0] *= sx;
  input.scissor.offset[1] *= sy;
  input.scissor.extent[0] *= sx;
  input.scissor.extent[1] *= sy;
  if (!input.rasterizer_discard &&
      (!input.viewport.xy_extent[0] || !input.viewport.xy_extent[1] ||
       !input.scissor.extent[0] || !input.scissor.extent[1])) {
    if (!memexport) {
      return true;
    }
    // No pixel is covered, but the vertex shader's memexport still runs. DrawPass::Record skips
    // empty viewports, and an empty scissor would make an empty render area.
    input.rasterizer_discard = true;
  }
  if (input.rasterizer_discard) {
    // Only the vertex shader's memexport runs; keep valid dynamic state.
    input.viewport.xy_offset[0] = input.viewport.xy_offset[1] = 0;
    input.viewport.xy_extent[0] = input.viewport.xy_extent[1] = 1;
    input.scissor = {};
    input.scissor.extent[0] = input.scissor.extent[1] = 1;
  }
  section.Next(DrawSection::kState);
  const auto transform = regs.Get<reg::PA_CL_VTE_CNTL>();
  const auto color = regs.Get<reg::RB_COLORCONTROL>();
  input.system.flags =
      (primitive_polygonal ? Translator::kSysFlag_PrimitivePolygonal : 0) |
      (draw_util::IsPrimitiveLine(regs) ? Translator::kSysFlag_PrimitiveLine : 0) |
      (uint32_t(color.alpha_test_enable ? color.alpha_func : xenos::CompareFunction::kAlways)
       << Translator::kSysFlag_AlphaPassIfLess_Shift);
  input.system.flags |= uint32_t(dimensions.msaa_samples) << Translator::kSysFlag_MsaaSamples_Shift;
  if (float_depth) {
    input.system.flags |= Translator::kSysFlag_DepthFloat24;
  }
  if (transform.vtx_xy_fmt)
    input.system.flags |= Translator::kSysFlag_XYDividedByW;
  if (transform.vtx_z_fmt)
    input.system.flags |= Translator::kSysFlag_ZDividedByW;
  if (transform.vtx_w0_fmt)
    input.system.flags |= Translator::kSysFlag_WNotReciprocal;
  std::optional<std::pair<uint32_t, uint32_t>> shared_index_read;
  if (expanded && index_buffer_info) {
    // The vertex shader loads each primitive's guest index itself: from the shared vertex
    // buffer at the guest address (any width and endianness, and GPU-newer memexport output
    // included), or decoded to 32 bits into the draw's own vertex data.
    input.system.flags |= Translator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad;
    if (!use_shared_vertices || index_buffer_info->format == xenos::IndexFormat::kInt32) {
      input.system.flags |= Translator::kSysFlag_ComputeOrPrimitiveVertexIndexLoad32Bit;
    }
    if (raster.multi_prim_ib_ena) {
      const uint32_t mask = index_buffer_info->format == xenos::IndexFormat::kInt16
                                ? uint32_t(UINT16_MAX)
                                : xenos::kVertexIndexMask;
      input.system.flags |= Translator::kSysFlag_ComputeOrPrimitiveVertexIndexReset;
      input.system.vertex_index_reset =
          regs.Get<reg::VGT_MULTI_PRIM_IB_RESET_INDX>().reset_indx & mask;
    }
    const auto& index = *index_buffer_info;
    const size_t index_bytes =
        size_t(index_count) *
        (index.format == xenos::IndexFormat::kInt32 ? sizeof(uint32_t) : sizeof(uint16_t));
    if (index_bytes > index.length || !IsPhysicalRange(index.guest_base, uint32_t(index_bytes))) {
      return false;
    }
    if (use_shared_vertices) {
      if (!EnsureSharedVertexRange(index.guest_base, uint32_t(index_bytes))) {
        return false;
      }
      input.system.vertex_index_load_address = index.guest_base;
      input.system.vertex_index_endian = index.endianness;
      shared_index_read.emplace(index.guest_base, uint32_t(index_bytes));
    } else {
      const auto src_bytes = ReadPhysical(index.guest_base, index_bytes);
      if (src_bytes.empty()) {
        return false;
      }
      input.vertices.resize(size_t(index_count) * sizeof(uint32_t));
      DecodeDmaIndices32(src_bytes, index.format, index.endianness,
                         reinterpret_cast<uint32_t*>(input.vertices.data()), index_count);
    }
  }
  section.Next(DrawSection::kIndices);
  IndexBinding index_binding{};
  std::span<const uint32_t> inline_indices{};
  if (expanded) {
    const uint32_t quad_count = rectangle ? index_count / 3 : index_count;
    if (!quad_count) {
      return true;
    }
    if (quad_count <= kMaxBuiltinQuadCount && builtin_quad_indices_ != VK_NULL_HANDLE) {
      index_binding = {true, builtin_quad_indices_, 0, VK_INDEX_TYPE_UINT32, quad_count * 5 - 1};
    } else {
      FillQuadStripIndices(quad_count, scratch_indices_);
      index_binding.indexed = true;
      inline_indices = scratch_indices_;
    }
  } else if (index_buffer_info) {
    const auto& index = *index_buffer_info;
    const size_t index_bytes =
        size_t(index_count) *
        (index.format == xenos::IndexFormat::kInt32 ? sizeof(uint32_t) : sizeof(uint16_t));
    if (index_bytes > index.length) {
      return false;
    }
    const bool use_uint16 = (index.format == xenos::IndexFormat::kInt16) &&
                            (!multi_prim_restart || restart_reset == UINT16_MAX);
    const IndexCacheKey cache_key{index.guest_base, index_count,        index.format,
                                  index.endianness, multi_prim_restart, restart_reset,
                                  use_uint16};
    const bool try_index_cache =
        !may_snapshot_fast_clear && index_cache_ &&
        index_count >= NativeIndexCache::kMinCachedIndices;
    if (try_index_cache && index_cache_->Find(cache_key, index_binding)) {
      // Cache hit: skip ReadPhysical page-access query.
    } else {
      const auto src_bytes = ReadPhysical(index.guest_base, index_bytes);
      if (src_bytes.empty()) {
        return false;
      }
      CachedIndexUpload queued_upload{};
      bool uploaded = false;
      if (try_index_cache &&
          index_cache_->GetOrCreate(cache_key, src_bytes, *draw_uploads_, index_binding,
                                    queued_upload, uploaded, true)) {
        if (uploaded) {
          ++stats_.index_cached;
          copy_steps_.Done(CopyStep::kMemoryToCard, queued_upload.size);
          pending_.emplace_back(QueuedIndexUpload{queued_upload.src_buffer, queued_upload.src_offset,
                                                  queued_upload.dst_buffer, queued_upload.dst_offset,
                                                  queued_upload.size});
        }
      } else {
      ++stats_.index_streamed;
      stats_.index_streamed_count += index_count;
      const VkDeviceSize host_stride = use_uint16 ? sizeof(uint16_t) : sizeof(uint32_t);
      const VkDeviceSize host_bytes = VkDeviceSize(index_count) * host_stride;
      copy_steps_.Done(CopyStep::kMemoryToCard, host_bytes);
      VkBuffer up_buf = VK_NULL_HANDLE;
      VkDeviceSize up_off = 0;
      uint8_t* dst =
          (!may_snapshot_fast_clear && host_bytes <= kDrawUploadPageSize)
              ? draw_uploads_->Request(clock_.next, host_bytes, 4, up_buf, up_off)
              : nullptr;
      if (dst) {
        if (use_uint16) {
          DecodeDmaIndices16(src_bytes, index.endianness, reinterpret_cast<uint16_t*>(dst),
                             index_count);
        } else {
          DecodeDmaIndices32(src_bytes, index.format, index.endianness,
                             reinterpret_cast<uint32_t*>(dst), index_count, multi_prim_restart,
                             restart_reset);
        }
        index_binding = {true, up_buf, up_off,
                         use_uint16 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32, index_count};
      } else {
        scratch_indices_.resize(index_count);
        DecodeDmaIndices32(src_bytes, index.format, index.endianness, scratch_indices_.data(),
                           index_count, multi_prim_restart, restart_reset);
        index_binding.indexed = true;
        inline_indices = scratch_indices_;
      }
      }
    }
  } else {
    index_binding = {false, VK_NULL_HANDLE, 0, VK_INDEX_TYPE_UINT32, index_count};
  }
  section.Next(DrawSection::kState);
  if (point) {
    const auto minmax = regs.Get<reg::PA_SU_POINT_MINMAX>();
    const auto size = regs.Get<reg::PA_SU_POINT_SIZE>();
    input.system.point_vertex_diameter_min = float(minmax.min_size) / 8.0f;
    input.system.point_vertex_diameter_max = float(minmax.max_size) / 8.0f;
    input.system.point_constant_diameter[0] = float(size.width) / 8.0f;
    input.system.point_constant_diameter[1] = float(size.height) / 8.0f;
    input.system.point_screen_diameter_to_ndc_radius[0] =
        float(sx) / float(input.viewport.xy_extent[0]);
    input.system.point_screen_diameter_to_ndc_radius[1] =
        float(sy) / float(input.viewport.xy_extent[1]);
  }
  input.system.alpha_test_reference = regs.Get<float>(XE_GPU_REG_RB_ALPHA_REF);
  input.system.alpha_to_mask = color.alpha_to_mask_enable ? (color.value >> 24) | (1u << 8) : 0;
  input.system.vertex_base_index = regs.Get<reg::VGT_INDX_OFFSET>().indx_offset;
  input.system.vertex_index_min = regs.Get<uint32_t>(XE_GPU_REG_VGT_MIN_VTX_INDX);
  input.system.vertex_index_max = regs.Get<uint32_t>(XE_GPU_REG_VGT_MAX_VTX_INDX);
  std::ranges::copy(input.viewport.ndc_scale, input.system.ndc_scale);
  std::ranges::copy(input.viewport.ndc_offset, input.system.ndc_offset);
  std::ranges::fill(input.system.color_exp_bias, 1.0f);
  if (!use_shared_vertices) {
    std::memcpy(input.fetch.data(), &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0],
                sizeof(input.fetch));
  }
  const bool need_fast_clear_constants =
      (!use_color && use_depth && dimensions.msaa_samples == xenos::MsaaSamples::k4X &&
       !raw_has_ps) ||
      (use_color && pixel != nullptr && input.textures.empty() &&
       prim_type == xenos::PrimitiveType::kRectangleList &&
       dimensions.msaa_samples == xenos::MsaaSamples::k4X);
  if (need_fast_clear_constants) {
    std::memcpy(input.bool_loop.data(), &regs.values[XE_GPU_REG_SHADER_CONSTANT_BOOL_000_031],
                sizeof(input.bool_loop));
    if (use_shared_vertices) {
      std::memcpy(input.fetch.data(), &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0],
                  sizeof(input.fetch));
    }
    const std::array<const Shader*, 2> shaders{&vs, ps};
    for (size_t stage = 0; stage < shaders.size(); ++stage) {
      if (!shaders[stage]) {
        continue;
      }
      const auto& map = shaders[stage]->constant_register_map();
      for (uint32_t w = 0; w < 4; ++w) {
        uint64_t bits = map.float_bitmap[w];
        while (bits) {
          const uint32_t b = uint32_t(std::countr_zero(bits));
          bits &= bits - 1;
          const auto* value =
              &regs.values[XE_GPU_REG_SHADER_CONSTANT_000_X + (stage * 256 + w * 64 + b) * 4];
          input.float_constants[stage].insert(input.float_constants[stage].end(), value, value + 4);
        }
      }
    }
  }

  section.Next(DrawSection::kVertices);
  uint64_t uploaded_lo = 0;
  uint64_t uploaded_hi = 0;
  std::array<std::pair<uint32_t, uint32_t>, 97> shared_vertex_reads;
  uint32_t shared_vertex_read_count = 0;
  if (shared_index_read) {
    shared_vertex_reads[shared_vertex_read_count++] = *shared_index_read;
  }
  for (const auto& binding : vs.vertex_bindings()) {
    const uint32_t fc = binding.fetch_constant;
    const bool already_uploaded =
        fc < 64 ? ((uploaded_lo & (UINT64_C(1) << fc)) != 0)
                : ((uploaded_hi & (UINT64_C(1) << (fc - 64))) != 0);
    if (already_uploaded) {
      continue;
    }
    auto fetch = regs.GetVertexFetch(fc);
    if (!UsableVertexFetch(fetch.type)) {
      return false;
    }
    if (use_shared_vertices) {
      const uint32_t addr = fetch.address << 2;
      const uint32_t size = fetch.size << 2;
      if (!EnsureSharedVertexRange(addr, size)) {
        return false;
      }
      shared_vertex_reads[shared_vertex_read_count++] = {addr, size};
    } else {
      const auto bytes = ReadPhysical(fetch.address << 2, fetch.size << 2);
      if (bytes.empty() || bytes.size() > properties.maxStorageBufferRange - input.vertices.size()) {
        return false;
      }
      fetch.address = uint32_t(input.vertices.size() / sizeof(uint32_t));
      std::memcpy(&input.fetch[fc * 2], &fetch, sizeof(fetch));
      input.vertices.insert(input.vertices.end(), bytes.begin(), bytes.end());
    }
    if (fc < 64) {
      uploaded_lo |= UINT64_C(1) << fc;
    } else {
      uploaded_hi |= UINT64_C(1) << (fc - 64);
    }
  }

  if (!use_shared_vertices && input.vertices.empty()) {
    input.vertices.resize(sizeof(uint32_t));
  }
  // Memexport writes the shared vertex buffer, so the guest data it partially
  // overwrites must be there first.
  std::vector<draw_util::MemExportRange> memexport_ranges;
  if (memexport) {
    if (!use_shared_vertices) {
      return false;
    }
    if (vs_memexport) {
      draw_util::AddMemExportRanges(regs, vs, memexport_ranges);
    }
    if (ps_memexport) {
      draw_util::AddMemExportRanges(regs, *ps, memexport_ranges);
    }
    // Once per shader pair: which titles and scenes use memexport, for testing it.
    const uint64_t memexport_shaders =
        vs.ucode_data_hash() ^ (ps ? std::rotl(ps->ucode_data_hash(), 1) : 0);
    if (logged_memexport_shaders_.insert(memexport_shaders).second) {
      REXGPU_INFO(
          "Native Vulkan: memexport draw at frame {} (vs {:016X}{}, ps {:016X}{}): {} ranges, "
          "first 0x{:08X} ({} bytes)",
          guest_frame_count(), vs.ucode_data_hash(), vs_memexport ? " exports" : "",
          ps ? ps->ucode_data_hash() : 0, ps_memexport ? " exports" : "",
          memexport_ranges.size(),
          memexport_ranges.empty() ? 0u : memexport_ranges.front().base_address_dwords << 2,
          memexport_ranges.empty() ? 0u : memexport_ranges.front().size_bytes);
    }
    for (const auto& range : memexport_ranges) {
      if (!EnsureSharedVertexRange(range.base_address_dwords << 2, range.size_bytes)) {
        return false;
      }
    }
  }

  section.Next(DrawSection::kTargets);
  const auto layout = ActiveEdramLayout();
  // Guest rows the draw may touch, for EDRAM tile ownership.
  const VkExtent2D draw_bounds =
      ComputeClippedDrawBounds(input.scissor, input.viewport, input.clip_disable, input.is_point);
  const uint32_t used_height = (draw_bounds.height + sy - 1) / sy;
  const uint32_t writes =
      // ps is null when the pixel shader writes only targets the color mask hides.
      use_color && ps ? draw_util::GetNormalizedColorMask(regs, ps->writes_color_targets()) : 0;
  std::array<bool, xenos::kMaxColorRenderTargets> bound_rt{};
  std::array<uint32_t, xenos::kMaxColorRenderTargets> bound_rt_tile{};
  std::array<bool, xenos::kMaxColorRenderTargets> bound_rt_64bpp{};
  std::array<VkFormat, xenos::kMaxColorRenderTargets> bound_rt_format{};
  bool any_blend_enabled = false;
  bool all_rt_pitch_valid = true;
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    const uint32_t mask = (writes >> (i * 4)) & 15;
    if (!mask) {
      continue;
    }
    const auto target = regs.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[i]);
    auto blend = GetBlend(regs, i, mask);
    const VkFormat format = ColorTargetFormat(target.color_format);
    if (!blend || format == VK_FORMAT_UNDEFINED) {
      return false;
    }
    if (blend->blendEnable && !ColorFormatBlendable(format)) {
      blend->blendEnable = VK_FALSE;
    }
    if (!vulkan_device_->properties().independentBlend && i != 0) {
      // Without independentBlend every attachment must have the same blend state.
      bool same_as_first = true;
      for (uint32_t j = 0; j < i; ++j) {
        if (input.color_formats[j] == VK_FORMAT_UNDEFINED) {
          continue;
        }
        const auto& other = input.blend[j];
        same_as_first &= other.blendEnable == blend->blendEnable &&
                         other.srcColorBlendFactor == blend->srcColorBlendFactor &&
                         other.dstColorBlendFactor == blend->dstColorBlendFactor &&
                         other.colorBlendOp == blend->colorBlendOp &&
                         other.srcAlphaBlendFactor == blend->srcAlphaBlendFactor &&
                         other.dstAlphaBlendFactor == blend->dstAlphaBlendFactor &&
                         other.alphaBlendOp == blend->alphaBlendOp &&
                         other.colorWriteMask == blend->colorWriteMask;
      }
      if (!same_as_first) {
        return false;
      }
    }
    const uint32_t rt_tile = layout.DecodeBase(target.value);
    const bool rt_is_64bpp = xenos::IsColorRenderTargetFormat64bpp(target.color_format);
    bool duplicate_rt = false;
    for (uint32_t j = 0; j < i; ++j) {
      if (bound_rt[j] && bound_rt_tile[j] == rt_tile && bound_rt_format[j] == format) {
        duplicate_rt = true;
        break;
      }
    }
    if (duplicate_rt) {
      continue;
    }
    bound_rt[i] = true;
    bound_rt_tile[i] = rt_tile;
    bound_rt_64bpp[i] = rt_is_64bpp;
    bound_rt_format[i] = format;
    if (!xenos::GetSurfacePitchTiles(dimensions.surface_pitch, xenos::MsaaSamples::k4X,
                                     rt_is_64bpp)) {
      all_rt_pitch_valid = false;
    }
    any_blend_enabled |= blend->blendEnable != VK_FALSE;
    input.blend[i] = *blend;
    input.color_formats[i] = format;
    input.system.color_exp_bias[i] = std::ldexp(1.0f, target.color_exp_bias);
    input.color_count = i + 1;
    if (target.color_format == xenos::ColorRenderTargetFormat::k_8_8_8_8_GAMMA) {
      input.system.flags |= Translator::kSysFlag_ConvertColor0ToGamma << i;
      if (blend->blendEnable != VK_FALSE && !gamma_blend_noted_) {
        gamma_blend_noted_ = true;
        REXGPU_INFO(
            "Native Vulkan: the game blends in a gamma target (at tile {}), done on the gamma values here and on "
            "linear ones by Direct3D 12",
            rt_tile);
      }
    }
  }
  if (!input.color_count && !use_depth && !memexport) {
    return true;
  }
  if (!vulkan_device_->properties().independentBlend) {
    // All blend attachment states must be identical; unbound slots (UNDEFINED, ignored) copy the
    // state of the bound ones.
    for (uint32_t i = 0; i < input.color_count; ++i) {
      if (input.color_formats[i] != VK_FORMAT_UNDEFINED) {
        for (uint32_t j = 0; j < input.color_count; ++j) {
          if (input.color_formats[j] == VK_FORMAT_UNDEFINED) {
            input.blend[j] = input.blend[i];
          }
        }
        break;
      }
    }
  }

  // D3D9 clears whole EDRAM tiles of 1x/2x depth and color targets by issuing a
  // 4x-MSAA depth-only (or constant-color) draw at the same tile with half the
  // horizontal pitch. Defer replaying onto existing aliases until they are used,
  // and skip the dummy 4x-MSAA pass itself unless a 4x target is actually used.
  const bool aliased_4x_depth_clear = !may_memexport && !use_color && use_depth &&
                                      dimensions.msaa_samples == xenos::MsaaSamples::k4X &&
                                      !raw_has_ps;
  const bool aliased_4x_color_depth_clear =
      !may_memexport &&
      IsAliased4xColorDepthClear(use_color, pixel != nullptr, !input.textures.empty(), prim_type,
                                 dimensions.msaa_samples, clip_cntl.clip_disable != 0,
                                 any_blend_enabled, use_depth, depth_control);
  const uint32_t depth_tile = layout.DecodeBase(depth_info.value);
  const uint32_t pitch_tiles_4x =
      xenos::GetSurfacePitchTiles(dimensions.surface_pitch, xenos::MsaaSamples::k4X, false);
  const bool defer_4x_depth_clear =
      !memexport && input.textures.empty() && rectangle && clip_cntl.clip_disable != 0 &&
      aliased_4x_depth_clear && pitch_tiles_4x != 0 &&
      (!depth_control.z_enable || depth_control.zfunc == xenos::CompareFunction::kAlways) &&
      (!depth_control.stencil_enable ||
       depth_control.stencilfunc == xenos::CompareFunction::kAlways);
  const bool defer_4x_color_depth_clear =
      !memexport && aliased_4x_color_depth_clear && (!use_depth || pitch_tiles_4x != 0) &&
      all_rt_pitch_valid;
  const bool skip_4x_draw = defer_4x_depth_clear || defer_4x_color_depth_clear;

  if (!skip_4x_draw) {
    QueuedDraw draw{};
    for (uint32_t i = 0; i < input.color_count; ++i) {
      if (!bound_rt[i]) {
        continue;
      }
      ColorImage* color_target =
          FindTargetRaw(bound_rt_tile[i], dimensions.surface_pitch, dimensions.msaa_samples,
                        bound_rt_format[i], VK_IMAGE_ASPECT_COLOR_BIT, bound_rt_64bpp[i],
                        used_height, draw_scaled);
      if (!color_target) {
        return false;
      }
      if (std::find(draw.colors.begin(), draw.colors.begin() + i, color_target) !=
          draw.colors.begin() + i) {
        continue;
      }
      draw.colors[i] = color_target;
    }
    draw.color_count = input.color_count;
    draw.memexport = memexport;
    if (use_depth) {
      ColorImage* depth_target =
          FindTargetRaw(depth_tile, dimensions.surface_pitch, dimensions.msaa_samples,
                        input.depth_format, VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT,
                        false, used_height, draw_scaled);
      if (!depth_target) {
        return false;
      }
      draw.depth = depth_target;
    }
    section.Next(DrawSection::kConstants);
    PreuploadedConstants preuploaded_constants{};
    if (!PreparePreuploadedConstants(input, vs, ps, use_shared_vertices, preuploaded_constants)) {
      return false;
    }
    section.Next(DrawSection::kPass);
    draw.pass_index =
        AddPendingPass(input, index_binding, inline_indices, vertex, pixel,
                       use_shared_vertices ? shared_vertex_->buffer() : VK_NULL_HANDLE,
                       &preuploaded_constants, use_kept_textures ? kept_textures : nullptr,
                       &section);
    if (draw.pass_index == SIZE_MAX) {
      return false;
    }
    section.Next(DrawSection::kTextures);
    if (check_kept_textures) {
      CheckKeptTextures(*kept_textures, input, pending_passes_[draw.pass_index]);
    } else if (kept_textures && !use_kept_textures) {
      KeepDrawTextures(*kept_textures, input, pending_passes_[draw.pass_index]);
    }
    section.Next(DrawSection::kQueue);
    const bool draw_memexport = draw.memexport;
    const auto draw_colors = draw.colors;
    ColorImage* const draw_depth = draw.depth;
    pending_.emplace_back(std::move(draw));
    ChunkQueuedDraw();
    if (draw_memexport) {
      ResetCurrentRunVertexReads();
    } else {
      if (draw_colors != last_run_colors_ || draw_depth != last_run_depth_) {
        ClearCurrentRunVertexReadPages();
        last_run_colors_ = draw_colors;
        last_run_depth_ = draw_depth;
      }
      if (use_shared_vertices) {
        for (uint32_t i = 0; i < shared_vertex_read_count; ++i) {
          MarkCurrentRunVertexRead(shared_vertex_reads[i].first, shared_vertex_reads[i].second);
        }
      }
    }
    // The draw, including its texture uploads, will be recorded, so update cached
    // texture upload state before later draws in the same batch sample them.
    for (const auto& texture : input.textures) {
      if (texture.upload_cached && texture.cached_texture) {
        texture.cached_texture->uploaded = true;
        if (texture.resolved_cube_face_versions[0] != 0) {
          texture.cached_texture->resolved_face_versions = texture.resolved_cube_face_versions;
        }
        if (texture.resolved_crop_version != 0) {
          texture.cached_texture->resolved_crop_version = texture.resolved_crop_version;
        }
      }
    }
    if (memexport) {
      // The shared vertex buffer now holds the newest data of these ranges, and
      // anything decoded from the guest copies is stale. Unknown destinations
      // (dynamic stream constants) conservatively invalidate every texture.
      if (memexport_ranges.empty()) {
        texture_cache_->InvalidateTextures(0, kPhysicalMemorySize);
        texture_cache_->InvalidateResolvedTextures(0, kPhysicalMemorySize);
        NoteMemexportPages(0, kPhysicalMemorySize);
      }
      for (const auto& range : memexport_ranges) {
        NoteMemexportPages(range.base_address_dwords << 2, range.size_bytes);
        texture_cache_->InvalidateTextures(range.base_address_dwords << 2, range.size_bytes);
        texture_cache_->InvalidateResolvedTextures(range.base_address_dwords << 2,
                                                   range.size_bytes);
        // Index buffers decoded from these bytes are stale too; the next decode waits for the
        // output to reach guest RAM (SyncMemexportForDraw).
        if (index_cache_) {
          index_cache_->Invalidate(range.base_address_dwords << 2, range.size_bytes);
        }
      }
      if (IsReadbackMemexportEnabled(false) && !memexport_ranges.empty()) {
        const bool ok = REXCVAR_GET(readback_memexport_fast)
                            ? ReadBackMemexportFast(memexport_ranges)
                            : ReadBackMemexport(memexport_ranges);
        if (!ok) {
          return false;
        }
      } else {
        copy_steps_.Skip(CopyStep::kShaderToGame,
                         memexport_ranges.empty() ? CopySkip::kKind : CopySkip::kSettings);
      }
    }
  }

  if (skip_4x_draw) {
    // The skipped 4x pass would have claimed its tiles. They now hold the clear, so no older
    // contents of another target there may be copied over the replayed clear later.
    const uint32_t edram_tile_count = layout.tile_count;
    for (uint32_t i = 0; i < input.color_count; ++i) {
      if (bound_rt[i]) {
        target_cache_->ReleaseTiles(bound_rt_tile[i], dimensions.surface_pitch,
                                    dimensions.msaa_samples, bound_rt_64bpp[i], used_height,
                                    edram_tile_count, draw_scaled);
      }
    }
    if (use_depth) {
      target_cache_->ReleaseTiles(depth_tile, dimensions.surface_pitch, dimensions.msaa_samples,
                                  false, used_height, edram_tile_count, draw_scaled);
    }
  }

  auto fill_clear_indices = [&](std::vector<uint32_t>& out) {
    if (!inline_indices.empty()) {
      out.assign(inline_indices.begin(), inline_indices.end());
    } else if (expanded) {
      FillQuadStripIndices(rectangle ? index_count / 3 : index_count, out);
    } else {
      out.resize(index_count);
      std::iota(out.begin(), out.end(), 0u);
    }
  };
  if (aliased_4x_depth_clear && pitch_tiles_4x && !input.textures.empty()) {
    // The stored input is replayed frames later, when the texture pointers, views and upload
    // offsets it holds are gone. A textured draw is not a clear: it just supersedes the tiles.
    target_cache_->pending_fast_clears().erase({depth_tile, pitch_tiles_4x});
    target_cache_->ErasePendingColorFastClears(depth_tile, pitch_tiles_4x);
  } else if (aliased_4x_depth_clear && pitch_tiles_4x) {
    auto clear = std::make_shared<PendingFastClear>();
    clear->input = input;
    fill_clear_indices(clear->indices);
    clear->vertex = &vertex;
    clear->depth_format = depth_info.depth_format;
    clear->color_clear_capable =
        IsEdramDepthClearToColor(depth_info.depth_format, depth_control, front.stencilwritemask);
    clear->clear_stencil =
        depth_control.stencilzpass == xenos::StencilOp::kReplace ? front.stencilref : 0u;
    clear->resolution_scaled = draw_scaled;
    clear->apply_to_4x = skip_4x_draw;
    target_cache_->DeferAliasedFastClear(depth_tile, pitch_tiles_4x, std::move(clear),
                                         skip_4x_draw);
  } else if (aliased_4x_color_depth_clear) {
    if (use_depth && pitch_tiles_4x) {
      const Shader::Translation* depth_vs = &vertex;
      if (interpolators != 0) {
        auto depth_vs_mod = vertex_modification;
        depth_vs_mod.vertex.interpolator_mask = 0;
        auto* candidate_depth_vs = vs.GetOrCreateTranslation(depth_vs_mod.value);
        if (candidate_depth_vs &&
            (candidate_depth_vs->is_translated() ||
             translator_->TranslateAnalyzedShader(*candidate_depth_vs)) &&
            candidate_depth_vs->is_valid()) {
          depth_vs = candidate_depth_vs;
        }
      }
      auto clear = std::make_shared<PendingFastClear>();
      clear->input = input;
      clear->input.color_count = 0;
      clear->input.color_formats.fill(VK_FORMAT_UNDEFINED);
      clear->input.blend = {};
      clear->input.float_constants[1].clear();
      clear->input.system.flags &= ~(uint32_t(0xF) << Translator::kSysFlag_ConvertColor0ToGamma_Shift);
      fill_clear_indices(clear->indices);
      clear->vertex = depth_vs;
      clear->depth_format = depth_info.depth_format;
      clear->color_clear_capable = false;
      clear->clear_stencil = 0;
      clear->resolution_scaled = draw_scaled;
      clear->apply_to_4x = skip_4x_draw;
      target_cache_->DeferAliasedFastClear(depth_tile, pitch_tiles_4x, std::move(clear),
                                           skip_4x_draw);
    }
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if (!bound_rt[i]) {
        continue;
      }
      const uint32_t rt_tile = bound_rt_tile[i];
      const bool rt_is_64bpp = bound_rt_64bpp[i];
      const VkFormat rt_format = bound_rt_format[i];
      const uint32_t rt_pitch_tiles_4x =
          xenos::GetSurfacePitchTiles(dimensions.surface_pitch, xenos::MsaaSamples::k4X, rt_is_64bpp);
      if (!rt_pitch_tiles_4x) {
        continue;
      }
      auto color_clear = std::make_shared<PendingColorFastClear>();
      color_clear->input = input;
      color_clear->input.depth_format = VK_FORMAT_UNDEFINED;
      color_clear->input.depth_stencil = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
      color_clear->input.color_count = i + 1;
      for (uint32_t j = 0; j < xenos::kMaxColorRenderTargets; ++j) {
        if (j != i) {
          color_clear->input.color_formats[j] = VK_FORMAT_UNDEFINED;
          color_clear->input.blend[j] = {};
        }
      }
      fill_clear_indices(color_clear->indices);
      color_clear->vertex = &vertex;
      color_clear->pixel = pixel;
      color_clear->pixel_scaled = pixel;
      if (!draw_scaled && (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1) && ps) {
        Translator::Modification scaled_ps_mod(translator_->GetDefaultPixelShaderModification(
            ps->GetDynamicAddressableRegisterCount(program.ps_num_reg)));
        scaled_ps_mod.pixel.interpolator_mask = interpolators;
        scaled_ps_mod.pixel.interpolators_centroid =
            interpolators & ~xenos::GetInterpolatorSamplingPattern(
                                dimensions.msaa_samples,
                                regs.Get<reg::SQ_CONTEXT_MISC>().sc_sample_cntl,
                                regs.Get<reg::SQ_INTERPOLATOR_CNTL>().sampling_pattern);
        if (param_gen < xenos::kMaxInterpolators) {
          scaled_ps_mod.pixel.param_gen_enable = 1;
          scaled_ps_mod.pixel.param_gen_interpolator = param_gen;
          scaled_ps_mod.pixel.param_gen_point = point;
        }
        scaled_ps_mod.pixel.resolution_scale_native = 0;
        scaled_ps_mod.pixel.depth_stencil_mode = SelectPixelDepthStencilMode(
            ps->implicit_early_z_write_allowed(), ps->writes_color_target(0),
            draw_util::DoesCoverageDependOnAlpha(regs.Get<reg::RB_COLORCONTROL>()));
        if (auto* candidate_ps = ps->GetOrCreateTranslation(scaled_ps_mod.value);
            candidate_ps &&
            (candidate_ps->is_translated() ||
             translator_->TranslateAnalyzedShader(*candidate_ps)) &&
            candidate_ps->is_valid()) {
          color_clear->pixel_scaled = candidate_ps;
        }
      }
      color_clear->rt_index = i;
      color_clear->resolution_scaled = draw_scaled;
      color_clear->apply_to_4x = skip_4x_draw;
      target_cache_->DeferAliasedColorFastClear(rt_tile, rt_pitch_tiles_4x, rt_format, rt_is_64bpp,
                                                std::move(color_clear), skip_4x_draw);
    }
  } else if (!aliased_4x_depth_clear && !aliased_4x_color_depth_clear) {
    // Any ordinary draw at a tile consumes its pending fast clear.
    const bool has_depth_fast_clears = !target_cache_->pending_fast_clears().empty();
    const bool has_color_fast_clears = !target_cache_->pending_color_fast_clears().empty();
    if (has_depth_fast_clears || has_color_fast_clears) {
      const uint32_t pitch_tiles =
          xenos::GetSurfacePitchTiles(dimensions.surface_pitch, dimensions.msaa_samples, false);
      if (has_depth_fast_clears && pitch_tiles && use_depth) {
        target_cache_->pending_fast_clears().erase({depth_tile, pitch_tiles});
      }
      for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
        if ((writes >> (i * 4)) & 15) {
          const auto target =
              regs.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[i]);
          const uint32_t rt_tile = layout.DecodeBase(target.value);
          if (has_depth_fast_clears && pitch_tiles) {
            target_cache_->pending_fast_clears().erase({rt_tile, pitch_tiles});
          }
          if (has_color_fast_clears) {
            const uint32_t rt_pitch_tiles = xenos::GetSurfacePitchTiles(
                dimensions.surface_pitch, dimensions.msaa_samples,
                xenos::IsColorRenderTargetFormat64bpp(target.color_format));
            if (rt_pitch_tiles) {
              target_cache_->ErasePendingColorFastClears(rt_tile, rt_pitch_tiles);
            }
          }
        }
      }
    }
  }
  return true;
}

bool NativeCommandProcessor::QueryColorFormatBlendable(VkFormat format) {
  VkFormatProperties properties{};
  vulkan_device_->vulkan_instance()->functions().vkGetPhysicalDeviceFormatProperties(
      vulkan_device_->physical_device(), format, &properties);
  return (properties.optimalTilingFeatures & VK_FORMAT_FEATURE_COLOR_ATTACHMENT_BLEND_BIT) != 0;
}

bool NativeCommandProcessor::ColorFormatBlendable(VkFormat format) {
  // ColorTargetFormat only produces these; the table is filled once in SetupContext.
  switch (format) {
    case VK_FORMAT_R8G8B8A8_UNORM:
      return color_format_blendable_[0];
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
      return color_format_blendable_[1];
    case VK_FORMAT_R16G16_SFLOAT:
      return color_format_blendable_[2];
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return color_format_blendable_[3];
    case VK_FORMAT_R32_SFLOAT:
      return color_format_blendable_[4];
    default:
      return QueryColorFormatBlendable(format);
  }
}

std::shared_ptr<ColorImage> NativeCommandProcessor::FindTarget(uint32_t tile, uint32_t pitch,
                                                               xenos::MsaaSamples samples,
                                                               VkFormat format,
                                                               VkImageAspectFlags aspects,
                                                               bool is_64bpp,
                                                               uint32_t used_height,
                                                               bool resolution_scaled) {
  if (samples == xenos::MsaaSamples::k2X && !msaa_2x_supported_) {
    if (!msaa_2x_unsupported_logged_) {
      msaa_2x_unsupported_logged_ = true;
      REXGPU_WARN("Native Vulkan: this GPU has no 2x MSAA targets; 2x MSAA draws are skipped");
    }
    return nullptr;
  }
  return target_cache_->FindTarget(tile, pitch, samples, format, aspects, is_64bpp,
                                   ActiveEdramLayout().tile_count, presented_, used_height,
                                   resolution_scaled);
}

ColorImage* NativeCommandProcessor::FindTargetRaw(uint32_t tile, uint32_t pitch,
                                                  xenos::MsaaSamples samples, VkFormat format,
                                                  VkImageAspectFlags aspects, bool is_64bpp,
                                                  uint32_t used_height, bool resolution_scaled) {
  if (samples == xenos::MsaaSamples::k2X && !msaa_2x_supported_) {
    if (!msaa_2x_unsupported_logged_) {
      msaa_2x_unsupported_logged_ = true;
      REXGPU_WARN("Native Vulkan: this GPU has no 2x MSAA targets; 2x MSAA draws are skipped");
    }
    return nullptr;
  }
  return target_cache_->FindTargetRaw(tile, pitch, samples, format, aspects, is_64bpp,
                                      ActiveEdramLayout().tile_count, presented_, used_height,
                                      resolution_scaled);
}

void NativeCommandProcessor::ReleaseTextureOps(std::vector<DrawTextureOp>& ops) {
  if (vulkan_device_) {
    for (auto& op : ops) {
      ReleaseDrawTextureOp(*vulkan_device_, vma_allocator_, depth_resolve_.get(), op);
    }
  }
  ops.clear();
}

void NativeCommandProcessor::QueueReplayDraw(const DrawInput& input,
                                             std::span<const uint32_t> indices,
                                             const Shader::Translation& vertex,
                                             const Shader::Translation* pixel, uint32_t rt_index,
                                             const std::shared_ptr<ColorImage>& image) {
  KeepAliveImage(image);
  QueuedDraw draw{};
  if (image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) {
    draw.depth = image.get();
  } else {
    draw.colors[rt_index] = image.get();
    draw.color_count = rt_index + 1;
    if (input.edram_depth_clear_color) {
      // A replayed EDRAM depth clear of a float target renders into its integer
      // view, or into the target's own view when it was created without one.
      const VkImageView color_view = image->GetColorAttachmentView(input.color_formats[rt_index]);
      if (color_view == VK_NULL_HANDLE) {
        return;
      }
      if (color_view != image->view()) {
        draw.color_views[rt_index] = color_view;
      }
    }
  }
  const IndexBinding index_binding{true, VK_NULL_HANDLE, 0, VK_INDEX_TYPE_UINT32,
                                   uint32_t(indices.size())};
  draw.pass_index = AddPendingPass(input, index_binding, indices, vertex, pixel);
  if (draw.pass_index != SIZE_MAX) {
    if (draw.colors != last_run_colors_ || draw.depth != last_run_depth_) {
      ClearCurrentRunVertexReadPages();
      last_run_colors_ = draw.colors;
      last_run_depth_ = draw.depth;
    }
    pending_.emplace_back(std::move(draw));
    ChunkQueuedDraw();
  }
}

void NativeCommandProcessor::ChunkQueuedDraw() {
  if (!REXCVAR_GET(native_threaded_recording) || draw_recorder_failed_) {
    CloseDrawChunk();
    return;
  }
  if (!draw_recorder_) {
    auto recorder = std::make_unique<DrawRecorder>(*vulkan_device_);
    if (!cmd_execute_commands_ || !recorder->Initialize()) {
      draw_recorder_failed_ = true;
      REXGPU_WARN("Native Vulkan: no recording thread; draws are recorded at the swap");
      return;
    }
    draw_recorder_ = std::move(recorder);
  }
  const size_t command = pending_.size() - 1;
  const auto& draw = std::get<QueuedDraw>(pending_[command]);
  // A memexport draw has a render pass of its own, and the few replayed clears that render into
  // another view of an image have attachment formats the image does not tell.
  const bool eligible =
      !draw.memexport &&
      std::ranges::all_of(draw.color_views, [](VkImageView view) { return view == VK_NULL_HANDLE; });
  // The same rule RecordPending makes its runs by.
  bool continues = eligible && draw_chunker_.CanContinue(draw.pass_index) &&
                   draw.colors == chunk_target_.colors && draw.depth == chunk_target_.depth;
  for (size_t i = chunk_last_command_ + 1; continues && i < command; ++i) {
    const auto* upload = std::get_if<QueuedBufferUpload>(&pending_[i]);
    continues = upload ? upload->hoist_safe : std::holds_alternative<QueuedIndexUpload>(pending_[i]);
  }
  if (continues) {
    chunk_last_command_ = command;
    if (const auto chunk = draw_chunker_.Continue()) {
      draw_recorder_->Push(*chunk, chunk_target_, &pending_passes_[chunk->first]);
    }
    return;
  }
  CloseDrawChunk();
  if (!eligible) {
    return;
  }
  chunk_last_command_ = command;
  chunk_target_ = {draw.colors, draw.depth, draw.color_count, {UINT32_MAX, UINT32_MAX}};
  const auto take_extent = [this](const ColorImage* image) {
    if (image) {
      chunk_target_.extent.width = std::min(chunk_target_.extent.width, image->extent().width);
      chunk_target_.extent.height = std::min(chunk_target_.extent.height, image->extent().height);
    }
  };
  for (uint32_t i = 0; i < draw.color_count; ++i) {
    take_extent(draw.colors[i]);
  }
  take_extent(draw.depth);
  if (chunk_target_.extent.width == UINT32_MAX) {
    return;
  }
  draw_chunker_.Begin(draw.pass_index);
}

void NativeCommandProcessor::CloseDrawChunk() {
  if (const auto chunk = draw_chunker_.Close()) {
    draw_recorder_->Push(*chunk, chunk_target_, &pending_passes_[chunk->first]);
  }
}

std::pair<size_t, size_t> NativeCommandProcessor::FindRecordedChunks(
    std::span<const FrameCommand> commands, const QueuedDraw& draw) {
  if (!draw_recorder_ || draw.memexport) {
    return {};
  }
  const size_t count = CountRunChunks(
      [this](size_t i) -> const DrawChunk& { return draw_recorder_->job(i).chunk; },
      draw_recorder_->job_count(), recorded_chunk_cursor_, draw.pass_index, commands.size());
  if (!count) {
    // Too short a run, or its chunks are not exactly it: they are skipped by the next run.
    if (recorded_chunk_cursor_ < draw_recorder_->job_count() &&
        draw_recorder_->job(recorded_chunk_cursor_).chunk.first < draw.pass_index + commands.size()) {
      ++stats_.threaded_fallbacks;
    }
    return {};
  }
  const size_t begin = recorded_chunk_cursor_;
  recorded_chunk_cursor_ += count;
  bool usable = true;
  for (size_t i = begin; i < begin + count; ++i) {
    const auto& job = draw_recorder_->job(i);
    if (!job.done.load(std::memory_order_acquire)) {
      const auto wait_start = std::chrono::steady_clock::now();
      draw_recorder_->Wait(job);
      stats_.threaded_wait_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                              std::chrono::steady_clock::now() - wait_start)
                                              .count());
    }
    // The same images, so the same formats, sample count and extent.
    usable &= job.complete && job.target.colors == draw.colors && job.target.depth == draw.depth &&
              job.target.color_count == draw.color_count;
  }
  if (!usable) {
    ++stats_.threaded_fallbacks;
    return {};
  }
  return {begin, begin + count};
}

void NativeCommandProcessor::DiscardRecordedChunks() {
  // Nothing is handed over any more: what the open run holds is dropped with the rest.
  draw_chunker_ = {};
  chunk_last_command_ = 0;
  recorded_chunk_cursor_ = 0;
  if (draw_recorder_) {
    draw_recorder_->Discard();
  }
}

KeptDrawTextures* NativeCommandProcessor::FindKeptTextures(const SpirvShader& vs,
                                                           const SpirvShader* ps, bool& hit) {
  hit = false;
  uint32_t fetch_mask = 0;
  for (const SpirvShader* shader : {&vs, ps}) {
    if (!shader) {
      continue;
    }
    for (const auto& binding : shader->GetTextureBindingsAfterTranslation()) {
      fetch_mask |= UINT32_C(1) << binding.fetch_constant;
    }
    for (const auto& binding : shader->GetSamplerBindingsAfterTranslation()) {
      fetch_mask |= UINT32_C(1) << binding.fetch_constant;
    }
  }
  if (uint32_t(std::popcount(fetch_mask)) > KeptDrawTextures::kMaxFetchConstants) {
    return nullptr;
  }
  const uint32_t* const constants = &register_file_->values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0];
  uint64_t hash = (uint64_t(uintptr_t(&vs)) >> 4) * 0x9E3779B97F4A7C15ull;
  hash ^= (uint64_t(uintptr_t(ps)) >> 4) * 0xBF58476D1CE4E5B9ull;
  for (uint32_t bits = fetch_mask; bits; bits &= bits - 1) {
    std::array<uint64_t, 3> parts;
    std::memcpy(parts.data(), constants + std::countr_zero(bits) * 6, sizeof(parts));
    for (const uint64_t part : parts) {
      hash = std::rotl(hash ^ part, 29) * 0x94D049BB133111EBull;
    }
  }
  if (kept_textures_.empty()) {
    kept_textures_.resize(kKeptTextureEntries);
  }
  auto& kept = kept_textures_[size_t(hash ^ (hash >> 32)) & (kKeptTextureEntries - 1)];
  const uint32_t sampler_settings = (uint32_t(REXCVAR_GET(anisotropic_override)) << 1) |
                                    (REXCVAR_GET(non_seamless_cube_map) ? 1u : 0u);
  hit = kept.binding_version == texture_cache_->binding_version() &&
        kept.submission == clock_.next && kept.vertex == &vs && kept.pixel == ps &&
        kept.fetch_mask == fetch_mask && kept.sampler_settings == sampler_settings;
  uint32_t used = 0;
  for (uint32_t bits = fetch_mask; hit && bits; bits &= bits - 1, ++used) {
    hit = std::memcmp(&kept.fetch[used * 6], constants + std::countr_zero(bits) * 6,
                      6 * sizeof(uint32_t)) == 0;
  }
  if (hit) {
    return &kept;
  }
  kept.binding_version = 0;
  kept.submission = clock_.next;
  kept.vertex = &vs;
  kept.pixel = ps;
  kept.sampler_settings = sampler_settings;
  kept.fetch_mask = fetch_mask;
  used = 0;
  for (uint32_t bits = fetch_mask; bits; bits &= bits - 1, ++used) {
    std::memcpy(&kept.fetch[used * 6], constants + std::countr_zero(bits) * 6,
                6 * sizeof(uint32_t));
  }
  return &kept;
}

void NativeCommandProcessor::KeepDrawTextures(KeptDrawTextures& kept, const DrawInput& input,
                                              const DrawPass& pass) {
  const auto ops = std::span(pending_texture_ops_)
                       .subspan(pass.first_texture_op(), pass.texture_op_count());
  if (!std::ranges::all_of(ops, IsSampledResolveOp)) {
    // Something is uploaded for this draw; the next one finds it done.
    return;
  }
  kept.ops.assign(ops.begin(), ops.end());
  kept.binding_counts = {uint32_t(input.vertex_texture_bindings.size()),
                         uint32_t(input.vertex_samplers.size()),
                         uint32_t(input.texture_bindings.size()), uint32_t(input.samplers.size())};
  kept.textures_resolution_scaled = input.system.textures_resolution_scaled;
  std::ranges::copy(input.system.texture_swizzled_signs, kept.texture_swizzled_signs.begin());
  std::ranges::copy(input.system.texture_swizzles, kept.texture_swizzles.begin());
  kept.sets = {pass.descriptor_set(2), pass.descriptor_set(3)};
  // The version as it is now: reading the textures may have evicted others.
  kept.binding_version = texture_cache_->binding_version();
}

void NativeCommandProcessor::CheckKeptTextures(const KeptDrawTextures& kept,
                                               const DrawInput& input, const DrawPass& pass) {
  const std::array<uint32_t, 4> counts{
      uint32_t(input.vertex_texture_bindings.size()), uint32_t(input.vertex_samplers.size()),
      uint32_t(input.texture_bindings.size()), uint32_t(input.samplers.size())};
  const auto ops = std::span(pending_texture_ops_)
                       .subspan(pass.first_texture_op(), pass.texture_op_count());
  CheckKeptState(kept.binding_counts == counts, "texture binding counts");
  CheckKeptState(kept.sets[0] == pass.descriptor_set(2) && kept.sets[1] == pass.descriptor_set(3),
                 "texture descriptor sets");
  CheckKeptState(
      kept.textures_resolution_scaled == input.system.textures_resolution_scaled &&
          std::ranges::equal(kept.texture_swizzled_signs, input.system.texture_swizzled_signs) &&
          std::ranges::equal(kept.texture_swizzles, input.system.texture_swizzles),
      "texture system constants");
  CheckKeptState(std::ranges::equal(kept.ops, ops, {}, &DrawTextureOp::resolved,
                                    &DrawTextureOp::resolved) &&
                     std::ranges::all_of(ops, IsSampledResolveOp),
                 "sampled resolves");
}

size_t NativeCommandProcessor::AddPendingPass(const DrawInput& input,
                                              const IndexBinding& index_binding,
                                              std::span<const uint32_t> inline_indices,
                                              const Shader::Translation& vertex,
                                              const Shader::Translation* pixel,
                                              VkBuffer shared_vertex_buffer,
                                              const PreuploadedConstants* preuploaded_constants,
                                              const KeptDrawTextures* kept_textures,
                                              DrawSectionTimer* section) {
  if (draw_recorder_ && pending_passes_.size() == pending_passes_.capacity()) {
    // Growing moves the passes the recording thread reads. Only the first frames do that: the
    // frame slots hand their vectors on.
    draw_recorder_->WaitIdle();
  }
  auto& pass = pending_passes_.emplace_back(*vulkan_device_, vma_allocator_);
  const uint32_t shared_count = uint32_t(1) << translator_->GetSharedMemoryStorageBufferCountLog2();
  const size_t pipeline_count = pipelines_.size();
  pipelines_.SetWide(REXCVAR_GET(native_fast_pipeline_lookup));
  if (!pass.Initialize(input, index_binding, inline_indices, vertex, pixel, shared_count,
                       pipeline_cache_, pipelines_, draw_bindings_, *draw_uploads_, clock_.next,
                       clock_.retired, guest_frame_count() + 1,
                       DrawBindings::kPendingTextureSetSlot, shared_vertex_buffer,
                       pipeline_creation_.get(), &pipeline_cache_mutex_, preuploaded_constants,
                       depth_resolve_.get(), &pending_texture_ops_, kept_textures, section)) {
    pending_passes_.pop_back();
    return SIZE_MAX;
  }
  pending_passes_own_resources_ |= pass.has_owned_resources();
  // The clears of aliased EDRAM have a fragment shader of the renderer's own and are few.
  if (pipelines_.size() != pipeline_count && !input.edram_depth_clear_color) {
    StorePipeline(pass.pending_pipeline()->key, input, vertex, pixel);
  }
  return pending_passes_.size() - 1;
}

bool NativeCommandProcessor::IssueCopy() {
  if (!FlushPendingIfFull()) {
    return false;
  }
  const auto& regs = *register_file_;
  const auto surface_info = regs.Get<reg::RB_SURFACE_INFO>();
  const bool copy_native_1x = IsDrawScaleNativeForPitch(
      surface_info.surface_pitch, surface_info.msaa_samples,
      REXCVAR_GET(draw_resolution_scale_threshold), draw_resolution_scale_x_,
      draw_resolution_scale_y_);
  const uint32_t sx = copy_native_1x ? 1u : draw_resolution_scale_x_;
  const uint32_t sy = copy_native_1x ? 1u : draw_resolution_scale_y_;
  const bool copy_scaled =
      !copy_native_1x && (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1);
  const EdramLayout layout = ActiveEdramLayout();
  // For a report: left out for the `why` of the moment, unless the copy is queued.
  CopyAttempt attempt(copy_steps_, CopyStep::kPictureToMemory, CopySkip::kKind);
  draw_util::ResolveInfo copy;
  if (!draw_util::GetResolveInfo(regs, *memory_, sx, sy, false, false, layout, copy)) {
    return false;
  }
  if (!copy.coordinate_info.width_div_8 || !copy.height_div_8) {
    attempt.Nothing();
    return true;
  }
  std::optional<QueuedTargetClear> depth_clear;
  bool depth_clear_failed = false;
  if (copy.IsClearingDepth()) {
    const auto depth_format = xenos::DepthRenderTargetFormat(copy.depth_edram_info.format);
    auto depth = FindTarget(copy.depth_original_base, surface_info.surface_pitch,
                            surface_info.msaa_samples, target_cache_->GetDepthFormat(depth_format),
                            VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, false, 0,
                            copy_scaled);
    const auto rect =
        depth ? GetResolveRectangle(copy, layout, depth->extent().width, depth->extent().height,
                                    true, sx, sy)
              : std::nullopt;
    depth_clear_failed = !rect;
    if (rect) {
    // Claims the cleared rows (a hit now, so only the ownership is updated).
    FindTarget(copy.depth_original_base, surface_info.surface_pitch, surface_info.msaa_samples,
               target_cache_->GetDepthFormat(depth_format),
               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, false,
               (rect->y + rect->height + sy - 1) / sy, copy_scaled);
    VkClearValue depth_clear_value{};
    depth_clear_value.depthStencil = GetEdramDepthClearValue(depth_format, copy.rb_depth_clear);
    depth_clear = QueuedTargetClear{
        std::move(depth),
        {{int32_t(rect->x), int32_t(rect->y)}, {rect->width, rect->height}},
        depth_clear_value,
        true};
    }
  }
  const VkFormat color_format =
      ColorTargetFormat(xenos::ColorRenderTargetFormat(copy.color_edram_info.format));
  const bool color_is_64bpp =
      xenos::IsColorRenderTargetFormat64bpp(
          xenos::ColorRenderTargetFormat(copy.color_edram_info.format));
  const uint32_t clear_pitch_tiles =
      xenos::GetSurfacePitchTiles(surface_info.surface_pitch, surface_info.msaa_samples, false);
  const uint32_t color_clear_pitch_tiles = xenos::GetSurfacePitchTiles(
      surface_info.surface_pitch, surface_info.msaa_samples, color_is_64bpp);
  // A newer clear or copy of these tiles supersedes the fast clears waiting to be replayed
  // into aliasing targets.
  auto erase_fast_clears = [&](bool depth_tiles, bool color_tiles) {
    if (!clear_pitch_tiles) {
      return;
    }
    if (depth_tiles) {
      target_cache_->pending_fast_clears().erase({copy.depth_original_base, clear_pitch_tiles});
    }
    if (color_tiles) {
      target_cache_->pending_fast_clears().erase({copy.color_original_base, clear_pitch_tiles});
      if (color_clear_pitch_tiles) {
        target_cache_->ErasePendingColorFastClears(copy.color_original_base,
                                                   color_clear_pitch_tiles);
      }
    }
  };
  // The guest clears EDRAM even when the copy cannot be done here; without the clears the next
  // frame would draw over stale contents. The color clear normally travels in QueuedResolve.
  auto fail_keeping_clears = [&]() {
    if (depth_clear) {
      pending_.emplace_back(std::move(*depth_clear));
      depth_clear.reset();
      erase_fast_clears(true, false);
    }
    if (copy.IsClearingColor() && color_format != VK_FORMAT_UNDEFINED) {
      auto color = FindTarget(copy.color_original_base, surface_info.surface_pitch,
                              surface_info.msaa_samples, color_format, VK_IMAGE_ASPECT_COLOR_BIT,
                              color_is_64bpp, 0, copy_scaled);
      if (color) {
        const auto color_extent = color->extent();
        const auto rect = GetResolveRectangle(copy, layout, color_extent.width,
                                              color_extent.height, false, sx, sy);
        if (rect) {
          FindTarget(copy.color_original_base, surface_info.surface_pitch,
                     surface_info.msaa_samples, color_format, VK_IMAGE_ASPECT_COLOR_BIT,
                     color_is_64bpp, (rect->y + rect->height + sy - 1) / sy, copy_scaled);
          VkClearValue color_clear_value{};
          color_clear_value.color =
              UnpackEdramClearColor(color_format, copy.rb_color_clear, copy.rb_color_clear_lo);
          pending_.emplace_back(QueuedTargetClear{
              std::move(color),
              {{int32_t(rect->x), int32_t(rect->y)}, {rect->width, rect->height}},
              color_clear_value,
              false});
          erase_fast_clears(false, true);
        }
      }
    }
    return false;
  };
  if (depth_clear_failed) {
    attempt.why = CopySkip::kFailed;
    return fail_keeping_clears();
  }
  const auto samples = surface_info.msaa_samples;
  const auto selection = copy.copy_dest_coordinate_info.copy_sample_select;
  const bool average_selection =
      (samples == xenos::MsaaSamples::k2X && selection == xenos::CopySampleSelect::k01) ||
      (samples == xenos::MsaaSamples::k4X && selection == xenos::CopySampleSelect::k0123);
  const bool average_all = cmd_resolve_image_ && average_selection;
  const bool depth = copy.IsCopyingDepth();
  const bool single_sample = !depth && samples != xenos::MsaaSamples::k1X &&
                             xenos::IsSingleCopySampleSelected(selection);
  // Slices of an array destination are layers of one cached resolve image.
  constexpr uint32_t kResolveArrayLayers = 8;
  const bool dest_array = copy.copy_dest_info.copy_dest_array != 0;
  const int32_t exp_bias = depth ? 0 : copy.copy_dest_info.copy_dest_exp_bias;
  // The compute resolve picks one sample or averages them, and applies the exp
  // bias and the destination layer.
  const bool compute_resolve =
      !depth && color_format != VK_FORMAT_UNDEFINED &&
      (single_sample || exp_bias != 0 || dest_array) &&
      (samples == xenos::MsaaSamples::k1X || single_sample || average_selection);
  const VkFormat output_format =
      depth ? VK_FORMAT_R32_SFLOAT : CopyColorFormat(copy.copy_dest_info.copy_dest_format);
  const uint32_t resolve_address = regs[XE_GPU_REG_RB_COPY_DEST_BASE];
  const bool format_convert =
      !depth &&
      IsResolveFormatConvertSupported(copy, samples,
                                      xenos::ColorRenderTargetFormat(copy.color_edram_info.format),
                                      copy.copy_dest_info.copy_dest_format) &&
      (output_format == VK_FORMAT_R8_UNORM ? r8_resolve_blit_ : rg8_resolve_blit_);
  if ((!depth &&
       ((samples != xenos::MsaaSamples::k1X && !average_all && !compute_resolve) ||
        color_format == VK_FORMAT_UNDEFINED ||
        (color_format != output_format && (!format_convert || compute_resolve)) ||
        ((exp_bias != 0 || dest_array) && !compute_resolve))) ||
      (depth && dest_array) || !IsPhysicalRange(resolve_address, 1) ||
      copy.copy_dest_extent_start < resolve_address ||
      !IsPhysicalRange(copy.copy_dest_extent_start, copy.copy_dest_extent_length)) {
    return fail_keeping_clears();
  }
  const auto depth_format = xenos::DepthRenderTargetFormat(copy.depth_edram_info.format);
  auto source = depth ? FindTarget(copy.depth_original_base, surface_info.surface_pitch, samples,
                                   target_cache_->GetDepthFormat(depth_format),
                                   VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, false,
                                   0, copy_scaled)
                      : FindTarget(copy.color_original_base, surface_info.surface_pitch, samples,
                                   color_format, VK_IMAGE_ASPECT_COLOR_BIT, color_is_64bpp, 0,
                                   copy_scaled);
  if (!source) {
    attempt.why = CopySkip::kFailed;
    return fail_keeping_clears();
  }
  const auto source_extent = source->extent();
  const auto rect =
      GetResolveRectangle(copy, layout, source_extent.width, source_extent.height, depth, sx, sy);
  if (!rect) {
    return fail_keeping_clears();
  }
  erase_fast_clears(copy.IsClearingDepth() || depth, copy.IsClearingColor() || !depth);
  // Claims the resolved rows (a hit now, so only the ownership is updated).
  const uint32_t resolve_height = (rect->y + rect->height + sy - 1) / sy;
  if (depth) {
    FindTarget(copy.depth_original_base, surface_info.surface_pitch, samples,
               target_cache_->GetDepthFormat(depth_format),
               VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, false, resolve_height,
               copy_scaled);
  } else {
    FindTarget(copy.color_original_base, surface_info.surface_pitch, samples, color_format,
               VK_IMAGE_ASPECT_COLOR_BIT, color_is_64bpp, resolve_height, copy_scaled);
  }
  const VkExtent2D extent{rect->width, rect->height};

  const uint32_t dest_info = copy.copy_dest_info.value;
  const auto dest_pitch_reg = regs.Get<reg::RB_COPY_DEST_PITCH>();
  const uint32_t dest_pitch = dest_pitch_reg.value;
  const uint32_t guest_width =
      uint32_t(copy.coordinate_info.width_div_8) << xenos::kResolveAlignmentPixelsLog2;
  const uint32_t guest_height = copy.height_div_8 << xenos::kResolveAlignmentPixelsLog2;
  const VkExtent2D target_extent = GetResolveDestinationExtent(
      guest_width, guest_height, dest_pitch_reg.copy_dest_pitch, dest_pitch_reg.copy_dest_height,
      sx, sy);
  bool tiled_destination =
      target_extent.width != extent.width || target_extent.height != extent.height;
  const bool has_offset = copy.copy_dest_x || copy.copy_dest_y;
  auto existing = resolved_images().find(resolve_address);
  std::shared_ptr<ColorImage> destination;
  VkOffset2D destination_offset{};
  uint32_t dest_resolve_address = resolve_address;
  uint32_t dest_pitch_to_store = dest_pitch;
  const uint32_t dest_layers = dest_array ? kResolveArrayLayers : 1;
  const bool need_storage = depth || compute_resolve;
  if (existing != resolved_images().end() && existing->second.image->format() == output_format &&
      existing->second.image->array_layers() == dest_layers &&
      existing->second.resolution_scaled == copy_scaled &&
      (!need_storage || existing->second.image->storage_enabled())) {
    const auto existing_extent = existing->second.image->extent();
    if (!has_offset && existing_extent.width == target_extent.width &&
        existing_extent.height == target_extent.height) {
      destination = existing->second.image;
    } else if (has_offset && existing->second.dest_info == dest_info &&
               reg::RB_COPY_DEST_PITCH{existing->second.dest_pitch}.copy_dest_pitch ==
                   dest_pitch_reg.copy_dest_pitch) {
      const auto placed =
          GetCachedResolveRectangle(copy, existing_extent.width, existing_extent.height, sx, sy);
      if (placed) {
        destination = existing->second.image;
        destination_offset = {int32_t(placed->x), int32_t(placed->y)};
        dest_pitch_to_store = existing->second.dest_pitch;
        tiled_destination |= existing->second.tiled_destination;
      }
    }
  }
  if (!destination && dest_pitch_reg.copy_dest_pitch != 0 && !dest_array) {
    const uint32_t bpp_log2 = GetResolveBytesPerBlockLog2(output_format);
    uint64_t best_version = 0;
    for (const auto& [base_addr, entry] : resolved_images()) {
      if (!entry.tiled_destination || base_addr >= resolve_address ||
          entry.last_use_submission + 4 < clock_.next ||
          entry.image->format() != output_format || entry.dest_info != dest_info ||
          entry.resolution_scaled != copy_scaled ||
          (need_storage && !entry.image->storage_enabled()) ||
          reg::RB_COPY_DEST_PITCH{entry.dest_pitch}.copy_dest_pitch !=
              dest_pitch_reg.copy_dest_pitch) {
        continue;
      }
      uint32_t tile_x = 0;
      uint32_t tile_y = 0;
      const uint32_t delta = resolve_address - base_addr;
      if (!TryGetTiledResolveOffset2D(delta, dest_pitch_reg.copy_dest_pitch, bpp_log2,
                                      tile_x, tile_y)) {
        continue;
      }
      if (texture_util::GetTiledOffset2D(int32_t(tile_x), int32_t(tile_y),
                                         dest_pitch_reg.copy_dest_pitch, bpp_log2) !=
          int32_t(delta)) {
        continue;
      }
      const uint64_t dest_x = uint64_t(tile_x + copy.copy_dest_x) * sx;
      const uint64_t dest_y = uint64_t(tile_y + copy.copy_dest_y) * sy;
      const auto entry_extent = entry.image->extent();
      if (dest_x > entry_extent.width || dest_y > entry_extent.height ||
          extent.width > entry_extent.width - dest_x ||
          extent.height > entry_extent.height - dest_y) {
        continue;
      }
      if (!destination || entry.version > best_version) {
        destination = entry.image;
        destination_offset = {int32_t(dest_x), int32_t(dest_y)};
        dest_resolve_address = base_addr;
        dest_pitch_to_store = entry.dest_pitch;
        tiled_destination = true;
        best_version = entry.version;
      }
    }
  }
  if (!destination) {
    if (has_offset) {
      // A sub-rectangle that cannot be placed in an existing resolve would need
      // guest writeback, which this path does not provide.
      return fail_keeping_clears();
    }
    if (existing == resolved_images().end() && resolved_images().size() >= NativeTextureCache::kMaxResolvedImages) {
      // Drop the least recently used resolve whose GPU work has completed. Only
      // retired submissions are eligible, and the presented image is kept; the
      // shared owners in pending and in-flight commands keep surviving images alive.
      const auto victim = SelectRetiredEviction(resolved_images(), clock_.retired + 1,
                                                [this](uint32_t address, const CachedImage& entry) {
                                                  return entry.image != presented_ &&
                                                         address != presented_resolve_address();
                                                });
      if (!victim) {
        attempt.why = CopySkip::kNoRoom;
        return fail_keeping_clears();
      }
      const auto victim_it = resolved_images().find(*victim);
      if (victim_it != resolved_images().end()) {
        texture_cache_->InvalidateResolvedFetchEntry(&victim_it->second);
      }
      resolved_images().erase(*victim);
      texture_cache_->PruneResolvedDependents();
      texture_cache_->RebuildCachedTexturePages();
    }
    destination = texture_cache_->AcquireResolveImage(target_extent, output_format, dest_layers,
                                                      need_storage);
    if (!destination || (need_storage && !destination->storage_enabled())) {
      attempt.why = CopySkip::kNoRoom;
      // Storage usage is dropped for formats without storage support, and the depth and compute
      // resolves write the destination as a storage image.
      return fail_keeping_clears();
    }
  }
  const size_t depth_descriptor = depth ? depth_resolve_->Allocate() : SIZE_MAX;
  const size_t color_descriptor = compute_resolve ? color_resolve_->Allocate() : SIZE_MAX;
  if ((depth && depth_descriptor == SIZE_MAX) || (compute_resolve && color_descriptor == SIZE_MAX)) {
    if (depth_descriptor != SIZE_MAX) {
      depth_resolve_->Free(depth_descriptor);
    }
    if (color_descriptor != SIZE_MAX) {
      color_resolve_->Free(color_descriptor);
    }
    attempt.why = CopySkip::kNoRoom;
    return fail_keeping_clears();
  }
  texture_cache_->InvalidateTextures(copy.copy_dest_extent_start, copy.copy_dest_extent_length);
  bool erased_other_resolved = false;
  for (auto it = resolved_images().begin(); it != resolved_images().end();) {
    if (it->first != dest_resolve_address &&
        RangesOverlap(copy.copy_dest_extent_start, copy.copy_dest_extent_length,
                      it->second.guest_start, it->second.guest_length)) {
      if (presented_resolve_address() && *presented_resolve_address() == it->first) {
        presented_resolve_address().reset();
      }
      texture_cache_->InvalidateResolvedFetchEntry(&it->second);
      it = resolved_images().erase(it);
      erased_other_resolved = true;
    } else {
      ++it;
    }
  }
  uint32_t guest_start = copy.copy_dest_extent_start;
  uint32_t guest_end = copy.copy_dest_extent_start + copy.copy_dest_extent_length;
  auto prev = resolved_images().find(dest_resolve_address);
  if (prev != resolved_images().end() && prev->second.image == destination &&
      prev->second.guest_length) {
    guest_start = std::min(guest_start, prev->second.guest_start);
    guest_end = std::max(guest_end, prev->second.guest_start + prev->second.guest_length);
  }
  const bool same_resolve_slot =
      !erased_other_resolved && prev != resolved_images().end() &&
      prev->second.image == destination && prev->second.dest_info == dest_info &&
      prev->second.dest_pitch == dest_pitch_to_store &&
      prev->second.resolution_scaled == copy_scaled && prev->second.is_depth == depth &&
      prev->second.depth_format == depth_format &&
      prev->second.tiled_destination == tiled_destination;
  const uint32_t guest_length = guest_end - guest_start;
  const bool rgba8_readback_eligible =
      !depth && output_format == ColorImage::kFormat &&
      copy.copy_dest_info.copy_dest_format == xenos::ColorFormat::k_8_8_8_8 &&
      copy.copy_dest_info.copy_dest_number ==
          xenos::SurfaceNumberFormat::kUnsignedRepeatingFraction &&
      !copy.copy_dest_info.copy_dest_swap && !dest_array &&
      uint32_t(copy.copy_dest_info.copy_dest_endian) <= 3;
  // A depth resolve the CPU reads: read back from its R32_SFLOAT image as the guest's depth words
  // (ReadBackResolve). Spyro's Adventure picks the tiles the sun lights from one (without it the
  // shadow edges come out wrong, as on the Xenos backends without readback).
  const bool depth_readback_eligible = depth && output_format == VK_FORMAT_R32_SFLOAT &&
                                       !dest_array &&
                                       uint32_t(copy.copy_dest_info.copy_dest_endian) <= 3;
  const uint32_t copy_dest_pitch = regs.Get<reg::RB_COPY_DEST_PITCH>().copy_dest_pitch;
  // In the destination image's coordinates, which the deferred readback uses with the entry's
  // address: a resolve continuing a tiled destination starts at that destination's tile offset.
  const ResolveRectangle guest_rect{
      uint32_t(destination_offset.x) / sx, uint32_t(destination_offset.y) / sy,
      uint32_t(copy.coordinate_info.width_div_8) << xenos::kResolveAlignmentPixelsLog2,
      copy.height_div_8 << xenos::kResolveAlignmentPixelsLog2};
  CachedResolve resolve_entry{{destination, clock_.next},
                              dest_info,
                              dest_pitch_to_store,
                              next_resolve_version_++,
                              tiled_destination,
                              guest_start,
                              guest_length,
                              guest_rect,
                              copy_dest_pitch,
                              copy.copy_dest_info.copy_dest_endian,
                              rgba8_readback_eligible,
                              copy_scaled,
                              depth,
                              depth_format};
  if (!same_resolve_slot) {
    if (prev != resolved_images().end()) {
      texture_cache_->InvalidateResolvedFetchEntry(&prev->second);
    }
    texture_cache_->InvalidateResolvedFetchEntries(guest_start, guest_length);
  }
  auto& published = resolved_images()
                        .insert_or_assign(dest_resolve_address, std::move(resolve_entry))
                        .first->second;
  if (same_resolve_slot) {
    // A resolve re-published in place keeps its slot but bumps its version, so
    // dependent cube and crop fast slots must re-upload from the new texels.
    texture_cache_->NotifyResolveUpdated(&published, guest_start, guest_length);
  }
  {
    // Write callbacks run under the global critical region. Publishing the resolved pages,
    // numbering the resolve and arming the watch under it orders every guest write before or
    // after the resolve: earlier writes (even ones widened over these pages before they were
    // published) must not erase it, later ones must.
    auto global_lock = rex::thread::global_critical_region::AcquireDirect();
    if (erased_other_resolved) {
      texture_cache_->PruneResolvedDependents();
      texture_cache_->RebuildCachedTexturePages();
    } else {
      texture_cache_->MarkCachedPages(guest_start, guest_length);
    }
    published.arm_seq = invalidation_seq_.load(std::memory_order_acquire);
    WatchPhysicalRange(copy.copy_dest_extent_start, copy.copy_dest_extent_length);
  }
  const size_t resolve_index = pending_.size();
  const uint32_t depth_sample = depth ? GetResolveSampleIndex(samples, selection) : 0;
  pending_.emplace_back(
      QueuedResolve{std::move(source),
                    std::move(destination),
                    {int32_t(rect->x), int32_t(rect->y)},
                    destination_offset,
                    extent,
                    copy.IsClearingColor(),
                    UnpackEdramClearColor(color_format, copy.rb_color_clear, copy.rb_color_clear_lo),
                    depth_descriptor,
                    depth_sample,
                    depth_format == xenos::DepthRenderTargetFormat::kD24FS8 ? 2.0f : 1.0f,
                    color_descriptor,
                    single_sample ? int32_t(GetResolveSampleIndex(samples, selection))
                    : average_selection ? -1
                                        : 0,
                    format_convert,
                    std::ldexp(1.0f, exp_bias),
                    dest_array ? copy.copy_dest_info.copy_dest_slice : 0u});
  attempt.Done(copy.copy_dest_extent_length);
  ResetCurrentRunVertexReads();
  // "full": every eligible resolve, read back at once (waiting for the GPU). "fast" and "some": only
  // the ones readback_resolve_addresses lists, the few a game's CPU reads, without waiting: the copy
  // goes into the command stream and a later resolve to the address writes it to guest memory, a
  // frame late like the Xenos backends' "fast" (waiting at each cost Spyro's Adventure 145 -> 34
  // FPS). Without a list, "fast" and "some" read nothing back.
  // A depth clear that comes with the resolve goes in after the readback: its stencil copy reads
  // the source the resolve read, not the cleared one.
  bool result = true;
  const ReadbackResolveMode readback_mode = GetReadbackResolveMode(false);
  const bool listed = (readback_mode == ReadbackResolveMode::kFast ||
                       readback_mode == ReadbackResolveMode::kSome) &&
                      !REXCVAR_GET(readback_resolve_addresses).empty();
  const bool wanted =
      (readback_mode == ReadbackResolveMode::kFull || listed) &&
      IsResolveReadbackWanted(copy.copy_dest_extent_start, copy.copy_dest_extent_length);
  if (!wanted) {
    copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kSettings);
  }
  if (rgba8_readback_eligible || depth_readback_eligible) {
    // ReadBackResolvedMemory finds RGBA8 resolves by these notes; only the waiting readback
    // below already put the current pixels in guest memory.
    if (rgba8_readback_eligible && !(wanted && !listed)) {
      NoteResolvedRange(copy.copy_dest_extent_start, copy.copy_dest_extent_length, 32,
                        copy_scaled);
    }
    if (wanted) {
      const auto& resolve = std::get<QueuedResolve>(pending_[resolve_index]);
      if (listed) {
        result = QueueResolveReadback(copy, resolve_address, copy_dest_pitch, resolve, sx, sy,
                                      depth_readback_eligible,
                                      depth_format == xenos::DepthRenderTargetFormat::kD24FS8);
      } else {
        result = ReadBackResolve(copy, resolve_address, copy_dest_pitch, resolve.destination,
                                 resolve.destination_offset, resolve.extent, sx, sy,
                                 depth_readback_eligible,
                                 depth_format == xenos::DepthRenderTargetFormat::kD24FS8,
                                 resolve.source, resolve.source_offset);
      }
    }
  } else if (wanted) {
    copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kKind);
  }
  if (depth_clear) {
    pending_.emplace_back(std::move(*depth_clear));
  }
  return result;
}

bool NativeCommandProcessor::CaptureResolveImage(ColorImage& image, VkOffset2D src_offset,
                                                 VkExtent2D src_extent, uint32_t scale_x,
                                                 uint32_t scale_y,
                                                 std::vector<uint8_t>& pixels_out,
                                                 ColorImage* stencil_source,
                                                 VkOffset2D stencil_offset,
                                                 std::vector<uint8_t>* stencil_out) {
  ++stats_.resolve_captures;
  const bool scaled = scale_x > 1 || scale_y > 1;
  const VkExtent2D guest_extent{src_extent.width / scale_x, src_extent.height / scale_y};
  if (scaled && (!cmd_blit_image_ || !guest_extent.width || !guest_extent.height)) {
    return false;
  }
  std::optional<ColorImage> downsampled;
  if (scaled) {
    downsampled.emplace(*vulkan_device_, vma_allocator_);
    if (!downsampled->Initialize(guest_extent, image.format(), VK_SAMPLE_COUNT_1_BIT,
                                 VK_IMAGE_ASPECT_COLOR_BIT, 1, false)) {
      return false;
    }
  }
  auto readback = std::make_unique<ImageReadback>(*vulkan_device_);
  if (!readback->Initialize(scaled ? VkRect2D{{0, 0}, guest_extent}
                                   : VkRect2D{src_offset, src_extent})) {
    return false;
  }
  // The stencil at host resolution (no blit for stencil); the caller picks the guest pixels.
  std::unique_ptr<ImageReadback> stencil_readback;
  if (stencil_source && stencil_out && stencil_source->samples() == VK_SAMPLE_COUNT_1_BIT &&
      (stencil_source->aspects() & VK_IMAGE_ASPECT_STENCIL_BIT)) {
    stencil_readback = std::make_unique<ImageReadback>(*vulkan_device_);
    if (!stencil_readback->Initialize(VkRect2D{stencil_offset, src_extent}, 1,
                                      VK_IMAGE_ASPECT_STENCIL_BIT)) {
      stencil_readback.reset();
    }
  }
  if (!BeginCommands()) {
    return false;
  }
  RecordPending();
  image.Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  bool recorded = false;
  if (scaled) {
    downsampled->Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[0] = {src_offset.x, src_offset.y, 0};
    blit.srcOffsets[1] = {src_offset.x + int32_t(src_extent.width),
                          src_offset.y + int32_t(src_extent.height), 1};
    blit.dstOffsets[0] = {0, 0, 0};
    blit.dstOffsets[1] = {int32_t(guest_extent.width), int32_t(guest_extent.height), 1};
    cmd_blit_image_(command_buffer_, image.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    downsampled->image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                    image.format() == ColorImage::kFormat ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    downsampled->Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    recorded = readback->Record(command_buffer_, downsampled->image(), downsampled->extent());
  } else {
    recorded = readback->Record(command_buffer_, image.image(), image.extent());
  }
  if (stencil_readback) {
    // The draw passes set an attachment's layout themselves before rendering to it.
    stencil_source->Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    if (!stencil_readback->Record(command_buffer_, stencil_source->image(),
                                  stencil_source->extent())) {
      stencil_readback.reset();
    }
  }
  image.Transition(command_buffer_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kAllShaderReadStages,
                   VK_ACCESS_SHADER_READ_BIT);
  const uint32_t frame = current_frame_;
  const bool submitted = SubmitCommands();
  if (!submitted && !frames_[frame].submitted) {
    // AbandonRecording returned the command pool to the initial state, so the command buffer no
    // longer uses the readback or the image.
    return false;
  }
  if (!RetireAllSubmissions()) {
    // The copy may still use them, and the readback releases its buffer when destroyed.
    readback_retire_failed_ = true;
    AbandonRecording();
    return false;
  }
  const auto mapped = readback->Map(frames_[frame].fence);
  if (!recorded || mapped.empty()) {
    return false;
  }
  pixels_out.assign(mapped.begin(), mapped.end());
  if (stencil_out) {
    stencil_out->clear();
    if (stencil_readback) {
      const auto stencil = stencil_readback->Map(frames_[frame].fence);
      stencil_out->assign(stencil.begin(), stencil.end());
    }
  }
  return true;
}

uint64_t NativeCommandProcessor::PollCompletedSubmission() const {
  uint64_t completed = clock_.retired;
  if (!vulkan_device_) {
    return completed;
  }
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  for (const auto& frame : frames_) {
    if (frame.submitted && frame.submission > completed &&
        vk.vkGetFenceStatus(device, frame.fence) == VK_SUCCESS) {
      completed = frame.submission;
    }
  }
  return completed;
}

void NativeCommandProcessor::DestroyMemexportSlot(MemexportReadbackSlot& slot) {
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  if (slot.mapped && slot.memory != VK_NULL_HANDLE) {
    vk.vkUnmapMemory(device, slot.memory);
  }
  if (slot.buffer != VK_NULL_HANDLE) {
    vk.vkDestroyBuffer(device, slot.buffer, nullptr);
  }
  if (slot.memory != VK_NULL_HANDLE) {
    vk.vkFreeMemory(device, slot.memory, nullptr);
  }
  slot = {};
}

bool NativeCommandProcessor::CopyToGuest(uint32_t address, const uint8_t* bytes,
                                         uint32_t length) {
  if (!length || !IsPhysicalRange(address, length)) {
    return false;
  }
  const auto access =
      memory_->GetPhysicalHeap()->QueryRangeAccess(address, address + length - 1);
  if (access != memory::PageAccess::kReadWrite &&
      access != memory::PageAccess::kExecuteReadWrite) {
    return false;
  }
  std::memcpy(memory_->TranslatePhysical(address), bytes, length);
  return true;
}

void NativeCommandProcessor::MergeSegmentToGuest(const MemexportTracker::OwnedSegment& segment,
                                                 const uint8_t* gpu) {
  const auto guest = ReadPhysical(segment.start, segment.length);
  if (guest.size() == segment.length) {
    ForEachGuestWriteRun(guest.data(), segment.shadow.data(), segment.length,
                         [&](uint32_t offset, uint32_t length, bool cpu_written) {
                           if (!cpu_written) {
                             CopyToGuest(segment.start + offset, gpu + offset, length);
                           }
                         });
  }
  memexport_gpu_newer_.Erase(segment.start, segment.length);
}

void NativeCommandProcessor::DestroyMemexportReadbacks() {
  // The delayed resolve readbacks' slots too (commands still holding one keep it alive).
  if (resolve_converter_) {
    resolve_converter_->WaitIdle();
  }
  resolve_readbacks_.clear();
  if (!vulkan_device_) {
    memexport_readbacks_.clear();
    memexport_gpu_newer_.clear();
    return;
  }
  // Callers wait for all submissions first, so the newest output of every tracked byte is in
  // its slot: guest RAM gets it before the slots go.
  MakeGuestCurrent(0, kPhysicalMemorySize, false);
  memexport_gpu_newer_.clear();
  for (auto& [key, entry] : memexport_readbacks_) {
    for (auto& slot : entry.slots) {
      DestroyMemexportSlot(slot);
    }
  }
  memexport_readbacks_.clear();
}

bool NativeCommandProcessor::MakeGuestCurrent(uint32_t address, uint32_t length, bool wait) {
  if (memexport_gpu_newer_.empty() || !memexport_gpu_newer_.Overlaps(address, length)) {
    return true;
  }
  const auto segments = memexport_gpu_newer_.CopyOverlaps(address, length);
  uint64_t completed = PollCompletedSubmission();
  const auto find_slot = [this](const MemexportTracker::Source& source) -> MemexportReadbackSlot* {
    const auto it = memexport_readbacks_.find(source.key);
    if (it == memexport_readbacks_.end() || source.slot >= it->second.slots.size()) {
      return nullptr;
    }
    return &it->second.slots[source.slot];
  };
  if (wait && std::ranges::any_of(segments, [&](const MemexportTracker::OwnedSegment& segment) {
        const auto* slot = find_slot(segment.source);
        return slot && slot->submission_written > completed;
      })) {
    if (!pending_.empty()) {
      if (!BeginCommands()) {
        return false;
      }
      RecordPending();
      if (!SubmitCommands()) {
        return false;
      }
    }
    if (!RetireAllSubmissions()) {
      return false;
    }
    completed = clock_.retired;
  }
  const auto& vk = vulkan_device_->functions();
  for (const auto& segment : segments) {
    auto* slot = find_slot(segment.source);
    if (!slot || !slot->mapped || slot->submission_written > completed ||
        segment.source.offset + segment.length > slot->size) {
      continue;
    }
    if (!slot->host_coherent) {
      const VkMappedMemoryRange whole{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr,
                                      slot->memory, 0, VK_WHOLE_SIZE};
      vk.vkInvalidateMappedMemoryRanges(vulkan_device_->device(), 1, &whole);
    }
    MergeSegmentToGuest(segment,
                        static_cast<const uint8_t*>(slot->mapped) + segment.source.offset);
  }
  return true;
}

bool NativeCommandProcessor::SyncMemexportForDraw(const SpirvShader& vs, const SpirvShader* ps,
                                                  bool vertices_from_guest,
                                                  const IndexBufferInfo* index_buffer_info) {
  if (memexport_gpu_newer_.empty()) {
    return true;
  }
  const RegisterFile& regs = *register_file_;
  bool overlaps = false;
  const auto check_shader = [&](const SpirvShader& shader) {
    for (const auto& binding : shader.texture_bindings()) {
      if (overlaps) {
        return;
      }
      const auto fetch = regs.GetTextureFetch(binding.fetch_constant);
      if (!UsableTextureFetch(fetch.type)) {
        continue;
      }
      MemexportTextureRange& range = memexport_texture_ranges_[binding.fetch_constant];
      const std::array<uint32_t, 6> fetch_key{fetch.dword_0, fetch.dword_1, fetch.dword_2,
                                              fetch.dword_3, fetch.dword_4, fetch.dword_5};
      if (!range.valid || range.fetch != fetch_key) {
        uint32_t width_minus_1, height_minus_1, depth_minus_1, base_page, mip_page, mip_min,
            mip_max;
        texture_util::GetSubresourcesFromFetchConstant(fetch, &width_minus_1, &height_minus_1,
                                                       &depth_minus_1, &base_page, &mip_page,
                                                       &mip_min, &mip_max);
        const auto layout = texture_util::GetGuestTextureLayout(
            fetch.dimension, fetch.pitch, width_minus_1 + 1, height_minus_1 + 1,
            depth_minus_1 + 1, fetch.tiled, fetch.format, fetch.packed_mips, base_page != 0,
            mip_max);
        range.fetch = fetch_key;
        range.has_base = base_page != 0;
        range.base_start = base_page << 12;
        range.base_length = layout.base.level_data_extent_bytes;
        range.has_mip = mip_page != 0 && layout.max_level > 0;
        range.mip_start = mip_page << 12;
        range.mip_length = layout.mips_total_extent_bytes;
        range.valid = true;
      }
      if (range.has_base &&
          memexport_gpu_newer_.Overlaps(range.base_start, range.base_length)) {
        overlaps = true;
      }
      if (range.has_mip && memexport_gpu_newer_.Overlaps(range.mip_start, range.mip_length)) {
        overlaps = true;
      }
    }
  };
  check_shader(vs);
  if (ps) {
    check_shader(*ps);
  }
  if (index_buffer_info && index_buffer_info->length &&
      memexport_gpu_newer_.Overlaps(index_buffer_info->guest_base, index_buffer_info->length)) {
    overlaps = true;
  }
  if (vertices_from_guest) {
    // Vertices copied from guest RAM (instead of read from the shared vertex buffer, where
    // newer memexport output is restored from the readback slots).
    for (const auto& binding : vs.vertex_bindings()) {
      const auto fetch = regs.GetVertexFetch(binding.fetch_constant);
      if (UsableVertexFetch(fetch.type) &&
          memexport_gpu_newer_.Overlaps(fetch.address << 2, fetch.size << 2)) {
        overlaps = true;
      }
    }
  }
  if (!overlaps) {
    return true;
  }
  // The decoders read guest RAM, which only gets memexport output a few submissions later.
  // Nothing of this draw is queued yet, so pending work can be submitted and awaited here.
  return MakeGuestCurrent(0, kPhysicalMemorySize, true);
}

void NativeCommandProcessor::RecordSharedVertexRestore(const QueuedSharedVertexRestore& restore) {
  const auto& vk = vulkan_device_->functions();
  std::array<VkBufferMemoryBarrier, 2> before{};
  for (auto& barrier : before) {
    barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.size = VK_WHOLE_SIZE;
  }
  // The refill upload and draws wrote the shared buffer; the memexport copy wrote the slot.
  before[0].buffer = shared_vertex_->buffer();
  before[0].srcAccessMask =
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  before[0].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  before[1].buffer = restore.src_buffer;
  before[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  before[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  vk.vkCmdPipelineBarrier(command_buffer_,
                          kSharedMemoryShaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, uint32_t(before.size()),
                          before.data(), 0, nullptr);
  vk.vkCmdCopyBuffer(command_buffer_, restore.src_buffer, shared_vertex_->buffer(),
                     uint32_t(restore.regions.size()), restore.regions.data());
  VkBufferMemoryBarrier after{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  after.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  after.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  after.srcQueueFamilyIndex = after.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  after.buffer = shared_vertex_->buffer();
  after.size = VK_WHOLE_SIZE;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          kSharedMemoryShaderStages, 0, 0, nullptr, 1, &after, 0, nullptr);
}

void NativeCommandProcessor::RecordMemexportCopy(const QueuedMemexportCopy& copy) {
  const auto& vk = vulkan_device_->functions();
  vk.vkCmdCopyBuffer(command_buffer_, shared_vertex_->buffer(), copy.dst_buffer,
                     uint32_t(copy.regions.size()), copy.regions.data());
  VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.buffer = copy.dst_buffer;
  barrier.size = VK_WHOLE_SIZE;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
}

bool NativeCommandProcessor::ReadBackMemexportFast(
    std::span<const draw_util::MemExportRange> ranges) {
  uint64_t total_size = 0;
  for (const auto& range : ranges) {
    total_size += range.size_bytes;
  }
  if (!total_size) {
    return true;
  }
  // The whole range list is the key: lists with the same base and total size but a different
  // split must not share slots, which are read back with the list's own split.
  uint64_t key = XXH3_64bits(&ranges.front(), ranges.size() * sizeof(ranges.front()));
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  const auto slot_busy_after = [](const MemexportReadbackSlot& slot, uint64_t submission) {
    return slot.submission_written > submission || slot.last_read > submission;
  };
  if (memexport_readbacks_.size() > 64) {
    for (auto it = memexport_readbacks_.begin(); it != memexport_readbacks_.end();) {
      if (it->first != key && it->second.last_use_submission + 120 < clock_.next &&
          std::ranges::none_of(it->second.slots, [&](const MemexportReadbackSlot& slot) {
            return slot_busy_after(slot, clock_.retired);
          })) {
        const uint64_t evicted = it->first;
        MakeGuestCurrent(0, kPhysicalMemorySize, false);
        memexport_gpu_newer_.EraseIf(
            [evicted](const MemexportTracker::Source& source) { return source.key == evicted; });
        for (auto& slot : it->second.slots) {
          DestroyMemexportSlot(slot);
        }
        it = memexport_readbacks_.erase(it);
        continue;
      }
      ++it;
    }
  }
  const uint64_t completed = PollCompletedSubmission();
  auto [entry_it, inserted] = memexport_readbacks_.try_emplace(key);
  auto& entry = entry_it->second;
  if (inserted) {
    entry.ranges.assign(ranges.begin(), ranges.end());
  } else if (!std::ranges::equal(entry.ranges, ranges, [](const auto& a, const auto& b) {
               return a.base_address_dwords == b.base_address_dwords &&
                      a.size_bytes == b.size_bytes;
             })) {
    // A hash collision: keep the existing slots and read this one back synchronously.
    return ReadBackMemexport(ranges);
  }
  entry.last_use_submission = clock_.next;
  uint32_t write_slot = UINT32_MAX;
  for (uint32_t i = 0; i < entry.slots.size(); ++i) {
    const uint32_t s = (entry.next_write_slot + i) % uint32_t(entry.slots.size());
    if (!slot_busy_after(entry.slots[s], completed)) {
      write_slot = s;
      break;
    }
  }
  if (write_slot == UINT32_MAX) {
    if (entry.slots.size() >= kMaxMemexportReadbackSlots) {
      return ReadBackMemexport(ranges);
    }
    // More draws with these ranges are in flight than there are slots: add one rather than
    // waiting for the GPU.
    write_slot = uint32_t(entry.slots.size());
    entry.slots.emplace_back();
  }
  auto& slot = entry.slots[write_slot];
  if (slot.buffer == VK_NULL_HANDLE || slot.size < total_size) {
    // The slot's last output is complete: guest RAM takes whatever is still tracked to it.
    MakeGuestCurrent(0, kPhysicalMemorySize, false);
    memexport_gpu_newer_.EraseIf([key, write_slot](const MemexportTracker::Source& source) {
      return source.key == key && source.slot == write_slot;
    });
    DestroyMemexportSlot(slot);
    const VkDeviceSize alloc_size = rex::align<VkDeviceSize>(total_size, 4096);
    uint32_t mem_type = UINT32_MAX;
    if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
            vulkan_device_, alloc_size,
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            ui::vulkan::util::MemoryPurpose::kReadback, slot.buffer, slot.memory, &mem_type) ||
        vk.vkMapMemory(device, slot.memory, 0, VK_WHOLE_SIZE, 0, &slot.mapped) != VK_SUCCESS) {
      DestroyMemexportSlot(slot);
      return ReadBackMemexport(ranges);
    }
    slot.size = alloc_size;
    slot.host_coherent =
        mem_type < 32 &&
        (vulkan_device_->memory_types().host_coherent & (UINT32_C(1) << mem_type)) != 0;
  }
  std::vector<VkBufferCopy> regions;
  regions.reserve(ranges.size());
  VkDeviceSize offset = 0;
  for (const auto& range : ranges) {
    const uint32_t address = range.base_address_dwords << 2;
    regions.push_back({VkDeviceSize(address), offset, range.size_bytes});
    // Until guest RAM gets these bytes, the slot holds the newest copy of them.
    const auto guest_now = ReadPhysical(address, range.size_bytes);
    memexport_gpu_newer_.Add(address, range.size_bytes, {key, write_slot, offset}, guest_now);
    offset += range.size_bytes;
  }
  pending_.emplace_back(QueuedMemexportCopy{slot.buffer, std::move(regions)});
  slot.submission_written = clock_.next;
  slot.written_size = total_size;
  entry.next_write_slot = (write_slot + 1) % uint32_t(entry.slots.size());

  // Guest RAM gets the newest finished output for these ranges (lagged, like the Xenos
  // backend's fast readback).
  uint32_t best_read = UINT32_MAX;
  uint64_t best_sub = 0;
  for (uint32_t s = 0; s < entry.slots.size(); ++s) {
    const auto& candidate = entry.slots[s];
    if (s != write_slot && candidate.mapped && candidate.submission_written != 0 &&
        candidate.submission_written <= completed && candidate.written_size == total_size &&
        candidate.submission_written >= best_sub) {
      best_sub = candidate.submission_written;
      best_read = s;
    }
  }
  if (best_read == UINT32_MAX) {
    return ReadBackMemexport(ranges);
  }
  const auto& read_slot = entry.slots[best_read];
  if (!read_slot.host_coherent) {
    const VkMappedMemoryRange whole{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr,
                                    read_slot.memory, 0, VK_WHOLE_SIZE};
    vk.vkInvalidateMappedMemoryRanges(device, 1, &whole);
  }
  // Older than the slot just queued, which the tracker keeps pointing at: the shared vertex
  // buffer restores from that one after a guest-RAM refill, and decoders wait for it.
  // Only tracked bytes are written: untracked ones already hold newer output (an earlier
  // MakeGuestCurrent) or bytes the guest CPU wrote, and bytes the CPU wrote since their output
  // (guest differs from the shadow) stay the CPU's.
  const auto* bytes = static_cast<const uint8_t*>(read_slot.mapped);
  for (const auto& range : ranges) {
    const uint32_t address = range.base_address_dwords << 2;
    for (const auto& segment : memexport_gpu_newer_.CopyOverlaps(address, range.size_bytes)) {
      const auto guest = ReadPhysical(segment.start, segment.length);
      if (guest.size() != segment.length) {
        continue;
      }
      const uint8_t* gpu = bytes + (segment.start - address);
      const bool from_read_slot =
          segment.source.key == key && segment.source.slot == best_read;
      ForEachGuestWriteRun(
          guest.data(), segment.shadow.data(), segment.length,
          [&](uint32_t run_offset, uint32_t run_length, bool cpu_written) {
            const uint32_t run_address = segment.start + run_offset;
            if (cpu_written) {
              memexport_gpu_newer_.Erase(run_address, run_length);
            } else if (CopyToGuest(run_address, gpu + run_offset, run_length)) {
              if (from_read_slot) {
                memexport_gpu_newer_.Erase(run_address, run_length);
              } else {
                // Still newer on the GPU (a later slot), but guest RAM now has this output.
                memexport_gpu_newer_.UpdateShadow(run_address, run_length, gpu + run_offset);
              }
            }
          });
    }
    bytes += range.size_bytes;
  }
  memexport_gpu_newer_.EraseIf([key, best_read](const MemexportTracker::Source& source) {
    return source.key == key && source.slot == best_read;
  });
  ++stats_.memexport_fast;
  copy_steps_.Done(CopyStep::kShaderToGame, total_size);
  return true;
}

bool NativeCommandProcessor::ReadBackMemexport(
    std::span<const draw_util::MemExportRange> ranges) {
  ++stats_.memexport_full;
  uint64_t total_size = 0;
  for (const auto& range : ranges) {
    total_size += range.size_bytes;
  }
  if (!total_size) {
    return true;
  }
  CopyAttempt attempt(copy_steps_, CopyStep::kShaderToGame, CopySkip::kFailed);
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  VkBuffer buffer = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  uint32_t mem_type = UINT32_MAX;
  if (!ui::vulkan::util::CreateDedicatedAllocationBuffer(
          vulkan_device_, total_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
          ui::vulkan::util::MemoryPurpose::kReadback, buffer, memory, &mem_type)) {
    REXLOG_ERROR("Native Vulkan: could not create a {} byte memexport readback buffer",
                 total_size);
    attempt.why = CopySkip::kNoRoom;
    return false;
  }
  // Released only once no submission can use the buffer.
  const auto release = [&] {
    vk.vkDestroyBuffer(device, buffer, nullptr);
    vk.vkFreeMemory(device, memory, nullptr);
  };
  if (!BeginCommands()) {
    release();
    return false;
  }
  RecordPending();
  std::vector<VkBufferCopy> copies;
  VkDeviceSize offset = 0;
  for (const auto& range : ranges) {
    copies.push_back({VkDeviceSize(range.base_address_dwords) << 2, offset, range.size_bytes});
    offset += range.size_bytes;
  }
  vk.vkCmdCopyBuffer(command_buffer_, shared_vertex_->buffer(), buffer, uint32_t(copies.size()),
                     copies.data());
  VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.buffer = buffer;
  barrier.size = VK_WHOLE_SIZE;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &barrier, 0, nullptr);
  void* mapped = nullptr;
  const VkMappedMemoryRange whole{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, memory, 0,
                                  VK_WHOLE_SIZE};
  if (!SubmitCommands()) {
    release();
    return false;
  }
  if (!RetireAllSubmissions()) {
    // The copy may still be running on the shared vertex buffer and the readback buffer.
    // AbandonRecording waits for it, and every other submission using them, before the release.
    readback_retire_failed_ = true;
    AbandonRecording();
    release();
    return false;
  }
  if (vk.vkMapMemory(device, memory, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS) {
    release();
    return false;
  }
  if (mem_type >= 32 || (vulkan_device_->memory_types().host_coherent & (UINT32_C(1) << mem_type)) == 0) {
    vk.vkInvalidateMappedMemoryRanges(device, 1, &whole);
  }
  // The CPU writes guest memory directly, bypassing the access watches; the
  // shared vertex buffer already holds the same bytes.
  bool all_stored = true;
  const auto* bytes = static_cast<const uint8_t*>(mapped);
  for (const auto& range : ranges) {
    const uint32_t address = range.base_address_dwords << 2;
    all_stored &= CopyToGuest(address, bytes, range.size_bytes);
    // Guest RAM now holds the newest output of these bytes.
    memexport_gpu_newer_.Erase(address, range.size_bytes);
    bytes += range.size_bytes;
  }
  if (all_stored) {
    attempt.Done(total_size);
  } else {
    attempt.why = CopySkip::kLocked;
  }
  vk.vkUnmapMemory(device, memory);
  release();
  return true;
}

bool NativeCommandProcessor::ReadBackResolve(const draw_util::ResolveInfo& copy, uint32_t address,
                                             uint32_t pitch, std::shared_ptr<ColorImage> destination,
                                             VkOffset2D offset, VkExtent2D extent,
                                             uint32_t scale_x, uint32_t scale_y, bool depth,
                                             bool float_depth,
                                             std::shared_ptr<ColorImage> depth_source,
                                             VkOffset2D depth_source_offset) {
  const uint32_t end = copy.copy_dest_extent_start + copy.copy_dest_extent_length;
  const auto access = memory_->GetPhysicalHeap()->QueryRangeAccess(address, end - 1);
  if (access != memory::PageAccess::kReadWrite && access != memory::PageAccess::kExecuteReadWrite) {
    copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kLocked);
    return true;
  }
  std::vector<uint8_t> pixels;
  std::vector<uint8_t> stencil;
  if (!CaptureResolveImage(*destination, offset, extent, scale_x, scale_y, pixels,
                           depth ? depth_source.get() : nullptr, depth_source_offset,
                           depth ? &stencil : nullptr)) {
    copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kFailed);
    return false;
  }
  const ResolveRectangle rect{copy.copy_dest_x, copy.copy_dest_y, extent.width / scale_x,
                              extent.height / scale_y};
  return StoreResolvePixels(address, end, pitch, rect, copy.copy_dest_info.copy_dest_endian, extent,
                            scale_x, scale_y, depth, float_depth, pixels, stencil);
}

bool NativeCommandProcessor::StoreResolvePixels(uint32_t address, uint32_t end, uint32_t pitch,
                                                const ResolveRectangle& rect,
                                                xenos::Endian128 endian, VkExtent2D extent,
                                                uint32_t scale_x, uint32_t scale_y, bool depth,
                                                bool float_depth, std::span<const uint8_t> pixels,
                                                std::span<const uint8_t> stencil) {
  const auto access = memory_->GetPhysicalHeap()->QueryRangeAccess(address, end - 1);
  CopyAttempt attempt(copy_steps_, CopyStep::kPictureToGame, CopySkip::kFailed);
  if (access != memory::PageAccess::kReadWrite && access != memory::PageAccess::kExecuteReadWrite) {
    attempt.why = CopySkip::kLocked;
    return true;
  }
  const std::span<uint8_t> guest{memory_->TranslatePhysical(address), end - address};
  bool stored;
  if (depth) {
    // The image holds the depth the way depth_pack_rgba8.comp reads it for shaders; the guest word
    // is the 24-bit depth (20e4 float or unorm) over the 8-bit stencil, taken from the source at
    // host resolution (the top-left host pixel of each guest pixel). Without it (a multisampled
    // source) the stencil is 0, as depth_pack_rgba8.comp packs it.
    const uint32_t guest_width = extent.width / scale_x;
    if (!guest_width || guest_width != rect.width) {
      return false;
    }
    const bool have_stencil = stencil.size() == size_t(extent.width) * extent.height;
    if (!have_stencil) {
      static bool warned = false;
      if (!warned) {
        warned = true;
        REXGPU_WARN("Native Vulkan: depth resolve readback at {:#010x} without its stencil", address);
      }
    }
    // The pixels' size is checked there.
    stored = StoreTiledResolveDepth(guest, pitch, rect, endian, pixels, float_depth,
                                    have_stencil ? stencil : std::span<const uint8_t>{},
                                    extent.width, scale_x, scale_y);
  } else {
    stored = StoreTiledResolveRgba8(guest, pitch, rect, endian, pixels);
  }
  if (stored) {
    // The CPU wrote guest memory directly, bypassing the access-violation watch,
    // so anything cached from the written range is stale now.
    texture_cache_->InvalidateTextures(address, end - address);
    InvalidateSharedVertices(address, end - address);
    attempt.Done(end - address);
  }
  return stored;
}

void NativeCommandProcessor::StartResolveConversions() {
  if (resolve_readbacks_.empty() || resolve_converter_failed_ ||
      !REXCVAR_GET(native_threaded_resolve_store)) {
    return;
  }
  const uint64_t completed = PollCompletedSubmission();
  for (auto& [address, entry] : resolve_readbacks_) {
    // The one the next resolve to the address stores, unless a newer one is done by then.
    ResolveReadbackSlot* newest = nullptr;
    for (const auto& slot : entry.slots) {
      if (slot->submission_written > entry.stored_submission &&
          slot->submission_written <= completed &&
          (!newest || slot->submission_written > newest->submission_written)) {
        newest = slot.get();
      }
    }
    if (!newest || newest->conversion_submission == newest->submission_written) {
      continue;
    }
    newest->conversion_submission = newest->submission_written;
    const TiledRows rows = WholeTileRows32bpp(newest->pitch, newest->rect);
    const uint32_t guest_width = newest->extent.width / std::max(newest->scale_x, 1u);
    const auto pixels = newest->pixels ? newest->pixels->MapRecorded() : std::span<const uint8_t>{};
    if (!rows.size || guest_width != newest->rect.width || pixels.empty() ||
        address + uint64_t(rows.offset) + rows.size > newest->end) {
      // Left to the resolve that stores it.
      continue;
    }
    if (!resolve_converter_) {
      auto converter = std::make_unique<ResolveConverter>();
      if (!converter->Initialize()) {
        REXGPU_WARN("Native Vulkan: could not start the thread for resolves");
        resolve_converter_failed_ = true;
        return;
      }
      resolve_converter_ = std::move(converter);
    }
    if (newest->conversion) {
      resolve_converter_->Wait(*newest->conversion);
    }
    auto conversion = std::make_shared<ResolveConversion>();
    if (newest->conversion) {
      conversion->guest = std::move(newest->conversion->guest);
    }
    conversion->submission = newest->submission_written;
    conversion->pixels = pixels;
    const auto stencil =
        newest->stencil ? newest->stencil->MapRecorded() : std::span<const uint8_t>{};
    if (stencil.size() == size_t(newest->extent.width) * newest->extent.height) {
      conversion->stencil = stencil;
    }
    conversion->stencil_width = newest->extent.width;
    conversion->scale_x = newest->scale_x;
    conversion->scale_y = newest->scale_y;
    conversion->pitch = newest->pitch;
    conversion->width = newest->rect.width;
    conversion->height = newest->rect.height;
    conversion->endian = newest->endian;
    conversion->depth = newest->depth;
    conversion->float_depth = newest->float_depth;
    conversion->rows = rows;
    newest->conversion = conversion;
    resolve_converter_->Push(std::move(conversion));
  }
}

bool NativeCommandProcessor::StoreConvertedResolve(uint32_t address,
                                                   const ResolveReadbackSlot& slot) {
  if (!slot.conversion || slot.conversion->submission != slot.submission_written) {
    return false;
  }
  const ResolveConversion& conversion = *slot.conversion;
  resolve_converter_->Wait(conversion);
  if (!conversion.converted) {
    return false;
  }
  const auto access = memory_->GetPhysicalHeap()->QueryRangeAccess(address, slot.end - 1);
  if (access != memory::PageAccess::kReadWrite && access != memory::PageAccess::kExecuteReadWrite) {
    copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kLocked);
    // As StoreResolvePixels.
    return true;
  }
  if (REXCVAR_GET(native_check_kept_state)) {
    std::vector<uint8_t> fresh(slot.end - address);
    const bool stored =
        conversion.depth
            ? StoreTiledResolveDepth(fresh, slot.pitch, slot.rect, slot.endian, conversion.pixels,
                                     slot.float_depth, conversion.stencil, slot.extent.width,
                                     slot.scale_x, slot.scale_y)
            : StoreTiledResolveRgba8(fresh, slot.pitch, slot.rect, slot.endian, conversion.pixels);
    if (!CheckKeptState(stored && std::memcmp(fresh.data() + conversion.rows.offset,
                                              conversion.guest.data(), conversion.rows.size) == 0,
                        "converted resolve")) {
      return false;
    }
  }
  std::memcpy(memory_->TranslatePhysical(address) + conversion.rows.offset,
              conversion.guest.data(), conversion.rows.size);
  // As StoreResolvePixels: written past the watches.
  texture_cache_->InvalidateTextures(address, slot.end - address);
  InvalidateSharedVertices(address, slot.end - address);
  ++stats_.resolves_converted;
  copy_steps_.Done(CopyStep::kPictureToGame, conversion.rows.size);
  return true;
}

bool NativeCommandProcessor::QueueResolveReadback(const draw_util::ResolveInfo& copy,
                                                  uint32_t address, uint32_t pitch,
                                                  const QueuedResolve& resolve, uint32_t scale_x,
                                                  uint32_t scale_y, bool depth, bool float_depth) {
  // Copied first: `resolve` lives in pending_, which the copy below is added to.
  const std::shared_ptr<ColorImage> image = resolve.destination;
  const std::shared_ptr<ColorImage> source = resolve.source;
  const VkOffset2D offset = resolve.destination_offset;
  const VkOffset2D source_offset = resolve.source_offset;
  const VkExtent2D extent = resolve.extent;
  const uint64_t completed = PollCompletedSubmission();
  auto& entry = resolve_readbacks_[address];
  // This resolve's range: an older copy is written only into the same one (a copy from before
  // the buffer at this address changed size could run past it).
  const uint32_t end = copy.copy_dest_extent_start + copy.copy_dest_extent_length;
  const VkExtent2D guest_extent{extent.width / scale_x, extent.height / scale_y};
  const ResolveRectangle rect{copy.copy_dest_x, copy.copy_dest_y, guest_extent.width,
                              guest_extent.height};
  const auto same_layout = [&](const ResolveReadbackSlot& slot) {
    return slot.end == end && slot.pitch == pitch && slot.rect.x == rect.x &&
           slot.rect.y == rect.y && slot.rect.width == rect.width &&
           slot.rect.height == rect.height;
  };
  // Guest memory gets the newest finished copy it hasn't had yet.
  ResolveReadbackSlot* newest = nullptr;
  for (const auto& slot : entry.slots) {
    if (slot->submission_written > entry.stored_submission &&
        slot->submission_written <= completed && same_layout(*slot) &&
        (!newest || slot->submission_written > newest->submission_written)) {
      newest = slot.get();
    }
  }
  if (newest) {
    entry.stored_submission = newest->submission_written;
    const auto mapped = newest->pixels ? newest->pixels->MapRecorded() : std::span<const uint8_t>{};
    if (!mapped.empty()) {
      const uint64_t store_start = debug_stats_enabled_ ? ProfileTicks() : 0;
      if (!StoreConvertedResolve(address, *newest)) {
        const auto stencil =
            newest->stencil ? newest->stencil->MapRecorded() : std::span<const uint8_t>{};
        StoreResolvePixels(address, newest->end, newest->pitch, newest->rect, newest->endian,
                           newest->extent, newest->scale_x, newest->scale_y, newest->depth,
                           newest->float_depth, mapped, stencil);
      }
      if (debug_stats_enabled_) {
        stats_.resolve_store_ticks += ProfileTicks() - store_start;
      }
    } else {
      copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kFailed);
    }
  }
  // This resolve's copy goes into a slot whose last copy is done; with all of them still in
  // flight it is skipped (a later one is read).
  std::shared_ptr<ResolveReadbackSlot> slot;
  for (const auto& candidate : entry.slots) {
    if (candidate->submission_written <= completed) {
      slot = candidate;
      break;
    }
  }
  if (!slot) {
    if (entry.slots.size() >= kMaxResolveReadbackSlots) {
      copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kNotReady);
      return true;
    }
    slot = entry.slots.emplace_back(std::make_shared<ResolveReadbackSlot>());
  }
  if (slot->conversion) {
    // Its buffers are about to change.
    resolve_converter_->Wait(*slot->conversion);
  }
  const bool scaled = scale_x > 1 || scale_y > 1;
  if (!guest_extent.width || !guest_extent.height || (scaled && !cmd_blit_image_)) {
    copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kKind);
    return true;
  }
  if (!scaled) {
    slot->downsampled.reset();
  } else if (!slot->downsampled || slot->downsampled->format() != image->format() ||
             slot->downsampled->extent().width != guest_extent.width ||
             slot->downsampled->extent().height != guest_extent.height) {
    slot->downsampled.reset();
    slot->downsampled.emplace(*vulkan_device_, vma_allocator_);
    if (!slot->downsampled->Initialize(guest_extent, image->format(), VK_SAMPLE_COUNT_1_BIT,
                                       VK_IMAGE_ASPECT_COLOR_BIT, 1, false)) {
      slot->downsampled.reset();
      copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kNoRoom);
      return true;
    }
  }
  const auto same_rect = [](VkRect2D a, VkRect2D b) {
    return a.offset.x == b.offset.x && a.offset.y == b.offset.y &&
           a.extent.width == b.extent.width && a.extent.height == b.extent.height;
  };
  const VkRect2D pixel_rect = scaled ? VkRect2D{{0, 0}, guest_extent} : VkRect2D{offset, extent};
  if (!slot->pixels || !same_rect(slot->pixels->rectangle(), pixel_rect)) {
    slot->pixels = std::make_unique<ImageReadback>(*vulkan_device_);
    if (!slot->pixels->Initialize(pixel_rect)) {
      slot->pixels.reset();
      copy_steps_.Skip(CopyStep::kPictureToGame, CopySkip::kNoRoom);
      return true;
    }
  }
  const bool with_stencil = depth && source && source->samples() == VK_SAMPLE_COUNT_1_BIT &&
                            (source->aspects() & VK_IMAGE_ASPECT_STENCIL_BIT);
  const VkRect2D stencil_rect{source_offset, extent};
  if (!with_stencil) {
    slot->stencil.reset();
  } else if (!slot->stencil || !same_rect(slot->stencil->rectangle(), stencil_rect)) {
    slot->stencil = std::make_unique<ImageReadback>(*vulkan_device_);
    if (!slot->stencil->Initialize(stencil_rect, 1, VK_IMAGE_ASPECT_STENCIL_BIT)) {
      slot->stencil.reset();
    }
  }
  slot->end = end;
  slot->pitch = pitch;
  slot->rect = rect;
  slot->endian = copy.copy_dest_info.copy_dest_endian;
  slot->extent = extent;
  slot->scale_x = scale_x;
  slot->scale_y = scale_y;
  slot->depth = depth;
  slot->float_depth = float_depth;
  // pending_ goes out with the next submission, which gets this number.
  slot->submission_written = clock_.next;
  pending_.emplace_back(QueuedResolveReadback{slot, image, offset, extent,
                                              slot->stencil ? source : nullptr});
  return true;
}

void NativeCommandProcessor::RecordResolveReadback(const QueuedResolveReadback& readback) {
  ResolveReadbackSlot& slot = *readback.slot;
  ColorImage& image = *readback.image;
  if (!slot.pixels) {
    return;
  }
  ++stats_.resolve_captures;
  image.Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                   VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
  if (slot.downsampled) {
    // (Not 'small': a macro in the Windows headers.)
    ColorImage& guest_image = *slot.downsampled;
    guest_image.Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageBlit blit{};
    blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    blit.srcOffsets[0] = {readback.offset.x, readback.offset.y, 0};
    blit.srcOffsets[1] = {readback.offset.x + int32_t(readback.extent.width),
                          readback.offset.y + int32_t(readback.extent.height), 1};
    blit.dstOffsets[0] = {0, 0, 0};
    blit.dstOffsets[1] = {int32_t(guest_image.extent().width),
                          int32_t(guest_image.extent().height), 1};
    cmd_blit_image_(command_buffer_, image.image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    guest_image.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit,
                    image.format() == ColorImage::kFormat ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
    guest_image.Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    slot.pixels->Record(command_buffer_, guest_image.image(), guest_image.extent());
  } else {
    slot.pixels->Record(command_buffer_, image.image(), image.extent());
  }
  image.Transition(command_buffer_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kAllShaderReadStages,
                   VK_ACCESS_SHADER_READ_BIT);
  if (slot.stencil && readback.stencil_source) {
    // The draw passes set an attachment's layout themselves before rendering to it.
    readback.stencil_source->Transition(command_buffer_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                        VK_PIPELINE_STAGE_TRANSFER_BIT,
                                        VK_ACCESS_TRANSFER_READ_BIT);
    slot.stencil->Record(command_buffer_, readback.stencil_source->image(),
                         readback.stencil_source->extent());
  }
}

bool NativeCommandProcessor::ReadBackResolvedRange(uint32_t address, uint32_t length,
                                                   uint32_t bits_per_pixel, bool /*scaled*/,
                                                   uint32_t clip_start, uint32_t clip_end) {
  if (!vulkan_device_ || !length || bits_per_pixel != 32) {
    return false;
  }
  DrainMemoryInvalidations();
  const CachedResolve* best = nullptr;
  uint32_t best_base = 0;
  for (const auto& [base_addr, entry] : resolved_images()) {
    if (!entry.rgba8_readback_valid ||
        !RangesOverlap(address, length, entry.guest_start, entry.guest_length)) {
      continue;
    }
    if (!best || base_addr == address || entry.version > best->version) {
      best = &entry;
      best_base = base_addr;
      if (base_addr == address) {
        break;
      }
    }
  }
  if (!best || !best->guest_length || !best->image->initialized()) {
    return false;
  }
  const uint32_t entry_end = best->guest_start + best->guest_length;
  const uint32_t clip_first = std::max(best_base, clip_start);
  const uint32_t clip_last = std::min(entry_end, clip_end);
  if (clip_first >= clip_last || !IsPhysicalRange(best_base, entry_end - best_base)) {
    return false;
  }
  const auto access = memory_->GetPhysicalHeap()->QueryRangeAccess(clip_first, clip_last - 1);
  if (access != memory::PageAccess::kReadWrite && access != memory::PageAccess::kExecuteReadWrite) {
    return false;
  }
  const uint32_t sx = best->resolution_scaled ? draw_resolution_scale_x_ : 1;
  const uint32_t sy = best->resolution_scaled ? draw_resolution_scale_y_ : 1;
  const VkOffset2D src_offset{int32_t(best->last_rect.x * sx), int32_t(best->last_rect.y * sy)};
  const VkExtent2D src_extent{best->last_rect.width * sx, best->last_rect.height * sy};
  std::vector<uint8_t> pixels;
  if (!CaptureResolveImage(*best->image, src_offset, src_extent, sx, sy, pixels)) {
    return false;
  }
  // Only the last rectangle comes from the GPU; the rest of the copied range (earlier resolves into
  // the same surface, padding inside the tiles) keeps its guest bytes. Only the clipped range is
  // read: its pages are the ones checked above.
  std::vector<uint8_t> tiled(entry_end - best_base);
  std::memcpy(tiled.data() + (clip_first - best_base), memory_->TranslatePhysical(clip_first),
              clip_last - clip_first);
  if (!StoreTiledResolveRgba8(tiled, best->copy_dest_pitch, best->last_rect, best->endian,
                              pixels)) {
    return false;
  }
  std::memcpy(memory_->TranslatePhysical(clip_first), tiled.data() + (clip_first - best_base),
              clip_last - clip_first);
  texture_cache_->InvalidateTextures(clip_first, clip_last - clip_first);
  InvalidateSharedVertices(clip_first, clip_last - clip_first);
  return true;
}

void NativeCommandProcessor::DeferClear(ColorImage* target, VkRect2D area, VkClearValue value,
                                        bool is_depth) {
  if (auto it = deferred_clears_.find(target); it != deferred_clears_.end()) {
    if (area.extent.width < it->second.area.extent.width ||
        area.extent.height < it->second.area.extent.height) {
      FlushDeferredClear(target);
    }
  }
  deferred_clears_[target] = {target, area, value, is_depth};
}

void NativeCommandProcessor::FlushDeferredClear(ColorImage* target) {
  auto it = deferred_clears_.find(target);
  if (it == deferred_clears_.end()) {
    return;
  }
  const DeferredClear dc = it->second;
  deferred_clears_.erase(it);
  if (dc.is_depth) {
    ExecuteDepthClear(dc.target, dc.area, dc.value.depthStencil);
  } else {
    ExecuteColorClear(dc.target, dc.area, dc.value.color);
  }
}

void NativeCommandProcessor::FlushAllDeferredClears() {
  while (!deferred_clears_.empty()) {
    auto it = deferred_clears_.begin();
    const DeferredClear dc = it->second;
    deferred_clears_.erase(it);
    if (dc.is_depth) {
      ExecuteDepthClear(dc.target, dc.area, dc.value.depthStencil);
    } else {
      ExecuteColorClear(dc.target, dc.area, dc.value.color);
    }
  }
}

void NativeCommandProcessor::ExecuteDepthClear(ColorImage* target, VkRect2D area,
                                               VkClearDepthStencilValue value) {
  const auto& vk = vulkan_device_->functions();
  target->Transition(
      command_buffer_, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
      VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
  VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  depth.imageView = target->view();
  depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
  depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  depth.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  depth.clearValue.depthStencil = value;
  VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
  rendering.renderArea = area;
  rendering.layerCount = 1;
  rendering.pDepthAttachment = rendering.pStencilAttachment = &depth;
  vk.vkCmdBeginRendering(command_buffer_, &rendering);
  vk.vkCmdEndRendering(command_buffer_);
}

void NativeCommandProcessor::ExecuteColorClear(ColorImage* target, VkRect2D area,
                                               const VkClearColorValue& value) {
  const auto& vk = vulkan_device_->functions();
  target->Transition(command_buffer_, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  attachment.imageView = target->view();
  attachment.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  attachment.clearValue.color = value;
  VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
  rendering.renderArea = area;
  rendering.layerCount = rendering.colorAttachmentCount = 1;
  rendering.pColorAttachments = &attachment;
  vk.vkCmdBeginRendering(command_buffer_, &rendering);
  vk.vkCmdEndRendering(command_buffer_);
}

void NativeCommandProcessor::BuildPendingImageEvents() {
  ++dead_track_epoch_;
  dead_tracked_count_ = 0;
  auto track_target = [&](ColorImage* img) {
    if (!img || img->dead_track_epoch() == dead_track_epoch_) {
      return;
    }
    const uint32_t slot = dead_tracked_count_++;
    if (slot >= dead_tracked_events_.size()) {
      dead_tracked_events_.emplace_back();
    } else {
      dead_tracked_events_[slot].clear();
    }
    img->set_dead_track(dead_track_epoch_, slot);
  };
  for (const auto& cmd : pending_) {
    if (const auto* r = std::get_if<QueuedResolve>(&cmd)) {
      if (r->destination_layer == 0 && r->destination->array_layers() == 1) {
        track_target(r->destination.get());
      }
    } else if (const auto* c = std::get_if<QueuedTargetClear>(&cmd)) {
      track_target(c->target.get());
    }
  }
  if (!dead_tracked_count_) {
    return;
  }
  auto record_event = [&](ColorImage* img, uint32_t idx, bool is_overwrite, VkRect2D rect) {
    if (!img || img->dead_track_epoch() != dead_track_epoch_) {
      return;
    }
    auto& ev = dead_tracked_events_[img->dead_track_slot()];
    if (!ev.empty() && ev.back().cmd_idx == idx) {
      if (!is_overwrite) {
        ev.back().is_overwrite = false;
      }
      return;
    }
    if (!is_overwrite && !ev.empty() && !ev.back().is_overwrite) {
      ev.back().cmd_idx = idx;
      return;
    }
    ev.push_back({idx, is_overwrite, rect});
  };
  for (uint32_t idx = 0; idx < uint32_t(pending_.size()); ++idx) {
    const auto& cmd = pending_[idx];
    if (const auto* d = std::get_if<QueuedDraw>(&cmd)) {
      record_event(d->depth, idx, false, {});
      for (uint32_t i = 0; i < d->color_count; ++i) {
        record_event(d->colors[i], idx, false, {});
      }
      const auto& pass = pending_passes_[d->pass_index];
      if (pass.has_texture_image_ops()) {
        const uint32_t first_op = pass.first_texture_op();
        const uint32_t end_op = first_op + pass.texture_op_count();
        for (uint32_t op_idx = first_op; op_idx < end_op; ++op_idx) {
          const auto& op = pending_texture_ops_[op_idx];
          record_event(op.resolved, idx, false, {});
          record_event(op.crop_source, idx, false, {});
          record_event(op.depth_pack_source, idx, false, {});
          if (op.has_resolved_faces) {
            for (ColorImage* face : op.resolved_cube_faces) {
              record_event(face, idx, false, {});
            }
          }
        }
      }
    } else if (const auto* t = std::get_if<QueuedTileTransfer>(&cmd)) {
      record_event(t->source.get(), idx, false, {});
      record_event(t->destination.get(), idx, false, {});
    } else if (const auto* r = std::get_if<QueuedResolve>(&cmd)) {
      record_event(r->source.get(), idx, false, {});
      record_event(r->destination.get(), idx,
                   r->destination_layer == 0 && r->destination->array_layers() == 1,
                   {r->destination_offset, r->extent});
    } else if (const auto* c = std::get_if<QueuedTargetClear>(&cmd)) {
      record_event(c->target.get(), idx, true, c->area);
    } else if (const auto* rb = std::get_if<QueuedResolveReadback>(&cmd)) {
      record_event(rb->image.get(), idx, false, {});
      record_event(rb->stencil_source.get(), idx, false, {});
    }
  }
}

bool NativeCommandProcessor::IsAttachmentDeadAfterRun(ColorImage* target,
                                                      size_t scan_start,
                                                      VkRect2D render_area) const {
  if (!target || target->dead_track_epoch() != dead_track_epoch_) {
    return false;
  }
  const auto& events = dead_tracked_events_[target->dead_track_slot()];
  const auto it = std::lower_bound(
      events.begin(), events.end(), uint32_t(scan_start),
      [](const PendingImageEvent& ev, uint32_t idx) { return ev.cmd_idx < idx; });
  if (it == events.end() || !it->is_overwrite) {
    return false;
  }
  return RectCoversRect(it->rect, render_area);
}

bool NativeCommandProcessor::RecordDraws(std::span<const FrameCommand> commands,
                                         size_t next_command_index,
                                         const QueuedResolve* inline_resolve) {
  const auto& vk = vulkan_device_->functions();
  const auto& draw = std::get<QueuedDraw>(commands.front());
  ColorImage* const candidate_dest = inline_resolve ? inline_resolve->destination.get() : nullptr;
  bool dest_used_as_texture = false;
  VkExtent2D covered{};
  std::vector<const DrawTextureOp*>& upload_ops = record_upload_ops_scratch_;
  std::vector<VkImageMemoryBarrier>& upload_barriers = record_upload_barriers_scratch_;
  std::vector<ColorImage*>& resolved_transitions = record_resolved_transitions_scratch_;
  upload_ops.clear();
  upload_barriers.clear();
  resolved_transitions.clear();
  auto flush_upload_batch = [&]() {
    if (upload_ops.empty()) {
      return;
    }
    const uint32_t count = uint32_t(upload_barriers.size());
    vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, count,
                            upload_barriers.data());
    for (const DrawTextureOp* op : upload_ops) {
      const VkImage image = op->cached ? op->cached->image : op->image;
      vk.vkCmdCopyBufferToImage(command_buffer_, op->copy_buffer, image,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(op->uploads.size()),
                                op->uploads.data());
    }
    for (auto& barrier : upload_barriers) {
      barrier.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
      barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    }
    vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT, kAllShaderReadStages,
                            0, 0, nullptr, 0, nullptr, count, upload_barriers.data());
    upload_ops.clear();
    upload_barriers.clear();
  };
  const auto [first_chunk, end_chunk] = FindRecordedChunks(commands, draw);
  const bool execute_chunks = first_chunk != end_chunk;
  bool texture_record_ops = !execute_chunks;
  for (size_t i = first_chunk; i < end_chunk; ++i) {
    const auto& job = draw_recorder_->job(i);
    covered.width = std::max(covered.width, job.covered.width);
    covered.height = std::max(covered.height, job.covered.height);
    texture_record_ops |= job.texture_record_ops;
  }
  for (const auto& command : commands) {
    if (!texture_record_ops) {
      // Everything this loop is for came with the chunks.
      break;
    }
    const auto& pass = pending_passes_[std::get<QueuedDraw>(command).pass_index];
    const VkExtent2D bounds = ComputeClippedDrawBounds(pass.scissor(), pass.viewport(),
                                                       pass.clip_disable(), pass.is_point());
    covered.width = std::max(covered.width, bounds.width);
    covered.height = std::max(covered.height, bounds.height);
    if (!pass.has_texture_record_ops()) {
      continue;
    }
    const uint32_t first_op = pass.first_texture_op();
    const uint32_t end_op = first_op + pass.texture_op_count();
    for (uint32_t op_idx = first_op; op_idx < end_op; ++op_idx) {
      const auto& op = pending_texture_ops_[op_idx];
      bool has_resolved_faces = false;
      if (pass.has_texture_image_ops()) {
        if (op.resolved) FlushDeferredClear(op.resolved);
        if (op.crop_source) FlushDeferredClear(op.crop_source);
        if (op.depth_pack_source) FlushDeferredClear(op.depth_pack_source);
        if (op.has_resolved_faces) {
          for (ColorImage* face : op.resolved_cube_faces) {
            if (face) {
              FlushDeferredClear(face);
              has_resolved_faces = true;
            }
          }
        }
        if (candidate_dest &&
            (op.resolved == candidate_dest || op.crop_source == candidate_dest ||
             op.depth_pack_source == candidate_dest ||
             std::ranges::find(op.resolved_cube_faces, candidate_dest) !=
                 op.resolved_cube_faces.end())) {
          dest_used_as_texture = true;
        }
      }
      if (op.resolved) {
        resolved_transitions.push_back(op.resolved);
        continue;
      }
      if (op.cached && !op.upload_cached) {
        continue;
      }
      if (op.depth_pack_source || op.crop_source || has_resolved_faces) {
        flush_upload_batch();
        RecordDrawTextureOp(*vulkan_device_, depth_resolve_.get(), command_buffer_, op);
        continue;
      }
      const VkImage image = op.cached ? op.cached->image : op.image;
      for (const VkImageMemoryBarrier& existing : upload_barriers) {
        if (existing.image == image) {
          flush_upload_batch();
          break;
        }
      }
      VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
      barrier.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
      barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
      barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.image = image;
      barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, op.level_count, 0, op.array_layers};
      barrier.srcAccessMask = 0;
      barrier.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      upload_ops.push_back(&op);
      upload_barriers.push_back(barrier);
    }
  }
  flush_upload_batch();
  if (!resolved_transitions.empty()) {
    constexpr size_t kInlineResolved = 16;
    std::array<VkImageMemoryBarrier, kInlineResolved> inline_res_barriers{};
    std::vector<VkImageMemoryBarrier> heap_res_barriers;
    VkImageMemoryBarrier* res_barriers = inline_res_barriers.data();
    if (resolved_transitions.size() > kInlineResolved) {
      heap_res_barriers.resize(resolved_transitions.size());
      res_barriers = heap_res_barriers.data();
    }
    uint32_t res_count = 0;
    VkPipelineStageFlags res_src_stages = 0;
    for (ColorImage* img : resolved_transitions) {
      VkPipelineStageFlags src_s = 0;
      if (img->PrepareTransition(VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, kAllShaderReadStages,
                                 VK_ACCESS_SHADER_READ_BIT, res_barriers[res_count], src_s)) {
        res_src_stages |= src_s;
        ++res_count;
      }
    }
    if (res_count > 0) {
      vk.vkCmdPipelineBarrier(command_buffer_, res_src_stages, kAllShaderReadStages, 0, 0, nullptr,
                              0, nullptr, res_count, res_barriers);
    }
  }
  {
    // The render area is limited to the smallest attachment (a 64bpp color target is half as
    // tall as 32bpp depth at the same pitch). A larger attachment that holds nothing yet would
    // leave UNDEFINED with only that part written, so it is cleared to its own extent first.
    VkExtent2D smallest{UINT32_MAX, UINT32_MAX};
    auto take_extent = [&](ColorImage* image) {
      if (image) {
        smallest.width = std::min(smallest.width, image->extent().width);
        smallest.height = std::min(smallest.height, image->extent().height);
      }
    };
    for (uint32_t i = 0; i < draw.color_count; ++i) {
      take_extent(draw.colors[i]);
    }
    take_extent(draw.depth);
    auto clear_if_larger = [&](ColorImage* image, bool depth) {
      if (!image || image->initialized() || deferred_clears_.contains(image)) {
        return;
      }
      const VkExtent2D ext = image->extent();
      if (ext.width <= smallest.width && ext.height <= smallest.height) {
        return;
      }
      if (depth) {
        ExecuteDepthClear(image, {{0, 0}, ext}, {0.0f, 0});
      } else {
        ExecuteColorClear(image, {{0, 0}, ext}, VkClearColorValue{});
      }
    };
    for (uint32_t i = 0; i < draw.color_count; ++i) {
      clear_if_larger(draw.colors[i], false);
    }
    clear_if_larger(draw.depth, true);
  }
  VkExtent2D attachment_extent{UINT32_MAX, UINT32_MAX};
  std::array<VkRect2D, xenos::kMaxColorRenderTargets + 1> clear_areas{};
  uint32_t deferred_count = 0;
  bool has_uninitialized_sibling = false;
  // A deferred color clear is recorded with the image's own view, so it cannot
  // be folded into a pass whose attachment is a different (integer) view of the
  // same image: the clear value is in the image's float format.
  bool has_integer_attachment = false;
  for (uint32_t i = 0; i < draw.color_count; ++i) {
    ColorImage* image = draw.colors[i];
    if (!image) {
      continue;
    }
    has_integer_attachment |= draw.color_views[i] != VK_NULL_HANDLE;
    const auto ext = image->extent();
    attachment_extent.width = std::min(attachment_extent.width, ext.width);
    attachment_extent.height = std::min(attachment_extent.height, ext.height);
    if (auto it = deferred_clears_.find(image); it != deferred_clears_.end()) {
      clear_areas[deferred_count++] = it->second.area;
    } else if (!image->initialized()) {
      has_uninitialized_sibling = true;
    }
  }
  if (draw.depth) {
    const auto ext = draw.depth->extent();
    attachment_extent.width = std::min(attachment_extent.width, ext.width);
    attachment_extent.height = std::min(attachment_extent.height, ext.height);
    if (auto it = deferred_clears_.find(draw.depth); it != deferred_clears_.end()) {
      clear_areas[deferred_count++] = it->second.area;
    } else if (!draw.depth->initialized()) {
      has_uninitialized_sibling = true;
    }
  }
  if (attachment_extent.width == UINT32_MAX) {
    // Memexport-only draws have no attachments.
    attachment_extent = draw.memexport ? VkExtent2D{1, 1} : VkExtent2D{};
  }
  const bool fold_deferred =
      deferred_count > 0 && !has_integer_attachment &&
      CanFoldDeferredClears(std::span<const VkRect2D>(clear_areas.data(), deferred_count),
                            covered, attachment_extent, has_uninitialized_sibling);
  if (fold_deferred) {
    ++stats_.load_clear_folded;
  }
  if (deferred_count > 0 && !fold_deferred) {
    for (uint32_t i = 0; i < draw.color_count; ++i) {
      if (draw.colors[i]) FlushDeferredClear(draw.colors[i]);
    }
    if (draw.depth) FlushDeferredClear(draw.depth);
  }

  std::array<VkRenderingAttachmentInfo, xenos::kMaxColorRenderTargets> colors{};
  VkRenderingAttachmentInfo depth{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
  rendering.layerCount = 1;
  rendering.colorAttachmentCount = draw.color_count;
  rendering.pColorAttachments = colors.data();
  bool needs_full_clear = false;
  const VkExtent2D fold_clear_extent = fold_deferred ? clear_areas[0].extent : VkExtent2D{};
  std::array<VkImageMemoryBarrier, xenos::kMaxColorRenderTargets + 2> att_barriers{};
  uint32_t att_barrier_count = 0;
  VkPipelineStageFlags att_src_stages = 0;
  VkPipelineStageFlags att_dst_stages = 0;
  for (uint32_t i = 0; i < draw.color_count; ++i) {
    auto& color = colors[i];
    color.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ColorImage* image = draw.colors[i];
    if (!image) {
      continue;
    }
    color.loadOp = image->initialized() ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
    if (fold_deferred) {
      if (auto it = deferred_clears_.find(image); it != deferred_clears_.end()) {
        color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        color.clearValue = it->second.value;
        deferred_clears_.erase(it);
      }
    }
    needs_full_clear |= color.loadOp == VK_ATTACHMENT_LOAD_OP_CLEAR && !fold_deferred;
    color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    color.imageView = draw.color_views[i] != VK_NULL_HANDLE ? draw.color_views[i] : image->view();
    color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    VkPipelineStageFlags src_s = 0;
    constexpr VkPipelineStageFlags kColorStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (image->PrepareTransition(color.imageLayout, kColorStage,
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                 att_barriers[att_barrier_count], src_s)) {
      ++att_barrier_count;
      att_src_stages |= src_s;
      att_dst_stages |= kColorStage;
    }
  }
  bool depth_needs_full_clear = false;
  if (draw.depth) {
    const bool depth_deferred = fold_deferred && deferred_clears_.contains(draw.depth);
    depth_needs_full_clear = !draw.depth->initialized() && !depth_deferred;
  }
  const bool any_needs_full_clear = needs_full_clear || depth_needs_full_clear;
  uint32_t inline_slot = UINT32_MAX;
  bool fold_inline = false;
  // A pass rendering through an integer view cannot take an averaging resolve into the float
  // destination (the resolve view would have another format), so that resolve is recorded alone.
  if (!draw.memexport && inline_resolve && !dest_used_as_texture && !has_integer_attachment &&
      inline_resolve->destination.get() != draw.depth) {
    uint32_t source_matches = 0;
    bool dest_in_colors = false;
    for (uint32_t i = 0; i < draw.color_count; ++i) {
      if (draw.colors[i] == inline_resolve->source.get()) {
        inline_slot = i;
        ++source_matches;
      }
      if (draw.colors[i] == inline_resolve->destination.get()) {
        dest_in_colors = true;
      }
    }
    if (source_matches == 1 && !dest_in_colors &&
        CanFoldInlineMsaaResolve(
            inline_resolve->depth_descriptor != SIZE_MAX,
            inline_resolve->color_descriptor != SIZE_MAX, inline_resolve->format_convert,
            inline_resolve->source == inline_resolve->destination, inline_resolve->source->samples(),
            inline_resolve->destination->samples(), inline_resolve->source->format(),
            inline_resolve->destination->format(), inline_resolve->source->aspects(),
            inline_resolve->destination->aspects(), inline_resolve->source->array_layers(),
            inline_resolve->destination->array_layers(), inline_resolve->destination_layer,
            inline_resolve->source_offset, inline_resolve->destination_offset,
            inline_resolve->source->extent(), inline_resolve->destination->extent(),
            inline_resolve->extent, attachment_extent, covered, any_needs_full_clear,
            fold_deferred, fold_clear_extent)) {
      fold_inline = true;
    }
  }
  if (fold_inline) {
    rendering.renderArea = {{0, 0}, inline_resolve->extent};
  } else if (fold_deferred) {
    rendering.renderArea = {{0, 0}, fold_clear_extent};
  } else if (any_needs_full_clear) {
    rendering.renderArea = {{0, 0}, attachment_extent};
  } else {
    // At least 1x1: an empty render area is invalid, and IssueDraw already dropped draws that
    // cover nothing.
    rendering.renderArea = {{0, 0},
                            {std::max(1u, std::min(covered.width, attachment_extent.width)),
                             std::max(1u, std::min(covered.height, attachment_extent.height))}};
  }
  const size_t dead_scan_start = fold_inline ? next_command_index + 1 : next_command_index;
  for (uint32_t i = 0; i < draw.color_count; ++i) {
    ColorImage* image = draw.colors[i];
    if (!image) {
      continue;
    }
    if (fold_inline && i == inline_slot) {
      const bool cleared_after =
          inline_resolve->clear_color &&
          RectCoversRect({inline_resolve->source_offset, inline_resolve->extent},
                         rendering.renderArea);
      colors[i].storeOp =
          (cleared_after || IsAttachmentDeadAfterRun(image, dead_scan_start, rendering.renderArea))
              ? VK_ATTACHMENT_STORE_OP_DONT_CARE
              : VK_ATTACHMENT_STORE_OP_STORE;
    } else if (IsAttachmentDeadAfterRun(image, dead_scan_start, rendering.renderArea)) {
      colors[i].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
    }
    if (colors[i].storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) {
      ++stats_.dont_care_color;
    }
  }
  if (fold_inline) {
    ++stats_.inline_resolves;
    deferred_clears_.erase(inline_resolve->destination.get());
    VkPipelineStageFlags src_s = 0;
    constexpr VkPipelineStageFlags kColorStage = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (inline_resolve->destination->PrepareTransition(
            VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, kColorStage,
            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, att_barriers[att_barrier_count], src_s)) {
      ++att_barrier_count;
      att_src_stages |= src_s;
      att_dst_stages |= kColorStage;
    }
    colors[inline_slot].resolveMode = VK_RESOLVE_MODE_AVERAGE_BIT;
    colors[inline_slot].resolveImageView = inline_resolve->destination->view();
    colors[inline_slot].resolveImageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  }
  if (draw.depth) {
    depth.loadOp =
        draw.depth->initialized() ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
    depth.clearValue.depthStencil = {0.0f, 0};
    if (fold_deferred) {
      if (auto it = deferred_clears_.find(draw.depth); it != deferred_clears_.end()) {
        depth.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
        depth.clearValue.depthStencil = it->second.value.depthStencil;
        deferred_clears_.erase(it);
      }
    }
    depth.storeOp =
        IsAttachmentDeadAfterRun(draw.depth, dead_scan_start, rendering.renderArea)
            ? VK_ATTACHMENT_STORE_OP_DONT_CARE
            : VK_ATTACHMENT_STORE_OP_STORE;
    if (depth.storeOp == VK_ATTACHMENT_STORE_OP_DONT_CARE) {
      ++stats_.dont_care_depth;
    }
    depth.imageView = draw.depth->view();
    depth.imageLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
    VkPipelineStageFlags src_s = 0;
    constexpr VkPipelineStageFlags kDepthStage =
        VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
    if (draw.depth->PrepareTransition(depth.imageLayout, kDepthStage,
                                      VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                      att_barriers[att_barrier_count], src_s)) {
      ++att_barrier_count;
      att_src_stages |= src_s;
      att_dst_stages |= kDepthStage;
    }
    rendering.pDepthAttachment = rendering.pStencilAttachment = &depth;
  }
  if (att_barrier_count > 0) {
    vk.vkCmdPipelineBarrier(command_buffer_, att_src_stages, att_dst_stages, 0, 0, nullptr, 0,
                            nullptr, att_barrier_count, att_barriers.data());
  }
  if (draw.memexport) {
    // Earlier draws reading the memory this one writes must be done.
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = shared_vertex_->buffer();
    barrier.size = VK_WHOLE_SIZE;
    vk.vkCmdPipelineBarrier(command_buffer_, kSharedMemoryShaderStages, kSharedMemoryShaderStages,
                            0, 0, nullptr, 1, &barrier, 0, nullptr);
  }
  ++stats_.render_passes;
  if (execute_chunks) {
    rendering.flags |= VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
  }
  gpu_pass_timer_.BeginPass(draw.color_count ? GpuPass::kColor : GpuPass::kDepth);
  vk.vkCmdBeginRendering(command_buffer_, &rendering);
  DrawRenderState state;
  uint32_t recorded_draws = 0;
  if (execute_chunks) {
    execute_commands_scratch_.clear();
    for (size_t i = first_chunk; i < end_chunk; ++i) {
      const auto& job = draw_recorder_->job(i);
      execute_commands_scratch_.push_back(job.commands);
      recorded_draws += job.recorded;
      stats_.draws_dropped += job.dropped;
      stats_.pipeline_us += job.pipeline_wait_ns / 1000;
      stats_.threaded_ns += job.record_ns;
    }
    stats_.threaded_draws += recorded_draws;
    stats_.threaded_chunks += end_chunk - first_chunk;
    cmd_execute_commands_(command_buffer_, uint32_t(execute_commands_scratch_.size()),
                          execute_commands_scratch_.data());
    // The chunks hold every draw of the run.
    commands = {};
  }
  // A frame that never reaches IssueSwap still starts with a fresh budget on the next guest
  // frame; a mid-frame flush of the same frame keeps what it has already used.
  if (guest_frame_count() != pipeline_wait_budget_frame_) {
    pipeline_wait_used_us_ = 0;
    pipeline_wait_budget_frame_ = guest_frame_count();
  }
  // Bound how long this frame's draws may block on pipelines still being created.
  const bool wait_budget = REXCVAR_GET(async_shader_compilation) && pipeline_creation_;
  const uint64_t budget_us =
      wait_budget ? uint64_t(REXCVAR_GET(pipeline_wait_budget_ms)) * 1000 : 0;
  for (const auto& command : commands) {
    auto& pass = pending_passes_[std::get<QueuedDraw>(command).pass_index];
    std::optional<uint64_t> max_wait_us;
    if (wait_budget) {
      max_wait_us = pipeline_wait_used_us_ < budget_us ? budget_us - pipeline_wait_used_us_ : 0;
    }
    const DrawPass::RecordResult result =
        pass.Record(command_buffer_, attachment_extent, state, max_wait_us);
    // Record waits for the pipeline if a creation thread is still making it; that block is what
    // pipeline_ms measures, whether or not the draw could be recorded.
    const uint64_t wait_us = pass.TakePipelineWaitNs() / 1000;
    stats_.pipeline_us += wait_us;
    stats_.pipeline_max_us = std::max(stats_.pipeline_max_us, wait_us);
    if (wait_budget && !pass.HasUnboundedPipelineWait()) {
      // Memexport and EDRAM depth-clear draws wait without a deadline; that time must not eat
      // the budget the other draws in this frame can still use.
      pipeline_wait_used_us_ += wait_us;
    }
    if (result == DrawPass::RecordResult::kDeferred) {
      // Its pipeline was still being created at the deadline. The draw is skipped for this frame
      // only; the pipeline creation keeps running and a later frame records it.
      ++stats_.draws_deferred;
      ++left_out_draws_;
      ++left_out_.draws;
      continue;
    }
    if (result == DrawPass::RecordResult::kDropped) {
      // Its pipeline could not be created, so the draw is dropped as when the pipeline failed
      // while the draw was queued.
      ++stats_.draws_dropped;
      ++left_out_draws_;
      continue;
    }
    ++recorded_draws;
  }
  stats_.recorded_draws += recorded_draws;
  vk.vkCmdEndRendering(command_buffer_);
  gpu_pass_timer_.EndPass();
  if (fold_inline) {
    inline_resolve->destination->Transition(command_buffer_,
                                            VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                            kAllShaderReadStages, VK_ACCESS_SHADER_READ_BIT);
    if (inline_resolve->clear_color) {
      if (inline_resolve->source_offset.x == 0 && inline_resolve->source_offset.y == 0 &&
          inline_resolve->source->initialized()) {
        VkClearValue cv{};
        cv.color = inline_resolve->clear;
        DeferClear(inline_resolve->source.get(), {{0, 0}, inline_resolve->extent}, cv, false);
      } else {
        FlushDeferredClear(inline_resolve->source.get());
        ExecuteColorClear(inline_resolve->source.get(),
                          {inline_resolve->source_offset, inline_resolve->extent},
                          inline_resolve->clear);
      }
    }
  }
  if (draw.memexport) {
    // Make the exported data visible to later draws, copies and readback.
    VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
    barrier.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.buffer = shared_vertex_->buffer();
    barrier.size = VK_WHOLE_SIZE;
    vk.vkCmdPipelineBarrier(command_buffer_, kSharedMemoryShaderStages,
                            kSharedMemoryShaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                            nullptr, 1, &barrier, 0, nullptr);
  }
  return fold_inline;
}

void NativeCommandProcessor::RecordTargetClear(const QueuedTargetClear& clear) {
  const auto full_extent = clear.target->extent();
  if (!clear.target->initialized() && !CoversFullExtent(clear.area, full_extent)) {
    if (clear.depth) {
      ExecuteDepthClear(clear.target.get(), {{0, 0}, full_extent}, {0.0f, 0});
    } else {
      ExecuteColorClear(clear.target.get(), {{0, 0}, full_extent}, VkClearColorValue{});
    }
  }
  if (clear.area.offset.x == 0 && clear.area.offset.y == 0 && clear.target->initialized()) {
    DeferClear(clear.target.get(), clear.area, clear.value, clear.depth);
    return;
  }
  FlushDeferredClear(clear.target.get());
  if (clear.depth) {
    ExecuteDepthClear(clear.target.get(), clear.area, clear.value.depthStencil);
  } else {
    ExecuteColorClear(clear.target.get(), clear.area, clear.value.color);
  }
}

static void TransitionTwoImages(VkCommandBuffer cmd, const ui::vulkan::VulkanDevice& dev,
                                ColorImage& first, VkImageLayout first_layout,
                                VkPipelineStageFlags first_stage, VkAccessFlags first_access,
                                ColorImage& second, VkImageLayout second_layout,
                                VkPipelineStageFlags second_stage, VkAccessFlags second_access) {
  if (&first == &second) {
    first.Transition(cmd, first_layout, first_stage, first_access);
    second.Transition(cmd, second_layout, second_stage, second_access);
    return;
  }
  std::array<VkImageMemoryBarrier, 2> barriers{};
  uint32_t count = 0;
  VkPipelineStageFlags src_stages = 0;
  VkPipelineStageFlags dst_stages = 0;
  VkPipelineStageFlags s0 = 0;
  if (first.PrepareTransition(first_layout, first_stage, first_access, barriers[count], s0)) {
    src_stages |= s0;
    dst_stages |= first_stage;
    ++count;
  }
  VkPipelineStageFlags s1 = 0;
  if (second.PrepareTransition(second_layout, second_stage, second_access, barriers[count], s1)) {
    src_stages |= s1;
    dst_stages |= second_stage;
    ++count;
  }
  if (count) {
    dev.functions().vkCmdPipelineBarrier(cmd, src_stages, dst_stages, 0, 0, nullptr, 0, nullptr,
                                         count, barriers.data());
  }
}

void NativeCommandProcessor::RecordTileTransfer(const QueuedTileTransfer& transfer) {
  FlushDeferredClear(transfer.source.get());
  FlushDeferredClear(transfer.destination.get());
  auto& destination = *transfer.destination;
  if (!transfer.source->initialized()) {
    // Nothing was ever drawn to the aliased tiles.
    return;
  }
  if (!destination.initialized()) {
    // Unowned EDRAM outside the copied tiles reads as zero bits.
    if (destination.aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) {
      ExecuteDepthClear(&destination, {{0, 0}, destination.extent()}, {0.0f, 0});
    } else {
      destination.Clear(command_buffer_, {});
    }
  }
  constexpr auto transfer_stage = VK_PIPELINE_STAGE_TRANSFER_BIT;
  TransitionTwoImages(command_buffer_, *vulkan_device_, *transfer.source,
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transfer_stage,
                      VK_ACCESS_TRANSFER_READ_BIT, destination,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, transfer_stage,
                      VK_ACCESS_TRANSFER_WRITE_BIT);
  vulkan_device_->functions().vkCmdCopyImage(
      command_buffer_, transfer.source->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
      destination.image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, uint32_t(transfer.copies.size()),
      transfer.copies.data());
}

void NativeCommandProcessor::RecordResolve(const QueuedResolve& resolve) {
  ++stats_.separate_resolves;
  FlushDeferredClear(resolve.source.get());
  FlushDeferredClear(resolve.destination.get());
  if (resolve.depth_descriptor != SIZE_MAX) {
    ++stats_.depth_resolves;
    if (!resolve.source->initialized()) {
      ExecuteDepthClear(resolve.source.get(), {{0, 0}, resolve.source->extent()}, {0.0f, 0});
    }
    gpu_pass_timer_.BeginPass(GpuPass::kDepthResolve);
    constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    TransitionTwoImages(command_buffer_, *vulkan_device_, *resolve.source,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, compute,
                        VK_ACCESS_SHADER_READ_BIT, *resolve.destination, VK_IMAGE_LAYOUT_GENERAL,
                        compute, VK_ACCESS_SHADER_WRITE_BIT);
    depth_resolve_->Record(command_buffer_, resolve.depth_descriptor, resolve.source->depth_view(),
                           resolve.destination->depth_view(),
                           {resolve.source_offset, resolve.extent}, resolve.destination_offset,
                           resolve.source->samples() != VK_SAMPLE_COUNT_1_BIT, resolve.depth_sample,
                           resolve.depth_scale);
    gpu_pass_timer_.EndPass();
    return;
  }
  const auto& vk = vulkan_device_->functions();
  if (!resolve.source->initialized()) {
    resolve.source->Clear(command_buffer_, {});
  }
  gpu_pass_timer_.BeginPass(GpuPass::kColorResolve);
  if (resolve.color_descriptor != SIZE_MAX) {
    ++stats_.compute_color_resolves;
    constexpr auto compute = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    TransitionTwoImages(command_buffer_, *vulkan_device_, *resolve.source,
                        VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, compute,
                        VK_ACCESS_SHADER_READ_BIT, *resolve.destination, VK_IMAGE_LAYOUT_GENERAL,
                        compute, VK_ACCESS_SHADER_WRITE_BIT);
    color_resolve_->Record(command_buffer_, resolve.color_descriptor, resolve.source->view(),
                           resolve.destination->view(), {resolve.source_offset, resolve.extent},
                           resolve.destination_offset, resolve.color_sample,
                           resolve.destination->format(),
                           resolve.source->samples() != VK_SAMPLE_COUNT_1_BIT,
                           resolve.exp_bias_scale, resolve.destination_layer);
  } else {
    constexpr auto transfer = VK_PIPELINE_STAGE_TRANSFER_BIT;
    TransitionTwoImages(command_buffer_, *vulkan_device_, *resolve.source,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, transfer,
                        VK_ACCESS_TRANSFER_READ_BIT, *resolve.destination,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, transfer,
                        VK_ACCESS_TRANSFER_WRITE_BIT);
    VkImageCopy copy{};
    copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.srcOffset = {resolve.source_offset.x, resolve.source_offset.y, 0};
    copy.dstOffset = {resolve.destination_offset.x, resolve.destination_offset.y, 0};
    copy.extent = {resolve.extent.width, resolve.extent.height, 1};
    if (resolve.format_convert) {
      VkImageBlit blit{};
      blit.srcSubresource = copy.srcSubresource;
      blit.dstSubresource = copy.dstSubresource;
      blit.srcOffsets[0] = copy.srcOffset;
      blit.srcOffsets[1] = {copy.srcOffset.x + int32_t(copy.extent.width),
                            copy.srcOffset.y + int32_t(copy.extent.height), 1};
      blit.dstOffsets[0] = copy.dstOffset;
      blit.dstOffsets[1] = {copy.dstOffset.x + int32_t(copy.extent.width),
                            copy.dstOffset.y + int32_t(copy.extent.height), 1};
      cmd_blit_image_(command_buffer_, resolve.source->image(),
                      VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, resolve.destination->image(),
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_NEAREST);
    } else if (resolve.source->samples() == VK_SAMPLE_COUNT_1_BIT) {
      vk.vkCmdCopyImage(command_buffer_, resolve.source->image(),
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, resolve.destination->image(),
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    } else {
      const VkImageResolve region{copy.srcSubresource, copy.srcOffset, copy.dstSubresource,
                                  copy.dstOffset, copy.extent};
      cmd_resolve_image_(command_buffer_, resolve.source->image(),
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, resolve.destination->image(),
                         VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    }
  }
  gpu_pass_timer_.EndPass();
  resolve.destination->Transition(command_buffer_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  kAllShaderReadStages, VK_ACCESS_SHADER_READ_BIT);
  if (resolve.clear_color) {
    if (resolve.source_offset.x == 0 && resolve.source_offset.y == 0 &&
        resolve.source->initialized()) {
      VkClearValue cv{};
      cv.color = resolve.clear;
      DeferClear(resolve.source.get(), {{0, 0}, resolve.extent}, cv, false);
    } else {
      FlushDeferredClear(resolve.source.get());
      ExecuteColorClear(resolve.source.get(), {resolve.source_offset, resolve.extent},
                        resolve.clear);
    }
  }
}

void NativeCommandProcessor::LogFrameTiming(const FrameTiming& frame, const char* result) {
  frame_timing_ << frame.swap << ',' << frame.address << ',' << frame.extent.width << ','
                << frame.extent.height << ',' << frame.ready_ns << ',' << result << '\n';
  if (frame.swap % 60 == 0) {
    frame_timing_.flush();
  }
}

// The same line as VulkanCommandProcessor::LogGpuWait, from the guest's swaps (see the header).
void NativeCommandProcessor::LogGpuWait() {
  const int64_t now_us =
      std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
          .count();
  frame_pacing_.Frame(now_us);
  if (SlowMinutes::Minute minute; slow_minutes_.Frame(now_us, uint64_t(gpu_wait_us_), minute)) {
    REXGPU_INFO("Native Vulkan: {} {:.1f} FPS in the last minute (best so far {:.1f}), {:.0f} % of it waiting for the GPU",
                minute.slow ? "slow," : "back to speed,", minute.fps, minute.best_fps, minute.wait_percent);
  }
  if (SlowDips::Dip dip; slow_dips_.Frame(now_us, uint64_t(gpu_wait_us_), dip)) {
    REXGPU_INFO("Native Vulkan: a drop of {:.0f} s to {:.1f} FPS (usual {:.1f}), {:.0f} % of it waiting for the GPU, core speed {:.0f}",
                dip.seconds, dip.fps, dip.usual_fps, dip.wait_percent, CoreSpeed());
  }
  if (gpu_wait_since_us_ == 0) {
    gpu_wait_since_us_ = now_us;
    gpu_wait_us_ = 0;
    gpu_wait_frames_ = 0;
    rex::thread::LogWaitStats(0);  // the baseline: the wait counts from the first frame on
    return;
  }
  const int64_t window_us = gpu_wait_reports_ == 0 ? 30000000 : gpu_wait_reports_ == 1 ? 90000000 : 600000000;
  const int64_t span_us = now_us - gpu_wait_since_us_;
  if (span_us < window_us || gpu_wait_frames_ == 0) return;
  const double frame_ms = span_us / 1000.0 / double(gpu_wait_frames_);
  const double wait_ms = gpu_wait_us_ / 1000.0 / double(gpu_wait_frames_);
  REXGPU_INFO(
      "Native Vulkan: {:.1f} FPS over {:.0f} s, {:.2f} ms per frame, of it {:.2f} ms waiting for the GPU ({:.0f} %)",
      gpu_wait_frames_ * 1000000.0 / double(span_us), span_us / 1000000.0, frame_ms, wait_ms,
      frame_ms > 0 ? 100.0 * wait_ms / frame_ms : 0.0);
  // How even they came: an average hides stutters.
  const FramePacing::Summary pacing = frame_pacing_.Summarize();
  REXGPU_INFO("Native Vulkan: 1 % low {:.1f} FPS, 0.1 % low {:.1f} FPS, worst frame {:.0f} ms, {} of {} frames over twice the median of {:.1f} ms",
              pacing.low_1_fps, pacing.low_01_fps, pacing.worst_ms, pacing.stutters, pacing.frames, pacing.median_ms);
  REXGPU_INFO("Native Vulkan: core speed {:.0f}", CoreSpeed());
  frame_pacing_.Reset();
  // Which threads spent that window in the guest's wait loops, and how (Core of Light #136).
  rex::thread::LogWaitStats(span_us / 1000000.0);
  ++gpu_wait_reports_;
  gpu_wait_since_us_ = now_us;
  gpu_wait_us_ = 0;
  gpu_wait_frames_ = 0;
}

void NativeCommandProcessor::RunFailTest() {
  const uint32_t frame = fail_test_frames_++;
  const auto now = [frame](std::string_view kind) {
    return system::GpuFailTestFrame(kind) == std::optional<uint32_t>(frame);
  };
  if (now("lost")) {
    REXGPU_WARN("native_fail_test: the graphics device counts as lost from here");
    graphics_system_->OnHostGpuLossFromAnyThread(true);
  } else if (now("crash")) {
    REXGPU_WARN("native_fail_test: the renderer crashes here");
    // Nothing is ever mapped at the first page. Volatile: the compiler must not leave it out.
    volatile uintptr_t nowhere = 16;
    *reinterpret_cast<volatile uint32_t*>(nowhere) = 0;
  } else if (now("hang") || now("slow")) {
    // As a wait for the graphics card in RetireFrame, without giving it anything to do.
    const bool forever = now("hang");
    REXGPU_WARN("native_fail_test: the renderer stops here");
    system::NoteGpuAnswering(false);
    do {
      std::this_thread::sleep_for(std::chrono::seconds(15));
    } while (forever);
    system::NoteGpuAnswering(true);
  }
}

bool NativeCommandProcessor::RetireFrame(FrameSlot& frame) {
  if (!frame.submitted) {
    return true;
  }
  const auto& vk = vulkan_device_->functions();
  VkResult result = vk.vkGetFenceStatus(vulkan_device_->device(), frame.fence);
  if (result == VK_NOT_READY) {
    const auto wait_start = std::chrono::steady_clock::now();
    // A frame takes milliseconds, and a driver that resets the card reports the lost device by
    // itself. Longer than this, the start guard knows it, should the game be ended meanwhile.
    constexpr uint64_t kPatienceNs = 8'000'000'000;
    result = vk.vkWaitForFences(vulkan_device_->device(), 1, &frame.fence, VK_TRUE, kPatienceNs);
    if (result == VK_TIMEOUT) {
      REXGPU_ERROR("Native Vulkan: the graphics card has not finished a frame for {} s, waiting on",
                   kPatienceNs / 1'000'000'000);
      system::NoteGpuAnswering(false);
      result = vk.vkWaitForFences(vulkan_device_->device(), 1, &frame.fence, VK_TRUE, UINT64_MAX);
      system::NoteGpuAnswering(true);
      REXGPU_WARN("Native Vulkan: the graphics card answers again ({})", int(result));
    }
    const uint64_t waited_us = uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                            std::chrono::steady_clock::now() - wait_start)
                                            .count());
    ++stats_.fence_blocks;
    stats_.fence_wait_us += waited_us;
    gpu_wait_us_ += waited_us;
  }
  if (result != VK_SUCCESS && result != VK_ERROR_DEVICE_LOST) {
    return false;
  }
  if (frame.frame) {
    LogFrameTiming(*frame.frame, result == VK_SUCCESS ? "rendered" : "gpu_failed");
    frame.frame.reset();
  }
  FreeResolveDescriptors(frame.commands);
  // A fence also waits for every earlier submission to the queue; advance
  // clock_.retired BEFORE clearing kept_textures / kept_images so purges and
  // descriptor-set reclamation see the updated retired submission.
  if (result == VK_SUCCESS) {
    gpu_pass_timer_.Collect(uint32_t(&frame - frames_.data()), stats_.gpu);
    clock_.retired = std::max(clock_.retired, frame.submission);
    draw_uploads_->Reclaim(clock_.retired);
  }
  frame.commands.clear();
  frame.passes.clear();
  ReleaseTextureOps(frame.texture_ops);
  frame.kept_textures.clear();
  frame.kept_images.clear();
  const uint32_t frame_index = uint32_t(&frame - frames_.data());
  for (auto& [key, bindings] : draw_bindings_) {
    bindings->ReclaimTextureSets(clock_.retired);
    bindings->ReleaseFrameTextureSets(frame_index);
  }
  frame.submitted = false;
  if (result == VK_ERROR_DEVICE_LOST) {
    graphics_system_->OnHostGpuLossFromAnyThread(true);
  }
  return result == VK_SUCCESS;
}

bool NativeCommandProcessor::RetireAllSubmissions() {
  bool retired = true;
  for (uint32_t i = 0; i < kMaxFramesInFlight; ++i) {
    retired &= RetireFrame(frames_[(current_frame_ + i) % kMaxFramesInFlight]);
  }
  return retired;
}

void NativeCommandProcessor::WaitForAllSubmissions() {
  const bool any_submitted =
      std::ranges::any_of(frames_, [](const FrameSlot& frame) { return frame.submitted; });
  if (!RetireAllSubmissions() && any_submitted) {
    auto queue = vulkan_device_->AcquireQueue(vulkan_device_->queue_family_graphics_compute(), 0);
    vulkan_device_->functions().vkQueueWaitIdle(queue.queue());
  }
  for (auto& frame : frames_) {
    FreeResolveDescriptors(frame.commands);
    frame.commands.clear();
    frame.passes.clear();
    ReleaseTextureOps(frame.texture_ops);
    frame.kept_textures.clear();
    frame.kept_images.clear();
    frame.frame.reset();
    frame.submitted = false;
  }
  for (auto& [key, bindings] : draw_bindings_) {
    bindings->ReclaimTextureSets(clock_.retired);
    for (uint32_t f = 0; f <= DrawBindings::kPendingTextureSetSlot; ++f) {
      bindings->ReleaseFrameTextureSets(f);
    }
  }
  InvalidateConstantState();
}

void NativeCommandProcessor::LogLeftOutDraws() {
  if (!left_out_.draws) {
    return;
  }
  using namespace std::chrono;
  const auto now = steady_clock::now();
  if (left_out_.draws != left_out_.draws_seen) {
    if (!left_out_.draws_seen) {
      left_out_.first = now;
    }
    left_out_.draws_seen = left_out_.draws;
    left_out_.last = now;
    if (!left_out_.still_logged && now - left_out_.first >= seconds(60)) {
      left_out_.still_logged = true;
      REXGPU_INFO(
          "Native Vulkan: draws are left out since 60 s, their pipelines aren't made yet ({} so far)",
          left_out_.draws);
    }
  } else if (now - left_out_.last >= seconds(5)) {
    REXGPU_INFO(
        "Native Vulkan: {} draws were left out within {:.1f} s until their pipelines were made "
        "({} new pipelines were not in the stored list)",
        left_out_.draws, duration<double>(left_out_.last - left_out_.first).count(),
        left_out_.new_pipelines);
    left_out_ = {};
  }
}

void NativeCommandProcessor::IssueSwap(uint32_t frontbuffer_ptr, uint32_t width, uint32_t height) {
  // Every guest swap counts as a frame, the ones that present nothing too (the guest's frame rate).
  ++gpu_wait_frames_;
  LogGpuWait();
  LogLeftOutDraws();
  if (texture_cache_) {
    texture_cache_->TrimResolveImages();
    texture_cache_->UpdatePatchedTextures();
    texture_cache_->LimitMemory();
  }
  auto* presenter = graphics_system_->presenter();
  bool swap_scaled = true;
  std::optional<VkExtent2D> resolved_extent;
  if (const auto resolved = resolved_images().find(frontbuffer_ptr & (kPhysicalMemorySize - 1));
      resolved != resolved_images().end()) {
    resolved_extent = resolved->second.image->extent();
    swap_scaled = resolved->second.resolution_scaled;
  }
  const uint32_t sx = swap_scaled ? draw_resolution_scale_x_ : 1;
  const uint32_t sy = swap_scaled ? draw_resolution_scale_y_ : 1;
  const uint32_t scaled_width = width * sx;
  const uint32_t scaled_height = height * sy;
  const VkExtent2D output_extent =
      GetSwapOutputExtent({scaled_width, scaled_height}, resolved_extent);
  uint32_t display_width = width;
  uint32_t display_height = height;
  if (REXCVAR_GET(present_use_actual_aspect)) {
    int32_t configured_width = 0;
    int32_t configured_height = 0;
    if (video_mode_util::TryParseResolutionPreset(REXCVAR_GET(resolution), configured_width,
                                                  configured_height) &&
        configured_width > 0 && configured_height > 0) {
      display_width = uint32_t(configured_width);
      display_height = uint32_t(configured_height);
    } else {
      display_width = output_extent.width;
      display_height = output_extent.height;
    }
  }
  RefreshDebugStatsEnabled();
  const bool time_swap = debug_stats_enabled_;
  std::chrono::steady_clock::time_point swap_start{};
  if (time_swap) {
    swap_start = std::chrono::steady_clock::now();
    if (last_swap_time_) {
      ++stats_.frames;
      stats_.frame_ns += uint64_t(
          std::chrono::duration_cast<std::chrono::nanoseconds>(swap_start - *last_swap_time_)
              .count());
    }
    last_swap_time_ = swap_start;
  } else {
    last_swap_time_.reset();
  }
  const bool ready = presenter && output_extent.width && output_extent.height &&
                     presenter->RefreshGuestOutput(
                         output_extent.width, output_extent.height, display_width, display_height,
                         [this, output_extent,
                          frontbuffer_ptr](ui::Presenter::GuestOutputRefreshContext& context) {
                           return RenderGuestOutput(context, output_extent, frontbuffer_ptr);
                         });
  if (time_swap) {
    stats_.swap_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                   std::chrono::steady_clock::now() - swap_start)
                                   .count());
  }
  const bool fresh = ready && presented_ && presented_->TakeResolvedOutput();
  if (ready && presented_ && started_frames_ <= kStartedFrames) {
    started_frames_ += started_frames_ < kStartedFrames;
    // Frames made are not frames seen: the window may refuse every one of them.
    if (started_frames_ == kStartedFrames && presenter->painted_frames() >= kStartedFrames) {
      ++started_frames_;
      system::NoteGpuRunning();
    }
  }
  if (fail_test_) {
    RunFailTest();
  }
  // Creation threads compile while the next frame is queued: count what finished, without
  // waiting for the jobs the frame that is starting will need.
  TakePipelineStats();
  if (preload_start_ && pipeline_creation_ && pipeline_creation_->PreloadsDone()) {
    REXGPU_INFO("Native Vulkan: the stored pipelines were ready after {:.1f} s, at frame {}",
                std::chrono::duration<double>(std::chrono::steady_clock::now() - *preload_start_)
                    .count(),
                guest_frame_count());
    preload_start_.reset();
  }
  if (index_cache_ && (guest_frame_count() % 60) == 0) {
    index_cache_->ClearRecentInvalidations();
  }
  if (guest_frame_count() % kShaderVolatileFrames == 0) {
    std::fill(shader_volatile_pages_.begin(), shader_volatile_pages_.end(), 0);
  }
  if (guest_frame_count() > 0 && (guest_frame_count() % kStatsReportFrames) == 0) {
    // Report this window's delta, then start a new one; the lifetime totals stay for shutdown.
    AddWindowStatsToTotal();
    LogFrameStats(stats_, guest_frame_count());
    stats_ = {};
  }
  const size_t created_pipelines = pipeline_count_.load(std::memory_order_acquire);
  const size_t saved_pipelines = saved_pipeline_count_.load(std::memory_order_acquire);
  if (ShouldAttemptBackgroundPipelineSave(!pipelines_.unreported.empty(), created_pipelines,
                                          saved_pipelines, guest_frame_count(),
                                          last_pipeline_save_attempt_swap_,
                                          last_pipeline_created_swap_)) {
    // On another thread: the GPU worker does not wait for the file in the middle of a frame.
    // Wait for a quiet frame: creation jobs still queued or running would only make the write
    // take the cache lock again later. The attempt frame backs off even if the thread cannot
    // start or its try_to_lock is skipped, so a burst cannot spawn a writer every swap.
    last_pipeline_save_attempt_swap_ = guest_frame_count();
    SavePipelineCache(true);
  } else if (ShouldWriteStoredPipelines(guest_frame_count(), last_stored_pipelines_write_swap_)) {
    last_stored_pipelines_write_swap_ = guest_frame_count();
    WriteStoredPipelines();
  }
  // A new frame gets the whole pipeline_wait_budget_ms again.
  pipeline_wait_used_us_ = 0;
  if (!frame_timing_.is_open()) {
    return;
  }
  using namespace std::chrono;
  const FrameTiming timing{
      guest_frame_count(),
      frontbuffer_ptr,
      output_extent,
      duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count()};
  if (!ready) {
    LogFrameTiming(timing, "refresh_failed");
  } else if (!presented_) {
    LogFrameTiming(timing, "missing");
  } else if (!fresh) {
    LogFrameTiming(timing, "stale");
  } else {
    frames_[last_submitted_frame_].frame = timing;
  }
}

bool NativeCommandProcessor::BeginCommands() {
  const auto& vk = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  // Only the slot submitted kMaxFramesInFlight submissions ago is waited for.
  auto& frame = frames_[current_frame_];
  if (!RetireFrame(frame)) {
    return false;
  }
  if (vk.vkResetFences(device, 1, &frame.fence) != VK_SUCCESS ||
      vk.vkResetCommandPool(device, frame.command_pool, 0) != VK_SUCCESS) {
    return false;
  }
  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (vk.vkBeginCommandBuffer(frame.command_buffer, &begin) != VK_SUCCESS) {
    return false;
  }
  command_buffer_ = frame.command_buffer;
  gpu_pass_timer_.Begin(*vulkan_device_, command_buffer_, current_frame_, debug_stats_enabled_);
  presented_.reset();
  return true;
}

void NativeCommandProcessor::RecordBufferUploads(std::span<const FrameCommand> commands) {
  const auto& vk = vulkan_device_->functions();
  VkBufferMemoryBarrier pre{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  pre.srcAccessMask =
      VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
  pre.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  pre.srcQueueFamilyIndex = pre.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  pre.buffer = shared_vertex_->buffer();
  pre.offset = 0;
  pre.size = VK_WHOLE_SIZE;
  vk.vkCmdPipelineBarrier(command_buffer_,
                          kSharedMemoryShaderStages | VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 1, &pre, 0, nullptr);
  for (const auto& command : commands) {
    const auto& upload = std::get<QueuedBufferUpload>(command);
    const VkBufferCopy copy{upload.src_offset, upload.dst_offset, upload.size};
    vk.vkCmdCopyBuffer(command_buffer_, upload.src_buffer, shared_vertex_->buffer(), 1, &copy);
  }
  VkBufferMemoryBarrier post{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
  post.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
  post.srcQueueFamilyIndex = post.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  post.buffer = shared_vertex_->buffer();
  post.offset = 0;
  post.size = VK_WHOLE_SIZE;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          kSharedMemoryShaderStages, 0, 0, nullptr, 1, &post, 0, nullptr);
}

void NativeCommandProcessor::RecordIndexUploads(std::span<const FrameCommand> commands) {
  const auto& vk = vulkan_device_->functions();
  for (const auto& command : commands) {
    const auto& upload = std::get<QueuedIndexUpload>(command);
    const VkBufferCopy copy{upload.src_offset, upload.dst_offset, upload.size};
    vk.vkCmdCopyBuffer(command_buffer_, upload.src_buffer, upload.dst_buffer, 1, &copy);
  }
  VkMemoryBarrier barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
  barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barrier.dstAccessMask = VK_ACCESS_INDEX_READ_BIT;
  vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                          VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 1, &barrier, 0, nullptr, 0,
                          nullptr);
}

size_t NativeCommandProcessor::RecordPending() {
  const bool time_record = debug_stats_enabled_;
  std::chrono::steady_clock::time_point record_start{};
  if (time_record) {
    record_start = std::chrono::steady_clock::now();
  }
  // The thread can start on the last chunk while everything before it is recorded.
  CloseDrawChunk();
  recorded_chunk_cursor_ = 0;
  // Clear the fallback textures and move them to the shader-read layout once,
  // before any draw that may sample them.
  texture_cache_->RecordNullTextureInitialization(command_buffer_);
  if (!builtin_quad_indices_uploaded_ && builtin_quad_indices_ != VK_NULL_HANDLE) {
    const VkDeviceSize quad_bytes =
        VkDeviceSize(kMaxBuiltinQuadCount * 5 - 1) * sizeof(uint32_t);
    VkBuffer src_buf = VK_NULL_HANDLE;
    VkDeviceSize src_off = 0;
    if (uint8_t* dst = draw_uploads_->Request(clock_.next, quad_bytes, 4, src_buf, src_off)) {
      auto* out = reinterpret_cast<uint32_t*>(dst);
      for (uint32_t p = 0; p < kMaxBuiltinQuadCount; ++p) {
        if (p) {
          *(out++) = UINT32_MAX;
        }
        const uint32_t base = p * 4;
        out[0] = base;
        out[1] = base + 1;
        out[2] = base + 2;
        out[3] = base + 3;
        out += 4;
      }
      const auto& vk = vulkan_device_->functions();
      const VkBufferCopy copy{src_off, 0, quad_bytes};
      vk.vkCmdCopyBuffer(command_buffer_, src_buf, builtin_quad_indices_, 1, &copy);
      VkBufferMemoryBarrier barrier{VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER};
      barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
      barrier.dstAccessMask = VK_ACCESS_INDEX_READ_BIT;
      barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
      barrier.buffer = builtin_quad_indices_;
      barrier.size = VK_WHOLE_SIZE;
      vk.vkCmdPipelineBarrier(command_buffer_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              VK_PIPELINE_STAGE_VERTEX_INPUT_BIT, 0, 0, nullptr, 1, &barrier, 0,
                              nullptr);
      builtin_quad_indices_uploaded_ = true;
    }
  }
  BuildPendingImageEvents();
  size_t drawn = 0;
  RecentResolves<QueuedResolve> recent_resolves;
  for (size_t first = 0; first < pending_.size();) {
    const auto& command = pending_[first];
    if (const auto* draw = std::get_if<QueuedDraw>(&command)) {
      recent_resolves.Reset();
      size_t end = first + 1;
      size_t last_draw_end = first + 1;
      bool has_interleaved_upload = false;
      // A memexport draw is recorded alone, so the barriers around it can be
      // outside the render pass. Hoist hoist-safe buffer/index uploads inside a
      // compatible draw run ahead of the render pass so it stays unbroken.
      for (; end < pending_.size() && !draw->memexport; ++end) {
        const auto& candidate = pending_[end];
        if (const auto* next = std::get_if<QueuedDraw>(&candidate)) {
          // A replayed depth clear renders through an integer view of a float target; draws with
          // the target's own view need a pass of their own (the attachment formats differ).
          if (next->memexport || next->colors != draw->colors || next->depth != draw->depth ||
              next->color_views != draw->color_views) {
            break;
          }
          last_draw_end = end + 1;
        } else if (std::holds_alternative<QueuedIndexUpload>(candidate)) {
          has_interleaved_upload = true;
        } else if (const auto* buf = std::get_if<QueuedBufferUpload>(&candidate)) {
          if (!buf->hoist_safe) {
            break;
          }
          has_interleaved_upload = true;
        } else {
          break;
        }
      }
      const QueuedResolve* candidate_resolve =
          (!draw->memexport && last_draw_end < pending_.size())
              ? std::get_if<QueuedResolve>(&pending_[last_draw_end])
              : nullptr;
      bool folded_resolve = false;
      if (has_interleaved_upload && last_draw_end > first + 1) {
        auto run_begin = pending_.begin() + ptrdiff_t(first);
        auto run_end = pending_.begin() + ptrdiff_t(last_draw_end);
        auto mid1 = std::stable_partition(run_begin, run_end, [](const FrameCommand& c) {
          return std::holds_alternative<QueuedBufferUpload>(c);
        });
        auto mid2 = std::stable_partition(mid1, run_end, [](const FrameCommand& c) {
          return std::holds_alternative<QueuedIndexUpload>(c);
        });
        if (mid1 != run_begin) {
          RecordBufferUploads(std::span(&*run_begin, size_t(mid1 - run_begin)));
        }
        if (mid2 != mid1) {
          RecordIndexUploads(std::span(&*mid1, size_t(mid2 - mid1)));
        }
        folded_resolve = RecordDraws(std::span(&*mid2, size_t(run_end - mid2)), last_draw_end,
                                     candidate_resolve);
        drawn += size_t(run_end - mid2);
      } else {
        folded_resolve =
            RecordDraws(std::span(pending_).subspan(first, last_draw_end - first), last_draw_end,
                        candidate_resolve);
        drawn += last_draw_end - first;
      }
      first = folded_resolve ? last_draw_end + 1 : last_draw_end;
    } else if (std::holds_alternative<QueuedBufferUpload>(command)) {
      size_t end = first + 1;
      for (; end < pending_.size(); ++end) {
        if (!std::holds_alternative<QueuedBufferUpload>(pending_[end])) {
          break;
        }
      }
      RecordBufferUploads(std::span(pending_).subspan(first, end - first));
      first = end;
    } else if (std::holds_alternative<QueuedIndexUpload>(command)) {
      size_t end = first + 1;
      for (; end < pending_.size(); ++end) {
        if (!std::holds_alternative<QueuedIndexUpload>(pending_[end])) {
          break;
        }
      }
      RecordIndexUploads(std::span(pending_).subspan(first, end - first));
      first = end;
    } else {
      if (const auto* resolve = std::get_if<QueuedResolve>(&command)) {
        if (!recent_resolves.IsDuplicate(*resolve)) {
          RecordResolve(*resolve);
          recent_resolves.Recorded(*resolve);
        }
      } else {
        recent_resolves.Reset();
        if (const auto* transfer = std::get_if<QueuedTileTransfer>(&command)) {
          RecordTileTransfer(*transfer);
        } else if (const auto* memexport_copy = std::get_if<QueuedMemexportCopy>(&command)) {
          RecordMemexportCopy(*memexport_copy);
        } else if (const auto* restore = std::get_if<QueuedSharedVertexRestore>(&command)) {
          RecordSharedVertexRestore(*restore);
        } else if (const auto* readback = std::get_if<QueuedResolveReadback>(&command)) {
          RecordResolveReadback(*readback);
        } else {
          RecordTargetClear(std::get<QueuedTargetClear>(command));
        }
      }
      ++first;
    }
  }
  FlushAllDeferredClears();
  if (draw_recorder_) {
    // Chunks nobody used too: what follows may move or drop their passes.
    draw_recorder_->WaitIdle();
  }
  if (time_record) {
    stats_.record_us += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                                     std::chrono::steady_clock::now() - record_start)
                                     .count());
  }
  return drawn;
}

bool NativeCommandProcessor::SubmitCommands() {
  struct SubmitTimer {
    uint64_t* total_ns;
    std::chrono::steady_clock::time_point start{};
    ~SubmitTimer() {
      if (total_ns) {
        *total_ns += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                  std::chrono::steady_clock::now() - start)
                                  .count());
      }
    }
  } submit_timer{debug_stats_enabled_ ? &stats_.submit_ns : nullptr,
                 std::chrono::steady_clock::now()};
  const auto& vk = vulkan_device_->functions();
  gpu_pass_timer_.End();
  if (vk.vkEndCommandBuffer(command_buffer_) != VK_SUCCESS) {
    AbandonRecording();
    return false;
  }
  draw_uploads_->FlushWrites();
  auto& frame = frames_[current_frame_];
  // Granules committed while recording are bound before the commands using them run.
  bool wait_for_binds = false;
  VkResult result =
      shared_vertex_ ? shared_vertex_->FlushBinds(frame.sparse_bind_semaphore, wait_for_binds)
                     : VK_SUCCESS;
  const bool bind_signaled = result == VK_SUCCESS && wait_for_binds;
  if (result == VK_SUCCESS) {
    constexpr VkPipelineStageFlags kBindWaitStages = VK_PIPELINE_STAGE_TRANSFER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT;
    VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    submit.waitSemaphoreCount = wait_for_binds ? 1 : 0;
    submit.pWaitSemaphores = &frame.sparse_bind_semaphore;
    submit.pWaitDstStageMask = &kBindWaitStages;
    submit.commandBufferCount = 1;
    submit.pCommandBuffers = &command_buffer_;
    auto queue = vulkan_device_->AcquireQueue(vulkan_device_->queue_family_graphics_compute(), 0);
    result = vk.vkQueueSubmit(queue.queue(), 1, &submit, frame.fence);
  }
  if (result != VK_SUCCESS) {
    if (result == VK_ERROR_DEVICE_LOST) {
      graphics_system_->OnHostGpuLossFromAnyThread(true);
    } else if (bind_signaled) {
      // The bind signaled the semaphore but no submission waits on it; signaling it again
      // would be invalid, so replace it once the queues are idle. The bind ran on the sparse
      // binding queue, which can be in another family than the graphics queue.
      const VkDevice device = vulkan_device_->device();
      {
        auto queue =
            vulkan_device_->AcquireQueue(vulkan_device_->queue_family_graphics_compute(), 0);
        vk.vkQueueWaitIdle(queue.queue());
      }
      if (vulkan_device_->queue_family_sparse_binding() !=
          vulkan_device_->queue_family_graphics_compute()) {
        auto queue = vulkan_device_->AcquireQueue(vulkan_device_->queue_family_sparse_binding(), 0);
        vk.vkQueueWaitIdle(queue.queue());
      }
      vk.vkDestroySemaphore(device, frame.sparse_bind_semaphore, nullptr);
      frame.sparse_bind_semaphore = VK_NULL_HANDLE;
      const VkSemaphoreCreateInfo semaphore{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
      vk.vkCreateSemaphore(device, &semaphore, nullptr, &frame.sparse_bind_semaphore);
    }
    AbandonRecording();
    return false;
  }
  frame.submission = clock_.next++;
  frame.submitted = true;
  for (const auto& command : pending_) {
    if (const auto* resolve = std::get_if<QueuedResolve>(&command)) {
      resolve->destination->MarkResolved();
    }
  }
  frame.commands.swap(pending_);
  if (REXCVAR_GET(native_reuse_pass_memory) && !pending_passes_own_resources_) {
    pending_passes_.clear();
  } else {
    frame.passes.swap(pending_passes_);
  }
  pending_passes_own_resources_ = false;
  if (draw_recorder_) {
    // The slot was retired before this frame was recorded, so its old command buffers are free.
    draw_recorder_->Submitted(frame.recorded);
  }
  frame.texture_ops.swap(pending_texture_ops_);
  frame.kept_textures.swap(pending_kept_textures_);
  frame.kept_images.swap(pending_kept_images_);
  ResetCurrentRunVertexReads();
  for (auto& [key, bindings] : draw_bindings_) {
    bindings->CommitPendingTextureSets(current_frame_);
  }
  InvalidateConstantState();
  last_submitted_frame_ = current_frame_;
  current_frame_ = (current_frame_ + 1) % kMaxFramesInFlight;
  return true;
}

void NativeCommandProcessor::FreeResolveDescriptors(std::span<const FrameCommand> commands) {
  for (const auto& command : commands) {
    const auto* resolve = std::get_if<QueuedResolve>(&command);
    if (!resolve) {
      continue;
    }
    if (resolve->depth_descriptor != SIZE_MAX) {
      depth_resolve_->Free(resolve->depth_descriptor);
    }
    if (resolve->color_descriptor != SIZE_MAX) {
      color_resolve_->Free(resolve->color_descriptor);
    }
  }
}

void NativeCommandProcessor::AbandonRecording() {
  const auto& vk = vulkan_device_->functions();
  // A readback whose retire this gives up on may still copy into the images that recording kept
  // alive. Waiting for the queue the copy was submitted to ends it before any of them is
  // dropped below.
  if (readback_retire_failed_) {
    readback_retire_failed_ = false;
    auto queue = vulkan_device_->AcquireQueue(vulkan_device_->queue_family_graphics_compute(), 0);
    vk.vkQueueWaitIdle(queue.queue());
  }
  // Returns the command buffer to the initial state whether or not it was ended. The slot's
  // fence was reset by BeginCommands and stays unsignaled; the slot is not marked submitted.
  vk.vkResetCommandPool(vulkan_device_->device(), frames_[current_frame_].command_pool, 0);
  // A dropped readback copy never runs: its slot is free again and holds nothing to store.
  for (const auto& command : pending_) {
    if (const auto* readback = std::get_if<QueuedResolveReadback>(&command)) {
      readback->slot->submission_written = 0;
    }
  }
  FreeResolveDescriptors(pending_);
  DiscardRecordedChunks();
  pending_.clear();
  pending_passes_.clear();
  deferred_clears_.clear();
  ReleaseTextureOps(pending_texture_ops_);
  pending_kept_textures_.clear();
  pending_kept_images_.clear();
  ResetCurrentRunVertexReads();
  presented_.reset();
  fxaa_source_.reset();
  // The image layout trackers and upload flags already describe the abandoned work, so every
  // cache built on them is rebuilt. Pipelines do not depend on them and are kept.
  ClearCachesKeepingPipelines(true);
}

bool NativeCommandProcessor::FlushPendingIfFull() {
  // Grow the batch enough that a whole frame records into a single command
  // buffer, so no mid-frame vkWaitForFences stall is needed. The largest
  // observed scene queues about 5.6K draws and resolves, so 16K leaves headroom
  // while still bounding memory.
  constexpr size_t kMaxPendingCommands = 16384;
  if (pending_.size() < kMaxPendingCommands) {
    return true;
  }
  if (!BeginCommands()) {
    return false;
  }
  RecordPending();
  return SubmitCommands();
}

ColorImage* NativeCommandProcessor::PrepareFxaaSource(VkExtent2D extent) {
  if (GetActualSwapPostEffect() == SwapPostEffect::kNone || fxaa_failed_) {
    return nullptr;
  }
  if (!output_fxaa_) {
    auto fxaa = std::make_unique<OutputFxaa>(*vulkan_device_);
    if (!fxaa->Initialize() || !output_gamma_->InitializeFxaaLuma()) {
      fxaa_failed_ = true;
      REXGPU_WARN("Native Vulkan: the FXAA pass could not be made, the picture stays without it");
      return nullptr;
    }
    output_fxaa_ = std::move(fxaa);
  }
  if (!fxaa_source_ || fxaa_source_->extent().width != extent.width ||
      fxaa_source_->extent().height != extent.height) {
    // Submissions in flight keep the one before alive (KeepAliveImage below).
    fxaa_source_.reset();
    auto image = std::make_shared<ColorImage>(*vulkan_device_, vma_allocator_);
    if (!image->Initialize(extent, OutputFxaa::kSourceFormat) || !image->storage_enabled()) {
      fxaa_failed_ = true;
      REXGPU_WARN("Native Vulkan: no {}x{} image for the FXAA pass, the picture stays without it",
                  extent.width, extent.height);
      return nullptr;
    }
    fxaa_source_ = std::move(image);
    REXGPU_INFO("Native Vulkan: FXAA over the picture at {}x{}", extent.width, extent.height);
  }
  KeepAliveImage(fxaa_source_);
  return fxaa_source_.get();
}

bool NativeCommandProcessor::RenderGuestOutput(ui::Presenter::GuestOutputRefreshContext& context,
                                               VkExtent2D extent, uint32_t frontbuffer_address) {
  auto& output =
      static_cast<ui::vulkan::VulkanPresenter::VulkanGuestOutputRefreshContext&>(context);
  const auto& vk = vulkan_device_->functions();
  if (!BeginCommands()) {
    return false;
  }
  const size_t drawn = RecordPending();

  const auto resolved = resolved_images().find(frontbuffer_address & (kPhysicalMemorySize - 1));
  const bool use_pwl = resolved != resolved_images().end() &&
                       resolved->second.image->format() == VK_FORMAT_A2B10G10R10_UNORM_PACK32;
  if (resolved != resolved_images().end() && resolved->second.image->initialized() &&
      (resolved->second.image->format() == ColorImage::kFormat || use_pwl) &&
      resolved->second.image->extent().width >= extent.width &&
      resolved->second.image->extent().height >= extent.height) {
    presented_ = resolved->second.image;
    // The output pass samples it in this submission; a later copy may erase the resolve entry.
    KeepAliveImage(presented_);
    resolved->second.last_use_submission = clock_.next;
    presented_resolve_address() = resolved->first;
  } else {
    presented_resolve_address().reset();
  }

  gpu_pass_timer_.BeginPass(GpuPass::kPresent);
  VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
  barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barrier.image = output.image();
  barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  const bool written = output.image_ever_written_previously();
  barrier.oldLayout =
      written ? VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL : VK_IMAGE_LAYOUT_UNDEFINED;
  barrier.newLayout =
      presented_ ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  barrier.srcAccessMask = written ? VK_ACCESS_SHADER_READ_BIT : 0;
  const VkPipelineStageFlags output_stage = presented_
                                                ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
  const VkAccessFlags output_access =
      presented_ ? VK_ACCESS_SHADER_WRITE_BIT : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  barrier.dstAccessMask = output_access;
  vk.vkCmdPipelineBarrier(
      command_buffer_,
      written ? VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
      output_stage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
  bool fxaa = false;
  if (presented_) {
    presented_->Transition(command_buffer_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
    const auto ramp = use_pwl ? std::as_bytes(std::span(gamma_ramp_pwl_rgb(), 128 * 3))
                              : std::as_bytes(std::span(gamma_ramp_256_entry_table(), 256));
    ColorImage* const fxaa_source = PrepareFxaaSource(extent);
    if (fxaa_source) {
      fxaa_source->Transition(command_buffer_, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT);
    }
    if (!output_gamma_->Record(command_buffer_, current_frame_, presented_->view(),
                               fxaa_source ? fxaa_source->view() : output.image_view(), extent,
                               presented_->extent(), ramp, use_pwl, fxaa_source != nullptr)) {
      AbandonRecording();
      return false;
    }
    if (fxaa_source) {
      fxaa = true;
      fxaa_source->Transition(command_buffer_, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
      output_fxaa_->Record(command_buffer_, current_frame_, fxaa_source->view(),
                           output.image_view(), extent,
                           GetActualSwapPostEffect() == SwapPostEffect::kFxaaExtreme);
    }
  } else {
    VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
    attachment.imageView = output.image_view();
    attachment.imageLayout = barrier.newLayout;
    attachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
    attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
    rendering.renderArea.extent = extent;
    rendering.layerCount = rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &attachment;
    vk.vkCmdBeginRendering(command_buffer_, &rendering);
    vk.vkCmdEndRendering(command_buffer_);
  }
  barrier.oldLayout = barrier.newLayout;
  barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
  barrier.srcAccessMask = output_access;
  barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
  vk.vkCmdPipelineBarrier(command_buffer_, output_stage, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0,
                          0, nullptr, 0, nullptr, 1, &barrier);
  if (!SubmitCommands()) {
    return false;
  }
  if (presented_ && drawn && !reported_frame_) {
    reported_frame_ = true;
    REXLOG_INFO(
        "Native Vulkan: presented guest framebuffer {:08X} at {}x{} with {} submitted draws",
        frontbuffer_address, extent.width, extent.height, drawn);
  }
  // FXAA blends between texels: more than 8 bits, as in the other renderers.
  output.SetIs8bpc(!presented_ || (!use_pwl && !fxaa));
  return true;
}

}  // namespace rex::graphics::native
