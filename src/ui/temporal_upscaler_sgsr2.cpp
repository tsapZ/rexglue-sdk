/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Built-in Qualcomm Snapdragon Game Super Resolution 2 (SGSR 2, 2-pass compute)
// temporal upscaler provider. Uses pure Vulkan 1.0 compute shaders adapted from
// SnapdragonGameStudios/snapdragon-gsr (Copyright (c) 2024, Qualcomm Innovation
// Center, Inc., SPDX-License-Identifier: BSD-3-Clause; see
// src/ui/shaders/sgsr2_convert.comp and src/ui/shaders/sgsr2_upscale.comp).
// Requires zero external SDK binaries or vendor extensions.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>

#include <rex/logging.h>
#include <rex/platform.h>
#include <rex/ui/temporal_upscaler.h>

#if REX_HAS_VULKAN

#ifndef VK_NO_PROTOTYPES
#define VK_NO_PROTOTYPES
#endif
#include <vulkan/vulkan.h>

#include "shaders/vulkan_spirv/sgsr2_convert_cs.h"
#include "shaders/vulkan_spirv/sgsr2_upscale_cs.h"

namespace rex {
namespace ui {
namespace {

constexpr uint32_t kFrameSlots = 4;
constexpr uint32_t kFlagInvertedDepth = 1u << 0;
constexpr uint32_t kFlagHasDepth = 1u << 1;
constexpr uint32_t kFlagHasMotion = 1u << 2;

struct Sgsr2Params {
  uint32_t render_size[2];
  uint32_t display_size[2];
  float render_size_rcp[2];
  float display_size_rcp[2];
  float jitter_offset[2];
  float motion_to_ndc[2];
  float clip_to_prev_clip[16];
  float pre_exposure;
  float camera_fov_angle_hor;
  float camera_near;
  float min_lerp_contribution;
  uint32_t same_camera;
  uint32_t reset;
  uint32_t flags;
  uint32_t pad;
};

static_assert(offsetof(Sgsr2Params, render_size) == 0x00, "render_size std140 offset");
static_assert(offsetof(Sgsr2Params, display_size) == 0x08, "display_size std140 offset");
static_assert(offsetof(Sgsr2Params, render_size_rcp) == 0x10, "render_size_rcp std140 offset");
static_assert(offsetof(Sgsr2Params, display_size_rcp) == 0x18, "display_size_rcp std140 offset");
static_assert(offsetof(Sgsr2Params, jitter_offset) == 0x20, "jitter_offset std140 offset");
static_assert(offsetof(Sgsr2Params, motion_to_ndc) == 0x28, "motion_to_ndc std140 offset");
static_assert(offsetof(Sgsr2Params, clip_to_prev_clip) == 0x30, "clip_to_prev_clip std140 offset");
static_assert(offsetof(Sgsr2Params, pre_exposure) == 0x70, "pre_exposure std140 offset");
static_assert(offsetof(Sgsr2Params, camera_fov_angle_hor) == 0x74,
              "camera_fov_angle_hor std140 offset");
static_assert(offsetof(Sgsr2Params, camera_near) == 0x78, "camera_near std140 offset");
static_assert(offsetof(Sgsr2Params, min_lerp_contribution) == 0x7C,
              "min_lerp_contribution std140 offset");
static_assert(offsetof(Sgsr2Params, same_camera) == 0x80, "same_camera std140 offset");
static_assert(offsetof(Sgsr2Params, reset) == 0x84, "reset std140 offset");
static_assert(offsetof(Sgsr2Params, flags) == 0x88, "flags std140 offset");
static_assert(offsetof(Sgsr2Params, pad) == 0x8C, "pad std140 offset");
static_assert(sizeof(Sgsr2Params) == 0x90, "Sgsr2Params std140 size");

struct Sgsr2VkFunctions {
  PFN_vkGetPhysicalDeviceProperties get_physical_device_properties = nullptr;
  PFN_vkGetPhysicalDeviceFormatProperties get_physical_device_format_properties = nullptr;
  PFN_vkGetPhysicalDeviceMemoryProperties get_physical_device_memory_properties = nullptr;

  PFN_vkDeviceWaitIdle device_wait_idle = nullptr;
  PFN_vkCreateShaderModule create_shader_module = nullptr;
  PFN_vkDestroyShaderModule destroy_shader_module = nullptr;
  PFN_vkCreateDescriptorSetLayout create_descriptor_set_layout = nullptr;
  PFN_vkDestroyDescriptorSetLayout destroy_descriptor_set_layout = nullptr;
  PFN_vkCreatePipelineLayout create_pipeline_layout = nullptr;
  PFN_vkDestroyPipelineLayout destroy_pipeline_layout = nullptr;
  PFN_vkCreateComputePipelines create_compute_pipelines = nullptr;
  PFN_vkDestroyPipeline destroy_pipeline = nullptr;
  PFN_vkCreateDescriptorPool create_descriptor_pool = nullptr;
  PFN_vkDestroyDescriptorPool destroy_descriptor_pool = nullptr;
  PFN_vkAllocateDescriptorSets allocate_descriptor_sets = nullptr;
  PFN_vkUpdateDescriptorSets update_descriptor_sets = nullptr;
  PFN_vkCreateSampler create_sampler = nullptr;
  PFN_vkDestroySampler destroy_sampler = nullptr;
  PFN_vkCreateImage create_image = nullptr;
  PFN_vkDestroyImage destroy_image = nullptr;
  PFN_vkGetImageMemoryRequirements get_image_memory_requirements = nullptr;
  PFN_vkBindImageMemory bind_image_memory = nullptr;
  PFN_vkCreateImageView create_image_view = nullptr;
  PFN_vkDestroyImageView destroy_image_view = nullptr;
  PFN_vkCreateBuffer create_buffer = nullptr;
  PFN_vkDestroyBuffer destroy_buffer = nullptr;
  PFN_vkGetBufferMemoryRequirements get_buffer_memory_requirements = nullptr;
  PFN_vkBindBufferMemory bind_buffer_memory = nullptr;
  PFN_vkAllocateMemory allocate_memory = nullptr;
  PFN_vkFreeMemory free_memory = nullptr;
  PFN_vkMapMemory map_memory = nullptr;
  PFN_vkUnmapMemory unmap_memory = nullptr;
  PFN_vkCmdBindPipeline cmd_bind_pipeline = nullptr;
  PFN_vkCmdBindDescriptorSets cmd_bind_descriptor_sets = nullptr;
  PFN_vkCmdDispatch cmd_dispatch = nullptr;
  PFN_vkCmdPipelineBarrier cmd_pipeline_barrier = nullptr;
  PFN_vkCmdClearColorImage cmd_clear_color_image = nullptr;
};

struct OwnedImage {
  VkImage image = VK_NULL_HANDLE;
  VkDeviceMemory memory = VK_NULL_HANDLE;
  VkImageView view = VK_NULL_HANDLE;
};

uint32_t FindMemoryType(const VkPhysicalDeviceMemoryProperties& props, uint32_t type_bits,
                        VkMemoryPropertyFlags required) {
  for (uint32_t i = 0; i < props.memoryTypeCount; ++i) {
    if ((type_bits & (1u << i)) &&
        (props.memoryTypes[i].propertyFlags & required) == required) {
      return i;
    }
  }
  return UINT32_MAX;
}

class Sgsr2TemporalUpscaler final : public TemporalUpscaler {
 public:
  Sgsr2TemporalUpscaler() = default;
  ~Sgsr2TemporalUpscaler() override { Destroy(); }

  bool Initialize(const TemporalUpscalerDevice& device,
                  const TemporalUpscalerImage& max_render_size,
                  const TemporalUpscalerImage& max_output_size) override {
    Destroy();
    device_info_ = device;
    caps_ = {};
    caps_.supports_depth = true;
    caps_.supports_motion_vectors = true;
    caps_.supports_reactive_mask = false;
    caps_.supports_inverted_depth = true;
    caps_.supports_linear_depth = false;
    caps_.supports_jitter = true;
    caps_.supports_hdr = true;
    caps_.max_render_width = max_render_size.width;
    caps_.max_render_height = max_render_size.height;
    caps_.max_output_width = max_output_size.width;
    caps_.max_output_height = max_output_size.height;

    if (!device.instance || !device.device || !device.physical_device ||
        !device.get_instance_proc_addr || !device.get_device_proc_addr) {
      return false;
    }

    instance_ = static_cast<VkInstance>(device.instance);
    physical_device_ = static_cast<VkPhysicalDevice>(device.physical_device);
    device_ = static_cast<VkDevice>(device.device);

    if (!LoadFunctions(reinterpret_cast<PFN_vkGetInstanceProcAddr>(device.get_instance_proc_addr),
                       reinterpret_cast<PFN_vkGetDeviceProcAddr>(device.get_device_proc_addr))) {
      Destroy();
      return false;
    }

    if (!FormatSupports(VK_FORMAT_R16G16B16A16_SFLOAT,
                        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                            VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) ||
        !FormatSupports(VK_FORMAT_R32_UINT,
                        VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT |
                            VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT)) {
      REXLOG_WARN("SGSR 2: required internal storage/sampled formats unsupported on this device");
      Destroy();
      return false;
    }

    VkPhysicalDeviceProperties props = {};
    vk_.get_physical_device_properties(physical_device_, &props);
    ubo_stride_ = std::max<VkDeviceSize>(
        256, std::max<VkDeviceSize>(sizeof(Sgsr2Params), props.limits.minUniformBufferOffsetAlignment));
    // Round up to a multiple of minUniformBufferOffsetAlignment.
    const VkDeviceSize align = std::max<VkDeviceSize>(1, props.limits.minUniformBufferOffsetAlignment);
    ubo_stride_ = ((ubo_stride_ + align - 1) / align) * align;

    vk_.get_physical_device_memory_properties(physical_device_, &memory_props_);

    if (!CreateStaticResources()) {
      Destroy();
      return false;
    }
    initialized_ = true;
    return true;
  }

  bool Record(const TemporalUpscalerFrame& frame) override {
    if (!initialized_ || !frame.command_buffer || !frame.color.image || !frame.color.image_view ||
        !frame.output.image || !frame.output.image_view || !frame.color.width ||
        !frame.color.height || !frame.output.width || !frame.output.height) {
      return false;
    }

    const VkFormat output_format = static_cast<VkFormat>(frame.output.format);
    const VkPipeline upscale_pipeline = SelectUpscalePipeline(output_format);
    if (upscale_pipeline == VK_NULL_HANDLE) {
      REXLOG_WARN("SGSR 2: unsupported output format {}", frame.output.format);
      return false;
    }

    if (!EnsureSizeResources(frame.color.width, frame.color.height, frame.output.width,
                             frame.output.height)) {
      return false;
    }

    const VkCommandBuffer cmd = static_cast<VkCommandBuffer>(frame.command_buffer);

    if (!dummies_initialized_) {
      InitializeDummyImages(cmd);
      dummies_initialized_ = true;
    }

    const uint32_t read_idx = history_index_;
    const uint32_t write_idx = history_index_ ^ 1u;
    const bool first_frame = !images_initialized_;
    const bool effective_reset = frame.reset || first_frame;

    // Populate UBO for this frame slot.
    Sgsr2Params params = {};
    params.render_size[0] = render_width_;
    params.render_size[1] = render_height_;
    params.display_size[0] = output_width_;
    params.display_size[1] = output_height_;
    params.render_size_rcp[0] = 1.0f / float(render_width_);
    params.render_size_rcp[1] = 1.0f / float(render_height_);
    params.display_size_rcp[0] = 1.0f / float(output_width_);
    params.display_size_rcp[1] = 1.0f / float(output_height_);
    params.jitter_offset[0] = frame.jitter_x;
    params.jitter_offset[1] = frame.jitter_y;
    // Presenter motion vectors store previous-minus-current offsets; SGSR 2
    // consumes current-minus-previous NDC motion so PrevUV = -0.5 * Motion + Hruv.
    params.motion_to_ndc[0] = frame.motion_scale_x != 0.0f
                                  ? (-2.0f * frame.motion_scale_x / float(render_width_))
                                  : -2.0f;
    params.motion_to_ndc[1] = frame.motion_scale_y != 0.0f
                                  ? (-2.0f * frame.motion_scale_y / float(render_height_))
                                  : -2.0f;
    // Identity clipToPrevClip (motion is zero when no motion texture is provided).
    params.clip_to_prev_clip[0] = 1.0f;
    params.clip_to_prev_clip[5] = 1.0f;
    params.clip_to_prev_clip[10] = 1.0f;
    params.clip_to_prev_clip[15] = 1.0f;
    params.pre_exposure = frame.pre_exposure > 0.0f ? frame.pre_exposure : 1.0f;
    const float fov_y =
        std::clamp(frame.camera_fov_y > 0.0f ? frame.camera_fov_y : 1.0472f, 0.05f, 3.0f);
    params.camera_fov_angle_hor =
        std::tan(fov_y * 0.5f) * (float(render_width_) / float(render_height_));
    params.camera_near = frame.camera_near > 0.0f ? frame.camera_near : 0.1f;
    params.min_lerp_contribution = 0.0f;
    // Use the full 9-tap neighborhood Lanczos kernel.
    params.same_camera = 1u;
    params.reset = effective_reset ? 1u : 0u;
    const bool has_depth = frame.depth.image != nullptr && frame.depth.image_view != nullptr;
    const bool has_motion = frame.motion.image != nullptr && frame.motion.image_view != nullptr;
    params.flags = (frame.inverted_depth ? kFlagInvertedDepth : 0u) |
                   (has_depth ? kFlagHasDepth : 0u) | (has_motion ? kFlagHasMotion : 0u);

    const uint32_t slot = slot_index_;
    const VkDeviceSize ubo_offset = VkDeviceSize(slot) * ubo_stride_;
    std::memcpy(static_cast<uint8_t*>(ubo_mapped_) + ubo_offset, &params, sizeof(params));

    // Update descriptors for this frame slot.
    UpdateDescriptors(slot, static_cast<VkImageView>(frame.color.image_view),
                      has_depth ? static_cast<VkImageView>(frame.depth.image_view)
                                : dummy_depth_.view,
                      has_motion ? static_cast<VkImageView>(frame.motion.image_view)
                                 : dummy_motion_.view,
                      static_cast<VkImageView>(frame.output.image_view), read_idx, write_idx,
                      ubo_offset);

    // Prepare internal image layouts before Convert.
    if (first_frame) {
      VkImageMemoryBarrier clear_barriers[2] = {
          MakeBarrier(history_[0].image, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT),
          MakeBarrier(history_[1].image, VK_IMAGE_LAYOUT_UNDEFINED,
                      VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT),
      };
      vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                               clear_barriers);
      const VkClearColorValue zero_color = {{0.0f, 0.0f, 0.0f, 0.0f}};
      const VkImageSubresourceRange color_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
      vk_.cmd_clear_color_image(cmd, history_[0].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &zero_color, 1, &color_range);
      vk_.cmd_clear_color_image(cmd, history_[1].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                &zero_color, 1, &color_range);

      VkImageMemoryBarrier init_barriers[4] = {
          MakeBarrier(motion_depth_clip_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                      0, VK_ACCESS_SHADER_WRITE_BIT),
          MakeBarrier(ycocg_color_.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
                      VK_ACCESS_SHADER_WRITE_BIT),
          MakeBarrier(history_[read_idx].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_READ_BIT),
          MakeBarrier(history_[write_idx].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT),
      };
      vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 4,
                               init_barriers);
      images_initialized_ = true;
    } else {
      VkImageMemoryBarrier prep_barriers[3] = {
          MakeBarrier(motion_depth_clip_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT),
          MakeBarrier(ycocg_color_.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT),
          MakeBarrier(history_[write_idx].image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                      VK_IMAGE_LAYOUT_GENERAL, VK_ACCESS_SHADER_READ_BIT,
                      VK_ACCESS_SHADER_WRITE_BIT),
      };
      vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                               VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 3,
                               prep_barriers);
    }

    // Pass 1: Convert (render resolution).
    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_pipeline_);
    vk_.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, convert_pipeline_layout_, 0,
                                 1, &convert_sets_[slot], 0, nullptr);
    vk_.cmd_dispatch(cmd, (render_width_ + 7u) / 8u, (render_height_ + 7u) / 8u, 1u);

    // Transition Convert outputs for Upscale sampling.
    VkImageMemoryBarrier mid_barriers[2] = {
        MakeBarrier(motion_depth_clip_.image, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT),
        MakeBarrier(ycocg_color_.image, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT),
    };
    vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                             mid_barriers);

    // Pass 2: Upscale (display resolution).
    vk_.cmd_bind_pipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upscale_pipeline);
    vk_.cmd_bind_descriptor_sets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, upscale_pipeline_layout_, 0,
                                 1, &upscale_sets_[slot], 0, nullptr);
    vk_.cmd_dispatch(cmd, (output_width_ + 7u) / 8u, (output_height_ + 7u) / 8u, 1u);

    // Transition newly written history to SHADER_READ_ONLY_OPTIMAL for next frame.
    // frame.output stays in GENERAL for VulkanPresenter's post-dispatch barrier.
    VkImageMemoryBarrier post_barrier =
        MakeBarrier(history_[write_idx].image, VK_IMAGE_LAYOUT_GENERAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT);
    vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                             &post_barrier);

    history_index_ ^= 1u;
    slot_index_ = (slot_index_ + 1u) % kFrameSlots;
    return true;
  }

  void Destroy() override {
    if (device_ != VK_NULL_HANDLE) {
      if (vk_.device_wait_idle) {
        vk_.device_wait_idle(device_);
      }
      DestroySizeResources();
      DestroyOwnedImage(dummy_depth_);
      DestroyOwnedImage(dummy_motion_);
      if (ubo_mapped_ && vk_.unmap_memory && ubo_memory_ != VK_NULL_HANDLE) {
        vk_.unmap_memory(device_, ubo_memory_);
        ubo_mapped_ = nullptr;
      }
      if (ubo_buffer_ != VK_NULL_HANDLE && vk_.destroy_buffer) {
        vk_.destroy_buffer(device_, ubo_buffer_, nullptr);
        ubo_buffer_ = VK_NULL_HANDLE;
      }
      if (ubo_memory_ != VK_NULL_HANDLE && vk_.free_memory) {
        vk_.free_memory(device_, ubo_memory_, nullptr);
        ubo_memory_ = VK_NULL_HANDLE;
      }
      if (descriptor_pool_ != VK_NULL_HANDLE && vk_.destroy_descriptor_pool) {
        vk_.destroy_descriptor_pool(device_, descriptor_pool_, nullptr);
        descriptor_pool_ = VK_NULL_HANDLE;
      }
      convert_sets_.fill(VK_NULL_HANDLE);
      upscale_sets_.fill(VK_NULL_HANDLE);
      if (linear_sampler_ != VK_NULL_HANDLE && vk_.destroy_sampler) {
        vk_.destroy_sampler(device_, linear_sampler_, nullptr);
        linear_sampler_ = VK_NULL_HANDLE;
      }
      if (nearest_sampler_ != VK_NULL_HANDLE && vk_.destroy_sampler) {
        vk_.destroy_sampler(device_, nearest_sampler_, nullptr);
        nearest_sampler_ = VK_NULL_HANDLE;
      }
      if (convert_pipeline_ != VK_NULL_HANDLE && vk_.destroy_pipeline) {
        vk_.destroy_pipeline(device_, convert_pipeline_, nullptr);
        convert_pipeline_ = VK_NULL_HANDLE;
      }
      for (VkPipeline& p : upscale_pipelines_) {
        if (p != VK_NULL_HANDLE && vk_.destroy_pipeline) {
          vk_.destroy_pipeline(device_, p, nullptr);
          p = VK_NULL_HANDLE;
        }
      }
      if (convert_pipeline_layout_ != VK_NULL_HANDLE && vk_.destroy_pipeline_layout) {
        vk_.destroy_pipeline_layout(device_, convert_pipeline_layout_, nullptr);
        convert_pipeline_layout_ = VK_NULL_HANDLE;
      }
      if (upscale_pipeline_layout_ != VK_NULL_HANDLE && vk_.destroy_pipeline_layout) {
        vk_.destroy_pipeline_layout(device_, upscale_pipeline_layout_, nullptr);
        upscale_pipeline_layout_ = VK_NULL_HANDLE;
      }
      if (convert_set_layout_ != VK_NULL_HANDLE && vk_.destroy_descriptor_set_layout) {
        vk_.destroy_descriptor_set_layout(device_, convert_set_layout_, nullptr);
        convert_set_layout_ = VK_NULL_HANDLE;
      }
      if (upscale_set_layout_ != VK_NULL_HANDLE && vk_.destroy_descriptor_set_layout) {
        vk_.destroy_descriptor_set_layout(device_, upscale_set_layout_, nullptr);
        upscale_set_layout_ = VK_NULL_HANDLE;
      }
    }
    initialized_ = false;
    dummies_initialized_ = false;
    images_initialized_ = false;
    history_index_ = 0;
    slot_index_ = 0;
    instance_ = VK_NULL_HANDLE;
    physical_device_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
  }

  const char* provider_version() const override { return "SGSR 2 (2-pass CS, built-in)"; }
  TemporalUpscalerKind kind() const override { return TemporalUpscalerKind::kSgsr2; }
  const TemporalUpscalerCaps& caps() const override { return caps_; }

 private:
  enum UpscaleVariant {
    kVariantRgb10A2 = 0,
    kVariantRgba8 = 1,
    kVariantRgba16f = 2,
    kVariantCount = 3,
  };

  bool LoadFunctions(PFN_vkGetInstanceProcAddr gipa, PFN_vkGetDeviceProcAddr gdpa) {
#define LOAD_INST(field, name)                                                     \
  do {                                                                             \
    vk_.field = reinterpret_cast<decltype(vk_.field)>(gipa(instance_, #name));     \
    if (!vk_.field) return false;                                                  \
  } while (false)
#define LOAD_DEV(field, name)                                                      \
  do {                                                                             \
    vk_.field = reinterpret_cast<decltype(vk_.field)>(gdpa(device_, #name));       \
    if (!vk_.field) return false;                                                  \
  } while (false)

    LOAD_INST(get_physical_device_properties, vkGetPhysicalDeviceProperties);
    LOAD_INST(get_physical_device_format_properties, vkGetPhysicalDeviceFormatProperties);
    LOAD_INST(get_physical_device_memory_properties, vkGetPhysicalDeviceMemoryProperties);

    LOAD_DEV(device_wait_idle, vkDeviceWaitIdle);
    LOAD_DEV(create_shader_module, vkCreateShaderModule);
    LOAD_DEV(destroy_shader_module, vkDestroyShaderModule);
    LOAD_DEV(create_descriptor_set_layout, vkCreateDescriptorSetLayout);
    LOAD_DEV(destroy_descriptor_set_layout, vkDestroyDescriptorSetLayout);
    LOAD_DEV(create_pipeline_layout, vkCreatePipelineLayout);
    LOAD_DEV(destroy_pipeline_layout, vkDestroyPipelineLayout);
    LOAD_DEV(create_compute_pipelines, vkCreateComputePipelines);
    LOAD_DEV(destroy_pipeline, vkDestroyPipeline);
    LOAD_DEV(create_descriptor_pool, vkCreateDescriptorPool);
    LOAD_DEV(destroy_descriptor_pool, vkDestroyDescriptorPool);
    LOAD_DEV(allocate_descriptor_sets, vkAllocateDescriptorSets);
    LOAD_DEV(update_descriptor_sets, vkUpdateDescriptorSets);
    LOAD_DEV(create_sampler, vkCreateSampler);
    LOAD_DEV(destroy_sampler, vkDestroySampler);
    LOAD_DEV(create_image, vkCreateImage);
    LOAD_DEV(destroy_image, vkDestroyImage);
    LOAD_DEV(get_image_memory_requirements, vkGetImageMemoryRequirements);
    LOAD_DEV(bind_image_memory, vkBindImageMemory);
    LOAD_DEV(create_image_view, vkCreateImageView);
    LOAD_DEV(destroy_image_view, vkDestroyImageView);
    LOAD_DEV(create_buffer, vkCreateBuffer);
    LOAD_DEV(destroy_buffer, vkDestroyBuffer);
    LOAD_DEV(get_buffer_memory_requirements, vkGetBufferMemoryRequirements);
    LOAD_DEV(bind_buffer_memory, vkBindBufferMemory);
    LOAD_DEV(allocate_memory, vkAllocateMemory);
    LOAD_DEV(free_memory, vkFreeMemory);
    LOAD_DEV(map_memory, vkMapMemory);
    LOAD_DEV(unmap_memory, vkUnmapMemory);
    LOAD_DEV(cmd_bind_pipeline, vkCmdBindPipeline);
    LOAD_DEV(cmd_bind_descriptor_sets, vkCmdBindDescriptorSets);
    LOAD_DEV(cmd_dispatch, vkCmdDispatch);
    LOAD_DEV(cmd_pipeline_barrier, vkCmdPipelineBarrier);
    LOAD_DEV(cmd_clear_color_image, vkCmdClearColorImage);

#undef LOAD_INST
#undef LOAD_DEV
    return true;
  }

  bool FormatSupports(VkFormat format, VkFormatFeatureFlags features) const {
    VkFormatProperties props = {};
    vk_.get_physical_device_format_properties(physical_device_, format, &props);
    return (props.optimalTilingFeatures & features) == features;
  }

  VkPipeline SelectUpscalePipeline(VkFormat format) const {
    switch (format) {
      case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
        return FormatSupports(format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
                   ? upscale_pipelines_[kVariantRgb10A2]
                   : VK_NULL_HANDLE;
      case VK_FORMAT_R8G8B8A8_UNORM:
        return FormatSupports(format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
                   ? upscale_pipelines_[kVariantRgba8]
                   : VK_NULL_HANDLE;
      case VK_FORMAT_R16G16B16A16_SFLOAT:
        return FormatSupports(format, VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)
                   ? upscale_pipelines_[kVariantRgba16f]
                   : VK_NULL_HANDLE;
      default:
        return VK_NULL_HANDLE;
    }
  }

  static VkImageMemoryBarrier MakeBarrier(VkImage image, VkImageLayout old_layout,
                                          VkImageLayout new_layout, VkAccessFlags src_access,
                                          VkAccessFlags dst_access) {
    VkImageMemoryBarrier barrier = {};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = src_access;
    barrier.dstAccessMask = dst_access;
    barrier.oldLayout = old_layout;
    barrier.newLayout = new_layout;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.image = image;
    barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel = 0;
    barrier.subresourceRange.levelCount = 1;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount = 1;
    return barrier;
  }

  bool CreateComputePipeline(const uint32_t* code, size_t code_bytes, VkPipelineLayout layout,
                             VkPipeline* out_pipeline) {
    VkShaderModuleCreateInfo module_info = {};
    module_info.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    module_info.codeSize = code_bytes;
    module_info.pCode = code;
    VkShaderModule module = VK_NULL_HANDLE;
    if (vk_.create_shader_module(device_, &module_info, nullptr, &module) != VK_SUCCESS) {
      return false;
    }
    VkComputePipelineCreateInfo pipe_info = {};
    pipe_info.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_info.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    pipe_info.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    pipe_info.stage.module = module;
    pipe_info.stage.pName = "main";
    pipe_info.layout = layout;
    const VkResult res =
        vk_.create_compute_pipelines(device_, VK_NULL_HANDLE, 1, &pipe_info, nullptr, out_pipeline);
    vk_.destroy_shader_module(device_, module, nullptr);
    return res == VK_SUCCESS;
  }

  bool CreateOwnedImage(uint32_t width, uint32_t height, VkFormat format, VkImageUsageFlags usage,
                        OwnedImage* out) {
    VkImageCreateInfo image_info = {};
    image_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    image_info.imageType = VK_IMAGE_TYPE_2D;
    image_info.format = format;
    image_info.extent = {width, height, 1};
    image_info.mipLevels = 1;
    image_info.arrayLayers = 1;
    image_info.samples = VK_SAMPLE_COUNT_1_BIT;
    image_info.tiling = VK_IMAGE_TILING_OPTIMAL;
    image_info.usage = usage;
    image_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    image_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (vk_.create_image(device_, &image_info, nullptr, &out->image) != VK_SUCCESS) {
      return false;
    }

    VkMemoryRequirements req = {};
    vk_.get_image_memory_requirements(device_, out->image, &req);
    uint32_t mem_type = FindMemoryType(memory_props_, req.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
      mem_type = FindMemoryType(memory_props_, req.memoryTypeBits, 0);
    }
    if (mem_type == UINT32_MAX) {
      DestroyOwnedImage(*out);
      return false;
    }

    VkMemoryAllocateInfo alloc_info = {};
    alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    alloc_info.allocationSize = req.size;
    alloc_info.memoryTypeIndex = mem_type;
    if (vk_.allocate_memory(device_, &alloc_info, nullptr, &out->memory) != VK_SUCCESS ||
        vk_.bind_image_memory(device_, out->image, out->memory, 0) != VK_SUCCESS) {
      DestroyOwnedImage(*out);
      return false;
    }

    VkImageViewCreateInfo view_info = {};
    view_info.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_info.image = out->image;
    view_info.viewType = VK_IMAGE_VIEW_TYPE_2D;
    view_info.format = format;
    view_info.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
    view_info.subresourceRange.baseMipLevel = 0;
    view_info.subresourceRange.levelCount = 1;
    view_info.subresourceRange.baseArrayLayer = 0;
    view_info.subresourceRange.layerCount = 1;
    if (vk_.create_image_view(device_, &view_info, nullptr, &out->view) != VK_SUCCESS) {
      DestroyOwnedImage(*out);
      return false;
    }
    return true;
  }

  void DestroyOwnedImage(OwnedImage& img) {
    if (img.view != VK_NULL_HANDLE && vk_.destroy_image_view) {
      vk_.destroy_image_view(device_, img.view, nullptr);
      img.view = VK_NULL_HANDLE;
    }
    if (img.image != VK_NULL_HANDLE && vk_.destroy_image) {
      vk_.destroy_image(device_, img.image, nullptr);
      img.image = VK_NULL_HANDLE;
    }
    if (img.memory != VK_NULL_HANDLE && vk_.free_memory) {
      vk_.free_memory(device_, img.memory, nullptr);
      img.memory = VK_NULL_HANDLE;
    }
  }

  bool CreateStaticResources() {
    // Both Convert and Upscale share the same 6-binding layout shape:
    // 0: UBO, 1..3: combined image samplers, 4..5: storage images.
    const VkDescriptorSetLayoutBinding bindings[6] = {
        {0, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    };
    VkDescriptorSetLayoutCreateInfo dsl_info = {};
    dsl_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_info.bindingCount = 6;
    dsl_info.pBindings = bindings;
    if (vk_.create_descriptor_set_layout(device_, &dsl_info, nullptr, &convert_set_layout_) !=
            VK_SUCCESS ||
        vk_.create_descriptor_set_layout(device_, &dsl_info, nullptr, &upscale_set_layout_) !=
            VK_SUCCESS) {
      return false;
    }

    VkPipelineLayoutCreateInfo pl_info = {};
    pl_info.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_info.setLayoutCount = 1;
    pl_info.pSetLayouts = &convert_set_layout_;
    if (vk_.create_pipeline_layout(device_, &pl_info, nullptr, &convert_pipeline_layout_) !=
        VK_SUCCESS) {
      return false;
    }
    pl_info.pSetLayouts = &upscale_set_layout_;
    if (vk_.create_pipeline_layout(device_, &pl_info, nullptr, &upscale_pipeline_layout_) !=
        VK_SUCCESS) {
      return false;
    }

    if (!CreateComputePipeline(vulkan::shaders::kSgsr2Convert,
                               sizeof(vulkan::shaders::kSgsr2Convert), convert_pipeline_layout_,
                               &convert_pipeline_) ||
        !CreateComputePipeline(vulkan::shaders::kSgsr2UpscaleRgb10A2,
                               sizeof(vulkan::shaders::kSgsr2UpscaleRgb10A2),
                               upscale_pipeline_layout_, &upscale_pipelines_[kVariantRgb10A2]) ||
        !CreateComputePipeline(vulkan::shaders::kSgsr2UpscaleRgba8,
                               sizeof(vulkan::shaders::kSgsr2UpscaleRgba8),
                               upscale_pipeline_layout_, &upscale_pipelines_[kVariantRgba8]) ||
        !CreateComputePipeline(vulkan::shaders::kSgsr2UpscaleRgba16f,
                               sizeof(vulkan::shaders::kSgsr2UpscaleRgba16f),
                               upscale_pipeline_layout_, &upscale_pipelines_[kVariantRgba16f])) {
      return false;
    }

    VkSamplerCreateInfo sampler_info = {};
    sampler_info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sampler_info.magFilter = VK_FILTER_LINEAR;
    sampler_info.minFilter = VK_FILTER_LINEAR;
    sampler_info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sampler_info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sampler_info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vk_.create_sampler(device_, &sampler_info, nullptr, &linear_sampler_) != VK_SUCCESS) {
      return false;
    }
    sampler_info.magFilter = VK_FILTER_NEAREST;
    sampler_info.minFilter = VK_FILTER_NEAREST;
    if (vk_.create_sampler(device_, &sampler_info, nullptr, &nearest_sampler_) != VK_SUCCESS) {
      return false;
    }

    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, kFrameSlots * 2},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kFrameSlots * 6},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kFrameSlots * 4},
    };
    VkDescriptorPoolCreateInfo pool_info = {};
    pool_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_info.maxSets = kFrameSlots * 2;
    pool_info.poolSizeCount = 3;
    pool_info.pPoolSizes = pool_sizes;
    if (vk_.create_descriptor_pool(device_, &pool_info, nullptr, &descriptor_pool_) != VK_SUCCESS) {
      return false;
    }

    std::array<VkDescriptorSetLayout, kFrameSlots> convert_layouts;
    convert_layouts.fill(convert_set_layout_);
    VkDescriptorSetAllocateInfo alloc_sets = {};
    alloc_sets.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    alloc_sets.descriptorPool = descriptor_pool_;
    alloc_sets.descriptorSetCount = kFrameSlots;
    alloc_sets.pSetLayouts = convert_layouts.data();
    if (vk_.allocate_descriptor_sets(device_, &alloc_sets, convert_sets_.data()) != VK_SUCCESS) {
      return false;
    }

    std::array<VkDescriptorSetLayout, kFrameSlots> upscale_layouts;
    upscale_layouts.fill(upscale_set_layout_);
    alloc_sets.pSetLayouts = upscale_layouts.data();
    if (vk_.allocate_descriptor_sets(device_, &alloc_sets, upscale_sets_.data()) != VK_SUCCESS) {
      return false;
    }

    // Host-visible coherent UBO ring.
    VkBufferCreateInfo buf_info = {};
    buf_info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_info.size = ubo_stride_ * kFrameSlots;
    buf_info.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    buf_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    if (vk_.create_buffer(device_, &buf_info, nullptr, &ubo_buffer_) != VK_SUCCESS) {
      return false;
    }
    VkMemoryRequirements buf_req = {};
    vk_.get_buffer_memory_requirements(device_, ubo_buffer_, &buf_req);
    const uint32_t ubo_mem_type =
        FindMemoryType(memory_props_, buf_req.memoryTypeBits,
                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (ubo_mem_type == UINT32_MAX) {
      return false;
    }
    VkMemoryAllocateInfo ubo_alloc = {};
    ubo_alloc.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ubo_alloc.allocationSize = buf_req.size;
    ubo_alloc.memoryTypeIndex = ubo_mem_type;
    if (vk_.allocate_memory(device_, &ubo_alloc, nullptr, &ubo_memory_) != VK_SUCCESS ||
        vk_.bind_buffer_memory(device_, ubo_buffer_, ubo_memory_, 0) != VK_SUCCESS ||
        vk_.map_memory(device_, ubo_memory_, 0, VK_WHOLE_SIZE, 0, &ubo_mapped_) != VK_SUCCESS) {
      return false;
    }

    // 1x1 dummy inputs so missing depth or motion textures always bind valid descriptors.
    if (!CreateOwnedImage(1, 1, VK_FORMAT_R32_SFLOAT,
                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &dummy_depth_) ||
        !CreateOwnedImage(1, 1, VK_FORMAT_R16G16_SFLOAT,
                          VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                          &dummy_motion_)) {
      return false;
    }
    return true;
  }

  void InitializeDummyImages(VkCommandBuffer cmd) {
    VkImageMemoryBarrier to_clear[2] = {
        MakeBarrier(dummy_depth_.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT),
        MakeBarrier(dummy_motion_.image, VK_IMAGE_LAYOUT_UNDEFINED,
                    VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT),
    };
    vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, to_clear);
    const VkImageSubresourceRange color_range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    const VkClearColorValue depth_clear = {{1.0f, 0.0f, 0.0f, 0.0f}};
    const VkClearColorValue motion_clear = {{0.0f, 0.0f, 0.0f, 0.0f}};
    vk_.cmd_clear_color_image(cmd, dummy_depth_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              &depth_clear, 1, &color_range);
    vk_.cmd_clear_color_image(cmd, dummy_motion_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              &motion_clear, 1, &color_range);
    VkImageMemoryBarrier to_read[2] = {
        MakeBarrier(dummy_depth_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT),
        MakeBarrier(dummy_motion_.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                    VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_ACCESS_SHADER_READ_BIT),
    };
    vk_.cmd_pipeline_barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 0, nullptr, 0, nullptr, 2,
                             to_read);
  }

  bool EnsureSizeResources(uint32_t render_w, uint32_t render_h, uint32_t output_w,
                           uint32_t output_h) {
    if (render_w == render_width_ && render_h == render_height_ && output_w == output_width_ &&
        output_h == output_height_ && motion_depth_clip_.image != VK_NULL_HANDLE) {
      return true;
    }
    if (motion_depth_clip_.image != VK_NULL_HANDLE && vk_.device_wait_idle) {
      vk_.device_wait_idle(device_);
    }
    DestroySizeResources();

    const VkImageUsageFlags intermediate_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags history_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;

    if (!CreateOwnedImage(render_w, render_h, VK_FORMAT_R16G16B16A16_SFLOAT, intermediate_usage,
                          &motion_depth_clip_) ||
        !CreateOwnedImage(render_w, render_h, VK_FORMAT_R32_UINT, intermediate_usage,
                          &ycocg_color_) ||
        !CreateOwnedImage(output_w, output_h, VK_FORMAT_R16G16B16A16_SFLOAT, history_usage,
                          &history_[0]) ||
        !CreateOwnedImage(output_w, output_h, VK_FORMAT_R16G16B16A16_SFLOAT, history_usage,
                          &history_[1])) {
      DestroySizeResources();
      return false;
    }

    render_width_ = render_w;
    render_height_ = render_h;
    output_width_ = output_w;
    output_height_ = output_h;
    images_initialized_ = false;
    history_index_ = 0;
    return true;
  }

  void DestroySizeResources() {
    DestroyOwnedImage(motion_depth_clip_);
    DestroyOwnedImage(ycocg_color_);
    DestroyOwnedImage(history_[0]);
    DestroyOwnedImage(history_[1]);
    render_width_ = 0;
    render_height_ = 0;
    output_width_ = 0;
    output_height_ = 0;
    images_initialized_ = false;
  }

  void UpdateDescriptors(uint32_t slot, VkImageView color_view, VkImageView depth_view,
                         VkImageView motion_view, VkImageView output_view, uint32_t read_idx,
                         uint32_t write_idx, VkDeviceSize ubo_offset) {
    const VkDescriptorBufferInfo ubo_info = {ubo_buffer_, ubo_offset, sizeof(Sgsr2Params)};

    // Convert pass descriptors.
    const VkDescriptorImageInfo color_info = {linear_sampler_, color_view,
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo depth_info = {nearest_sampler_, depth_view,
                                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo motion_info = {nearest_sampler_, motion_view,
                                               VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo mda_store_info = {VK_NULL_HANDLE, motion_depth_clip_.view,
                                                  VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo ycocg_store_info = {VK_NULL_HANDLE, ycocg_color_.view,
                                                    VK_IMAGE_LAYOUT_GENERAL};

    // Upscale pass descriptors. Note: ycocg_color_ is R32_UINT (usampler2D) so
    // it must use nearest_sampler_ to satisfy Vulkan integer-sampling rules.
    const VkDescriptorImageInfo prev_hist_info = {linear_sampler_, history_[read_idx].view,
                                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo mda_sample_info = {linear_sampler_, motion_depth_clip_.view,
                                                   VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo ycocg_sample_info = {nearest_sampler_, ycocg_color_.view,
                                                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    const VkDescriptorImageInfo out_store_info = {VK_NULL_HANDLE, output_view,
                                                  VK_IMAGE_LAYOUT_GENERAL};
    const VkDescriptorImageInfo hist_store_info = {VK_NULL_HANDLE, history_[write_idx].view,
                                                   VK_IMAGE_LAYOUT_GENERAL};

    auto make_buf_write = [](VkDescriptorSet set, uint32_t binding,
                             const VkDescriptorBufferInfo* info) {
      VkWriteDescriptorSet w = {};
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = set;
      w.dstBinding = binding;
      w.descriptorCount = 1;
      w.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
      w.pBufferInfo = info;
      return w;
    };
    auto make_img_write = [](VkDescriptorSet set, uint32_t binding, VkDescriptorType type,
                             const VkDescriptorImageInfo* info) {
      VkWriteDescriptorSet w = {};
      w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
      w.dstSet = set;
      w.dstBinding = binding;
      w.descriptorCount = 1;
      w.descriptorType = type;
      w.pImageInfo = info;
      return w;
    };

    const VkWriteDescriptorSet writes[12] = {
        make_buf_write(convert_sets_[slot], 0, &ubo_info),
        make_img_write(convert_sets_[slot], 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       &color_info),
        make_img_write(convert_sets_[slot], 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       &depth_info),
        make_img_write(convert_sets_[slot], 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       &motion_info),
        make_img_write(convert_sets_[slot], 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &mda_store_info),
        make_img_write(convert_sets_[slot], 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &ycocg_store_info),

        make_buf_write(upscale_sets_[slot], 0, &ubo_info),
        make_img_write(upscale_sets_[slot], 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       &prev_hist_info),
        make_img_write(upscale_sets_[slot], 2, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       &mda_sample_info),
        make_img_write(upscale_sets_[slot], 3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                       &ycocg_sample_info),
        make_img_write(upscale_sets_[slot], 4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &out_store_info),
        make_img_write(upscale_sets_[slot], 5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &hist_store_info),
    };
    vk_.update_descriptor_sets(device_, 12, writes, 0, nullptr);
  }

  TemporalUpscalerDevice device_info_ = {};
  TemporalUpscalerCaps caps_ = {};
  Sgsr2VkFunctions vk_ = {};
  VkPhysicalDeviceMemoryProperties memory_props_ = {};

  VkInstance instance_ = VK_NULL_HANDLE;
  VkPhysicalDevice physical_device_ = VK_NULL_HANDLE;
  VkDevice device_ = VK_NULL_HANDLE;

  VkDescriptorSetLayout convert_set_layout_ = VK_NULL_HANDLE;
  VkDescriptorSetLayout upscale_set_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout convert_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipelineLayout upscale_pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline convert_pipeline_ = VK_NULL_HANDLE;
  std::array<VkPipeline, kVariantCount> upscale_pipelines_{};
  VkSampler linear_sampler_ = VK_NULL_HANDLE;
  VkSampler nearest_sampler_ = VK_NULL_HANDLE;

  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kFrameSlots> convert_sets_{};
  std::array<VkDescriptorSet, kFrameSlots> upscale_sets_{};

  VkBuffer ubo_buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory ubo_memory_ = VK_NULL_HANDLE;
  void* ubo_mapped_ = nullptr;
  VkDeviceSize ubo_stride_ = 256;

  OwnedImage dummy_depth_;
  OwnedImage dummy_motion_;
  OwnedImage motion_depth_clip_;
  OwnedImage ycocg_color_;
  std::array<OwnedImage, 2> history_{};

  uint32_t render_width_ = 0;
  uint32_t render_height_ = 0;
  uint32_t output_width_ = 0;
  uint32_t output_height_ = 0;
  uint32_t history_index_ = 0;
  uint32_t slot_index_ = 0;
  bool initialized_ = false;
  bool dummies_initialized_ = false;
  bool images_initialized_ = false;
};

}  // namespace

std::unique_ptr<TemporalUpscaler> CreateSgsr2TemporalUpscaler() {
  return std::make_unique<Sgsr2TemporalUpscaler>();
}

}  // namespace ui
}  // namespace rex

#else  // REX_HAS_VULKAN

namespace rex {
namespace ui {

std::unique_ptr<TemporalUpscaler> CreateSgsr2TemporalUpscaler() { return nullptr; }

}  // namespace ui
}  // namespace rex

#endif  // REX_HAS_VULKAN
