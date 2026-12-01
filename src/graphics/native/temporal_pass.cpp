#include "temporal_pass.h"

#include <array>
#include <cstring>

#include <rex/ui/vulkan/util.h>

#include "camera_motion_spirv.h"
#include "depth_to_r32f_spirv.h"

namespace rex::graphics::native {
namespace {

constexpr uint32_t kWorkgroupWidth = 8;
constexpr uint32_t kWorkgroupHeight = 8;
constexpr uint32_t kPushConstantSize = 128;

// Matches the push constant block in depth_to_r32f.comp.
struct DepthConstants {
  int32_t width;
  int32_t height;
  uint32_t inverted;
};
static_assert(sizeof(DepthConstants) == 12);

// Matches the push constant block in camera_motion.comp (two column-major mat4).
struct MotionConstants {
  float inv_curr_vp[16];
  float prev_vp[16];
};
static_assert(sizeof(MotionConstants) == kPushConstantSize);

}  // namespace

TemporalInputPass::~TemporalInputPass() {
  Shutdown();
}

bool TemporalInputPass::Initialize(const ui::vulkan::VulkanDevice& device) {
  Shutdown();
  device_ = &device;
  return InitializePipelines();
}

bool TemporalInputPass::InitializePipelines() {
  if (!device_) {
    return false;
  }
  const auto& vk = device_->functions();
  const VkDevice device = device_->device();
  constexpr std::array<VkDescriptorSetLayoutBinding, 2> bindings{{
      {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
      {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
  }};
  VkDescriptorSetLayoutCreateInfo set_layout{};
  set_layout.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
  set_layout.bindingCount = uint32_t(bindings.size());
  set_layout.pBindings = bindings.data();
  if (vk.vkCreateDescriptorSetLayout(device, &set_layout, nullptr, &set_layout_) != VK_SUCCESS) {
    Shutdown();
    return false;
  }

  constexpr VkPushConstantRange push{VK_SHADER_STAGE_COMPUTE_BIT, 0, kPushConstantSize};
  VkPipelineLayoutCreateInfo pipeline_layout{};
  pipeline_layout.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
  pipeline_layout.setLayoutCount = 1;
  pipeline_layout.pSetLayouts = &set_layout_;
  pipeline_layout.pushConstantRangeCount = 1;
  pipeline_layout.pPushConstantRanges = &push;
  if (vk.vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &pipeline_layout_) !=
      VK_SUCCESS) {
    Shutdown();
    return false;
  }

  depth_pipelines_[0] = ui::vulkan::util::CreateComputePipeline(device_, pipeline_layout_,
                                                                kDepthToR32f, sizeof(kDepthToR32f));
  depth_pipelines_[1] = ui::vulkan::util::CreateComputePipeline(
      device_, pipeline_layout_, kDepthToR32fMsaa, sizeof(kDepthToR32fMsaa));
  camera_motion_pipeline_ = ui::vulkan::util::CreateComputePipeline(
      device_, pipeline_layout_, kCameraMotion, sizeof(kCameraMotion));
  if (!depth_pipelines_[0] || !depth_pipelines_[1] || !camera_motion_pipeline_) {
    Shutdown();
    return false;
  }

  VkSamplerCreateInfo sampler{};
  sampler.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
  sampler.magFilter = sampler.minFilter = VK_FILTER_NEAREST;
  sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  sampler.maxLod = 0.0f;
  if (vk.vkCreateSampler(device, &sampler, nullptr, &sampler_) != VK_SUCCESS) {
    Shutdown();
    return false;
  }

  constexpr std::array<VkDescriptorPoolSize, 2> sizes{{
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlotCount},
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlotCount},
  }};
  VkDescriptorPoolCreateInfo pool{};
  pool.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
  pool.maxSets = kSlotCount;
  pool.poolSizeCount = uint32_t(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (vk.vkCreateDescriptorPool(device, &pool, nullptr, &descriptor_pool_) != VK_SUCCESS) {
    Shutdown();
    return false;
  }
  std::array<VkDescriptorSetLayout, kSlotCount> layouts{};
  layouts.fill(set_layout_);
  VkDescriptorSetAllocateInfo allocate{};
  allocate.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
  allocate.descriptorPool = descriptor_pool_;
  allocate.descriptorSetCount = kSlotCount;
  allocate.pSetLayouts = layouts.data();
  if (vk.vkAllocateDescriptorSets(device, &allocate, sets_.data()) != VK_SUCCESS) {
    Shutdown();
    return false;
  }
  return true;
}

void TemporalInputPass::Shutdown() {
  if (!device_) {
    return;
  }
  const auto& vk = device_->functions();
  const VkDevice device = device_->device();
  for (auto& pipeline : depth_pipelines_) {
    vk.vkDestroyPipeline(device, pipeline, nullptr);
    pipeline = VK_NULL_HANDLE;
  }
  vk.vkDestroyPipeline(device, camera_motion_pipeline_, nullptr);
  camera_motion_pipeline_ = VK_NULL_HANDLE;
  vk.vkDestroyPipelineLayout(device, pipeline_layout_, nullptr);
  pipeline_layout_ = VK_NULL_HANDLE;
  vk.vkDestroySampler(device, sampler_, nullptr);
  sampler_ = VK_NULL_HANDLE;
  vk.vkDestroyDescriptorPool(device, descriptor_pool_, nullptr);
  descriptor_pool_ = VK_NULL_HANDLE;
  vk.vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
  set_layout_ = VK_NULL_HANDLE;
  sets_.fill(VK_NULL_HANDLE);
  device_ = nullptr;
}

void TemporalInputPass::UpdateImages(VkDescriptorSet set, VkImageView source,
                                     VkImageView destination) {
  const VkDescriptorImageInfo source_info{sampler_, source,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  const VkDescriptorImageInfo destination_info{VK_NULL_HANDLE, destination,
                                               VK_IMAGE_LAYOUT_GENERAL};
  const std::array<VkWriteDescriptorSet, 2> writes{{
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &source_info, nullptr, nullptr},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &destination_info, nullptr, nullptr},
  }};
  device_->functions().vkUpdateDescriptorSets(device_->device(), uint32_t(writes.size()),
                                              writes.data(), 0, nullptr);
}

bool TemporalInputPass::RecordDepthToR32F(VkCommandBuffer commands, VkImageView src_depth,
                                          VkImageView dst_r32f, VkExtent2D extent, bool msaa,
                                          bool inverted, uint32_t slot) {
  if (!device_ || !src_depth || !dst_r32f || !extent.width || !extent.height) {
    return false;
  }
  const auto& vk = device_->functions();
  const VkDescriptorSet set = DescriptorSet(slot);
  UpdateImages(set, src_depth, dst_r32f);
  vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, depth_pipelines_[msaa ? 1 : 0]);
  vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1, &set,
                             0, nullptr);
  const DepthConstants constants{int32_t(extent.width), int32_t(extent.height), inverted ? 1u : 0u};
  vk.vkCmdPushConstants(commands, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                        sizeof(constants), &constants);
  vk.vkCmdDispatch(commands, (extent.width + kWorkgroupWidth - 1) / kWorkgroupWidth,
                   (extent.height + kWorkgroupHeight - 1) / kWorkgroupHeight, 1);
  return true;
}

bool TemporalInputPass::RecordCameraMotion(VkCommandBuffer commands, VkImageView depth_r32f,
                                           VkImageView dst_mv, VkExtent2D extent,
                                           const float inv_vp[16], const float prev_vp[16],
                                           uint32_t slot) {
  if (!device_ || !depth_r32f || !dst_mv || !inv_vp || !prev_vp || !extent.width ||
      !extent.height) {
    return false;
  }
  const auto& vk = device_->functions();
  const VkDescriptorSet set = DescriptorSet(slot);
  UpdateImages(set, depth_r32f, dst_mv);
  vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, camera_motion_pipeline_);
  vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1, &set,
                             0, nullptr);
  MotionConstants constants{};
  std::memcpy(constants.inv_curr_vp, inv_vp, sizeof(constants.inv_curr_vp));
  std::memcpy(constants.prev_vp, prev_vp, sizeof(constants.prev_vp));
  vk.vkCmdPushConstants(commands, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                        sizeof(constants), &constants);
  vk.vkCmdDispatch(commands, (extent.width + kWorkgroupWidth - 1) / kWorkgroupWidth,
                   (extent.height + kWorkgroupHeight - 1) / kWorkgroupHeight, 1);
  return true;
}

}  // namespace rex::graphics::native
