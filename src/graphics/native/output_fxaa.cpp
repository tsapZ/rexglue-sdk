#include "output_fxaa.h"

#include <cstddef>

#include <rex/ui/vulkan/util.h>

#include "output_fxaa_spirv.h"

namespace rex::graphics::native {
namespace {

constexpr uint32_t kWorkgroupWidth = 16;
constexpr uint32_t kWorkgroupHeight = 8;

// Matches the push constant block in output_fxaa.comp.
struct FxaaConstants {
  VkExtent2D size;
  float edge_threshold;
  float edge_threshold_min;
  float subpixel;
  uint32_t preset;
};
static_assert(offsetof(FxaaConstants, edge_threshold) == 8 && sizeof(FxaaConstants) == 24);

}  // namespace

OutputFxaa::~OutputFxaa() {
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  vk.vkDestroyPipeline(device, pipeline_, nullptr);
  vk.vkDestroyPipelineLayout(device, pipeline_layout_, nullptr);
  vk.vkDestroyDescriptorPool(device, descriptors_, nullptr);
  vk.vkDestroySampler(device, sampler_, nullptr);
  vk.vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
}

bool OutputFxaa::Initialize() {
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  constexpr std::array<VkDescriptorSetLayoutBinding, 2> bindings{{
      {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT},
      {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT},
  }};
  VkDescriptorSetLayoutCreateInfo set_layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  set_layout.bindingCount = uint32_t(bindings.size());
  set_layout.pBindings = bindings.data();
  if (vk.vkCreateDescriptorSetLayout(device, &set_layout, nullptr, &set_layout_) != VK_SUCCESS) {
    return false;
  }
  constexpr VkPushConstantRange constants{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(FxaaConstants)};
  VkPipelineLayoutCreateInfo pipeline_layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pipeline_layout.setLayoutCount = 1;
  pipeline_layout.pSetLayouts = &set_layout_;
  pipeline_layout.pushConstantRangeCount = 1;
  pipeline_layout.pPushConstantRanges = &constants;
  if (vk.vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &pipeline_layout_) !=
      VK_SUCCESS) {
    return false;
  }
  pipeline_ = ui::vulkan::util::CreateComputePipeline(&device_, pipeline_layout_, kOutputFxaa,
                                                      sizeof(kOutputFxaa));
  if (!pipeline_) {
    return false;
  }
  constexpr std::array<VkDescriptorPoolSize, 2> sizes{{
      {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, kSlotCount},
      {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, kSlotCount},
  }};
  VkDescriptorPoolCreateInfo pool{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
  pool.maxSets = kSlotCount;
  pool.poolSizeCount = uint32_t(sizes.size());
  pool.pPoolSizes = sizes.data();
  if (vk.vkCreateDescriptorPool(device, &pool, nullptr, &descriptors_) != VK_SUCCESS) {
    return false;
  }
  std::array<VkDescriptorSetLayout, kSlotCount> layouts{};
  layouts.fill(set_layout_);
  VkDescriptorSetAllocateInfo set{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
  set.descriptorPool = descriptors_;
  set.descriptorSetCount = kSlotCount;
  set.pSetLayouts = layouts.data();
  if (vk.vkAllocateDescriptorSets(device, &set, sets_.data()) != VK_SUCCESS) {
    return false;
  }
  VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  sampler.magFilter = sampler.minFilter = VK_FILTER_LINEAR;
  sampler.addressModeU = sampler.addressModeV = sampler.addressModeW =
      VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
  return vk.vkCreateSampler(device, &sampler, nullptr, &sampler_) == VK_SUCCESS;
}

void OutputFxaa::Record(VkCommandBuffer commands, uint32_t slot, VkImageView source,
                        VkImageView output, VkExtent2D extent, bool extreme) {
  const auto& vk = device_.functions();
  const VkDescriptorSet set = sets_[slot];
  const VkDescriptorImageInfo output_info{VK_NULL_HANDLE, output, VK_IMAGE_LAYOUT_GENERAL};
  const VkDescriptorImageInfo source_info{sampler_, source,
                                          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
  const std::array<VkWriteDescriptorSet, 2> writes{{
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 0, 0, 1,
       VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &output_info},
      {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, 1, 0, 1,
       VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &source_info},
  }};
  vk.vkUpdateDescriptorSets(device_.device(), uint32_t(writes.size()), writes.data(), 0, nullptr);
  vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
  vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout_, 0, 1,
                             &set, 0, nullptr);
  // The values of the D3D12 backend's two shaders, fxaa_cs and fxaa_extreme_cs.
  const FxaaConstants constants = extreme ? FxaaConstants{extent, 0.063f, 0.0312f, 1.0f, 1}
                                          : FxaaConstants{extent, 0.166f, 0.0833f, 0.75f, 0};
  vk.vkCmdPushConstants(commands, pipeline_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                        sizeof(constants), &constants);
  vk.vkCmdDispatch(commands, (extent.width + kWorkgroupWidth - 1) / kWorkgroupWidth,
                   (extent.height + kWorkgroupHeight - 1) / kWorkgroupHeight, 1);
}

}  // namespace rex::graphics::native
