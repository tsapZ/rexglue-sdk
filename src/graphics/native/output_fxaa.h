#pragma once

#include <array>
#include <cstdint>

#include <rex/ui/vulkan/device.h>

#include "output_gamma.h"

namespace rex::graphics::native {

// The FXAA pass of swap_post_effect, from the gamma-corrected picture with its luma in alpha
// (OutputGamma::Record with fxaa_luma) into the presenter's image.
class OutputFxaa {
 public:
  explicit OutputFxaa(const ui::vulkan::VulkanDevice& device) : device_(device) {}
  ~OutputFxaa();
  OutputFxaa(const OutputFxaa&) = delete;
  OutputFxaa& operator=(const OutputFxaa&) = delete;

  static constexpr VkFormat kSourceFormat = VK_FORMAT_R16G16B16A16_SFLOAT;
  // One descriptor set per frame in flight, as in OutputGamma.
  static constexpr uint32_t kSlotCount = OutputGamma::kSlotCount;

  bool Initialize();
  // `source` (a 2D array view) in the shader-read layout, `output` in the general one, both
  // `extent` large.
  void Record(VkCommandBuffer commands, uint32_t slot, VkImageView source, VkImageView output,
              VkExtent2D extent, bool extreme);

 private:
  const ui::vulkan::VulkanDevice& device_;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptors_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kSlotCount> sets_{};
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
};

}  // namespace rex::graphics::native
