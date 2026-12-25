#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

#include <rex/ui/vulkan/device.h>

namespace rex::graphics::native {

class OutputGamma {
 public:
  explicit OutputGamma(const ui::vulkan::VulkanDevice& device) : device_(device) {}
  ~OutputGamma();

  // One descriptor set and lookup slice per frame in flight, so recording a frame
  // never rewrites what the GPU may still read for the previous one.
  static constexpr uint32_t kSlotCount = 3;

  bool Initialize();
  // The pipeline for Record with fxaa_luma. Only once, after Initialize.
  bool InitializeFxaaLuma();
  // extent is the output extent; source_extent bounds the pixels sampled from source.
  // fxaa_luma: output is OutputFxaa's source (a 2D array view), which gets the luma in alpha.
  bool Record(VkCommandBuffer commands, uint32_t slot, VkImageView source, VkImageView output,
              VkExtent2D extent, VkExtent2D source_extent,
              std::span<const std::byte> register_values, bool pwl, bool fxaa_luma = false);

 private:
  const ui::vulkan::VulkanDevice& device_;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptors_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kSlotCount> sets_{};
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkPipeline pipeline_ = VK_NULL_HANDLE;
  VkPipeline fxaa_luma_pipeline_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkBuffer lookup_ = VK_NULL_HANDLE;
  VkDeviceMemory lookup_memory_ = VK_NULL_HANDLE;
  void* lookup_data_ = nullptr;
  VkDeviceSize lookup_stride_ = 0;
  std::array<std::array<std::byte, 128 * 3 * sizeof(uint32_t)>, kSlotCount> slot_tables_{};
  std::array<size_t, kSlotCount> slot_table_sizes_{};
  std::array<bool, kSlotCount> slot_table_valid_{};
};

}  // namespace rex::graphics::native
