#pragma once

#include <array>
#include <cstdint>

#include <rex/ui/vulkan/device.h>

namespace rex::graphics::native {

// Records the compute passes that prepare a temporal upscaler's depth and
// camera-only motion-vector inputs. The caller owns the images and their
// layouts, exactly like DepthResolve: sources are sampled from
// SHADER_READ_ONLY_OPTIMAL and destinations are written as GENERAL storage
// images.
class TemporalInputPass {
 public:
  TemporalInputPass() = default;
  explicit TemporalInputPass(const ui::vulkan::VulkanDevice& device) : device_(&device) {}
  ~TemporalInputPass();

  TemporalInputPass(const TemporalInputPass&) = delete;
  TemporalInputPass& operator=(const TemporalInputPass&) = delete;

  // One descriptor set per frame in flight, so recording a frame never rewrites
  // what the GPU may still read for the previous one.
  static constexpr uint32_t kSlotCount = 3;

  bool Initialize(const ui::vulkan::VulkanDevice& device);
  bool Initialize() { return device_ && Initialize(*device_); }
  void Shutdown();

  bool RecordDepthToR32F(VkCommandBuffer commands, VkImageView src_depth, VkImageView dst_r32f,
                         VkExtent2D extent, bool msaa, bool inverted, uint32_t slot = 0);
  bool RecordCameraMotion(VkCommandBuffer commands, VkImageView depth_r32f, VkImageView dst_mv,
                          VkExtent2D extent, const float inv_vp[16], const float prev_vp[16],
                          uint32_t slot = 0);

 private:
  bool InitializePipelines();
  VkDescriptorSet DescriptorSet(uint32_t slot) const { return sets_[slot % kSlotCount]; }
  void UpdateImages(VkDescriptorSet set, VkImageView source, VkImageView destination);

  const ui::vulkan::VulkanDevice* device_ = nullptr;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  VkDescriptorPool descriptor_pool_ = VK_NULL_HANDLE;
  std::array<VkDescriptorSet, kSlotCount> sets_{};
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  std::array<VkPipeline, 2> depth_pipelines_{};
  VkPipeline camera_motion_pipeline_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
};

}  // namespace rex::graphics::native
