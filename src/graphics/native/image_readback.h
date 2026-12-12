#pragma once

#include <cstdint>
#include <span>

#include <rex/ui/vulkan/device.h>

namespace rex::graphics::native {

// Host-visible buffer for a tightly packed RGBA8 rectangle. Keep it alive
// until the submission completes.
class ImageReadback {
 public:
  explicit ImageReadback(const ui::vulkan::VulkanDevice& device) : device_(device) {}
  ~ImageReadback();

  ImageReadback(const ImageReadback&) = delete;
  ImageReadback& operator=(const ImageReadback&) = delete;

  // `texel_bytes` and `aspect`: 4 and color, or 1 and VK_IMAGE_ASPECT_STENCIL_BIT for the stencil
  // of a depth image (copied as VK_FORMAT_S8_UINT).
  bool Initialize(VkRect2D rectangle, uint32_t texel_bytes = 4,
                  VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT);
  // The source image must be in VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL.
  bool Record(VkCommandBuffer commands, VkImage image, VkExtent2D image_extent);
  // Access is available only after the copy's fence signals.
  std::span<const uint8_t> Map(VkFence fence);
  // As Map, for a caller that knows the copy's submission is done (by its submission number).
  std::span<const uint8_t> MapRecorded();
  VkRect2D rectangle() const { return rectangle_; }

 private:
  bool Invalidate();

  const ui::vulkan::VulkanDevice& device_;
  VkBuffer buffer_ = VK_NULL_HANDLE;
  VkDeviceMemory memory_ = VK_NULL_HANDLE;
  uint32_t memory_type_ = UINT32_MAX;
  VkDeviceSize memory_size_ = 0;
  void* mapped_ = nullptr;
  VkRect2D rectangle_{};
  VkImageAspectFlags aspect_ = VK_IMAGE_ASPECT_COLOR_BIT;
  VkDeviceSize size_ = 0;
  bool recorded_ = false;
};

}  // namespace rex::graphics::native
