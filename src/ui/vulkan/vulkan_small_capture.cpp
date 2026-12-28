/**
 * @file        ui/vulkan/vulkan_small_capture.cpp
 * @brief       A small copy of the guest output now and then, without anybody waiting for the GPU
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <memory>
#include <mutex>
#include <utility>

#include <rex/logging.h>
#include <rex/ui/vulkan/presenter.h>
#include <rex/ui/vulkan/util.h>

namespace rex {
namespace ui {
namespace vulkan {

VulkanPresenter::SmallCapture::~SmallCapture() {
  submission_tracker.Shutdown();
  DestroyImage();
  if (command_pool != VK_NULL_HANDLE) {
    vulkan_device->functions().vkDestroyCommandPool(vulkan_device->device(), command_pool, nullptr);
  }
}

void VulkanPresenter::SmallCapture::DestroyImage() {
  const VulkanDevice::Functions& dfn = vulkan_device->functions();
  const VkDevice device = vulkan_device->device();
  util::DestroyAndNullHandle(dfn.vkDestroyImage, device, image);
  util::DestroyAndNullHandle(dfn.vkFreeMemory, device, image_memory);
  util::DestroyAndNullHandle(dfn.vkDestroyBuffer, device, buffer);
  util::DestroyAndNullHandle(dfn.vkFreeMemory, device, buffer_memory);
}

std::unique_ptr<VulkanPresenter::SmallCapture> VulkanPresenter::CreateSmallCapture() const {
  const VulkanDevice::Functions& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  auto capture = std::make_unique<SmallCapture>(vulkan_device_);
  VkCommandPoolCreateInfo command_pool_create_info = {};
  command_pool_create_info.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
  command_pool_create_info.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
  command_pool_create_info.queueFamilyIndex = vulkan_device_->queue_family_graphics_compute();
  if (dfn.vkCreateCommandPool(device, &command_pool_create_info, nullptr, &capture->command_pool) !=
      VK_SUCCESS) {
    capture->command_pool = VK_NULL_HANDLE;
    return nullptr;
  }
  VkCommandBufferAllocateInfo command_buffer_allocate_info = {};
  command_buffer_allocate_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
  command_buffer_allocate_info.commandPool = capture->command_pool;
  command_buffer_allocate_info.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  command_buffer_allocate_info.commandBufferCount = 1;
  if (dfn.vkAllocateCommandBuffers(device, &command_buffer_allocate_info,
                                   &capture->command_buffer) != VK_SUCCESS) {
    return nullptr;
  }
  return capture;
}

bool VulkanPresenter::ResizeSmallCapture(SmallCapture& capture, uint32_t width,
                                         uint32_t height) const {
  if (capture.image != VK_NULL_HANDLE && capture.width == width && capture.height == height) {
    return true;
  }
  // Nothing is under way here, so the GPU is done with the old ones.
  capture.DestroyImage();
  VkImageCreateInfo image_create_info = {};
  image_create_info.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
  image_create_info.imageType = VK_IMAGE_TYPE_2D;
  image_create_info.format = kGuestOutputFormat;
  image_create_info.extent = {width, height, 1};
  image_create_info.mipLevels = 1;
  image_create_info.arrayLayers = 1;
  image_create_info.samples = VK_SAMPLE_COUNT_1_BIT;
  image_create_info.tiling = VK_IMAGE_TILING_OPTIMAL;
  image_create_info.usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
  image_create_info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
  image_create_info.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  if (!util::CreateDedicatedAllocationImage(vulkan_device_, image_create_info,
                                            util::MemoryPurpose::kDeviceLocal, capture.image,
                                            capture.image_memory)) {
    capture.image = VK_NULL_HANDLE;
    capture.image_memory = VK_NULL_HANDLE;
    return false;
  }
  if (!util::CreateDedicatedAllocationBuffer(
          vulkan_device_, VkDeviceSize(sizeof(uint32_t)) * width * height,
          VK_BUFFER_USAGE_TRANSFER_DST_BIT, util::MemoryPurpose::kReadback, capture.buffer,
          capture.buffer_memory)) {
    capture.buffer = VK_NULL_HANDLE;
    capture.buffer_memory = VK_NULL_HANDLE;
    capture.DestroyImage();
    return false;
  }
  capture.width = width;
  capture.height = height;
  return true;
}

bool VulkanPresenter::StartSmallCapture(uint32_t max_width) {
  if (small_capture_failed_ || (small_capture_ && small_capture_->submission)) {
    return false;
  }
  std::shared_ptr<GuestOutputImage> guest_output_image;
  {
    uint32_t guest_output_mailbox_index;
    std::unique_lock<std::mutex> guest_output_consumer_lock(
        ConsumeGuestOutput(guest_output_mailbox_index, nullptr, nullptr));
    if (guest_output_mailbox_index != UINT32_MAX) {
      guest_output_image = guest_output_images_[guest_output_mailbox_index].image;
    }
  }
  if (!guest_output_image) {
    return false;
  }

  if (!small_capture_) {
    small_capture_ = CreateSmallCapture();
  }
  const VkExtent2D source_extent = guest_output_image->extent();
  const std::pair<uint32_t, uint32_t> size =
      SmallCaptureSize(source_extent.width, source_extent.height, max_width);
  if (!small_capture_ || !ResizeSmallCapture(*small_capture_, size.first, size.second)) {
    REXLOG_ERROR("VulkanPresenter: No small captures, the objects for them can't be created");
    small_capture_failed_ = true;
    return false;
  }
  SmallCapture& capture = *small_capture_;
  const VulkanDevice::Functions& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  VkCommandBufferBeginInfo begin_info = {};
  begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
  begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  if (dfn.vkResetCommandPool(device, capture.command_pool, 0) != VK_SUCCESS ||
      dfn.vkBeginCommandBuffer(capture.command_buffer, &begin_info) != VK_SUCCESS) {
    return false;
  }
  VkImageMemoryBarrier barriers[2] = {};
  barriers[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  barriers[0].srcAccessMask = kGuestOutputInternalAccessMask;
  barriers[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barriers[0].oldLayout = kGuestOutputInternalLayout;
  barriers[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  barriers[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barriers[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  barriers[0].image = guest_output_image->image();
  barriers[0].subresourceRange = util::InitializeSubresourceRange();
  barriers[1] = barriers[0];
  barriers[1].srcAccessMask = 0;
  barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barriers[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  barriers[1].image = capture.image;
  dfn.vkCmdPipelineBarrier(capture.command_buffer,
                           kGuestOutputInternalStageMask | VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, barriers);
  // Blitting this format with a linear filter is supported everywhere (Vulkan's required formats).
  VkImageBlit blit = {};
  blit.srcSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
  blit.srcSubresource.layerCount = 1;
  blit.srcOffsets[1] = {int32_t(source_extent.width), int32_t(source_extent.height), 1};
  blit.dstSubresource = blit.srcSubresource;
  blit.dstOffsets[1] = {int32_t(capture.width), int32_t(capture.height), 1};
  dfn.vkCmdBlitImage(capture.command_buffer, guest_output_image->image(),
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, capture.image,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &blit, VK_FILTER_LINEAR);
  std::swap(barriers[0].srcAccessMask, barriers[0].dstAccessMask);
  std::swap(barriers[0].oldLayout, barriers[0].newLayout);
  barriers[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  barriers[1].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  barriers[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
  barriers[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  dfn.vkCmdPipelineBarrier(capture.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           kGuestOutputInternalStageMask | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                           nullptr, 0, nullptr, 2, barriers);
  VkBufferImageCopy copy = {};
  copy.imageSubresource = blit.dstSubresource;
  copy.imageExtent = {capture.width, capture.height, 1};
  dfn.vkCmdCopyImageToBuffer(capture.command_buffer, capture.image,
                             VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, capture.buffer, 1, &copy);
  // A fence doesn't guarantee host visibility and availability.
  VkBufferMemoryBarrier buffer_barrier = {};
  buffer_barrier.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
  buffer_barrier.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
  buffer_barrier.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
  buffer_barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  buffer_barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  buffer_barrier.buffer = capture.buffer;
  buffer_barrier.size = VK_WHOLE_SIZE;
  dfn.vkCmdPipelineBarrier(capture.command_buffer, VK_PIPELINE_STAGE_TRANSFER_BIT,
                           VK_PIPELINE_STAGE_HOST_BIT, 0, 0, nullptr, 1, &buffer_barrier, 0,
                           nullptr);
  if (dfn.vkEndCommandBuffer(capture.command_buffer) != VK_SUCCESS) {
    return false;
  }
  VkSubmitInfo submit_info = {};
  submit_info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
  submit_info.commandBufferCount = 1;
  submit_info.pCommandBuffers = &capture.command_buffer;
  const uint64_t submission = capture.submission_tracker.GetCurrentSubmission();
  {
    VulkanSubmissionTracker::FenceAcquisition fence_acquisition(
        capture.submission_tracker.AcquireFenceToAdvanceSubmission());
    if (!fence_acquisition.fence()) {
      fence_acquisition.SubmissionFailedOrDropped();
      return false;
    }
    const VulkanDevice::Queue::Acquisition queue_acquisition =
        vulkan_device_->AcquireQueue(vulkan_device_->queue_family_graphics_compute(), 0);
    if (dfn.vkQueueSubmit(queue_acquisition.queue(), 1, &submit_info, fence_acquisition.fence()) !=
        VK_SUCCESS) {
      fence_acquisition.SubmissionFailedOrDropped();
      return false;
    }
  }
  capture.source = std::move(guest_output_image);
  capture.submission = submission;
  return true;
}

bool VulkanPresenter::TakeSmallCapture(RawImage& image_out) {
  if (!small_capture_ || !small_capture_->submission ||
      small_capture_->submission_tracker.UpdateAndGetCompletedSubmission() <
          small_capture_->submission) {
    return false;
  }
  SmallCapture& capture = *small_capture_;
  capture.submission = 0;
  capture.source.reset();
  const VulkanDevice::Functions& dfn = vulkan_device_->functions();
  const VkDevice device = vulkan_device_->device();
  void* mapping;
  if (dfn.vkMapMemory(device, capture.buffer_memory, 0, VK_WHOLE_SIZE, 0, &mapping) != VK_SUCCESS) {
    return false;
  }
  // The memory may be cached and not coherent.
  VkMappedMemoryRange range = {};
  range.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE;
  range.memory = capture.buffer_memory;
  range.size = VK_WHOLE_SIZE;
  dfn.vkInvalidateMappedMemoryRanges(device, 1, &range);
  image_out.width = capture.width;
  image_out.height = capture.height;
  image_out.stride = sizeof(uint32_t) * image_out.width;
  image_out.data.resize(image_out.stride * image_out.height);
  uint32_t* pixels = reinterpret_cast<uint32_t*>(image_out.data.data());
  for (size_t i = 0; i < size_t(capture.width) * capture.height; ++i) {
    pixels[i] = Packed10bpcRGBTo8bpcBytes(reinterpret_cast<const uint32_t*>(mapping)[i]);
  }
  dfn.vkUnmapMemory(device, capture.buffer_memory);
  return true;
}

}  // namespace vulkan
}  // namespace ui
}  // namespace rex
