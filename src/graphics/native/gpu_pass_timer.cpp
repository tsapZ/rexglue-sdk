#include "gpu_pass_timer.h"

#include <rex/logging.h>
#include <rex/ui/vulkan/instance.h>

namespace rex::graphics::native {

bool GpuPassTimer::EnsureInitialized(const ui::vulkan::VulkanDevice& device) {
  if (device_) {
    return true;
  }
  if (unavailable_) {
    return false;
  }
  // Until everything below worked, so a failure is logged once and not tried again.
  unavailable_ = true;
  const auto& instance = device.vulkan_instance()->functions();
  uint32_t family_count = 0;
  instance.vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device(), &family_count,
                                                    nullptr);
  std::vector<VkQueueFamilyProperties> families(family_count);
  instance.vkGetPhysicalDeviceQueueFamilyProperties(device.physical_device(), &family_count,
                                                    families.data());
  const uint32_t family = device.queue_family_graphics_compute();
  valid_bits_ = family < family_count ? families[family].timestampValidBits : 0;
  VkPhysicalDeviceProperties properties{};
  instance.vkGetPhysicalDeviceProperties(device.physical_device(), &properties);
  period_ns_ = double(properties.limits.timestampPeriod);
  // Not in the runtime's function table: loaded here, their only user.
  cmd_write_timestamp_ = reinterpret_cast<PFN_vkCmdWriteTimestamp>(
      instance.vkGetDeviceProcAddr(device.device(), "vkCmdWriteTimestamp"));
  get_query_pool_results_ = reinterpret_cast<PFN_vkGetQueryPoolResults>(
      instance.vkGetDeviceProcAddr(device.device(), "vkGetQueryPoolResults"));
  if (!valid_bits_ || period_ns_ <= 0.0 || !cmd_write_timestamp_ || !get_query_pool_results_) {
    REXGPU_WARN("Native Vulkan: the graphics queue has no timestamps, no GPU pass times");
    return false;
  }
  VkQueryPoolCreateInfo info{};
  info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
  info.queryType = VK_QUERY_TYPE_TIMESTAMP;
  info.queryCount = kQueriesPerSlot;
  const auto& vk = device.functions();
  for (Slot& slot : slots_) {
    if (vk.vkCreateQueryPool(device.device(), &info, nullptr, &slot.pool) != VK_SUCCESS) {
      slot.pool = VK_NULL_HANDLE;
      for (Slot& created : slots_) {
        vk.vkDestroyQueryPool(device.device(), created.pool, nullptr);
        created.pool = VK_NULL_HANDLE;
      }
      REXGPU_WARN("Native Vulkan: could not create the timestamp queries, no GPU pass times");
      return false;
    }
  }
  device_ = &device;
  unavailable_ = false;
  return true;
}

void GpuPassTimer::Write(uint32_t query) {
  cmd_write_timestamp_(commands_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                       slots_[recording_slot_].pool, query);
}

void GpuPassTimer::Begin(const ui::vulkan::VulkanDevice& device, VkCommandBuffer commands,
                         uint32_t slot, bool enabled) {
  slots_[slot].passes.clear();
  slots_[slot].untimed_passes = 0;
  slots_[slot].recorded = false;
  in_pass_ = false;
  recording_slot_ = kNoSlot;
  if (!enabled || !EnsureInitialized(device)) {
    return;
  }
  commands_ = commands;
  recording_slot_ = slot;
  device_->functions().vkCmdResetQueryPool(commands, slots_[slot].pool, 0, kQueriesPerSlot);
  Write(0);
}

void GpuPassTimer::BeginPass(GpuPass pass) {
  if (recording_slot_ == kNoSlot) {
    return;
  }
  Slot& slot = slots_[recording_slot_];
  if ((slot.passes.size() + 2) * 2 > kQueriesPerSlot) {
    ++slot.untimed_passes;
    return;
  }
  slot.passes.push_back(pass);
  in_pass_ = true;
  Write(uint32_t(slot.passes.size()) * 2);
}

void GpuPassTimer::EndPass() {
  if (!in_pass_) {
    return;
  }
  in_pass_ = false;
  Write(uint32_t(slots_[recording_slot_].passes.size()) * 2 + 1);
}

void GpuPassTimer::End() {
  if (recording_slot_ == kNoSlot) {
    return;
  }
  EndPass();
  Write(1);
  slots_[recording_slot_].recorded = true;
  recording_slot_ = kNoSlot;
}

void GpuPassTimer::Collect(uint32_t slot_index, GpuPassTimes& times) {
  Slot& slot = slots_[slot_index];
  if (!slot.recorded) {
    return;
  }
  slot.recorded = false;
  const uint32_t query_count = uint32_t(slot.passes.size() + 1) * 2;
  results_.resize(query_count);
  // No wait flag: with the fence signaled the results are there, and if a driver says otherwise
  // this submission is left out.
  if (get_query_pool_results_(device_->device(), slot.pool, 0, query_count,
                              query_count * sizeof(uint64_t), results_.data(), sizeof(uint64_t),
                              VK_QUERY_RESULT_64_BIT) != VK_SUCCESS) {
    return;
  }
  times.total_ns += TimestampDeltaNs(results_[0], results_[1], valid_bits_, period_ns_);
  for (size_t i = 0; i < slot.passes.size(); ++i) {
    times.pass_ns[size_t(slot.passes[i])] += TimestampDeltaNs(
        results_[(i + 1) * 2], results_[(i + 1) * 2 + 1], valid_bits_, period_ns_);
  }
  times.untimed_passes += slot.untimed_passes;
}

void GpuPassTimer::Shutdown() {
  if (device_) {
    for (Slot& slot : slots_) {
      device_->functions().vkDestroyQueryPool(device_->device(), slot.pool, nullptr);
    }
  }
  slots_ = {};
  device_ = nullptr;
  unavailable_ = false;
  recording_slot_ = kNoSlot;
  in_pass_ = false;
}

}  // namespace rex::graphics::native
