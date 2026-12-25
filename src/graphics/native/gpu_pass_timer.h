#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <rex/ui/vulkan/device.h>

namespace rex::graphics::native {

// What a timed stretch of a submission's commands does.
enum class GpuPass : uint8_t {
  // Render passes with a color attachment (with the resolve folded into them, if any).
  kColor,
  // Render passes without one: shadow maps, depth prepasses.
  kDepth,
  // Resolve copies outside render passes.
  kColorResolve,
  kDepthResolve,
  // Writing the presenter's guest output image.
  kPresent,
  kCount,
};

struct GpuPassTimes {
  std::array<uint64_t, size_t(GpuPass::kCount)> pass_ns{};
  // From the first to the last command of the submissions, everything outside passes included.
  uint64_t total_ns = 0;
  // Passes left out because their submission had more than the query pool holds.
  uint64_t untimed_passes = 0;

  void Add(const GpuPassTimes& other) {
    for (size_t i = 0; i < pass_ns.size(); ++i) {
      pass_ns[i] += other.pass_ns[i];
    }
    total_ns += other.total_ns;
    untimed_passes += other.untimed_passes;
  }
};

// Nanoseconds between two timestamps. Only valid_bits bits of a timestamp count (the queue
// family's timestampValidBits), and the counter may wrap between the two.
constexpr uint64_t TimestampDeltaNs(uint64_t start, uint64_t end, uint32_t valid_bits,
                                    double period_ns) {
  const uint64_t mask = valid_bits >= 64 ? UINT64_MAX : (uint64_t(1) << valid_bits) - 1;
  return uint64_t(double((end - start) & mask) * period_ns);
}

// GPU time of the passes in each frame slot's submission, from timestamp queries. The results are
// read when the slot's fence is known to be signaled, so nothing waits for the GPU. Every
// timestamp is taken once the commands before it are done: passes that overlap on the GPU are
// split at the end of the earlier one, so the times of a submission do not add up to more than
// its total.
class GpuPassTimer {
 public:
  static constexpr uint32_t kSlotCount = 3;

  GpuPassTimer() = default;
  ~GpuPassTimer() { Shutdown(); }
  GpuPassTimer(const GpuPassTimer&) = delete;
  GpuPassTimer& operator=(const GpuPassTimer&) = delete;

  // Starts timing the submission recorded into `commands`, which has just begun and is outside a
  // render pass. Creates the queries the first time. With `enabled` false nothing is recorded for
  // this submission.
  void Begin(const ui::vulkan::VulkanDevice& device, VkCommandBuffer commands, uint32_t slot,
             bool enabled);
  // Around a pass, outside vkCmdBeginRendering / vkCmdEndRendering. Passes do not nest.
  void BeginPass(GpuPass pass);
  void EndPass();
  // Before vkEndCommandBuffer.
  void End();
  // Adds the times of the slot's last submission, whose fence must be signaled, to `times`. The
  // times of a submission that is never collected are dropped by the slot's next Begin.
  void Collect(uint32_t slot, GpuPassTimes& times);
  // No submission may still use the queries.
  void Shutdown();

 private:
  // Queries 0 and 1 are the submission's own begin and end. Scenes record at most a few hundred
  // passes per frame.
  static constexpr uint32_t kQueriesPerSlot = 2048;
  static constexpr uint32_t kNoSlot = UINT32_MAX;
  struct Slot {
    VkQueryPool pool = VK_NULL_HANDLE;
    // One per query pair after the submission's.
    std::vector<GpuPass> passes;
    uint64_t untimed_passes = 0;
    bool recorded = false;
  };

  bool EnsureInitialized(const ui::vulkan::VulkanDevice& device);
  void Write(uint32_t query);

  const ui::vulkan::VulkanDevice* device_ = nullptr;
  PFN_vkCmdWriteTimestamp cmd_write_timestamp_ = nullptr;
  PFN_vkGetQueryPoolResults get_query_pool_results_ = nullptr;
  double period_ns_ = 0.0;
  uint32_t valid_bits_ = 0;
  bool unavailable_ = false;
  std::array<Slot, kSlotCount> slots_;
  std::vector<uint64_t> results_;
  VkCommandBuffer commands_ = VK_NULL_HANDLE;
  uint32_t recording_slot_ = kNoSlot;
  bool in_pass_ = false;
};

}  // namespace rex::graphics::native
