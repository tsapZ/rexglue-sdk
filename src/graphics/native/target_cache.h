#pragma once

#include <functional>
#include <map>
#include <memory>
#include <span>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

#include <rex/ui/vulkan/device.h>

#include "color_image.h"
#include "draw_pass.h"

namespace rex::graphics::native {

// EDRAM render targets as host images, keyed by tile, pitch, sample count and
// format, plus the aliased 4x-MSAA fast clears D3D9 issues for 1x/2x tiles.
class NativeTargetCache {
 public:
  // A 4x-MSAA depth-only draw that D3D9 issued to clear an aliased 1x- or
  // 2x-MSAA EDRAM tile. Kept so a target created later for the same tile is
  // initialized with the clear before it is drawn to.
  struct PendingFastClear {
    DrawInput input;
    std::vector<uint32_t> indices;
    const Shader::Translation* vertex = nullptr;
    xenos::DepthRenderTargetFormat depth_format = xenos::DepthRenderTargetFormat::kD24S8;
    bool color_clear_capable = false;
    uint32_t clear_stencil = 0;
    bool resolution_scaled = false;
    bool apply_to_4x = false;
    // Set by DeferAliasedFastClear: tiles claimed after it hold newer contents than the clear.
    uint64_t claim_seq = 0;
  };
  struct PendingColorFastClear {
    DrawInput input;
    std::vector<uint32_t> indices;
    const Shader::Translation* vertex = nullptr;
    const Shader::Translation* pixel = nullptr;
    const Shader::Translation* pixel_scaled = nullptr;
    uint32_t rt_index = 0;
    bool resolution_scaled = false;
    bool apply_to_4x = false;
    // Set by DeferAliasedColorFastClear, as PendingFastClear::claim_seq.
    uint64_t claim_seq = 0;
  };
  // Queues a replayed clear draw on `image`: color attachment `rt_index` of a
  // color image, or the depth attachment of a depth image.
  using QueueDraw =
      std::function<void(const DrawInput& input, std::span<const uint32_t> indices,
                         const Shader::Translation& vertex, const Shader::Translation* pixel,
                         uint32_t rt_index, const std::shared_ptr<ColorImage>& image)>;
  // Queues copies of EDRAM tiles from the target that used them last into a
  // target aliasing them.
  // `copies` for an alias of the same format, sample count and pitch; otherwise `draw` reinterprets
  // the source's EDRAM bits (edram_transfer.frag).
  using QueueTransfer = std::function<void(const std::shared_ptr<ColorImage>& source,
                                           const std::shared_ptr<ColorImage>& destination,
                                           std::vector<VkImageCopy> copies,
                                           std::optional<EdramTransferDraw> draw)>;
  struct TargetKey {
    uint32_t tile = 0;
    uint32_t pitch = 0;
    xenos::MsaaSamples samples = xenos::MsaaSamples::k1X;
    VkFormat format = VK_FORMAT_UNDEFINED;
    bool resolution_scaled = false;
    // Guest depth format of a depth target: D24S8 and D24FS8 hold different values even when both
    // are D32_SFLOAT_S8_UINT on the host.
    uint8_t depth_format = 0;
    auto operator<=>(const TargetKey&) const = default;
  };
  struct TargetKeyHash {
    size_t operator()(const TargetKey& k) const noexcept {
      uint64_t h = uint64_t(k.tile) * 0x9E3779B97F4A7C15ull;
      h ^= uint64_t(k.pitch) * 0xBF58476D1CE4E5B9ull;
      h ^= (uint64_t(k.format) ^ (uint64_t(k.samples) << 16) ^
            (uint64_t(k.resolution_scaled) << 20) ^ (uint64_t(k.depth_format) << 24)) *
           0x94D049BB133111EBull;
      return size_t(h ^ (h >> 32));
    }
  };

  NativeTargetCache(const ui::vulkan::VulkanDevice& device, VmaAllocator allocator,
                    const SubmissionClock& clock, uint32_t draw_resolution_scale_x,
                    uint32_t draw_resolution_scale_y, bool depth_unorm24_supported,
                    QueueDraw queue_draw, QueueTransfer queue_transfer)
      : device_(device),
        allocator_(allocator),
        clock_(clock),
        draw_resolution_scale_x_(draw_resolution_scale_x),
        draw_resolution_scale_y_(draw_resolution_scale_y),
        depth_unorm24_supported_(depth_unorm24_supported),
        queue_draw_(std::move(queue_draw)),
        queue_transfer_(std::move(queue_transfer)) {}

  // Never evicts `keep` (the presented image). used_height: guest pixel rows
  // from the top of the target about to be drawn or resolved; their EDRAM
  // tiles become owned by this target, taking over the contents left there by
  // an aliasing target of the same pitch, sample count and format.
  using KeepAliveImageFn = std::function<void(const std::shared_ptr<ColorImage>&)>;
  void set_keep_alive(KeepAliveImageFn fn) { keep_alive_ = std::move(fn); }

  std::shared_ptr<ColorImage> FindTarget(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                                         VkFormat format, VkImageAspectFlags aspects, bool is_64bpp,
                                         uint32_t edram_tile_count,
                                         const std::shared_ptr<ColorImage>& keep,
                                         uint32_t used_height = 0,
                                         bool resolution_scaled = true,
                                         xenos::DepthRenderTargetFormat depth_format =
                                             xenos::DepthRenderTargetFormat::kD24S8);
  ColorImage* FindTargetRaw(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                            VkFormat format, VkImageAspectFlags aspects, bool is_64bpp,
                            uint32_t edram_tile_count, const std::shared_ptr<ColorImage>& keep,
                            uint32_t used_height = 0, bool resolution_scaled = true,
                            xenos::DepthRenderTargetFormat depth_format =
                                xenos::DepthRenderTargetFormat::kD24S8);
  // Whether ClaimTiles may queue transfers of this destination sample count that reinterpret
  // another format (EdramTransfer::SupportsDestinationSamples).
  void set_format_transfer_samples(VkSampleCountFlags samples) {
    format_transfer_samples_ = samples;
  }
  VkFormat GetDepthFormat(xenos::DepthRenderTargetFormat format) const;

  // Replays an aliased 4x-MSAA fast clear onto a 1x/2x target that already
  // exists (depth or color).
  void ReplayAliasedFastClear(const PendingFastClear& clear,
                              const std::shared_ptr<ColorImage>& image, xenos::MsaaSamples samples,
                              bool target_scaled);
  void ReplayAliasedColorFastClear(const PendingColorFastClear& clear,
                                   const std::shared_ptr<ColorImage>& image,
                                   xenos::MsaaSamples samples, bool target_scaled);
  void ErasePendingColorFastClears(uint32_t tile, uint32_t pitch_tiles);
  // Marks the tiles a draw at (tile, pitch, samples) would claim as owned by no target, for a
  // skipped clear pass: later claims then copy nothing older over them.
  void ReleaseTiles(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples, bool is_64bpp,
                    uint32_t used_height, uint32_t edram_tile_count, bool resolution_scaled);
  void DeferAliasedFastClear(uint32_t tile, uint32_t pitch_tiles_4x,
                             std::shared_ptr<PendingFastClear> clear, bool include_4x);
  void DeferAliasedColorFastClear(uint32_t tile, uint32_t pitch_tiles_4x, VkFormat format,
                                  bool is_64bpp, std::shared_ptr<PendingColorFastClear> clear,
                                  bool include_4x);

  std::map<std::pair<uint32_t, uint32_t>, std::shared_ptr<const PendingFastClear>>&
  pending_fast_clears() {
    return pending_fast_clears_;
  }
  std::map<std::tuple<uint32_t, uint32_t, VkFormat>, std::shared_ptr<const PendingColorFastClear>>&
  pending_color_fast_clears() {
    return pending_color_fast_clears_;
  }
  void Clear() {
    pending_fast_clears_.clear();
    pending_color_fast_clears_.clear();
    targets_.clear();
    owners_.clear();
    tile_runs_.clear();
    ++target_cache_epoch_;
    ++ownership_epoch_;
  }
  void set_view_purger(const DrawBindingsViewPurger* purger) { view_purger_ = purger; }

 private:
  static constexpr size_t kMaxTargets = 64;

  struct DeferredTargetClear {
    std::shared_ptr<const PendingFastClear> depth_clear;
    std::shared_ptr<const PendingColorFastClear> color_clear;
  };
  struct CachedTarget : CachedImage {
    TargetKey key{};
    uint64_t owner_id = 0;
    // The tiles up to claimed_end were owned by this target at claimed_epoch.
    uint64_t claimed_epoch = 0;
    uint32_t claimed_end = 0;
    // TileRun::claim_seq of that claim.
    uint64_t claimed_seq = 0;
    std::vector<DeferredTargetClear> deferred_clears;
  };
  // Tiles a claim takes over, to copy from their previous owner.
  struct ClaimTransfer {
    // TileRun::claim_seq of the previous owner's run.
    uint64_t claim_seq = 0;
    CachedTarget* source = nullptr;
    std::vector<VkImageCopy> copies;
    std::optional<EdramTransferDraw> draw;
  };
  // A fast clear to replay on the claiming target.
  struct ClearReplay {
    uint64_t claim_seq = 0;
    std::function<void()> replay;
  };
  void AttachDeferredClear(CachedTarget& entry, DeferredTargetClear op);
  void ReplayDeferredClear(const CachedTarget& target, const DeferredTargetClear& op);
  // Stamps the tiles of a 4x target the clear pass was drawn into as newer than the clear.
  void MarkDrawnClearTarget(CachedTarget& target);
  void FlushDeferredClears(CachedTarget& target);
  // Queues the claim's copies and the target's clears in the order the guest made them: a copy
  // from tiles claimed before a clear lands under it, a copy from tiles claimed after it on top.
  void QueueClaimTransfers(CachedTarget& target, std::vector<ClaimTransfer> transfers,
                           std::vector<ClearReplay> clears);
  void PrepareExistingTarget(CachedTarget& target, uint32_t tile, uint32_t pitch,
                             xenos::MsaaSamples samples, VkFormat format, bool is_64bpp,
                             uint32_t used_height, uint32_t edram_tile_count, bool scaled);
  // One past the last EDRAM tile a draw `used_height` guest rows tall claims; `tile` if none.
  uint32_t GetClaimEnd(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples, bool is_64bpp,
                       uint32_t used_height, uint32_t edram_tile_count,
                       bool resolution_scaled) const;
  void ClaimTiles(CachedTarget& target, uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                  VkFormat format, bool is_64bpp, uint32_t used_height,
                  uint32_t edram_tile_count, bool resolution_scaled,
                  std::vector<ClaimTransfer>& transfers);

  DrawInput RescaleFastClearInput(const DrawInput& base, xenos::MsaaSamples samples,
                                  bool source_scaled, bool target_scaled) const;
  // Finds a pending fast clear for an aliased target tile and, if it is compatible with the newly
  // created image, adds its replay to `clears`.
  void ApplyPendingFastClear(uint32_t tile, uint32_t pitch_tiles, xenos::MsaaSamples samples,
                             const std::shared_ptr<ColorImage>& image, bool target_scaled,
                             std::vector<ClearReplay>& clears);
  void ApplyPendingColorFastClear(uint32_t tile, uint32_t pitch_tiles, xenos::MsaaSamples samples,
                                  VkFormat format, const std::shared_ptr<ColorImage>& image,
                                  bool target_scaled, std::vector<ClearReplay>& clears);

  const ui::vulkan::VulkanDevice& device_;
  VmaAllocator allocator_;
  const SubmissionClock& clock_;
  uint32_t draw_resolution_scale_x_;
  uint32_t draw_resolution_scale_y_;
  // Whether VK_FORMAT_D24_UNORM_S8_UINT supports optimal-tiling sampled image
  // and depth/stencil attachment usage on this device.
  bool depth_unorm24_supported_;
  QueueDraw queue_draw_;
  QueueTransfer queue_transfer_;
  std::unordered_map<TargetKey, CachedTarget, TargetKeyHash> targets_;
  std::unordered_map<uint64_t, CachedTarget*> owners_;
  std::vector<TileRun> tile_runs_;
  uint64_t next_owner_id_ = 1;
  static constexpr size_t kFastTargetCacheSize = 32;
  struct TargetCacheSlot {
    uint64_t epoch = 0;
    TargetKey key{};
    CachedTarget* target = nullptr;
  };
  uint64_t target_cache_epoch_ = 1;
  std::array<TargetCacheSlot, kFastTargetCacheSize> target_fast_cache_{};
  // Advances whenever a tile changes owner, so targets whose tiles are all
  // still their own skip the ownership scan.
  uint64_t ownership_epoch_ = 1;
  // Counts claims and fast clears and stamps tile runs and clears with it.
  uint64_t claim_seq_ = 0;
  // claim_seq of the newest fast clear: a target claimed before it claims again on its next use,
  // so its tiles are stamped newer than the clear.
  uint64_t last_clear_seq_ = 0;
  std::map<std::pair<uint32_t, uint32_t>, std::shared_ptr<const PendingFastClear>>
      pending_fast_clears_;
  std::map<std::tuple<uint32_t, uint32_t, VkFormat>, std::shared_ptr<const PendingColorFastClear>>
      pending_color_fast_clears_;
  KeepAliveImageFn keep_alive_;
  const DrawBindingsViewPurger* view_purger_ = nullptr;
  // Destination sample counts for which cross-format transfers can be drawn; none disables them.
  VkSampleCountFlags format_transfer_samples_ = 0;
};

}  // namespace rex::graphics::native
