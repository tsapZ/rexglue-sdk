#include "target_cache.h"

#include <algorithm>
#include <optional>

namespace rex::graphics::native {

using Translator = SpirvShaderTranslator;

namespace {

template <typename A, typename B>
bool SameOwner(const A& a, const B& b) {
  return !a.owner_before(b) && !b.owner_before(a);
}

}  // namespace

VkFormat NativeTargetCache::GetDepthFormat(xenos::DepthRenderTargetFormat format) const {
  return SelectDepthFormat(format, depth_unorm24_supported_);
}

DrawInput NativeTargetCache::RescaleFastClearInput(const DrawInput& base,
                                                   xenos::MsaaSamples samples, bool source_scaled,
                                                   bool target_scaled) const {
  // The 4x-MSAA clear covers the aliased target with half the horizontal pitch;
  // scale the guest-space viewport and scissor to the host pixels of the alias.
  const auto scale = GetMsaa4xAliasScale(samples);
  uint32_t sx = scale.x;
  uint32_t sy = scale.y;
  if (!source_scaled && target_scaled) {
    sx *= draw_resolution_scale_x_;
    sy *= draw_resolution_scale_y_;
  }
  const auto& properties = device_.properties();
  std::array<float, 3> ndc_scale;
  std::array<float, 3> ndc_offset;
  std::copy(std::begin(base.viewport.ndc_scale), std::end(base.viewport.ndc_scale),
            ndc_scale.begin());
  std::copy(std::begin(base.viewport.ndc_offset), std::end(base.viewport.ndc_offset),
            ndc_offset.begin());

  DrawInput input = base;
  input.samples = VkSampleCountFlagBits(1u << uint32_t(samples));
  constexpr uint32_t kMsaaSamplesFlagMask = ((1u << xenos::kMsaaSamplesBits) - 1u)
                                            << Translator::kSysFlag_MsaaSamples_Shift;
  input.system.flags = (base.system.flags & ~kMsaaSamplesFlagMask) |
                       (uint32_t(samples) << Translator::kSysFlag_MsaaSamples_Shift);
  ScaleViewportAndScissor(input.viewport, input.scissor, ndc_scale, ndc_offset, sx, sy,
                          properties.maxViewportDimensions[0], properties.maxViewportDimensions[1]);
  std::copy(ndc_scale.begin(), ndc_scale.end(), input.viewport.ndc_scale);
  std::copy(ndc_offset.begin(), ndc_offset.end(), input.viewport.ndc_offset);
  std::copy(ndc_scale.begin(), ndc_scale.end(), input.system.ndc_scale);
  std::copy(ndc_offset.begin(), ndc_offset.end(), input.system.ndc_offset);
  return input;
}

void NativeTargetCache::ReplayAliasedFastClear(const PendingFastClear& clear,
                                               const std::shared_ptr<ColorImage>& image,
                                               xenos::MsaaSamples samples, bool target_scaled) {
  const bool depth_target = (image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
  std::optional<uint32_t> clear_format;
  if (!depth_target) {
    clear_format = GetEdramClearColorFormatMode(image->format());
    if (!clear_format) {
      return;
    }
  }
  DrawInput input = RescaleFastClearInput(clear.input, samples, clear.resolution_scaled,
                                          target_scaled);
  if (!depth_target) {
    // The clear writes a 32-bit EDRAM depth-stencil word into an aliased color
    // target; the fragment shader unpacks it for the target format. The float
    // formats render through an integer view, when the image was created with
    // one, so NaN-pattern words keep their bits.
    const std::optional<VkFormat> uint_view_format =
        GetEdramClearColorUintViewFormat(image->format());
    const bool uint_view = uint_view_format && image->view_format() == *uint_view_format;
    input.color_count = 1;
    input.color_formats[0] = uint_view ? *uint_view_format : image->format();
    VkPipelineColorBlendAttachmentState blend{};
    blend.blendEnable = VK_FALSE;
    blend.colorWriteMask = 0xF;
    input.blend[0] = blend;
    input.depth_format = VK_FORMAT_UNDEFINED;
    input.depth_stencil = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    input.edram_depth_clear_color = true;
    input.edram_clear_stencil = clear.clear_stencil;
    input.edram_clear_format = *clear_format;
  }
  queue_draw_(input, clear.indices, *clear.vertex, nullptr, 0, image);
}

void NativeTargetCache::ApplyPendingFastClear(uint32_t tile, uint32_t pitch_tiles,
                                              xenos::MsaaSamples samples,
                                              const std::shared_ptr<ColorImage>& image,
                                              bool target_scaled,
                                              std::vector<ClearReplay>& clears) {
  const auto pending = pending_fast_clears_.find({tile, pitch_tiles});
  if (pending == pending_fast_clears_.end()) {
    return;
  }
  const PendingFastClear& clear = *pending->second;
  if (samples >= xenos::MsaaSamples::k4X && !clear.apply_to_4x) {
    return;
  }
  const bool depth_target = (image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                            image->format() == GetDepthFormat(clear.depth_format);
  const bool color_target = (image->aspects() & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
                            clear.color_clear_capable &&
                            GetEdramClearColorFormatMode(image->format()).has_value();
  if (depth_target || color_target) {
    clears.push_back({clear.claim_seq, [this, keep = pending->second, image, samples,
                                        target_scaled] {
                        ReplayAliasedFastClear(*keep, image, samples, target_scaled);
                      }});
  }
}

void NativeTargetCache::ReplayAliasedColorFastClear(const PendingColorFastClear& clear,
                                                    const std::shared_ptr<ColorImage>& image,
                                                    xenos::MsaaSamples samples,
                                                    bool target_scaled) {
  const Shader::Translation* ps =
      (target_scaled && !clear.resolution_scaled && clear.pixel_scaled) ? clear.pixel_scaled
                                                                        : clear.pixel;
  queue_draw_(RescaleFastClearInput(clear.input, samples, clear.resolution_scaled, target_scaled),
              clear.indices, *clear.vertex, ps, clear.rt_index, image);
}

void NativeTargetCache::ApplyPendingColorFastClear(uint32_t tile, uint32_t pitch_tiles,
                                                   xenos::MsaaSamples samples, VkFormat format,
                                                   const std::shared_ptr<ColorImage>& image,
                                                   bool target_scaled,
                                                   std::vector<ClearReplay>& clears) {
  if (!pitch_tiles) {
    return;
  }
  const auto pending = pending_color_fast_clears_.find({tile, pitch_tiles, format});
  if (pending == pending_color_fast_clears_.end()) {
    return;
  }
  const PendingColorFastClear& clear = *pending->second;
  if (samples >= xenos::MsaaSamples::k4X && !clear.apply_to_4x) {
    return;
  }
  clears.push_back({clear.claim_seq, [this, keep = pending->second, image, samples,
                                      target_scaled] {
                      ReplayAliasedColorFastClear(*keep, image, samples, target_scaled);
                    }});
}

void NativeTargetCache::ErasePendingColorFastClears(uint32_t tile, uint32_t pitch_tiles) {
  for (auto it = pending_color_fast_clears_.lower_bound({tile, pitch_tiles, VK_FORMAT_UNDEFINED});
       it != pending_color_fast_clears_.end() && std::get<0>(it->first) == tile &&
       std::get<1>(it->first) == pitch_tiles;) {
    it = pending_color_fast_clears_.erase(it);
  }
}

void NativeTargetCache::AttachDeferredClear(CachedTarget& entry, DeferredTargetClear op) {
  const bool is_depth_target = (entry.image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
  auto covers_existing = [is_depth_target](const DeferredTargetClear& newer,
                                           const DeferredTargetClear& older) {
    const DrawInput& newer_input = newer.depth_clear ? newer.depth_clear->input
                                                     : newer.color_clear->input;
    const DrawInput& older_input = older.depth_clear ? older.depth_clear->input
                                                     : older.color_clear->input;
    const Shader::Translation* newer_vertex =
        newer.depth_clear ? newer.depth_clear->vertex : newer.color_clear->vertex;
    const Shader::Translation* older_vertex =
        older.depth_clear ? older.depth_clear->vertex : older.color_clear->vertex;
    const std::vector<uint32_t>& newer_indices =
        newer.depth_clear ? newer.depth_clear->indices : newer.color_clear->indices;
    const std::vector<uint32_t>& older_indices =
        older.depth_clear ? older.depth_clear->indices : older.color_clear->indices;
    const bool newer_scaled =
        newer.depth_clear ? newer.depth_clear->resolution_scaled
                          : newer.color_clear->resolution_scaled;
    const bool older_scaled =
        older.depth_clear ? older.depth_clear->resolution_scaled
                          : older.color_clear->resolution_scaled;
    // Same geometry, and the newer clear culls no face the older one drew.
    const bool newer_culls_less =
        newer_input.cull == VK_CULL_MODE_NONE ||
        (newer_input.cull == older_input.cull && newer_input.front_face == older_input.front_face);
    if (newer_vertex != older_vertex || newer_scaled != older_scaled || !newer_culls_less ||
        newer_indices != older_indices || newer_input.vertices != older_input.vertices ||
        !DoesFastClearGeometryCover(newer_input.viewport, newer_input.scissor,
                                    older_input.viewport, older_input.scissor)) {
      return false;
    }
    if (is_depth_target) {
      if (!newer.depth_clear || !older.depth_clear) {
        return false;
      }
      return DoesDepthFastClearCover(newer_input.depth_stencil, older_input.depth_stencil);
    }
    bool newer_blend_enable = false;
    uint32_t newer_write_mask = 0xF;
    if (newer.color_clear) {
      const auto& b = newer.color_clear->input.blend[newer.color_clear->rt_index];
      newer_blend_enable = b.blendEnable != VK_FALSE;
      newer_write_mask = b.colorWriteMask;
    }
    uint32_t older_write_mask = 0xF;
    if (older.color_clear) {
      older_write_mask = older.color_clear->input.blend[older.color_clear->rt_index].colorWriteMask;
    }
    return DoesColorFastClearCover(newer_blend_enable, newer_write_mask, older_write_mask);
  };
  while (!entry.deferred_clears.empty() && covers_existing(op, entry.deferred_clears.back())) {
    entry.deferred_clears.pop_back();
  }
  if (entry.deferred_clears.size() >= 4) {
    FlushDeferredClears(entry);
  }
  entry.deferred_clears.push_back(std::move(op));
}

void NativeTargetCache::ReplayDeferredClear(const CachedTarget& target,
                                            const DeferredTargetClear& op) {
  if (op.depth_clear) {
    ReplayAliasedFastClear(*op.depth_clear, target.image, target.key.samples,
                           target.key.resolution_scaled);
  } else if (op.color_clear) {
    ReplayAliasedColorFastClear(*op.color_clear, target.image, target.key.samples,
                                target.key.resolution_scaled);
  }
}

void NativeTargetCache::FlushDeferredClears(CachedTarget& target) {
  if (target.deferred_clears.empty()) {
    return;
  }
  auto ops = std::move(target.deferred_clears);
  target.deferred_clears.clear();
  target.last_use_submission = clock_.next;
  for (const auto& op : ops) {
    ReplayDeferredClear(target, op);
  }
}

void NativeTargetCache::QueueClaimTransfers(CachedTarget& target,
                                            std::vector<ClaimTransfer> transfers,
                                            std::vector<ClearReplay> clears) {
  const auto by_seq = [](const auto& a, const auto& b) { return a.claim_seq < b.claim_seq; };
  std::stable_sort(transfers.begin(), transfers.end(), by_seq);
  std::stable_sort(clears.begin(), clears.end(), by_seq);
  size_t next = 0;
  const auto queue_until = [&](uint64_t seq) {
    for (; next < transfers.size() && transfers[next].claim_seq <= seq; ++next) {
      ClaimTransfer& transfer = transfers[next];
      // The source's own clears are older than anything copied out of it.
      FlushDeferredClears(*transfer.source);
      queue_transfer_(transfer.source->image, target.image, std::move(transfer.copies),
                      std::move(transfer.draw));
    }
  };
  for (const auto& clear : clears) {
    queue_until(clear.claim_seq);
    clear.replay();
  }
  queue_until(UINT64_MAX);
}

void NativeTargetCache::PrepareExistingTarget(CachedTarget& target, uint32_t tile, uint32_t pitch,
                                              xenos::MsaaSamples samples, VkFormat format,
                                              bool is_64bpp, uint32_t used_height,
                                              uint32_t edram_tile_count, bool scaled) {
  target.last_use_submission = clock_.next;
  std::vector<ClaimTransfer> transfers;
  ClaimTiles(target, tile, pitch, samples, format, is_64bpp, used_height, edram_tile_count, scaled,
             transfers);
  std::vector<ClearReplay> clears;
  if (!target.deferred_clears.empty()) {
    auto ops = std::move(target.deferred_clears);
    target.deferred_clears.clear();
    clears.reserve(ops.size());
    for (auto& op : ops) {
      const uint64_t seq = op.depth_clear ? op.depth_clear->claim_seq : op.color_clear->claim_seq;
      clears.push_back({seq, [this, &target, op = std::move(op)] {
                          ReplayDeferredClear(target, op);
                        }});
    }
  }
  if (!transfers.empty() || !clears.empty()) {
    QueueClaimTransfers(target, std::move(transfers), std::move(clears));
  }
}

void NativeTargetCache::MarkDrawnClearTarget(CachedTarget& target) {
  // The 4x pass was drawn into this target, so its tiles already hold the clear: copies taken from
  // them must land on top of the clear's replay on aliased targets, not under it (a stencil
  // operation replayed under the copy would be applied twice).
  const uint64_t seq = ++claim_seq_;
  for (auto& run : tile_runs_) {
    if (run.owner_id == target.owner_id) {
      run.claim_seq = seq;
    }
  }
  target.claimed_seq = seq;
}

void NativeTargetCache::DeferAliasedFastClear(uint32_t tile, uint32_t pitch_tiles_4x,
                                              std::shared_ptr<PendingFastClear> clear,
                                              bool include_4x) {
  clear->claim_seq = last_clear_seq_ = ++claim_seq_;
  for (auto& [target_key, entry] : targets_) {
    if (!include_4x && target_key.samples >= xenos::MsaaSamples::k4X) {
      if (target_key.tile == tile &&
          xenos::GetSurfacePitchTiles(target_key.pitch, target_key.samples, false) ==
              pitch_tiles_4x &&
          (entry.image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
          entry.image->format() == clear->input.depth_format) {
        MarkDrawnClearTarget(entry);
      }
      continue;
    }
    if (target_key.tile != tile ||
        xenos::GetSurfacePitchTiles(target_key.pitch, target_key.samples, false) !=
            pitch_tiles_4x) {
      continue;
    }
    const bool depth_target = (entry.image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0 &&
                              entry.image->format() == clear->input.depth_format;
    const bool color_target = (entry.image->aspects() & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
                              clear->color_clear_capable &&
                              GetEdramClearColorFormatMode(entry.image->format()).has_value();
    if (depth_target || color_target) {
      AttachDeferredClear(entry, DeferredTargetClear{clear, nullptr});
    }
  }
  const bool color_clear_capable = clear->color_clear_capable;
  pending_fast_clears_.insert_or_assign({tile, pitch_tiles_4x}, std::move(clear));
  if (color_clear_capable) {
    ErasePendingColorFastClears(tile, pitch_tiles_4x);
  }
}

void NativeTargetCache::DeferAliasedColorFastClear(
    uint32_t tile, uint32_t pitch_tiles_4x, VkFormat format, bool is_64bpp,
    std::shared_ptr<PendingColorFastClear> clear, bool include_4x) {
  clear->claim_seq = last_clear_seq_ = ++claim_seq_;
  for (auto& [target_key, entry] : targets_) {
    if (!include_4x && target_key.samples >= xenos::MsaaSamples::k4X) {
      if (target_key.tile == tile && target_key.format == format &&
          (entry.image->aspects() & VK_IMAGE_ASPECT_COLOR_BIT) != 0 &&
          xenos::GetSurfacePitchTiles(target_key.pitch, target_key.samples, is_64bpp) ==
              pitch_tiles_4x) {
        MarkDrawnClearTarget(entry);
      }
      continue;
    }
    if (target_key.tile != tile || target_key.format != format ||
        (entry.image->aspects() & VK_IMAGE_ASPECT_COLOR_BIT) == 0 ||
        xenos::GetSurfacePitchTiles(target_key.pitch, target_key.samples, is_64bpp) !=
            pitch_tiles_4x) {
      continue;
    }
    AttachDeferredClear(entry, DeferredTargetClear{nullptr, clear});
  }
  pending_color_fast_clears_.insert_or_assign({tile, pitch_tiles_4x, format}, std::move(clear));
  if (!is_64bpp) {
    if (auto fc = pending_fast_clears_.find({tile, pitch_tiles_4x});
        fc != pending_fast_clears_.end() && fc->second->color_clear_capable) {
      auto updated = std::make_shared<PendingFastClear>(*fc->second);
      updated->color_clear_capable = false;
      fc->second = std::move(updated);
    }
  }
}

void NativeTargetCache::ReleaseTiles(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                                     bool is_64bpp, uint32_t used_height,
                                     uint32_t edram_tile_count, bool resolution_scaled) {
  const bool scaled =
      resolution_scaled && (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1);
  const uint32_t end = GetClaimEnd(tile, pitch, samples, is_64bpp, used_height, edram_tile_count,
                                   scaled);
  if (end <= tile) {
    return;
  }
  // Owner ids start at 1, so a run owned by 0 has no image to copy from.
  const TileRun release{tile, end, 0, tile, xenos::GetSurfacePitchTiles(pitch, samples, is_64bpp),
                        samples, VK_FORMAT_UNDEFINED, is_64bpp, scaled};
  if (SpliceTileRun(tile_runs_, release, [](const TileRun&, uint32_t, uint32_t) {})) {
    ++ownership_epoch_;
  }
}

std::shared_ptr<ColorImage> NativeTargetCache::FindTarget(uint32_t tile, uint32_t pitch,
                                                          xenos::MsaaSamples samples,
                                                          VkFormat format,
                                                          VkImageAspectFlags aspects, bool is_64bpp,
                                                          uint32_t edram_tile_count,
                                                          const std::shared_ptr<ColorImage>& keep,
                                                          uint32_t used_height,
                                                          bool resolution_scaled,
                                                          xenos::DepthRenderTargetFormat depth_format) {
  const bool scaled =
      resolution_scaled && (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1);
  const uint32_t sx = scaled ? draw_resolution_scale_x_ : 1;
  const uint32_t sy = scaled ? draw_resolution_scale_y_ : 1;
  const TargetKey key{tile, pitch, samples, format, scaled,
                      uint8_t((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? uint32_t(depth_format) : 0)};
  const size_t fast_idx = TargetKeyHash{}(key) & (kFastTargetCacheSize - 1);
  auto& fast_slot = target_fast_cache_[fast_idx];
  if (fast_slot.epoch == target_cache_epoch_ && fast_slot.key == key) {
    CachedTarget* target = fast_slot.target;
    PrepareExistingTarget(*target, tile, pitch, samples, format, is_64bpp, used_height,
                          edram_tile_count, scaled);
    return target->image;
  }
  if (auto existing = targets_.find(key); existing != targets_.end()) {
    fast_slot = {target_cache_epoch_, key, &existing->second};
    PrepareExistingTarget(existing->second, tile, pitch, samples, format, is_64bpp, used_height,
                          edram_tile_count, scaled);
    return existing->second.image;
  }
  if (!pitch) {
    return {};
  }
  if (targets_.size() >= kMaxTargets) {
    // Evict the least recently used target whose GPU work has completed. Only
    // submissions up to the last retired fence are eligible, so queued and
    // in-flight draws keep their images, and the presented image is kept too.
    const auto victim = SelectRetiredEviction(
        targets_, clock_.retired + 1,
        [&keep](const auto&, const CachedImage& entry) { return entry.image != keep; });
    if (!victim) {
      return {};
    }
    if (auto it = targets_.find(*victim); it != targets_.end()) {
      owners_.erase(it->second.owner_id);
      ++target_cache_epoch_;
      targets_.erase(it);
    }
  }
  const auto& properties = device_.properties();
  const uint32_t max_width =
      std::min(properties.maxImageDimension2D, properties.maxFramebufferWidth);
  const uint32_t max_height =
      std::min(properties.maxImageDimension2D, properties.maxFramebufferHeight);
  if (uint64_t(pitch) * sx > max_width) {
    return {};
  }
  const uint32_t height =
      GetTargetHeight(pitch, samples, edram_tile_count, max_height / sy, is_64bpp);
  // Float color targets take a replayed EDRAM depth clear through an integer
  // view, so they are created with that view. Only 1x and 2x ones: the view needs a
  // mutable-format image, which loses color compression on some drivers, and replays land on
  // 4x targets only after a skipped 4x pass (those keep the float path).
  const VkFormat view_format =
      (aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0 && samples <= xenos::MsaaSamples::k2X &&
              IsEdramClearColorUintViewSupported(device_, format)
          ? *GetEdramClearColorUintViewFormat(format)
          : VK_FORMAT_UNDEFINED;
  auto image = std::make_shared<ColorImage>(device_, allocator_);
  image->set_view_purger(view_purger_);
  if (!image->Initialize({pitch * sx, height * sy}, format,
                         VkSampleCountFlagBits(1u << uint32_t(samples)), aspects, 1, false,
                         view_format)) {
    return {};
  }
  // ponytail: only same-format, same-sample, same-pitch aliases transfer their
  // tiles; reinterpreting other formats needs transfer shaders.
  const uint64_t owner_id = next_owner_id_++;
  auto& created =
      targets_.emplace(key, CachedTarget{{image, clock_.next}, key, owner_id}).first->second;
  owners_.emplace(owner_id, &created);
  target_fast_cache_[fast_idx] = {target_cache_epoch_, key, &created};
  // Inherit the aliased tiles and a fast clear still pending there, in the order they happened.
  std::vector<ClaimTransfer> transfers;
  ClaimTiles(created, tile, pitch, samples, format, is_64bpp, used_height, edram_tile_count,
             scaled, transfers);
  std::vector<ClearReplay> clears;
  if (!is_64bpp) {
    ApplyPendingFastClear(tile, xenos::GetSurfacePitchTiles(pitch, samples, false), samples, image,
                          scaled, clears);
  }
  if ((aspects & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
    ApplyPendingColorFastClear(tile, xenos::GetSurfacePitchTiles(pitch, samples, is_64bpp), samples,
                               format, image, scaled, clears);
  }
  if (!transfers.empty() || !clears.empty()) {
    QueueClaimTransfers(created, std::move(transfers), std::move(clears));
  }
  return image;
}

ColorImage* NativeTargetCache::FindTargetRaw(uint32_t tile, uint32_t pitch,
                                             xenos::MsaaSamples samples, VkFormat format,
                                             VkImageAspectFlags aspects, bool is_64bpp,
                                             uint32_t edram_tile_count,
                                             const std::shared_ptr<ColorImage>& keep,
                                             uint32_t used_height, bool resolution_scaled,
                                             xenos::DepthRenderTargetFormat depth_format) {
  const bool scaled =
      resolution_scaled && (draw_resolution_scale_x_ > 1 || draw_resolution_scale_y_ > 1);
  const TargetKey key{tile, pitch, samples, format, scaled,
                      uint8_t((aspects & VK_IMAGE_ASPECT_DEPTH_BIT) ? uint32_t(depth_format) : 0)};
  const auto& fast_slot = target_fast_cache_[TargetKeyHash{}(key) & (kFastTargetCacheSize - 1)];
  if (fast_slot.epoch == target_cache_epoch_ && fast_slot.key == key) {
    CachedTarget* target = fast_slot.target;
    PrepareExistingTarget(*target, tile, pitch, samples, format, is_64bpp, used_height,
                          edram_tile_count, scaled);
    if (keep_alive_ && target->image->last_keepalive_submission() != clock_.next) {
      keep_alive_(target->image);
    }
    return target->image.get();
  }
  auto image = FindTarget(tile, pitch, samples, format, aspects, is_64bpp, edram_tile_count, keep,
                          used_height, resolution_scaled, depth_format);
  if (image && keep_alive_ && image->last_keepalive_submission() != clock_.next) {
    keep_alive_(image);
  }
  return image.get();
}

uint32_t NativeTargetCache::GetClaimEnd(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                                        bool is_64bpp, uint32_t used_height,
                                        uint32_t edram_tile_count, bool resolution_scaled) const {
  const uint32_t pitch_tiles = xenos::GetSurfacePitchTiles(pitch, samples, is_64bpp);
  const uint32_t sx = resolution_scaled ? draw_resolution_scale_x_ : 1;
  const uint32_t sy = resolution_scaled ? draw_resolution_scale_y_ : 1;
  const uint32_t guest_tile_height = GetEdramTileHostExtent(samples, is_64bpp, sx, sy).height / sy;
  if (!used_height || !pitch_tiles || !guest_tile_height || tile >= edram_tile_count) {
    return tile;
  }
  const uint64_t used_rows = (uint64_t(used_height) + guest_tile_height - 1) / guest_tile_height;
  return uint32_t(std::min<uint64_t>(tile + used_rows * pitch_tiles, edram_tile_count));
}

void NativeTargetCache::ClaimTiles(CachedTarget& target, uint32_t tile, uint32_t pitch,
                                   xenos::MsaaSamples samples, VkFormat format, bool is_64bpp,
                                   uint32_t used_height, uint32_t edram_tile_count,
                                   bool resolution_scaled,
                                   std::vector<ClaimTransfer>& transfers) {
  const uint32_t pitch_tiles = xenos::GetSurfacePitchTiles(pitch, samples, is_64bpp);
  const uint32_t sx = resolution_scaled ? draw_resolution_scale_x_ : 1;
  const uint32_t sy = resolution_scaled ? draw_resolution_scale_y_ : 1;
  const VkExtent2D tile_extent = GetEdramTileHostExtent(samples, is_64bpp, sx, sy);
  const uint32_t end = GetClaimEnd(tile, pitch, samples, is_64bpp, used_height, edram_tile_count,
                                   resolution_scaled);
  if (end <= tile) {
    return;
  }
  if (target.claimed_epoch == ownership_epoch_ && target.claimed_end >= end &&
      target.claimed_seq > last_clear_seq_) {
    return;
  }
  const VkExtent2D extent = target.image->extent();
  const TileRun claim{tile,    end,     target.owner_id, tile,
                      pitch_tiles, samples, format,          is_64bpp,
                      resolution_scaled, target.key.depth_format, ++claim_seq_};
  const bool changed = SpliceTileRun(
      tile_runs_, claim, [&](const TileRun& owner, uint32_t run_start, uint32_t run_end) {
        if (owner.resolution_scaled != resolution_scaled) {
          return;
        }
        auto prev_it = owners_.find(owner.owner_id);
        if (prev_it == owners_.end()) {
          return;
        }
        CachedTarget* prev_target = prev_it->second;
        const auto& previous = prev_target->image;
        if (owner.pitch_tiles != pitch_tiles || owner.samples != samples ||
            owner.format != format || owner.is_64bpp != is_64bpp ||
            owner.depth_format != target.key.depth_format) {
          // Another layout: reinterpret the previous owner's EDRAM bits in a draw.
          const bool source_depth = (previous->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
          const bool dest_depth = (target.image->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
          const auto source_format = GetEdramTransferFormat(
              owner.format, source_depth, xenos::DepthRenderTargetFormat(owner.depth_format));
          const auto dest_format = GetEdramTransferFormat(
              format, dest_depth, xenos::DepthRenderTargetFormat(target.key.depth_format));
          if (!source_format || !dest_format ||
              (format_transfer_samples_ & target.image->samples()) == 0) {
            return;
          }
          EdramTransferDraw draw;
          GetEdramTransferRectangles(run_start, run_end, tile, pitch_tiles, samples, is_64bpp, sx,
                                     sy, edram_tile_count, draw.rectangles);
          GetEdramTransferRectangles(run_start, run_end, owner.base, owner.pitch_tiles,
                                     owner.samples, owner.is_64bpp, sx, sy, edram_tile_count,
                                     draw.source_rectangles);
          if (draw.rectangles.empty()) {
            return;
          }
          draw.address = PackEdramTransferAddress(pitch_tiles, owner.pitch_tiles,
                                                  int32_t(tile) - int32_t(owner.base));
          draw.formats = PackEdramTransferFormats(*source_format, *dest_format,
                                                  GetMsaaSamplesLog2(owner.samples),
                                                  GetMsaaSamplesLog2(samples), sx, sy);
          draw.tile_mask = edram_tile_count - 1;
          transfers.push_back({owner.claim_seq, prev_target, {}, std::move(draw)});
          return;
        }
        const VkExtent2D source_extent = previous->extent();
        std::vector<VkImageCopy> copies;
        for (const auto& rect : ComputeOverlappingEdramTileCopies(owner.base, tile, pitch_tiles,
                                                                  run_start, run_end)) {
          const uint32_t src_x = rect.src_x * tile_extent.width;
          const uint32_t src_y = rect.src_y * tile_extent.height;
          const uint32_t dst_x = rect.dst_x * tile_extent.width;
          const uint32_t dst_y = rect.dst_y * tile_extent.height;
          if (src_x >= source_extent.width || src_y >= source_extent.height ||
              dst_x >= extent.width || dst_y >= extent.height) {
            continue;
          }
          VkImageCopy copy{};
          copy.srcSubresource = copy.dstSubresource = {target.image->aspects(), 0, 0, 1};
          copy.srcOffset = {int32_t(src_x), int32_t(src_y), 0};
          copy.dstOffset = {int32_t(dst_x), int32_t(dst_y), 0};
          copy.extent = {std::min({rect.width * tile_extent.width, source_extent.width - src_x,
                                   extent.width - dst_x}),
                         std::min({rect.height * tile_extent.height, source_extent.height - src_y,
                                   extent.height - dst_y}),
                         1};
          copies.push_back(copy);
        }
        if (!copies.empty()) {
          transfers.push_back({owner.claim_seq, prev_target, std::move(copies), std::nullopt});
        }
      });
  if (changed) {
    ++ownership_epoch_;
  }
  target.claimed_epoch = ownership_epoch_;
  target.claimed_end = end;
  target.claimed_seq = claim.claim_seq;
}

}  // namespace rex::graphics::native
