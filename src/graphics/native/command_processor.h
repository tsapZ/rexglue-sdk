#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <filesystem>
#include <future>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <rex/graphics/command_processor.h>
#include <rex/graphics/util/frame_pacing.h>
#include <rex/graphics/pipeline/shader/spirv.h>
#include <rex/ui/presenter.h>

#include "color_resolve.h"
#include "depth_resolve.h"
#include "draw_input.h"
#include "draw_pass.h"
#include "draw_profile.h"
#include "draw_recorder.h"
#include "gpu_pass_timer.h"
#include "image_readback.h"
#include "index_cache.h"
#include "memexport_tracker.h"
#include "output_fxaa.h"
#include "output_gamma.h"
#include "pipeline_creation.h"
#include "pipeline_storage.h"
#include "resolve_converter.h"
#include "shared_vertex_memory.h"
#include "target_cache.h"
#include "texture_cache.h"

namespace rex::graphics::native {

class NativeGraphicsSystem;

class NativeCommandProcessor : public CommandProcessor {
 public:
  NativeCommandProcessor(NativeGraphicsSystem* graphics_system, system::KernelState* kernel_state);
  ~NativeCommandProcessor() override;

  void IssueSwap(uint32_t frontbuffer_ptr, uint32_t width, uint32_t height) override;
  void ClearCaches() override;
  void InvalidateGpuMemory() override;
  void InitializeShaderStorage(const std::filesystem::path& cache_root, uint32_t title_id,
                               bool blocking) override;
  void FlushShaderStorage() override;
  Shader* LoadShader(xenos::ShaderType shader_type, uint32_t guest_address,
                     const uint32_t* host_address, uint32_t dword_count) override;
  bool IssueDraw(xenos::PrimitiveType prim_type, uint32_t index_count,
                 IndexBufferInfo* index_buffer_info, bool major_mode_explicit) override;
  bool IssueCopy() override;

 protected:
  bool SetupContext() override;
  void ShutdownContext() override;
  void WriteRegister(uint32_t index, uint32_t value) override;
  void WriteRegistersFromMem(uint32_t start_index, uint32_t* base, uint32_t num_registers) override;
  bool ReadBackResolvedRange(uint32_t address, uint32_t length, uint32_t bits_per_pixel,
                             bool scaled, uint32_t clip_start, uint32_t clip_end) override;

 private:
  struct FrameStats;
  std::span<const uint8_t> ReadPhysical(uint32_t address, size_t size);
  struct QueuedDraw {
    std::array<ColorImage*, xenos::kMaxColorRenderTargets> colors{};
    // Views the color slots render into, when not the image's own view: the
    // integer view a replayed EDRAM depth clear writes float targets through.
    std::array<VkImageView, xenos::kMaxColorRenderTargets> color_views{};
    ColorImage* depth = nullptr;
    uint32_t color_count = 0;
    // Index into the passes recorded with the same commands.
    size_t pass_index = 0;
    bool memexport = false;
  };
  struct QueuedResolve {
    std::shared_ptr<ColorImage> source;
    std::shared_ptr<ColorImage> destination;
    VkOffset2D source_offset;
    VkOffset2D destination_offset;
    VkExtent2D extent;
    bool clear_color;
    VkClearColorValue clear;
    size_t depth_descriptor = SIZE_MAX;
    uint32_t depth_sample = 0;
    float depth_scale = 1.0f;
    size_t color_descriptor = SIZE_MAX;
    // Negative to average all samples.
    int32_t color_sample = 0;
    bool format_convert = false;
    float exp_bias_scale = 1.0f;
    uint32_t destination_layer = 0;
  };
  // An EDRAM clear of one target. Usually depth, queued after the resolve that carries it; a
  // color clear is queued on its own only when that resolve cannot be done.
  struct QueuedTargetClear {
    std::shared_ptr<ColorImage> target;
    VkRect2D area;
    VkClearValue value;
    bool depth = true;
  };
  struct QueuedBufferUpload {
    VkBuffer src_buffer = VK_NULL_HANDLE;
    VkDeviceSize src_offset = 0;
    VkDeviceSize dst_offset = 0;
    VkDeviceSize size = 0;
    bool hoist_safe = true;
  };
  struct QueuedIndexUpload {
    VkBuffer src_buffer = VK_NULL_HANDLE;
    VkDeviceSize src_offset = 0;
    VkBuffer dst_buffer = VK_NULL_HANDLE;
    VkDeviceSize dst_offset = 0;
    VkDeviceSize size = 0;
  };
  // EDRAM tiles an aliasing target left behind, copied into the target now using them.
  struct QueuedTileTransfer {
    std::shared_ptr<ColorImage> source;
    std::shared_ptr<ColorImage> destination;
    std::vector<VkImageCopy> copies;
  };
  struct QueuedMemexportCopy {
    VkBuffer dst_buffer = VK_NULL_HANDLE;
    std::vector<VkBufferCopy> regions;
  };
  // Memexport output copied back into the shared vertex buffer after a guest-RAM refill of its
  // page, so older guest bytes never replace newer GPU output.
  struct QueuedSharedVertexRestore {
    VkBuffer src_buffer = VK_NULL_HANDLE;
    std::vector<VkBufferCopy> regions;
  };
  // A resolve read back without waiting ("fast"/"some" with readback_resolve_addresses): its image
  // (and a depth resolve's source stencil) is copied into a slot's buffers in the command stream
  // right after the resolve; a later resolve to the same address writes the newest finished slot
  // to guest memory (QueueResolveReadback).
  struct ResolveReadbackSlot {
    std::unique_ptr<ImageReadback> pixels;
    std::unique_ptr<ImageReadback> stencil;
    // The guest-size copy of a resolution-scaled resolve, kept until the slot's copy is done.
    std::optional<ColorImage> downsampled;
    // The submission that carries the copy (0: none yet).
    uint64_t submission_written = 0;
    // What the store needs, from the resolve that wrote the slot.
    uint32_t end = 0;
    uint32_t pitch = 0;
    ResolveRectangle rect{};
    xenos::Endian128 endian = xenos::Endian128::kNone;
    VkExtent2D extent{};
    uint32_t scale_x = 1;
    uint32_t scale_y = 1;
    bool depth = false;
    bool float_depth = false;
    // With native_threaded_resolve_store: the slot's copy being made ready for guest memory. Reads
    // the buffers above, so they must not change before it is done.
    std::shared_ptr<ResolveConversion> conversion;
    // The copy it was started for, or that cannot be converted ahead.
    uint64_t conversion_submission = 0;
  };
  struct QueuedResolveReadback {
    std::shared_ptr<ResolveReadbackSlot> slot;
    // The resolve's destination and its rectangle there (host pixels).
    std::shared_ptr<ColorImage> image;
    VkOffset2D offset{};
    VkExtent2D extent{};
    // A depth resolve's source, when its stencil is copied too (the slot's stencil readback).
    std::shared_ptr<ColorImage> stencil_source;
  };
  using FrameCommand = std::variant<QueuedDraw, QueuedResolve, QueuedTargetClear,
                                    QueuedBufferUpload, QueuedIndexUpload, QueuedTileTransfer,
                                    QueuedMemexportCopy, QueuedSharedVertexRestore,
                                    QueuedResolveReadback>;
  using PendingFastClear = NativeTargetCache::PendingFastClear;
  using PendingColorFastClear = NativeTargetCache::PendingColorFastClear;
  using CachedResolve = NativeTextureCache::CachedResolve;

  std::unordered_map<uint32_t, CachedResolve>& resolved_images() {
    return texture_cache_->resolved_images();
  }
  std::optional<uint32_t>& presented_resolve_address() {
    return texture_cache_->presented_resolve_address();
  }
  // The refresh test (util/refresh_test.h), refresh.cpp.
  uint64_t RefreshMark() override { return clock_.next; }
  void RefreshCompareAndReload(bool compare, uint64_t mark, const std::vector<RefreshRange>& buffers, RefreshResult& result) override;
  void RefreshCompareVertices(const std::vector<RefreshRange>& buffers, RefreshResult& result);
  void RefreshCompareTextures(uint64_t mark, RefreshResult& result);
  // Runs `record` in a submission of its own, waits for it and hands the `bytes` it copied into the buffer to `read`.
  bool RefreshCopy(uint64_t bytes, const std::function<void(VkBuffer)>& record, const std::function<void(const uint8_t*)>& read);
  // The pages of shared_vertex_ a shader wrote since the game did: the game's memory may lack that.
  std::vector<uint64_t> memexport_pages_;
  void NoteMemexportPages(uint32_t start, uint32_t length) {
    if (memexport_pages_.empty()) memexport_pages_.assign((kSharedVertexPageCount + 63) / 64, 0);
    const auto [first_page, page_count] = GetPhysicalPageRange(start, length);
    SetPageRangeBits(memexport_pages_, first_page, page_count);
  }
  void InvalidateSharedVertices(uint32_t start, uint32_t length) {
    if (!memexport_pages_.empty()) {
      const auto [first_page, page_count] = GetPhysicalPageRange(start, length);
      ClearPageRangeBits(memexport_pages_, first_page, page_count);
    }
    if (shared_vertex_) {
      shared_vertex_->Invalidate(start, length);
    }
  }
  void DrainMemoryInvalidations();
  void WatchPhysicalRange(uint32_t address, uint32_t length);
  bool EnsureSharedVertexRange(uint32_t address, uint32_t size);
  static std::pair<uint32_t, uint32_t> MemoryInvalidationCallbackThunk(
      void* context_ptr, uint32_t physical_address_start, uint32_t length, bool exact_range);
  std::pair<uint32_t, uint32_t> MemoryInvalidationCallback(uint32_t physical_address_start,
                                                           uint32_t length, bool exact_range);

  // used_height: guest rows about to be drawn or resolved (see NativeTargetCache).
  std::shared_ptr<ColorImage> FindTarget(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                                         VkFormat format, VkImageAspectFlags aspects,
                                         bool is_64bpp = false, uint32_t used_height = 0,
                                         bool resolution_scaled = true);
  ColorImage* FindTargetRaw(uint32_t tile, uint32_t pitch, xenos::MsaaSamples samples,
                            VkFormat format, VkImageAspectFlags aspects, bool is_64bpp = false,
                            uint32_t used_height = 0, bool resolution_scaled = true);
  void QueueReplayDraw(const DrawInput& input, std::span<const uint32_t> indices,
                       const Shader::Translation& vertex, const Shader::Translation* pixel,
                       uint32_t rt_index, const std::shared_ptr<ColorImage>& image);
  bool BeginCommands();
  size_t RecordPending();
  bool SubmitCommands();
  // Drops a recording that never reached the queue (or whose readback could not be retired). The
  // image layout trackers and upload flags already describe its work, so every cache built on
  // them is rebuilt; pipelines are kept.
  void AbandonRecording();
  void ClearCachesKeepingPipelines(bool keep_pipelines);
  void FreeResolveDescriptors(std::span<const FrameCommand> commands);
  struct PendingImageEvent {
    uint32_t cmd_idx = 0;
    bool is_overwrite = false;
    VkRect2D rect{};
  };
  void BuildPendingImageEvents();
  bool FlushPendingIfFull();
  bool IsAttachmentDeadAfterRun(ColorImage* target, size_t scan_start, VkRect2D render_area) const;
  bool RecordDraws(std::span<const FrameCommand> commands, size_t next_command_index,
                   const QueuedResolve* inline_resolve = nullptr);
  void RecordBufferUploads(std::span<const FrameCommand> commands);
  void RecordIndexUploads(std::span<const FrameCommand> commands);
  void RecordResolve(const QueuedResolve& resolve);
  void RecordTargetClear(const QueuedTargetClear& clear);
  void RecordTileTransfer(const QueuedTileTransfer& transfer);
  void RecordMemexportCopy(const QueuedMemexportCopy& copy);
  void RecordSharedVertexRestore(const QueuedSharedVertexRestore& restore);
  // With `stencil_source` (a single-sampled depth image): also its stencil over `src_extent` at
  // `stencil_offset`, in the same submission, one byte per host pixel into `stencil_out`.
  bool CaptureResolveImage(ColorImage& image, VkOffset2D src_offset, VkExtent2D src_extent,
                           uint32_t scale_x, uint32_t scale_y, std::vector<uint8_t>& pixels_out,
                           ColorImage* stencil_source = nullptr, VkOffset2D stencil_offset = {},
                           std::vector<uint8_t>* stencil_out = nullptr);
  // `destination`, `offset` and `extent` are copies: capturing moves pending_, which holds the
  // queued resolve, into a frame slot that is then cleared. `depth`: an R32_SFLOAT depth resolve,
  // stored as 24-bit depth words (`float_depth`: D24FS8's 20e4) over the stencil of
  // `depth_source` at `depth_source_offset` (0 when that is multisampled).
  bool ReadBackResolve(const draw_util::ResolveInfo& copy, uint32_t address, uint32_t pitch,
                       std::shared_ptr<ColorImage> destination, VkOffset2D offset,
                       VkExtent2D extent, uint32_t scale_x, uint32_t scale_y, bool depth,
                       bool float_depth, std::shared_ptr<ColorImage> depth_source,
                       VkOffset2D depth_source_offset);
  // Converts read-back pixels (a depth resolve's R32_SFLOAT depth and, if given, its host-size
  // stencil) to the guest's words and stores them tiled in guest memory.
  bool StoreResolvePixels(uint32_t address, uint32_t end, uint32_t pitch,
                          const ResolveRectangle& rect, xenos::Endian128 endian,
                          VkExtent2D extent, uint32_t scale_x, uint32_t scale_y, bool depth,
                          bool float_depth, std::span<const uint8_t> pixels,
                          std::span<const uint8_t> stencil);
  // The "fast"/"some" readback of a listed resolve: stores the newest finished earlier copy of
  // `address`, then queues this resolve's copy after it in pending_.
  bool QueueResolveReadback(const draw_util::ResolveInfo& copy, uint32_t address,
                            uint32_t pitch, const QueuedResolve& resolve, uint32_t scale_x,
                            uint32_t scale_y, bool depth, bool float_depth);
  void RecordResolveReadback(const QueuedResolveReadback& readback);
  // Copies memexported ranges from the shared vertex buffer back to guest
  // memory, waiting for the GPU.
  bool ReadBackMemexport(std::span<const draw_util::MemExportRange> ranges);
  bool ReadBackMemexportFast(std::span<const draw_util::MemExportRange> ranges);
  uint64_t PollCompletedSubmission() const;
  void DestroyMemexportReadbacks();
  bool RenderGuestOutput(ui::Presenter::GuestOutputRefreshContext& context, VkExtent2D extent,
                         uint32_t frontbuffer_address);

  struct FrameTiming {
    uint64_t swap;
    uint32_t address;
    VkExtent2D extent;
    int64_t ready_ns;
  };
  // Three submissions in flight: overlap CPU recording, GPU execution, and presentation.
  static constexpr uint32_t kMaxFramesInFlight = 3;
  struct FrameSlot {
    VkCommandPool command_pool = VK_NULL_HANDLE;
    VkCommandBuffer command_buffer = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    // Signaled by the sparse binds this slot's submission waits for.
    VkSemaphore sparse_bind_semaphore = VK_NULL_HANDLE;
    bool submitted = false;
    uint64_t submission = 0;
    std::vector<FrameCommand> commands;
    std::vector<DrawPass> passes;
    // The command buffers the recording thread filled for the submission.
    DrawRecorder::Commands recorded;
    std::vector<DrawTextureOp> texture_ops;
    std::vector<std::shared_ptr<CachedTexture>> kept_textures;
    std::vector<std::shared_ptr<ColorImage>> kept_images;
    std::optional<FrameTiming> frame;
  };
  // Waits for the slot's submission and releases what it kept alive.
  bool RetireFrame(FrameSlot& frame);
  // Waits for every submission, oldest first.
  bool RetireAllSubmissions();
  // RetireAllSubmissions, falling back to waiting for the queue to go idle, and
  // dropping everything the frames kept alive either way.
  void WaitForAllSubmissions();
  // Adds a pass for the next pending draw, or returns SIZE_MAX if it fails to initialize.
  size_t AddPendingPass(const DrawInput& input, const IndexBinding& index_binding,
                        std::span<const uint32_t> inline_indices,
                        const Shader::Translation& vertex, const Shader::Translation* pixel,
                        VkBuffer shared_vertex_buffer = VK_NULL_HANDLE,
                        const PreuploadedConstants* preuploaded_constants = nullptr,
                        const KeptDrawTextures* kept_textures = nullptr,
                        DrawSectionTimer* section = nullptr);
  // The entry for a draw's shaders and fetch constants, or null if they use too many. `hit` tells
  // whether it can be used; otherwise its key is filled in and the results are to be stored.
  KeptDrawTextures* FindKeptTextures(const SpirvShader& vs, const SpirvShader* ps, bool& hit);
  // Takes over the results of a draw that went the long way, unless it had something to upload.
  void KeepDrawTextures(KeptDrawTextures& kept, const DrawInput& input, const DrawPass& pass);
  // With native_check_kept_state: compares an entry with a draw that did not use it.
  void CheckKeptTextures(const KeptDrawTextures& kept, const DrawInput& input,
                         const DrawPass& pass);
  // Hands the draws queued so far to the recording thread in chunks; called after each draw is
  // added to pending_. Does nothing without native_threaded_recording.
  void ChunkQueuedDraw();
  // Ends the run of draws being chunked, before anything records or drops pending_.
  void CloseDrawChunk();
  // The chunks that hold exactly the draws of `commands`, all recorded, for a render pass with
  // the attachments of `draw`, the first one; an empty range if they have to be recorded here.
  std::pair<size_t, size_t> FindRecordedChunks(std::span<const FrameCommand> commands,
                                               const QueuedDraw& draw);
  // Drops what the recording thread did since the last submission, before its passes go.
  void DiscardRecordedChunks();
  // Uses the title's VkPipelineCache file from now on and merges what it holds.
  void LoadPipelineCache(const std::filesystem::path& cache_root, uint32_t title_id);
  // Opens the title's pipeline storage and has the creation threads make the pipelines in it,
  // before draws need them.
  void PreloadStoredPipelines(const std::filesystem::path& cache_root, uint32_t title_id);
  // Remembers the pipeline of a draw for the next start.
  void StorePipeline(const DrawPipelineKey& key, const DrawInput& input,
                     const Shader::Translation& vertex, const Shader::Translation* pixel);
  // The shader with this microcode (in guest byte order), made if it is new.
  SpirvShader* FindOrCreateShader(xenos::ShaderType type, uint64_t hash,
                                  const uint32_t* ucode, uint32_t dword_count);
  // Writes the pipeline cache file while cache_lock is held, releasing it before the disk write.
  // With check_saved, skips the read when no pipelines were created since the last saved write.
  void WritePipelineCacheLocked(std::unique_lock<std::shared_timed_mutex>& cache_lock,
                                bool check_saved);
  // Writes the pipeline cache file. In the background the read, header and file write all run on
  // another thread (skipped while a previous background write still runs); otherwise it is
  // written before returning, after any background write finished.
  void SavePipelineCache(bool background = false);
  // Writes the new entries of the stored pipeline list on another thread, if there are any.
  void WriteStoredPipelines();
  // Waits for every creation job, so the pipeline cache and the layouts the jobs read can be
  // destroyed afterwards.
  void WaitForPipelineJobs();
  // Waits for the creation jobs, destroys the cached pipelines, and resets the counters built
  // from them.
  void DestroyCachedPipelines();
  // Adds the creation time of the jobs that finished since the previous call, and advances the
  // counts read when deciding whether to save the pipeline cache.
  void TakePipelineStats();
  // Folds the current window counters into total_stats_; called before each statistics report.
  void AddWindowStatsToTotal();
  // Writes the statistics lines for a window or for the lifetime totals, at the info level with
  // native_frame_stats and at the debug level otherwise.
  void LogFrameStats(const FrameStats& stats, uint64_t frame) const;
  // The second of those lines: where the command processor thread's time went, per frame and draw.
  void LogDrawCost(const FrameStats& stats, uint64_t frame) const;

  ui::vulkan::VulkanDevice* vulkan_device_ = nullptr;
  VmaAllocator vma_allocator_ = VK_NULL_HANDLE;
  PFN_vkGetPipelineCacheData get_pipeline_cache_data_ = nullptr;
  PFN_vkMergePipelineCaches merge_pipeline_caches_ = nullptr;
  VkPipelineCache pipeline_cache_ = VK_NULL_HANDLE;
  std::filesystem::path pipeline_cache_path_;
  // Mirrors !pipeline_cache_path_.empty() for checks on the GPU worker without
  // pipeline_cache_mutex_. Stored under that mutex wherever the path changes.
  std::atomic<bool> has_pipeline_cache_path_{false};
  // Shared by pipeline creation (shared) and by merges and cache data reads (exclusive). Saved
  // pipeline cache data and merges are externally synchronized against creation; creations do
  // not wait for each other.
  std::shared_timed_mutex pipeline_cache_mutex_;
  // Written by the creation threads, so declared before their queue.
  QuickPipelineCounters quick_pipelines_;
  // Graphics pipeline creation threads. Reset after the passes that point into the pipeline cache
  // are gone; its destructor drains the jobs it accepted before returning, and the cache and
  // bindings it reads are destroyed after this in ShutdownContext.
  std::unique_ptr<PipelineCreationQueue> pipeline_creation_;
  // Written by the pipeline cache's background writer, which is declared below it.
  PipelineStorage pipeline_storage_;
  // When the stored pipelines were queued; empty once they are all created.
  std::optional<std::chrono::steady_clock::time_point> preload_start_;
  // Pipeline wait time this frame's draws have used, bounded by pipeline_wait_budget_ms and reset
  // after the frame is recorded. The budget is per guest frame, so a frame that never reaches
  // IssueSwap still starts fresh on the next one.
  uint64_t pipeline_wait_used_us_ = 0;
  uint64_t pipeline_wait_budget_frame_ = 0;
  // A stretch of time in which draws were left out because their pipelines weren't made yet:
  // objects are black or missing then, and a player's log has to tell that from a real fault.
  struct LeftOutDraws {
    uint64_t draws = 0;
    uint64_t draws_seen = 0;
    // Pipelines finished since the stretch before that were not in the stored list.
    uint64_t new_pipelines = 0;
    std::chrono::steady_clock::time_point first{};
    std::chrono::steady_clock::time_point last{};
    bool still_logged = false;
  };
  LeftOutDraws left_out_;
  void LogLeftOutDraws();
  // Pipelines created successfully and still cached. Written by the worker when it takes the
  // jobs' statistics (TakePipelineStats), read by FlushShaderStorage on the UI thread.
  std::atomic<size_t> pipeline_count_{0};
  std::atomic<size_t> saved_pipeline_count_{0};
  uint32_t pipeline_cache_write_count_ = 0;
  // Orders the file writes: data sequence numbers are taken under pipeline_cache_mutex_, the
  // written one under pipeline_cache_file_mutex_.
  uint64_t pipeline_cache_data_sequence_ = 0;
  std::mutex pipeline_cache_file_mutex_;
  uint64_t pipeline_cache_written_sequence_ = 0;
  // Guards pipeline_cache_writer_ itself. The background task takes pipeline_cache_mutex_, so a
  // join must hold this mutex but never the cache mutex; the task never takes this mutex.
  std::mutex pipeline_cache_writer_mutex_;
  // The background pipeline cache write. Declared after the mutex that guards it and after what
  // the write touches, so it is joined before those are destroyed.
  std::future<void> pipeline_cache_writer_;
  uint64_t last_pipeline_created_swap_ = 0;
  // Guest frame of the last background pipeline cache save attempt, successful or skipped, so a
  // busy frame cannot spawn a writer every swap. Empty until the first attempt.
  std::optional<uint64_t> last_pipeline_save_attempt_swap_;
  uint64_t last_stored_pipelines_write_swap_ = 0;
  PFN_vkCmdResolveImage cmd_resolve_image_ = nullptr;
  PFN_vkCmdBlitImage cmd_blit_image_ = nullptr;
  PFN_vkCmdExecuteCommands cmd_execute_commands_ = nullptr;
  bool r8_resolve_blit_ = false;
  bool rg8_resolve_blit_ = false;
  // Guest 2x MSAA needs 2x color and depth attachments that can also be sampled; Vulkan only
  // guarantees 1x and 4x.
  bool msaa_2x_supported_ = false;
  bool msaa_2x_unsupported_logged_ = false;
  // Blending is optional for some color formats (R32_SFLOAT, R32G32_SFLOAT on many GPUs).
  // Queried once in SetupContext for the formats ColorTargetFormat can produce, in the order
  // below, so the per-draw check hashes nothing.
  bool ColorFormatBlendable(VkFormat format);
  bool QueryColorFormatBlendable(VkFormat format);
  std::array<bool, 5> color_format_blendable_{};
  uint32_t draw_resolution_scale_x_ = 1;
  uint32_t draw_resolution_scale_y_ = 1;
  std::array<FrameSlot, kMaxFramesInFlight> frames_;
  // The slot being recorded, and the one submitted last.
  uint32_t current_frame_ = 0;
  uint32_t last_submitted_frame_ = 0;
  // Command buffer of the slot being recorded.
  VkCommandBuffer command_buffer_ = VK_NULL_HANDLE;
  std::unordered_multimap<uint64_t, std::unique_ptr<SpirvShader>> shaders_;
  std::unordered_map<uint64_t, SpirvShader*> shader_addr_cache_;
  std::array<uint64_t, 2> last_shader_addr_key_{};
  std::array<SpirvShader*, 2> last_shader_{};
  static constexpr size_t kFastShaderCacheSize = 64;
  struct FastShaderSlot {
    uint64_t epoch = 0;
    const uint32_t* host_address = nullptr;
    uint32_t guest_address = 0;
    uint32_t dword_count = 0;
    xenos::ShaderType type = xenos::ShaderType::kVertex;
    SpirvShader* shader = nullptr;
  };
  uint64_t fast_shader_epoch_ = 1;
  std::array<FastShaderSlot, kFastShaderCacheSize> fast_shader_cache_{};
  uint64_t dead_track_epoch_ = 0;
  std::vector<std::vector<PendingImageEvent>> dead_tracked_events_;
  uint32_t dead_tracked_count_ = 0;
  // Per-window performance counters. stats_ is reported and reset every kStatsReportFrames
  // frames; total_stats_ keeps the sum since the context was created for the shutdown report.
  struct FrameStats {
    uint64_t render_passes = 0;
    uint64_t recorded_draws = 0;
    uint64_t inline_resolves = 0;
    uint64_t separate_resolves = 0;
    uint64_t compute_color_resolves = 0;
    uint64_t depth_resolves = 0;
    uint64_t dont_care_color = 0;
    uint64_t dont_care_depth = 0;
    uint64_t load_clear_folded = 0;
    uint64_t hoist_blocked = 0;
    uint64_t memexport_fast = 0;
    uint64_t memexport_full = 0;
    // Fence waits that blocked the command processor thread, their total time, the swapchain
    // acquire wait, and synchronous resolve captures (guest CPU reads of GPU-resolved memory).
    uint64_t fence_blocks = 0;
    uint64_t fence_wait_us = 0;
    uint64_t resolve_captures = 0;
    // Command processor thread wall time in IssueDraw, RecordPending and the presenter's guest
    // output refresh. The draws are summed in nanoseconds: thousands of them per frame take a
    // microsecond or a few each, so rounding every one down would lose most of their time.
    uint64_t draw_ns = 0;
    uint64_t record_us = 0;
    uint64_t swap_us = 0;
    // Write watches: guest writes that hit a watched page (each one a fault on a guest thread
    // under the global lock) and the pages they invalidated, and watch arming calls and pages.
    uint64_t watch_faults = 0;
    uint64_t watch_fault_pages = 0;
    uint64_t watch_arms = 0;
    uint64_t watch_arm_pages = 0;
    // Pipelines created: how many, how long the command processor was blocked on them, the
    // longest single block, and the creation time summed over the creation threads.
    uint64_t pipelines_created = 0;
    // native_quick_pipelines, see QuickPipelineCounters.
    uint64_t pipelines_cached = 0;
    uint64_t pipelines_quick = 0;
    uint64_t pipeline_quick_us = 0;
    uint64_t pipelines_improved = 0;
    uint64_t pipeline_improved_us = 0;
    uint64_t pipeline_us = 0;
    uint64_t pipeline_max_us = 0;
    uint64_t pipeline_job_us = 0;
    // Draws dropped because their pipeline could not be created, and draws deferred because it
    // was still being created at the wait deadline.
    uint64_t draws_dropped = 0;
    uint64_t draws_deferred = 0;
    // Guest swaps and their wall time, the draws issued (not copies) with the split of their time,
    // and the time of the copies, which draw_ns includes.
    uint64_t frames = 0;
    uint64_t frame_ns = 0;
    uint64_t issued_draws = 0;
    DrawSectionTicks section_ticks{};
    uint64_t copy_ticks = 0;
    // Draws the recording thread recorded (they count in recorded_draws too), in how many chunks,
    // how long that took it and how long this thread waited for it, and the runs that had chunks
    // but were recorded here (a pipeline was not ready).
    uint64_t threaded_draws = 0;
    uint64_t threaded_chunks = 0;
    uint64_t threaded_ns = 0;
    uint64_t threaded_wait_ns = 0;
    uint64_t threaded_fallbacks = 0;
    // Work a draw does only when something it uses is not in a cache: textures decoded, index
    // buffers decoded for the index cache and for one draw only, vertex data copied. Every one of
    // them runs on this thread.
    uint64_t texture_decodes = 0;
    uint64_t texture_decode_ns = 0;
    // Draws that took their textures and descriptor sets from an earlier one.
    uint64_t kept_textures = 0;
    uint64_t index_cached = 0;
    uint64_t index_streamed = 0;
    uint64_t index_streamed_count = 0;
    uint64_t vertex_uploads = 0;
    uint64_t vertex_upload_bytes = 0;
    // Draws that uploaded each constant buffer, and the bytes of all of them.
    std::array<uint64_t, SpirvShaderTranslator::kConstantBufferCount> constant_uploads{};
    uint64_t constant_bytes = 0;
    // One draw in kConstantSampleDraws is compared with the draw before it. Of its uploads of
    // vertex shader constants: how many there were, how many had the same values for another
    // selection of registers (only the shader changed) and how many had nothing new at all; the
    // registers they held and how many of them had changed. Of its uploads of fetch constants: how
    // many there were, and how many changed one that the shaders read.
    uint64_t sampled_vertex = 0;
    uint64_t sampled_vertex_shader_only = 0;
    uint64_t sampled_vertex_same = 0;
    uint64_t sampled_vertex_registers = 0;
    uint64_t sampled_vertex_registers_changed = 0;
    uint64_t sampled_fetch = 0;
    uint64_t sampled_fetch_changed = 0;
    // Register blocks and single registers the guest's packets wrote, and all their registers.
    uint64_t register_writes = 0;
    uint64_t registers_written = 0;
    // The copies among the draws. In their time: writing a resolve the guest reads into its memory.
    uint64_t copies = 0;
    uint64_t resolve_store_ticks = 0;
    // The ones converted on the other thread.
    uint64_t resolves_converted = 0;
    // Setting write watches, which is a protection change each. For copies, textures and vertices.
    uint64_t watch_arm_ticks = 0;
    // Ending and submitting the command buffer.
    uint64_t submit_ns = 0;
    // Waiting for the guest.
    GuestWaits guest_waits;
    // Pipelines that were the same as the draw before's, and lookups the small tables in front of
    // the maps missed.
    uint64_t pipelines_repeated = 0;
    uint64_t pipeline_map_lookups = 0;
    uint64_t texture_set_map_lookups = 0;
    // GPU time of the submissions that were retired in this window.
    GpuPassTimes gpu;

    void Add(const FrameStats& other);
  };
  static constexpr uint64_t kStatsReportFrames = 300;
  FrameStats stats_;
  FrameStats total_stats_;
  bool debug_stats_enabled_ = false;
  void RefreshDebugStatsEnabled();
  // Start of the statistics on both clocks, to turn profile ticks into time; and the last swap.
  uint64_t profile_start_ticks_ = 0;
  std::chrono::steady_clock::time_point profile_start_{};
  std::optional<std::chrono::steady_clock::time_point> last_swap_time_;
  // Records nothing while debug_stats_enabled_ is false.
  GpuPassTimer gpu_pass_timer_;
  static_assert(GpuPassTimer::kSlotCount == kMaxFramesInFlight);
  // Vertex/pixel shader hash pairs whose memexport draws were logged once.
  std::unordered_set<uint64_t> logged_memexport_shaders_;
  // Written by the physical memory invalidation callbacks on guest threads.
  std::atomic<uint64_t> stat_watch_faults_{0};
  std::atomic<uint64_t> stat_watch_fault_pages_{0};
  std::vector<uint64_t> shader_pages_;
  // Pages whose address-cached shaders were invalidated by guest writes (microcode next to data the
  // game rewrites, such as command buffers). Shaders there are looked up by microcode hash and not
  // watched: re-arming a watch every frame costs a protection change and a TLB shootdown on every
  // core. Cleared every kShaderVolatileFrames frames.
  std::vector<uint64_t> shader_volatile_pages_;
  static constexpr uint32_t kShaderVolatileFrames = 1800;
  static constexpr size_t kShaderBucketCount = (kSharedVertexPageCount + 63) / 64;
  std::array<std::vector<uint64_t>, kShaderBucketCount> shader_buckets_;
  std::vector<uint64_t> watched_pages_;
  std::unique_ptr<SpirvShaderTranslator> translator_;
  DrawPipelines pipelines_;
  DrawBindingCache draw_bindings_;
  std::unique_ptr<ui::vulkan::VulkanUploadBufferPool> draw_uploads_;
  uint64_t next_resolve_version_ = 1;
  SubmissionClock clock_;
  std::unique_ptr<SharedVertexMemory> shared_vertex_;
  std::unique_ptr<NativeIndexCache> index_cache_;
  std::unique_ptr<NativeTextureCache> texture_cache_;
  std::unique_ptr<NativeTargetCache> target_cache_;
  // Fast memexport readback: per range list, host-visible slots the GPU copies each draw's
  // output into, read back into guest RAM once their submission has completed. Slots are added
  // when several draws with the same ranges are in flight, up to the limit.
  static constexpr uint32_t kMaxMemexportReadbackSlots = 32;
  struct MemexportReadbackSlot {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    void* mapped = nullptr;
    VkDeviceSize size = 0;
    // Submission whose memexport copy last wrote the slot.
    uint64_t submission_written = 0;
    uint64_t written_size = 0;
    // Last submission that reads the slot (shared vertex restores).
    uint64_t last_read = 0;
    bool host_coherent = false;
  };
  struct MemexportReadbackEntry {
    std::vector<draw_util::MemExportRange> ranges;
    std::vector<MemexportReadbackSlot> slots;
    uint32_t next_write_slot = 0;
    uint64_t last_use_submission = 0;
  };
  std::unordered_map<uint64_t, MemexportReadbackEntry> memexport_readbacks_;
  struct ResolveReadbackEntry {
    std::vector<std::shared_ptr<ResolveReadbackSlot>> slots;
    // The newest submission whose copy went to guest memory.
    uint64_t stored_submission = 0;
  };
  static constexpr size_t kMaxResolveReadbackSlots = 4;
  std::unordered_map<uint32_t, ResolveReadbackEntry> resolve_readbacks_;
  std::unique_ptr<ResolveConverter> resolve_converter_;
  bool resolve_converter_failed_ = false;
  // Hands the copies the GPU has finished since the last call to the converter.
  void StartResolveConversions();
  // Copies the slot's converted bytes to guest memory; false if there are none for its copy.
  bool StoreConvertedResolve(uint32_t address, const ResolveReadbackSlot& slot);
  // Guest bytes whose newest memexport output is still only on the GPU.
  MemexportTracker memexport_gpu_newer_;
  // Guest ranges each texture fetch constant covers, for SyncMemexportForDraw. Keyed by the six
  // fetch dwords, so only the fetch itself can invalidate an entry.
  struct MemexportTextureRange {
    std::array<uint32_t, 6> fetch{};
    uint32_t base_start = 0;
    uint32_t base_length = 0;
    uint32_t mip_start = 0;
    uint32_t mip_length = 0;
    bool valid = false;
    bool has_base = false;
    bool has_mip = false;
  };
  std::array<MemexportTextureRange, xenos::kTextureFetchConstantCount>
      memexport_texture_ranges_{};
  void DestroyMemexportSlot(MemexportReadbackSlot& slot);
  // Copies tracked memexport output that the GPU has finished into guest RAM. With wait, pending
  // work is submitted and awaited first, so every overlapping byte becomes current.
  bool MakeGuestCurrent(uint32_t address, uint32_t length, bool wait);
  // Before a draw decodes textures or indices from guest RAM that memexport output covers.
  bool SyncMemexportForDraw(const SpirvShader& vs, const SpirvShader* ps, bool vertices_from_guest,
                            const IndexBufferInfo* index_buffer_info);
  // Returns whether the guest pages are writable and got the bytes.
  bool CopyToGuest(uint32_t address, const uint8_t* bytes, uint32_t length);
  // Writes GPU output for a tracked segment into guest RAM except where the guest CPU wrote the
  // bytes after the output (guest no longer matches the shadow), then stops tracking it.
  void MergeSegmentToGuest(const MemexportTracker::OwnedSegment& segment, const uint8_t* gpu);
  static constexpr uint32_t kMaxBuiltinQuadCount = 65536;
  VkBuffer builtin_quad_indices_ = VK_NULL_HANDLE;
  VkDeviceMemory builtin_quad_indices_memory_ = VK_NULL_HANDLE;
  VmaAllocation builtin_quad_indices_allocation_ = VK_NULL_HANDLE;
  bool builtin_quad_indices_uploaded_ = false;
  static constexpr uint32_t kAllConstantBuffersMask =
      (UINT32_C(1) << SpirvShaderTranslator::kConstantBufferCount) - 1;
  uint32_t dirty_constants_ = kAllConstantBuffersMask;
  VkBuffer last_constant_buffer_ = VK_NULL_HANDLE;
  std::array<uint32_t, SpirvShaderTranslator::kConstantBufferCount> last_constant_offsets_{};
  std::array<uint64_t, 4> last_vs_float_bitmap_{};
  std::array<uint64_t, 4> last_ps_float_bitmap_{};
  SpirvShaderTranslator::SystemConstants last_system_constants_{};
  bool has_last_system_constants_ = false;
  bool has_last_float_bitmaps_ = false;
  // The fetch constants that are in the buffer bound last. A write to any other changes nothing
  // there, and a draw that reads another uploads them again.
  FetchPairs uploaded_fetch_pairs_ = kAllFetchPairs;
  void InvalidateConstantState() {
    dirty_constants_ = kAllConstantBuffersMask;
    last_constant_buffer_ = VK_NULL_HANDLE;
    has_last_system_constants_ = false;
    has_last_float_bitmaps_ = false;
  }
  // With native_check_kept_state: the contents each constant buffer was uploaded with last, to
  // compare with what a draw that keeps the buffer would upload now.
  std::array<std::vector<uint8_t>, SpirvShaderTranslator::kConstantBufferCount> kept_constants_;
  std::vector<uint8_t> kept_constants_scratch_;
  // Differences native_check_kept_state found, for the statistics; the first few are logged.
  uint64_t kept_state_checks_ = 0;
  uint64_t kept_state_errors_ = 0;
  // The registers of the draw before a sampled one, for the statistics.
  static constexpr uint32_t kConstantSampleDraws = 16;
  struct ConstantSample {
    bool valid = false;
    std::array<uint64_t, 4> vertex_bitmap{};
    std::array<uint32_t, 256 * 4> vertex{};
    std::array<uint32_t, 192> fetch{};
  };
  ConstantSample constant_sample_;
  uint32_t constant_sample_draw_ = 0;
  void SampleConstants(const SpirvShader& vs, const SpirvShader* ps, uint32_t upload_mask);
  // Counts a comparison; logs `what` if it failed. Returns `same`.
  bool CheckKeptState(bool same, std::string_view what);
  bool PreparePreuploadedConstants(const DrawInput& input, const SpirvShader& vs,
                                   const SpirvShader* ps, bool use_shared_vertices,
                                   PreuploadedConstants& out);
  // Written from guest threads while the global critical region is held, so it
  // only guards the pending list - never call into memory_ or Vulkan here.
  std::mutex invalidation_mutex_;
  std::vector<SequencedRange> pending_invalidations_;
  // Reused by DrainMemoryInvalidations (command processor thread only; the pending list above is
  // the only part shared with guest threads) so a drain does not allocate.
  std::vector<SequencedRange> invalidation_drain_scratch_;
  std::vector<PhysicalRange> invalidation_ranges_scratch_;
  // Numbers guest writes; incremented by the write callback under the global critical region.
  std::atomic<uint64_t> invalidation_seq_{0};
  std::atomic<bool> has_pending_invalidations_{false};
  void* memory_invalidation_handle_ = nullptr;
  void KeepAliveTexture(const std::shared_ptr<CachedTexture>& texture) {
    if (texture && texture->last_keepalive_submission != clock_.next) {
      texture->last_keepalive_submission = clock_.next;
      pending_kept_textures_.push_back(texture);
    }
  }
  void KeepAliveImage(const std::shared_ptr<ColorImage>& image) {
    if (image && image->last_keepalive_submission() != clock_.next) {
      image->set_last_keepalive_submission(clock_.next);
      pending_kept_images_.push_back(image);
    }
  }
  void ReleaseTextureOps(std::vector<DrawTextureOp>& ops);

  void DeferClear(ColorImage* target, VkRect2D area, VkClearValue value, bool is_depth);
  void FlushDeferredClear(ColorImage* target);
  void FlushAllDeferredClears();
  void ExecuteDepthClear(ColorImage* target, VkRect2D area, VkClearDepthStencilValue value);
  void ExecuteColorClear(ColorImage* target, VkRect2D area, const VkClearColorValue& value);
  void ClearCurrentRunVertexReadPages() {
    for (uint32_t word : current_run_vertex_read_dirty_words_) {
      current_run_vertex_read_pages_[word] = 0;
    }
    current_run_vertex_read_dirty_words_.clear();
  }
  void ResetCurrentRunVertexReads() {
    ClearCurrentRunVertexReadPages();
    last_run_colors_.fill(nullptr);
    last_run_depth_ = nullptr;
  }
  void MarkCurrentRunVertexRead(uint32_t address, uint32_t size) {
    if (current_run_vertex_read_pages_.empty()) {
      return;
    }
    const auto [first_page, page_count] = GetPhysicalPageRange(address, size);
    if (!page_count) {
      return;
    }
    ForEachPageRangeWord(current_run_vertex_read_pages_, first_page, page_count,
                         [this](uint32_t word, uint64_t mask) {
                           if (current_run_vertex_read_pages_[word] == 0) {
                             current_run_vertex_read_dirty_words_.push_back(word);
                           }
                           current_run_vertex_read_pages_[word] |= mask;
                         });
  }
  bool OverlapsCurrentRunVertexReads(uint32_t address, uint32_t size) const {
    const auto [first_page, page_count] = GetPhysicalPageRange(address, size);
    return HasAnyPageBitSet(current_run_vertex_read_pages_, first_page, page_count);
  }

  struct DeferredClear {
    ColorImage* target = nullptr;
    VkRect2D area{};
    VkClearValue value{};
    bool is_depth = false;
  };
  std::unordered_map<ColorImage*, DeferredClear> deferred_clears_;
  std::vector<uint64_t> current_run_vertex_read_pages_;
  std::vector<uint32_t> current_run_vertex_read_dirty_words_;
  std::array<ColorImage*, xenos::kMaxColorRenderTargets> last_run_colors_{};
  ColorImage* last_run_depth_ = nullptr;

  std::vector<FrameCommand> pending_;
  std::vector<DrawPass> pending_passes_;
  // Any of them has to live until the GPU is done with it.
  bool pending_passes_own_resources_ = false;
  // Records runs of pending_passes_ while the frame is still being issued. Made by the first draw
  // with native_threaded_recording; the attachments and the index in pending_ are those of the
  // last draw the chunker got.
  std::unique_ptr<DrawRecorder> draw_recorder_;
  bool draw_recorder_failed_ = false;
  DrawChunker draw_chunker_;
  DrawRecorder::Target chunk_target_;
  size_t chunk_last_command_ = 0;
  // The first chunk RecordDraws has not looked at yet.
  size_t recorded_chunk_cursor_ = 0;
  std::vector<VkCommandBuffer> execute_commands_scratch_;
  std::vector<DrawTextureOp> pending_texture_ops_;
  // Everything the last draw's host viewport was computed from, and the result.
  struct ViewportKey {
    uint32_t clip_cntl;
    uint32_t vte_cntl;
    uint32_t mode_cntl;
    uint32_t vtx_cntl;
    uint32_t window_offset;
    uint32_t depth_control;
    // Scale and offset of X, Y and Z.
    std::array<uint32_t, 6> viewport;
    // The resolution scale, the depth format, whether the pixel shader writes depth, and the
    // half_pixel_offset setting.
    uint32_t flags;
    bool operator==(const ViewportKey&) const = default;
  };
  // Computes the host viewport of a draw, or takes the last draw's with native_keep_viewport.
  void GetViewport(uint32_t scale_x, uint32_t scale_y, reg::RB_DEPTHCONTROL depth_control,
                   bool float_depth, bool writes_depth, draw_util::ViewportInfo& out);
  std::optional<ViewportKey> last_viewport_key_;
  draw_util::ViewportInfo last_viewport_{};
  // Direct-mapped by the hash of what an entry was made from.
  static constexpr size_t kKeptTextureEntries = 512;
  std::vector<KeptDrawTextures> kept_textures_;
  std::vector<std::shared_ptr<CachedTexture>> pending_kept_textures_;
  std::vector<std::shared_ptr<ColorImage>> pending_kept_images_;
  // Reused by RecordDraws (called sequentially from RecordPending) so each run keeps their
  // capacity instead of allocating three fresh vectors.
  std::vector<const DrawTextureOp*> record_upload_ops_scratch_;
  std::vector<VkImageMemoryBarrier> record_upload_barriers_scratch_;
  std::vector<ColorImage*> record_resolved_transitions_scratch_;
  // A submitted readback copy outlived its successful wait for its fence, so it may still be
  // running when AbandonRecording drops what it uses.
  bool readback_retire_failed_ = false;
  DrawBindingsViewPurger view_purger_{};
  // Reused by IssueDraw so decoding guest indices and building DrawInput do not allocate per draw.
  std::vector<uint32_t> scratch_indices_;
  DrawInput scratch_input_;
  std::shared_ptr<ColorImage> presented_;
  // The line about blending in a k_8_8_8_8_GAMMA target was logged.
  bool gamma_blend_noted_ = false;
  // Frames presented, up to the one that tells the start guard this renderer works.
  static constexpr uint32_t kStartedFrames = 120;
  uint32_t started_frames_ = 0;
  // native_fail_test: the fault at its frame, counted in swaps.
  void RunFailTest();
  const bool fail_test_ = !rex::cvar::GetFlagByName("native_fail_test").empty();
  uint32_t fail_test_frames_ = 0;
  std::unique_ptr<OutputGamma> output_gamma_;
  // swap_post_effect: made at the first frame with one. The FXAA pass reads fxaa_source_, where the
  // gamma pass puts the frame. Null when the effect is off or could not be made.
  ColorImage* PrepareFxaaSource(VkExtent2D extent);
  std::unique_ptr<OutputFxaa> output_fxaa_;
  std::shared_ptr<ColorImage> fxaa_source_;
  bool fxaa_failed_ = false;
  std::unique_ptr<DepthResolve> depth_resolve_;
  std::unique_ptr<ColorResolve> color_resolve_;
  std::ofstream frame_timing_;
  void LogFrameTiming(const FrameTiming& frame, const char* result);
  // Guest swaps and the command processor thread's blocking fence waits over a window, logged at INFO 30 s and 2 min
  // after the first frame, then every 10 min, like the D3D12 and Vulkan FPS lines (LogGpuWait). The stats above log
  // only at debug level and reset every kStatsReportFrames, so a Steam Deck report with Native had no FPS line at all
  // (Core of Light #136, 2026-12-13). A wait near the whole frame time means the GPU is the limit.
  uint64_t gpu_wait_us_ = 0;
  uint64_t gpu_wait_frames_ = 0;
  FramePacing frame_pacing_;
  SlowMinutes slow_minutes_;
  SlowDips slow_dips_;
  int64_t gpu_wait_since_us_ = 0;
  int gpu_wait_reports_ = 0;
  void LogGpuWait();
  bool reported_frame_ = false;
};

}  // namespace rex::graphics::native
