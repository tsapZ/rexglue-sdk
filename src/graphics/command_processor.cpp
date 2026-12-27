/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <chrono>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_set>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/perf/counter.h>
#include <rex/chrono/clock.h>
#include <rex/graphics/command_processor.h>
#include <rex/graphics/flags.h>
#include <rex/graphics/graphics_system.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/pipeline/texture/info.h>
#include <rex/graphics/sampler_info.h>
#include <rex/graphics/util/draw.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/memory.h>
#include <rex/memory/ring_buffer.h>
#include <rex/memory/utils.h>
#include <rex/stream.h>
#include <rex/system/gpu_start_guard.h>
#include <rex/system/kernel_state.h>
#include <rex/system/user_module.h>
#include <rex/thread/guest_turns.h>

REXCVAR_DEFINE_BOOL(gpu_msaa_fill_at_1x, true, "GPU",
                    "Run Direct3D's 4x MSAA fills (clears drawn with its embedded shaders) at the sample count "
                    "of the render target that owns their EDRAM (1x or 2x, the size scaled to match), so that "
                    "render target keeps it and nothing is copied to a 4x render target and back");

REXCVAR_DEFINE_BOOL(vsync, true, "GPU", "Enable vertical sync");

// Off by default, as in Xenia: with it on, every page the CPU uploaded loses its valid bit at the
// end of each frame, so the next frame copies every vertex buffer it draws from guest memory
// again (Spyro's Adventure: 16.6 MB in ~950 uploads per frame, where the CPU's writes changed
// 2.9 MB). CPU writes are caught by the page watches anyway (access violations, and file reads
// trigger the callbacks themselves); only host code writing through TranslatePhysical bypasses
// them, and that is the GPU's own resolve/memexport data, which this keeps valid either way.
REXCVAR_DEFINE_BOOL(clear_memory_page_state, false, "GPU",
                    "Refresh page-valid state from GPU-written memory at frame end: every page "
                    "the CPU uploaded is uploaded again the next time it is drawn from. Costs "
                    "a lot of uploads; only for a game whose writes the page watches miss.")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(occlusion_query_enable, true, "GPU", "Enable host occlusion query handling")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_STRING(readback_resolve, "none", "GPU",
                      "Controls CPU readback of render-to-texture resolve results.\n"
                      " none: Disable readback (default)\n"
                      " fast: Read previous frame (delayed, copy every frame)\n"
                      " some: Read previous frame (delayed, copy on cache miss)\n"
                      " full: Immediate sync readback (accurate but stalls)")
    .allowed({"none", "fast", "some", "full"})
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(readback_resolve_half_pixel_offset, false, "GPU",
                    "When draw resolution scaling is active, sample from the center of each "
                    "scaled block during resolve readback downscale")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_UINT32(readback_resolve_max_size, 0, "GPU",
                      "With readback_resolve on: only resolves of up to this many bytes are read "
                      "back to the CPU (0 = all). A game that reads one small render-to-texture "
                      "result on the CPU needs only that one; the large ones cost the most")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_STRING(readback_resolve_addresses, "", "GPU",
                      "With readback_resolve on: only resolves to these guest physical addresses "
                      "(hex, comma separated) are read back (empty = all), for a game that reads "
                      "one known render-to-texture result on the CPU; readback_resolve_log names "
                      "the addresses")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(readback_resolve_log, false, "GPU",
                    "Log each resolve destination (address, size, format) the resolve readback "
                    "sees, once, to find the one a game reads")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(readback_memexport, true, "GPU",
                    "Enable CPU readback of shader memexport writes for guest memory "
                    "coherency (can reduce correctness issues, but may add GPU/CPU sync cost)")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(readback_memexport_fast, true, "GPU",
                    "Use fast double-buffered memexport readback when possible, with "
                    "automatic fallback to full synchronous readback")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_INT32(query_occlusion_fake_sample_count, 1000, "GPU",
                     "Fake sample count for occlusion queries")
    .range(1, 100000)
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

REXCVAR_DEFINE_BOOL(async_shader_compilation, true, "GPU",
                    "Compile shaders and create pipelines asynchronously in background "
                    "threads. This reduces stutter but may cause brief visual artifacts while "
                    "pipelines are being prepared.")
    .lifecycle(rex::cvar::Lifecycle::kHotReload);

namespace rex::graphics {

using namespace rex::graphics::xenos;

namespace {

// Adapted from gow2-recomp's patch 0034 (santiquiroz/gears-of-war-2-pc-port), BSD-3-Clause, see
// docs/third_party/gow2-recomp-LICENSE.txt.
//
// Whether the bound shaders came embedded in the packet stream (IM_LOAD_IMMEDIATE: Direct3D's own
// clears and copies) rather than from the game's memory.
bool g_vertex_shader_embedded = false;
bool g_pixel_shader_embedded = false;

constexpr uint32_t kMsaaFillMaxPitchPixels = 4096;
constexpr uint32_t kMsaaFillMaxWindowOffset = 4096;
constexpr uint32_t kScissorUnbounded = 8192;

bool IsConstantFillShader(const Shader* shader) {
  return shader && shader->is_ucode_analyzed() && shader->texture_bindings().empty() &&
         !shader->memexport_eM_written();
}

bool BlendReplaces(const RegisterFile& regs, uint32_t rt_index) {
  auto blend = regs.Get<reg::RB_BLENDCONTROL>(reg::RB_BLENDCONTROL::rt_register_indices[rt_index]);
  return blend.color_srcblend == xenos::BlendFactor::kOne &&
         blend.color_destblend == xenos::BlendFactor::kZero &&
         blend.color_comb_fcn == xenos::BlendOp::kAdd &&
         blend.alpha_srcblend == xenos::BlendFactor::kOne &&
         blend.alpha_destblend == xenos::BlendFactor::kZero &&
         blend.alpha_comb_fcn == xenos::BlendOp::kAdd;
}

bool ColorWritesReplace(const RegisterFile& regs, const Shader* pixel_shader) {
  uint32_t color_mask =
      pixel_shader ? draw_util::GetNormalizedColorMask(regs, pixel_shader->writes_color_targets()) : 0;
  for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
    if (((color_mask >> (4 * i)) & 0b1111) && !BlendReplaces(regs, i)) {
      return false;
    }
  }
  return true;
}

bool RasterizesLikeAFill(const RegisterFile& regs) {
  // Alpha test of a constant colour passes or fails everywhere alike; alpha to coverage depends on the
  // sample count.
  if (regs.Get<reg::RB_COLORCONTROL>().alpha_to_mask_enable) {
    return false;
  }
  auto mode = regs.Get<reg::PA_SU_SC_MODE_CNTL>();
  if (mode.poly_offset_front_enable || mode.poly_offset_back_enable ||
      mode.poly_mode != xenos::PolygonModeEnable::kDisabled) {
    return false;
  }
  // Direct3D draws its clears as rectangle lists.
  return draw_util::IsPrimitivePolygonal(regs) ||
         regs.Get<reg::VGT_DRAW_INITIATOR>().prim_type == xenos::PrimitiveType::kRectangleList;
}

bool FitsAtTwiceTheSize(const RegisterFile& regs) {
  auto window_offset = regs.Get<reg::PA_SC_WINDOW_OFFSET>();
  return regs.Get<reg::RB_SURFACE_INFO>().surface_pitch <= kMsaaFillMaxPitchPixels &&
         uint32_t(std::abs(int32_t(window_offset.window_x_offset))) < kMsaaFillMaxWindowOffset &&
         uint32_t(std::abs(int32_t(window_offset.window_y_offset))) < kMsaaFillMaxWindowOffset;
}

// A 4x MSAA pixel covers a 2x2 block of samples, the same EDRAM a 1x draw at twice the size covers. A fill
// with a constant value writes the same bits to every sample either way, so it can run at 1x on the
// render target that already owns the EDRAM instead of moving the EDRAM to a 4x render target and back.
// Only Direct3D's embedded shaders without textures qualify (its clears), drawn without blending, alpha
// to coverage or polygon offset.
bool IsMsaaFillAt1xEligible(const RegisterFile& regs, const Shader* vertex_shader, const Shader* pixel_shader) {
  if (!g_vertex_shader_embedded) {
    return false;
  }
  xenos::EdramMode edram_mode = regs.Get<reg::RB_MODECONTROL>().edram_mode;
  bool depth_only = edram_mode == xenos::EdramMode::kDepthOnly;
  if ((edram_mode != xenos::EdramMode::kColorDepth && !depth_only) ||
      regs.Get<reg::RB_SURFACE_INFO>().msaa_samples != xenos::MsaaSamples::k4X) {
    return false;
  }
  if (!IsConstantFillShader(vertex_shader)) {
    return false;
  }
  // In kDepth mode the pixel shader does not run and no colour is written.
  if (depth_only) {
    return RasterizesLikeAFill(regs) && FitsAtTwiceTheSize(regs);
  }
  if (!g_pixel_shader_embedded) {
    return false;
  }
  if (pixel_shader &&
      (!IsConstantFillShader(pixel_shader) || pixel_shader->writes_depth() || pixel_shader->kills_pixels())) {
    return false;
  }
  return RasterizesLikeAFill(regs) && ColorWritesReplace(regs, pixel_shader) && FitsAtTwiceTheSize(regs);
}

uint32_t DoubledScissor(uint32_t value) { return std::min(value * 2, kScissorUnbounded); }

class MsaaFillAt1x {
 public:
  explicit MsaaFillAt1x(RegisterFile& regs) : regs_(regs) {}
  MsaaFillAt1x(const MsaaFillAt1x&) = delete;
  MsaaFillAt1x& operator=(const MsaaFillAt1x&) = delete;
  ~MsaaFillAt1x() { Restore(); }

  // samples: 1x or 2x. A 4x pixel is 2x2 samples, a 2x one 1x2 (one above the other), a 1x one a
  // single sample: at 2x only the width doubles.
  void Apply(xenos::MsaaSamples samples) {
    for (size_t i = 0; i < kRegisters.size(); ++i) {
      saved_[i] = regs_[kRegisters[i]];
    }
    applied_ = true;
    double_y_ = samples == xenos::MsaaSamples::k1X;
    DoubleSurface(samples);
    DoubleViewport();
    DoubleWindow();
  }

 private:
  static constexpr std::array<uint32_t, 11> kRegisters = {
      XE_GPU_REG_RB_SURFACE_INFO,      XE_GPU_REG_PA_CL_VTE_CNTL,         XE_GPU_REG_PA_CL_VPORT_XSCALE,
      XE_GPU_REG_PA_CL_VPORT_XOFFSET,  XE_GPU_REG_PA_CL_VPORT_YSCALE,     XE_GPU_REG_PA_CL_VPORT_YOFFSET,
      XE_GPU_REG_PA_SC_WINDOW_OFFSET,  XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL, XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR,
      XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL, XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR};

  void Restore() {
    if (!applied_) {
      return;
    }
    for (size_t i = 0; i < kRegisters.size(); ++i) {
      regs_[kRegisters[i]] = saved_[i];
    }
    applied_ = false;
  }

  void DoubleSurface(xenos::MsaaSamples samples) {
    auto surface_info = regs_.Get<reg::RB_SURFACE_INFO>();
    surface_info.surface_pitch = surface_info.surface_pitch * 2;
    surface_info.msaa_samples = samples;
    regs_[XE_GPU_REG_RB_SURFACE_INFO] = surface_info.value;
  }

  // Screen position u (4x pixels) to U (1x pixels): U = 2u for pixel centres at .5, U = 2u + 0.5 for
  // Direct3D's centres at .0 (a 4x pixel's edge u = p - 0.5 lands on the edge 2p - 0.5 of its 1x block).
  void DoubleViewport() {
    auto vte = regs_.Get<reg::PA_CL_VTE_CNTL>();
    float centre = regs_.Get<reg::PA_SU_VTX_CNTL>().pix_center == xenos::PixelCenter::kD3DZero ? 0.5f : 0.0f;
    DoubleAxis(vte.vport_x_scale_ena, vte.vport_x_offset_ena, XE_GPU_REG_PA_CL_VPORT_XSCALE,
               XE_GPU_REG_PA_CL_VPORT_XOFFSET, centre);
    if (double_y_) {
      DoubleAxis(vte.vport_y_scale_ena, vte.vport_y_offset_ena, XE_GPU_REG_PA_CL_VPORT_YSCALE,
                 XE_GPU_REG_PA_CL_VPORT_YOFFSET, centre);
    } else if (!vte.vport_y_scale_ena || !vte.vport_y_offset_ena) {
      // Turned on below for both axes: Y keeps its values.
      KeepAxis(vte.vport_y_scale_ena, vte.vport_y_offset_ena, XE_GPU_REG_PA_CL_VPORT_YSCALE,
               XE_GPU_REG_PA_CL_VPORT_YOFFSET);
    }
    vte.vport_x_scale_ena = 1;
    vte.vport_x_offset_ena = 1;
    vte.vport_y_scale_ena = 1;
    vte.vport_y_offset_ena = 1;
    regs_[XE_GPU_REG_PA_CL_VTE_CNTL] = vte.value;
  }

  void DoubleAxis(uint32_t scale_enabled, uint32_t offset_enabled, uint32_t scale_register,
                  uint32_t offset_register, float centre) {
    float scale = scale_enabled ? regs_.Get<float>(scale_register) : 1.0f;
    float offset = offset_enabled ? regs_.Get<float>(offset_register) : 0.0f;
    regs_[scale_register] = rex::memory::Reinterpret<uint32_t>(scale * 2.0f);
    regs_[offset_register] = rex::memory::Reinterpret<uint32_t>(offset * 2.0f + centre);
  }

  void KeepAxis(uint32_t scale_enabled, uint32_t offset_enabled, uint32_t scale_register,
                uint32_t offset_register) {
    float scale = scale_enabled ? regs_.Get<float>(scale_register) : 1.0f;
    float offset = offset_enabled ? regs_.Get<float>(offset_register) : 0.0f;
    regs_[scale_register] = rex::memory::Reinterpret<uint32_t>(scale);
    regs_[offset_register] = rex::memory::Reinterpret<uint32_t>(offset);
  }

  uint32_t Y(uint32_t value) const { return double_y_ ? DoubledScissor(value) : value; }

  void DoubleWindow() {
    auto window_offset = regs_.Get<reg::PA_SC_WINDOW_OFFSET>();
    window_offset.window_x_offset = window_offset.window_x_offset * 2;
    if (double_y_) window_offset.window_y_offset = window_offset.window_y_offset * 2;
    regs_[XE_GPU_REG_PA_SC_WINDOW_OFFSET] = window_offset.value;
    auto window_tl = regs_.Get<reg::PA_SC_WINDOW_SCISSOR_TL>();
    window_tl.tl_x = DoubledScissor(window_tl.tl_x);
    window_tl.tl_y = Y(window_tl.tl_y);
    regs_[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL] = window_tl.value;
    auto window_br = regs_.Get<reg::PA_SC_WINDOW_SCISSOR_BR>();
    window_br.br_x = DoubledScissor(window_br.br_x);
    window_br.br_y = Y(window_br.br_y);
    regs_[XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR] = window_br.value;
    auto screen_tl = regs_.Get<reg::PA_SC_SCREEN_SCISSOR_TL>();
    screen_tl.tl_x = int32_t(DoubledScissor(uint32_t(std::max(int32_t(screen_tl.tl_x), int32_t(0)))));
    screen_tl.tl_y = int32_t(Y(uint32_t(std::max(int32_t(screen_tl.tl_y), int32_t(0)))));
    regs_[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_TL] = screen_tl.value;
    auto screen_br = regs_.Get<reg::PA_SC_SCREEN_SCISSOR_BR>();
    screen_br.br_x = int32_t(DoubledScissor(uint32_t(std::max(int32_t(screen_br.br_x), int32_t(0)))));
    screen_br.br_y = int32_t(Y(uint32_t(std::max(int32_t(screen_br.br_y), int32_t(0)))));
    regs_[XE_GPU_REG_PA_SC_SCREEN_SCISSOR_BR] = screen_br.value;
  }

  RegisterFile& regs_;
  std::array<uint32_t, kRegisters.size()> saved_{};
  bool applied_ = false;
  bool double_y_ = true;
};

void ReportMsaaFillAt1x(xenos::MsaaSamples samples) {
  static uint64_t counts[2] = {};
  const uint32_t i = samples == xenos::MsaaSamples::k1X ? 0 : 1;
  const uint64_t n = counts[i]++;
  if (n == 0) {
    REXGPU_INFO("MSAAFILL1X {} 4x fills drawn at 1x, {} at 2x", counts[0], counts[1]);
  } else if ((n & 0x3FFF) == 0) {  // the running count: debug level, for performance work
    REXGPU_DEBUG("MSAAFILL1X {} 4x fills drawn at 1x, {} at 2x", counts[0], counts[1]);
  }
}

ReadbackResolveMode ParseReadbackResolveMode(std::string_view value) {
  if (value == "fast") {
    return ReadbackResolveMode::kFast;
  }
  if (value == "some") {
    return ReadbackResolveMode::kSome;
  }
  if (value == "full") {
    return ReadbackResolveMode::kFull;
  }
  return ReadbackResolveMode::kDisabled;
}

}  // namespace

CommandProcessor::CommandProcessor(GraphicsSystem* graphics_system,
                                   system::KernelState* kernel_state)
    : memory_(graphics_system->memory()),
      kernel_state_(kernel_state),
      graphics_system_(graphics_system),
      register_file_(graphics_system_->register_file()),
      worker_running_(true),
      write_ptr_index_event_(rex::thread::Event::CreateAutoResetEvent(false)),
      write_ptr_index_(0) {
  assert_not_null(write_ptr_index_event_);
}

CommandProcessor::~CommandProcessor() = default;

bool CommandProcessor::Initialize() {
  // Initialize the gamma ramps to their default (linear) values - taken from
  // what games set when starting with the sRGB (return value 1)
  // VdGetCurrentDisplayGamma.
  for (uint32_t i = 0; i < 256; ++i) {
    uint32_t value = i * 0x3FF / 0xFF;
    reg::DC_LUT_30_COLOR& gamma_ramp_entry = gamma_ramp_256_entry_table_[i];
    gamma_ramp_entry.color_10_blue = value;
    gamma_ramp_entry.color_10_green = value;
    gamma_ramp_entry.color_10_red = value;
  }
  for (uint32_t i = 0; i < 128; ++i) {
    reg::DC_LUT_PWL_DATA gamma_ramp_entry = {};
    gamma_ramp_entry.base = (i * 0xFFFF / 0x7F) & ~UINT32_C(0x3F);
    gamma_ramp_entry.delta = i < 0x7F ? 0x200 : 0;
    for (uint32_t j = 0; j < 3; ++j) {
      gamma_ramp_pwl_rgb_[i][j] = gamma_ramp_entry;
    }
  }

  worker_running_ = true;
  if (rex::thread::turns::On()) rex::thread::turns::ExpectHelper();
  worker_thread_ = system::object_ref<system::XHostThread>(
      new system::XHostThread(kernel_state_, 128 * 1024, 0, [this]() {
        WorkerThreadMain();
        return 0;
      }));
  worker_thread_->set_name("GPU Commands");
  worker_thread_->Create();

  return true;
}

void CommandProcessor::Shutdown() {
  worker_running_ = false;
  write_ptr_index_event_->Set();
  worker_thread_->Wait(0, 0, 0, nullptr);
  worker_thread_.reset();
}

void CommandProcessor::InitializeShaderStorage(const std::filesystem::path& cache_root,
                                               uint32_t title_id, bool blocking) {}

void CommandProcessor::CallInThread(std::function<void()> fn) {
  {
    std::lock_guard lock(pending_fns_mutex_);
    if (!pending_fns_.empty() || !system::XThread::IsInThread(worker_thread_.get())) {
      pending_fns_.push(std::move(fn));
      has_pending_fns_.store(true, std::memory_order_release);
      write_ptr_index_event_->Set();
      return;
    }
  }
  fn();
}

void CommandProcessor::ClearCaches() {}

void CommandProcessor::InvalidateGpuMemory() {}

ReadbackResolveMode CommandProcessor::GetReadbackResolveMode(
    bool legacy_readback_resolve_enabled) const {
  ReadbackResolveMode shared_mode = ParseReadbackResolveMode(REXCVAR_GET(readback_resolve));
  bool shared_mode_overrides_legacy = shared_mode != ReadbackResolveMode::kDisabled ||
                                      rex::cvar::HasNonDefaultValue("readback_resolve");
  if (shared_mode_overrides_legacy) {
    return shared_mode;
  }
  return legacy_readback_resolve_enabled ? ReadbackResolveMode::kFast
                                         : ReadbackResolveMode::kDisabled;
}

bool CommandProcessor::IsResolveReadbackWanted(uint32_t written_address, uint32_t written_length) {
  if (REXCVAR_GET(readback_resolve_log)) {
    static std::mutex logged_mutex;
    static std::unordered_set<uint64_t> logged;
    std::lock_guard lock(logged_mutex);
    if (logged.insert((uint64_t(written_address) << 32) | written_length).second) {
      const auto info = register_file_->Get<reg::RB_COPY_DEST_INFO>();
      REXGPU_INFO("Resolve readback: address {:#010x}, {} bytes, format {}", written_address,
                  written_length, uint32_t(info.copy_dest_format));
    }
  }
  if (const uint32_t max_size = REXCVAR_GET(readback_resolve_max_size);
      max_size && written_length > max_size) {
    return false;
  }
  const std::string& list = REXCVAR_GET(readback_resolve_addresses);
  if (list.empty()) return true;
  for (size_t start = 0; start < list.size();) {
    size_t end = list.find(',', start);
    if (end == std::string::npos) end = list.size();
    const std::string one = list.substr(start, end - start);
    if (!one.empty() && std::strtoul(one.c_str(), nullptr, 16) == written_address) return true;
    start = end + 1;
  }
  return false;
}

bool CommandProcessor::IsReadbackMemexportEnabled(bool legacy_backend_flag) const {
  if (legacy_readback_memexport_cvar_name_ &&
      rex::cvar::HasNonDefaultValue(legacy_readback_memexport_cvar_name_)) {
    return legacy_backend_flag;
  }
  return REXCVAR_GET(readback_memexport);
}

// How many guest frames a noted resolve counts as fresh for ReadBackResolvedMemory.
constexpr uint64_t kResolvedRangeFrames = 120;

void CommandProcessor::NoteResolvedRange(uint32_t address, uint32_t length,
                                         uint32_t bits_per_pixel, bool scaled) {
  if (!length) {
    return;
  }
  const uint64_t frame = guest_frame_count_.load(std::memory_order_relaxed);
  // Older resolves that this one covers whole, or that are too old, are no use any more.
  std::erase_if(resolved_ranges_, [&](const ResolvedRange& r) {
    return (r.start >= address && r.start + r.length <= address + length) ||
           frame - r.frame > kResolvedRangeFrames;
  });
  if (resolved_ranges_.size() >= 256) {
    resolved_ranges_.erase(resolved_ranges_.begin());
  }
  resolved_ranges_.push_back({address, length, bits_per_pixel, frame, scaled});
}

bool CommandProcessor::ReadBackNotedResolves(uint32_t address, uint32_t length) {
  const uint64_t frame = guest_frame_count_.load(std::memory_order_relaxed);
  bool any = false;
  // Oldest first, each copied the way it was laid out and only its part inside the range: where
  // resolves overlap, the newest one's bytes end up in guest memory, as on the console.
  for (const ResolvedRange& r : resolved_ranges_) {
    if (r.start >= address + length || r.start + r.length <= address ||
        frame - r.frame > kResolvedRangeFrames) {
      continue;
    }
    if (ReadBackResolvedRange(r.start, r.length, r.bits_per_pixel, r.scaled, address,
                              address + length)) {
      any = true;
    }
  }
  return any;
}

bool CommandProcessor::ReadBackResolvedMemory(uint32_t physical_address, uint32_t length,
                                              uint32_t timeout_ms) {
  if (!length || !worker_running_) {
    return false;
  }
  if (system::XThread::IsInThread(worker_thread_.get())) {
    return ReadBackNotedResolves(physical_address, length);
  }
  // Guest threads in turn: first what the guest gave the GPU before this read, all of it.
  if (rex::thread::turns::On()) rex::thread::turns::DrainGpu();
  std::unique_lock<std::mutex> lock(readback_request_mutex_);
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
  // One request at a time.
  if (!readback_request_cv_.wait_until(lock, deadline, [this] { return !readback_request_; })) {
    return false;
  }
  ReadBackRequest request;
  request.address = physical_address;
  request.length = length;
  readback_request_ = &request;
  readback_request_pending_.store(true, std::memory_order_release);
  write_ptr_index_event_->Set();
  if (!readback_request_cv_.wait_until(lock, deadline, [&request] { return request.taken; })) {
    // Not picked up in time (the command processor is busy, or waits for this very thread):
    // give up rather than hang; the caller reads what the CPU has.
    readback_request_ = nullptr;
    readback_request_pending_.store(false, std::memory_order_release);
    readback_request_cv_.notify_all();
    REXGPU_WARN("Resolve read back of {:#010x} ({} bytes) not served within {} ms",
                physical_address, length, timeout_ms);
    return false;
  }
  // Taken: the copy itself is short, and the request lives on this stack until it is done.
  readback_request_cv_.wait(lock, [&request] { return request.done; });
  return request.result;
}

void CommandProcessor::ServeReadBackRequest() {
  ReadBackRequest* request;
  {
    std::lock_guard<std::mutex> lock(readback_request_mutex_);
    request = readback_request_;
    readback_request_ = nullptr;
    readback_request_pending_.store(false, std::memory_order_release);
    if (!request) {
      return;
    }
    request->taken = true;
  }
  readback_request_cv_.notify_all();
  const bool result = ReadBackNotedResolves(request->address, request->length);
  {
    std::lock_guard<std::mutex> lock(readback_request_mutex_);
    request->result = result;
    request->done = true;
  }
  readback_request_cv_.notify_all();
}

void CommandProcessor::SetDesiredSwapPostEffect(SwapPostEffect swap_post_effect) {
  if (swap_post_effect_desired_ == swap_post_effect) {
    return;
  }
  swap_post_effect_desired_ = swap_post_effect;
  CallInThread([this, swap_post_effect]() { swap_post_effect_actual_ = swap_post_effect; });
}

namespace {

// Adds the time from Start to its destruction to `ns`, and one to `count`.
class GuestWaitTimer {
 public:
  GuestWaitTimer(uint64_t& ns, uint64_t& count) : ns_(ns), count_(count) {}
  ~GuestWaitTimer() {
    if (start_) {
      ns_ += uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(
                          std::chrono::steady_clock::now() - *start_)
                          .count());
      ++count_;
    }
  }
  GuestWaitTimer(const GuestWaitTimer&) = delete;
  GuestWaitTimer& operator=(const GuestWaitTimer&) = delete;

  // Does nothing if it is running already.
  void Start() {
    if (!start_) {
      start_ = std::chrono::steady_clock::now();
    }
  }

 private:
  uint64_t& ns_;
  uint64_t& count_;
  std::optional<std::chrono::steady_clock::time_point> start_;
};

}  // namespace

void CommandProcessor::GiveToGuest(const GuestEffect& effect) {
  if (rex::thread::turns::On() && rex::thread::turns::GpuBeside()) {
    guest_effects_.push_back(effect);
  } else {
    MakeGuestEffect(effect);
  }
}

void CommandProcessor::MakeGuestEffect(const GuestEffect& effect) {
  switch (effect.kind) {
    case GuestEffect::Kind::kStore:
      memory::store(memory_->TranslatePhysical(effect.address), effect.value);
      break;
    case GuestEffect::Kind::kStoreCounter:
      memory::store(memory_->TranslatePhysical(effect.address),
                    GpuSwap(counter_, static_cast<xenos::Endian>(effect.value)));
      break;
    case GuestEffect::Kind::kExtents: {
      // Let us hope we can fake this.
      // This callback tells the driver the xy coordinates affected by a previous
      // drawcall.
      // https://www.google.com/patents/US20060055701
      uint16_t extents[] = {
          0 >> 3,                                    // min x
          xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max x
          0 >> 3,                                    // min y
          xenos::kTexture2DCubeMaxWidthHeight >> 3,  // max y
          0,                                         // min z
          1,                                         // max z
      };
      memory::copy_and_swap_16_unaligned(memory_->TranslatePhysical(effect.address), extents,
                                         rex::countof(extents));
      break;
    }
    case GuestEffect::Kind::kSampleCounts: {
      const uint32_t kQueryFinished = rex::byte_swap(0xFFFFFEED);
      auto* pSampleCounts = memory_->TranslatePhysical<xe_gpu_depth_sample_counts*>(effect.address);
      if (!pSampleCounts) {
        break;
      }
      // 0xFFFFFEED is written to this two locations by D3D only on D3DISSUE_END
      // and used to detect a finished query.
      bool is_end_via_z_pass =
          pSampleCounts->ZPass_A == kQueryFinished || pSampleCounts->ZPass_B == kQueryFinished;
      // Older versions of D3D also checks for ZFail (4D5307D5).
      bool is_end_via_z_fail =
          pSampleCounts->ZFail_A == kQueryFinished || pSampleCounts->ZFail_B == kQueryFinished;
      std::memset(pSampleCounts, 0, sizeof(xe_gpu_depth_sample_counts));
      if (is_end_via_z_pass || is_end_via_z_fail) {
        pSampleCounts->ZPass_A = effect.value;
        pSampleCounts->Total_A = effect.value;
      }
      break;
    }
    case GuestEffect::Kind::kInterrupt:
      if (graphics_system_) {
        graphics_system_->DispatchInterruptCallback(1, effect.address);
      }
      break;
  }
}

void CommandProcessor::HandOutGuestEffects() {
  // By number and as a copy: an interrupt's guest code may add to the list.
  for (size_t i = 0; i < guest_effects_.size(); ++i) {
    const GuestEffect effect = guest_effects_[i];
    MakeGuestEffect(effect);
  }
  guest_effects_.clear();
}

void CommandProcessor::GiveReadPointerAtWait() {
  // Otherwise it is only written once all that was submitted when a round began is worked off. How much that is depends
  // on how fast this thread was, so a wait packet in between left the game with another read pointer on another PC.
  if (read_ptr_writeback_ptr_) {
    GiveToGuest({GuestEffect::Kind::kStore, read_ptr_writeback_ptr_, rex::byte_swap(primary_packet_index_)});
  }
}

uint32_t CommandProcessor::LoadWithGuestEffects(uint32_t address) {
  for (auto effect = guest_effects_.rbegin(); effect != guest_effects_.rend(); ++effect) {
    if (effect->address != address) {
      continue;
    }
    if (effect->kind == GuestEffect::Kind::kStore) {
      return effect->value;
    }
    if (effect->kind == GuestEffect::Kind::kStoreCounter) {
      return GpuSwap(counter_, static_cast<xenos::Endian>(effect->value));
    }
  }
  return *reinterpret_cast<volatile uint32_t*>(memory_->TranslatePhysical(address));
}

void CommandProcessor::WorkerThreadMain() {
  namespace turns = rex::thread::turns;
  if (!SetupContext()) {
    system::NoteGpuFailed(system::GpuFailure::kStart, "its command processor could not be set up");
    rex::FatalError("Unable to setup command processor internal state");
    return;
  }
  // Only now: the guest's threads wait for it, and what the renderer can do (ActiveEdramLayout) is known. Before, a slow
  // start of the graphics card let a game lay out its picture for the smaller EDRAM on one of two linked PCs.
  if (turns::On()) turns::GpuAttach();

  while (worker_running_) {
    while (has_pending_fns_.load(std::memory_order_acquire)) {
      std::function<void()> fn;
      {
        std::lock_guard lock(pending_fns_mutex_);
        fn = std::move(pending_fns_.front());
        pending_fns_.pop();
        has_pending_fns_.store(!pending_fns_.empty(), std::memory_order_release);
      }
      fn();
    }
    if (HasReadBackRequest()) {
      ServeReadBackRequest();
    }

    // Guest threads in turn: how much of the guest's work this round knows of. Read before the
    // write pointer, so work that comes in between is only counted as not done yet.
    uint64_t turns_seen = turns::On() ? turns::GpuSeen() : 0;
    uint32_t write_ptr_index = write_ptr_index_.load();
    if (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index) {
      SCOPE_profile_cpu_i("gpu", "rex::graphics::CommandProcessor::Stall");
      GuestWaitTimer wait_timer(guest_waits_.ring_ns, guest_waits_.ring_count);
      if (measure_guest_waits_) {
        wait_timer.Start();
      }
      PrepareForWait();
      // Commands, host callbacks, readback and shutdown each signal the event.
      // Keep the Windows alertable wait. This host worker can use a plain
      // wait on POSIX, where alertable waits poll for guest APCs.
      // A replacement ring can publish the same index as the old ring's read
      // pointer. Service its generation even if both work signals coalesce.
      while (worker_running_ && !has_pending_fns_.load(std::memory_order_acquire) &&
             !HasReadBackRequest() && ring_generation_.load() == ring_generation_seen_ &&
             (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index)) {
        if (turns::On() && turns::GpuBeside()) {
          // Everything is worked off. The guest hears of it when it waits; more work may come before.
          if (turns::GpuMayHandOut(turns_seen)) {
            HandOutGuestEffects();
            turns::GpuDone(turns_seen);
            rex::thread::Wait(write_ptr_index_event_.get(), REX_PLATFORM_WIN32);
          }
        } else {
          if (turns::On()) turns::GpuDone(turns_seen);
          rex::thread::Wait(write_ptr_index_event_.get(), REX_PLATFORM_WIN32);
        }
        if (turns::On()) turns_seen = turns::GpuSeen();
        write_ptr_index = write_ptr_index_.load();
      }
      ReturnFromWait();
      if (!worker_running_ || has_pending_fns_.load(std::memory_order_acquire) ||
          HasReadBackRequest()) {
        continue;
      }
    }
    // The game set up a new ring (InitializeRingBuffer): it starts at its beginning, and only the
    // write pointers the game wrote since then belong to it.
    if (const uint32_t generation = ring_generation_.load(); generation != ring_generation_seen_) {
      ring_generation_seen_ = generation;
      read_ptr_index_ = 0;
      write_ptr_index = write_ptr_index_.load();
      if (write_ptr_index == 0xBAADF00D || read_ptr_index_ == write_ptr_index) {
        continue;
      }
    }
    assert_true(read_ptr_index_ != write_ptr_index);

    if (turns::On()) turns::GpuBegin();

    // Execute. Note that we handle wraparound transparently.
    read_ptr_index_ = ExecutePrimaryBuffer(read_ptr_index_, write_ptr_index);

    // TODO(benvanik): use reader->Read_update_freq_ and only issue after moving
    //     that many indices.
    if (read_ptr_writeback_ptr_) {
      GiveToGuest({GuestEffect::Kind::kStore, read_ptr_writeback_ptr_, rex::byte_swap(read_ptr_index_)});
    }

    // FIXME: We're supposed to process the WAIT_UNTIL register at this point,
    // but no games seem to actually use it.
  }

  ShutdownContext();
}

void CommandProcessor::Pause() {
  if (paused_) {
    return;
  }
  paused_ = true;

  thread::Fence fence;
  CallInThread([&fence]() {
    fence.Signal();
    thread::Thread::GetCurrentThread()->Suspend();
  });

  fence.Wait();
}

void CommandProcessor::Resume() {
  if (!paused_) {
    return;
  }
  paused_ = false;

  worker_thread_->thread()->Resume();
}

bool CommandProcessor::Save(::rex::stream::ByteStream* stream) {
  assert_true(paused_);

  stream->Write<uint32_t>(primary_buffer_ptr_);
  stream->Write<uint32_t>(primary_buffer_size_);
  stream->Write<uint32_t>(read_ptr_index_);
  stream->Write<uint32_t>(read_ptr_update_freq_);
  stream->Write<uint32_t>(read_ptr_writeback_ptr_);
  stream->Write<uint32_t>(write_ptr_index_.load());

  return true;
}

bool CommandProcessor::Restore(::rex::stream::ByteStream* stream) {
  assert_true(paused_);

  primary_buffer_ptr_ = stream->Read<uint32_t>();
  primary_buffer_size_ = stream->Read<uint32_t>();
  read_ptr_index_ = stream->Read<uint32_t>();
  read_ptr_update_freq_ = stream->Read<uint32_t>();
  read_ptr_writeback_ptr_ = stream->Read<uint32_t>();
  write_ptr_index_.store(stream->Read<uint32_t>());

  return true;
}

bool CommandProcessor::SetupContext() {
  return true;
}

void CommandProcessor::ShutdownContext() {}

void CommandProcessor::InitializeRingBuffer(uint32_t ptr, uint32_t size_log2) {
  primary_buffer_ptr_ = ptr;
  primary_buffer_size_ = uint32_t(1) << (size_log2 + 3);
  // A new ring holds no commands until the game writes its first write pointer. Games that set up
  // the ring again (Skylanders: Spyro's Adventure, when it recreates its device) leave the previous
  // ring's write pointer in place; taken for the new ring, it ran whatever that buffer held, and
  // the game's first real write pointer, below it, read as a wrap through the whole ring into
  // memory the game never wrote (a 0x0BADF00D guard, "ExecutePacketType0 overflow"), losing that
  // batch and the fence in it: the game then waited for the GPU forever. The worker thread resets
  // its read pointer to 0 when it sees the new generation (it owns that pointer).
  write_ptr_index_ = 0xBAADF00D;
  ring_generation_.fetch_add(1);
  if (rex::thread::turns::On()) rex::thread::turns::GpuSubmitted();
  write_ptr_index_event_->Set();
}

void CommandProcessor::EnableReadPointerWriteBack(uint32_t ptr, uint32_t block_size_log2) {
  // CP_RB_RPTR_ADDR Ring Buffer Read Pointer Address 0x70C
  // ptr = RB_RPTR_ADDR, pointer to write back the address to.
  read_ptr_writeback_ptr_ = ptr;
  // CP_RB_CNTL Ring Buffer Control 0x704
  // block_size = RB_BLKSZ, log2 of number of quadwords read between updates of
  //              the read pointer.
  read_ptr_update_freq_ = uint32_t(1) << block_size_log2 >> 2;
}

void CommandProcessor::UpdateWritePointer(uint32_t value) {
  if (rex::thread::turns::On()) rex::thread::turns::InOrder(rex::thread::turns::kSiteGpu);
  write_ptr_index_ = value;
  if (rex::thread::turns::On()) rex::thread::turns::GpuSubmitted();
  write_ptr_index_event_->Set();
}

uint32_t CommandProcessor::ReadRegisterValue(uint32_t index) const {
  if (index < RegisterFile::kRegisterCount) {
    return register_file_->values[index];
  }
  auto it = extended_register_values_.find(index);
  return it != extended_register_values_.end() ? it->second : 0;
}

void CommandProcessor::WriteRegister(uint32_t index, uint32_t value) {
  RegisterFile& regs = *register_file_;
  if (index >= RegisterFile::kRegisterCount) {
    auto [it, inserted] = extended_register_values_.insert_or_assign(index, value);
    (void)it;
    if (inserted) {
      REXGPU_WARN(
          "CommandProcessor::WriteRegister index out of bounds: {} (stored as extended register)",
          index);
    }
    return;
  }

  // Volatile for the WAIT_REG_MEM loop.
  const_cast<volatile uint32_t&>(regs.values[index]) = value;
  // GetRegisterInfo is a switch over every known register; ask it only when its debug line would
  // be written. Run for every register write, it was about a fifth of the command processor's time.
  if (log_unknown_register_writes_ && !regs.GetRegisterInfo(index)) {
    REXGPU_DEBUG("GPU: Write to unknown register ({:04X} = {:08X})", index, value);
  }

  // Scratch register writeback.
  if (index >= XE_GPU_REG_SCRATCH_REG0 && index <= XE_GPU_REG_SCRATCH_REG7) {
    uint32_t scratch_reg = index - XE_GPU_REG_SCRATCH_REG0;
    if ((1 << scratch_reg) & regs.values[XE_GPU_REG_SCRATCH_UMSK]) {
      // Enabled - write to address.
      uint32_t scratch_addr = regs.values[XE_GPU_REG_SCRATCH_ADDR];
      uint32_t mem_addr = scratch_addr + (scratch_reg * 4);
      GiveToGuest({GuestEffect::Kind::kStore, mem_addr, rex::byte_swap(value)});
    }
  } else {
    switch (index) {
      // If this is a COHER register, set the dirty flag.
      // This will block the command processor the next time it WAIT_REG_MEMs
      // and allow us to synchronize the memory.
      case XE_GPU_REG_COHER_STATUS_HOST: {
        const_cast<volatile uint32_t&>(regs.values[index]) |= UINT32_C(0x80000000);
      } break;

      case XE_GPU_REG_DC_LUT_RW_INDEX: {
        // Reset the sequential read / write component index (see the M56
        // DC_LUT_SEQ_COLOR documentation).
        gamma_ramp_rw_component_ = 0;
      } break;

      case XE_GPU_REG_DC_LUT_SEQ_COLOR: {
        // Should be in the 256-entry table writing mode.
        assert_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        // DC_LUT_SEQ_COLOR is in the red, green, blue order, but the write
        // enable mask is blue, green, red.
        bool write_gamma_ramp_component = (regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] &
                                           (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          // Bits 0:5 are hardwired to zero.
          uint32_t gamma_ramp_seq_color = regs.Get<reg::DC_LUT_SEQ_COLOR>().seq_color >> 6;
          switch (gamma_ramp_rw_component_) {
            case 0:
              gamma_ramp_entry.color_10_red = gamma_ramp_seq_color;
              break;
            case 1:
              gamma_ramp_entry.color_10_green = gamma_ramp_seq_color;
              break;
            case 2:
              gamma_ramp_entry.color_10_blue = gamma_ramp_seq_color;
              break;
          }
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          ++new_gamma_ramp_rw_index.rw_index;
          WriteRegister(XE_GPU_REG_DC_LUT_RW_INDEX,
                        rex::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;

      case XE_GPU_REG_DC_LUT_PWL_DATA: {
        // Should be in the PWL writing mode.
        assert_not_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        // Bit 7 of the index is ignored for PWL.
        uint32_t gamma_ramp_rw_index_pwl = gamma_ramp_rw_index.rw_index & 0x7F;
        // DC_LUT_PWL_DATA is likely in the red, green, blue order because
        // DC_LUT_SEQ_COLOR is, but the write enable mask is blue, green, red.
        bool write_gamma_ramp_component = (regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] &
                                           (UINT32_C(1) << (2 - gamma_ramp_rw_component_))) != 0;
        if (write_gamma_ramp_component) {
          reg::DC_LUT_PWL_DATA& gamma_ramp_entry =
              gamma_ramp_pwl_rgb_[gamma_ramp_rw_index_pwl][gamma_ramp_rw_component_];
          auto gamma_ramp_value = regs.Get<reg::DC_LUT_PWL_DATA>();
          // Bits 0:5 are hardwired to zero.
          gamma_ramp_entry.base = gamma_ramp_value.base & ~UINT32_C(0x3F);
          gamma_ramp_entry.delta = gamma_ramp_value.delta & ~UINT32_C(0x3F);
        }
        if (++gamma_ramp_rw_component_ >= 3) {
          gamma_ramp_rw_component_ = 0;
          reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
          // TODO(Triang3l): Should this increase beyond 7 bits for PWL?
          // Direct3D 9 explicitly sets rw_index to 0x80 after writing the last
          // PWL entry. However, the DC_LUT_RW_INDEX documentation says that for
          // PWL, the bit 7 is ignored.
          new_gamma_ramp_rw_index.rw_index = (gamma_ramp_rw_index.rw_index & ~UINT32_C(0x7F)) |
                                             ((gamma_ramp_rw_index_pwl + 1) & 0x7F);
          WriteRegister(XE_GPU_REG_DC_LUT_RW_INDEX,
                        rex::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        }
        if (write_gamma_ramp_component) {
          OnGammaRampPWLValueWritten();
        }
      } break;

      case XE_GPU_REG_DC_LUT_30_COLOR: {
        // Should be in the 256-entry table writing mode.
        assert_zero(regs[XE_GPU_REG_DC_LUT_RW_MODE] & 0b1);
        auto gamma_ramp_rw_index = regs.Get<reg::DC_LUT_RW_INDEX>();
        uint32_t gamma_ramp_write_enable_mask = regs[XE_GPU_REG_DC_LUT_WRITE_EN_MASK] & 0b111;
        if (gamma_ramp_write_enable_mask) {
          reg::DC_LUT_30_COLOR& gamma_ramp_entry =
              gamma_ramp_256_entry_table_[gamma_ramp_rw_index.rw_index];
          auto gamma_ramp_value = regs.Get<reg::DC_LUT_30_COLOR>();
          if (gamma_ramp_write_enable_mask & 0b001) {
            gamma_ramp_entry.color_10_blue = gamma_ramp_value.color_10_blue;
          }
          if (gamma_ramp_write_enable_mask & 0b010) {
            gamma_ramp_entry.color_10_green = gamma_ramp_value.color_10_green;
          }
          if (gamma_ramp_write_enable_mask & 0b100) {
            gamma_ramp_entry.color_10_red = gamma_ramp_value.color_10_red;
          }
        }
        // TODO(Triang3l): Should this reset the component write index? If this
        // increase is assumed to behave like a full DC_LUT_RW_INDEX write, it
        // probably should. Currently this also calls WriteRegister for
        // DC_LUT_RW_INDEX, which resets gamma_ramp_rw_component_ as well.
        gamma_ramp_rw_component_ = 0;
        reg::DC_LUT_RW_INDEX new_gamma_ramp_rw_index = gamma_ramp_rw_index;
        ++new_gamma_ramp_rw_index.rw_index;
        WriteRegister(XE_GPU_REG_DC_LUT_RW_INDEX,
                      rex::memory::Reinterpret<uint32_t>(new_gamma_ramp_rw_index));
        if (gamma_ramp_write_enable_mask) {
          OnGammaRamp256EntryTableValueWritten();
        }
      } break;
    }
  }
}

void CommandProcessor::WriteRegistersFromMem(uint32_t start_index, uint32_t* base,
                                             uint32_t num_registers) {
  for (uint32_t i = 0; i < num_registers; ++i) {
    uint32_t data = memory::load_and_swap<uint32_t>(base + i);
    WriteRegister(start_index + i, data);
  }
}

void CommandProcessor::WriteRegisterRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                                  uint32_t num_registers) {
  if (!num_registers) {
    return;
  }
  memory::RingBuffer::ReadRange range =
      ring->BeginRead(size_t(num_registers) * sizeof(uint32_t));
  if (range.first_length != 0) [[likely]] {
    uint32_t first_count = uint32_t(range.first_length / sizeof(uint32_t));
    WriteRegistersFromMem(base, reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(range.first)),
                          first_count);
    base += first_count;
  }
  if (range.second_length != 0) [[unlikely]] {
    WriteRegistersFromMem(base, reinterpret_cast<uint32_t*>(const_cast<uint8_t*>(range.second)),
                          uint32_t(range.second_length / sizeof(uint32_t)));
  }
  ring->EndRead(range);
}

void CommandProcessor::WriteALURangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                             uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4000, num_registers);
}

void CommandProcessor::WriteFetchRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                               uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4800, num_registers);
}

void CommandProcessor::WriteBoolRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                              uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4900, num_registers);
}

void CommandProcessor::WriteLoopRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                              uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x4908, num_registers);
}

void CommandProcessor::WriteREGISTERSRangeFromRing(memory::RingBuffer* ring, uint32_t base,
                                                   uint32_t num_registers) {
  WriteRegisterRangeFromRing(ring, base + 0x2000, num_registers);
}

void CommandProcessor::WriteALURangeFromMem(uint32_t start_index, uint32_t* base,
                                            uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4000, base, num_registers);
}

void CommandProcessor::WriteFetchRangeFromMem(uint32_t start_index, uint32_t* base,
                                              uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4800, base, num_registers);
}

void CommandProcessor::WriteBoolRangeFromMem(uint32_t start_index, uint32_t* base,
                                             uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4900, base, num_registers);
}

void CommandProcessor::WriteLoopRangeFromMem(uint32_t start_index, uint32_t* base,
                                             uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x4908, base, num_registers);
}

void CommandProcessor::WriteREGISTERSRangeFromMem(uint32_t start_index, uint32_t* base,
                                                  uint32_t num_registers) {
  WriteRegistersFromMem(start_index + 0x2000, base, num_registers);
}

void CommandProcessor::MakeCoherent() {
  SCOPE_profile_cpu_f("gpu");

  // Status host often has 0x01000000 or 0x03000000.
  // This is likely toggling VC (vertex cache) or TC (texture cache).
  // Or, it also has a direction in here maybe - there is probably
  // some way to check for dest coherency (what all the COHER_DEST_BASE_*
  // registers are for).
  // Best docs I've found on this are here:
  // https://web.archive.org/web/20160711162346/https://amd-dev.wpengine.netdna-cdn.com/wordpress/media/2013/10/R6xx_R7xx_3D.pdf
  // https://cgit.freedesktop.org/xorg/driver/xf86-video-radeonhd/tree/src/r6xx_accel.c?id=3f8b6eccd9dba116cc4801e7f80ce21a879c67d2#n454

  // Volatile because this may be called from the WAIT_REG_MEM loop.
  volatile uint32_t* regs_volatile = register_file_->values;
  auto status_host = rex::memory::Reinterpret<reg::COHER_STATUS_HOST>(
      uint32_t(regs_volatile[XE_GPU_REG_COHER_STATUS_HOST]));
  uint32_t base_host = regs_volatile[XE_GPU_REG_COHER_BASE_HOST];
  uint32_t size_host = regs_volatile[XE_GPU_REG_COHER_SIZE_HOST];

  if (!status_host.status) {
    return;
  }

  const char* action = "N/A";
  if (status_host.vc_action_ena && status_host.tc_action_ena) {
    action = "VC | TC";
  } else if (status_host.tc_action_ena) {
    action = "TC";
  } else if (status_host.vc_action_ena) {
    action = "VC";
  }

  // TODO(benvanik): notify resource cache of base->size and type.
  REXGPU_TRACE("Make {:08X} -> {:08X} ({}b) coherent, action = {}", base_host,
               base_host + size_host, size_host, action);

  // Mark coherent.
  regs_volatile[XE_GPU_REG_COHER_STATUS_HOST] = 0;
}

void CommandProcessor::PrepareForWait() {}

void CommandProcessor::ReturnFromWait() {}

uint32_t CommandProcessor::ExecutePrimaryBuffer(uint32_t read_index, uint32_t write_index) {
  SCOPE_profile_cpu_f("gpu");

  // For WriteRegister, here rather than on every register write.
  {
    auto* gpu_log = ::rex::GetLoggerRaw(::rex::log::gpu());
    log_unknown_register_writes_ = gpu_log && gpu_log->should_log(spdlog::level::debug);
  }

  // Execute commands!
  memory::RingBuffer reader(memory_->TranslatePhysical(primary_buffer_ptr_), primary_buffer_size_);
  reader.set_read_offset(read_index * sizeof(uint32_t));
  reader.set_write_offset(write_index * sizeof(uint32_t));
  do {
    primary_packet_index_ = uint32_t(reader.read_offset() / sizeof(uint32_t));
    if (!ExecutePacket(&reader)) {
      if (!worker_running_) {
        // A wait packet stopped because the worker is shutting down: not a bad packet.
        break;
      }
      // This probably should be fatal - but we're going to continue anyways.
      REXGPU_ERROR("**** PRIMARY RINGBUFFER: Failed to execute packet.");
      assert_always();
      break;
    }
  } while (reader.read_count());

  OnPrimaryBufferEnd();

  return write_index;
}

bool CommandProcessor::ExecuteIndirectBuffer(uint32_t ptr, uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // Execute commands!
  memory::RingBuffer reader(memory_->TranslatePhysical(ptr), count * sizeof(uint32_t));
  reader.set_write_offset(count * sizeof(uint32_t));
  do {
    if (!ExecutePacket(&reader)) {
      if (!worker_running_) {
        // A wait packet stopped because the worker is shutting down: not a bad packet, but the
        // primary ring must stop too.
        return false;
      }
      // Return up a level if we encounter a bad packet.
      REXGPU_ERROR("**** INDIRECT RINGBUFFER: Failed to execute packet.");
      assert_always();
      break;
    }
  } while (reader.read_count());
  return true;
}

void CommandProcessor::ExecutePacket(uint32_t ptr, uint32_t count) {
  // Execute commands!
  memory::RingBuffer reader(memory_->TranslatePhysical(ptr), count * sizeof(uint32_t));
  reader.set_write_offset(count * sizeof(uint32_t));
  do {
    if (!ExecutePacket(&reader)) {
      if (!worker_running_) {
        // A wait packet stopped because the worker is shutting down: not a bad packet.
        break;
      }
      REXGPU_ERROR("**** ExecutePacket: Failed to execute packet.");
      assert_always();
      break;
    }
  } while (reader.read_count());
}

bool CommandProcessor::ExecutePacket(memory::RingBuffer* reader) {
  const uint32_t packet = reader->ReadAndSwap<uint32_t>();
  const uint32_t packet_type = packet >> 30;
  if (packet == 0) {
    return true;
  }

  if (packet == 0xCDCDCDCD) {
    REXGPU_WARN("GPU packet is CDCDCDCD - probably read uninitialized memory!");
  }

  switch (packet_type) {
    case 0x00:
      return ExecutePacketType0(reader, packet);
    case 0x01:
      return ExecutePacketType1(reader, packet);
    case 0x02:
      return ExecutePacketType2(reader, packet);
    case 0x03:
      return ExecutePacketType3(reader, packet);
    default:
      assert_unhandled_case(packet_type);
      return false;
  }
}

bool CommandProcessor::ExecutePacketType0(memory::RingBuffer* reader, uint32_t packet) {
  // Type-0 packet.
  // Write count registers in sequence to the registers starting at
  // (base_index << 2).

  uint32_t count = ((packet >> 16) & 0x3FFF) + 1;
  if (reader->read_count() < count * sizeof(uint32_t)) {
    REXGPU_ERROR("ExecutePacketType0 overflow (read count {:08X}, packet count {:08X})",
                 reader->read_count(), count * sizeof(uint32_t));
    return false;
  }

  uint32_t base_index = (packet & 0x7FFF);
  uint32_t write_one_reg = (packet >> 15) & 0x1;
  if (!write_one_reg) {
    // Consecutive registers: through WriteRegistersFromMem, which the backends copy at once when
    // the range is all shader constants (and write one by one otherwise, as below).
    WriteRegisterRangeFromRing(reader, base_index, count);
    return true;
  }
  for (uint32_t m = 0; m < count; m++) {
    WriteRegister(base_index, reader->ReadAndSwap<uint32_t>());
  }

  return true;
}

bool CommandProcessor::ExecutePacketType1(memory::RingBuffer* reader, uint32_t packet) {
  // Type-1 packet.
  // Contains two registers of data. Type-0 should be more common.
  uint32_t reg_index_1 = packet & 0x7FF;
  uint32_t reg_index_2 = (packet >> 11) & 0x7FF;
  uint32_t reg_data_1 = reader->ReadAndSwap<uint32_t>();
  uint32_t reg_data_2 = reader->ReadAndSwap<uint32_t>();
  WriteRegister(reg_index_1, reg_data_1);
  WriteRegister(reg_index_2, reg_data_2);
  return true;
}

bool CommandProcessor::ExecutePacketType2(memory::RingBuffer* reader, uint32_t packet) {
  // Type-2 packet.
  // No-op. Do nothing.
  return true;
}

bool CommandProcessor::ExecutePacketType3(memory::RingBuffer* reader, uint32_t packet) {
  // Type-3 packet.
  uint32_t opcode = (packet >> 8) & 0x7F;
  uint32_t count = ((packet >> 16) & 0x3FFF) + 1;
  auto data_start_offset = reader->read_offset();

  if (reader->read_count() < count * sizeof(uint32_t)) {
    REXGPU_ERROR("ExecutePacketType3 overflow (read count {:08X}, packet count {:08X})",
                 reader->read_count(), count * sizeof(uint32_t));
    return false;
  }

  // & 1 == predicate - when set, we do bin check to see if we should execute
  // the packet. Only type 3 packets are affected.
  // We also skip predicated swaps, as they are never valid (probably?).
  if (packet & 1) {
    bool any_pass = (bin_select_ & bin_mask_) != 0;
    if (!any_pass || opcode == PM4_XE_SWAP) {
      reader->AdvanceRead(count * sizeof(uint32_t));
      return true;
    }
  }

  bool result = false;
  switch (opcode) {
    case PM4_ME_INIT:
      result = ExecutePacketType3_ME_INIT(reader, packet, count);
      break;
    case PM4_NOP:
      result = ExecutePacketType3_NOP(reader, packet, count);
      break;
    case PM4_INTERRUPT:
      result = ExecutePacketType3_INTERRUPT(reader, packet, count);
      break;
    case PM4_XE_SWAP:
      result = ExecutePacketType3_XE_SWAP(reader, packet, count);
      break;
    case PM4_INDIRECT_BUFFER:
    case PM4_INDIRECT_BUFFER_PFD:
      result = ExecutePacketType3_INDIRECT_BUFFER(reader, packet, count);
      break;
    case PM4_WAIT_REG_MEM:
      result = ExecutePacketType3_WAIT_REG_MEM(reader, packet, count);
      break;
    case PM4_REG_RMW:
      result = ExecutePacketType3_REG_RMW(reader, packet, count);
      break;
    case PM4_REG_TO_MEM:
      result = ExecutePacketType3_REG_TO_MEM(reader, packet, count);
      break;
    case PM4_MEM_WRITE:
      result = ExecutePacketType3_MEM_WRITE(reader, packet, count);
      break;
    case PM4_COND_WRITE:
      result = ExecutePacketType3_COND_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE:
      result = ExecutePacketType3_EVENT_WRITE(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_SHD:
      result = ExecutePacketType3_EVENT_WRITE_SHD(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_EXT:
      result = ExecutePacketType3_EVENT_WRITE_EXT(reader, packet, count);
      break;
    case PM4_EVENT_WRITE_ZPD:
      // Whether a game uses occlusion queries at all: Native answers them with a fixed count.
      ++occlusion_query_events_;
      if (occlusion_query_events_ == occlusion_query_events_log_at_) {
        REXGPU_INFO("Occlusion queries: {} begin and end commands from the game so far",
                    occlusion_query_events_);
        occlusion_query_events_log_at_ *= 100;
      }
      result = ExecutePacketType3_EVENT_WRITE_ZPD(reader, packet, count);
      break;
    case PM4_DRAW_INDX:
      result = ExecutePacketType3_DRAW_INDX(reader, packet, count);
      break;
    case PM4_DRAW_INDX_2:
      result = ExecutePacketType3_DRAW_INDX_2(reader, packet, count);
      break;
    case PM4_SET_CONSTANT:
      result = ExecutePacketType3_SET_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_CONSTANT2:
      result = ExecutePacketType3_SET_CONSTANT2(reader, packet, count);
      break;
    case PM4_LOAD_ALU_CONSTANT:
      result = ExecutePacketType3_LOAD_ALU_CONSTANT(reader, packet, count);
      break;
    case PM4_SET_SHADER_CONSTANTS:
      result = ExecutePacketType3_SET_SHADER_CONSTANTS(reader, packet, count);
      break;
    case PM4_IM_LOAD:
      result = ExecutePacketType3_IM_LOAD(reader, packet, count);
      break;
    case PM4_IM_LOAD_IMMEDIATE:
      result = ExecutePacketType3_IM_LOAD_IMMEDIATE(reader, packet, count);
      break;
    case PM4_INVALIDATE_STATE:
      result = ExecutePacketType3_INVALIDATE_STATE(reader, packet, count);
      break;
    case PM4_VIZ_QUERY:
      result = ExecutePacketType3_VIZ_QUERY(reader, packet, count);
      break;

    case PM4_SET_BIN_MASK_LO: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_MASK_HI: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_mask_ = (bin_mask_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_LO: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_select_ = (bin_select_ & 0xFFFFFFFF00000000ull) | value;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT_HI: {
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      bin_select_ = (bin_select_ & 0xFFFFFFFFull) | (static_cast<uint64_t>(value) << 32);
      result = true;
    } break;
    case PM4_SET_BIN_MASK: {
      assert_true(count == 2);
      uint64_t val_hi = reader->ReadAndSwap<uint32_t>();
      uint64_t val_lo = reader->ReadAndSwap<uint32_t>();
      bin_mask_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_SET_BIN_SELECT: {
      assert_true(count == 2);
      uint64_t val_hi = reader->ReadAndSwap<uint32_t>();
      uint64_t val_lo = reader->ReadAndSwap<uint32_t>();
      bin_select_ = (val_hi << 32) | val_lo;
      result = true;
    } break;
    case PM4_CONTEXT_UPDATE: {
      assert_true(count == 1);
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      REXGPU_INFO("GPU context update = {:08X}", value);
      assert_true(value == 0);
      result = true;
      break;
    }
    case PM4_WAIT_FOR_IDLE: {
      // This opcode is used by 5454084E while going / being ingame.
      assert_true(count == 1);
      uint32_t value = reader->ReadAndSwap<uint32_t>();
      REXGPU_INFO("GPU wait for idle = {:08X}", value);
      result = true;
      break;
    }

    default:
      REXGPU_INFO("Unimplemented GPU OPCODE: 0x{:02X}\t\tCOUNT: {}\n", opcode, count);
      assert_always();
      reader->AdvanceRead(count * sizeof(uint32_t));
      break;
  }

  assert_true(reader->read_offset() ==
              (data_start_offset + (count * sizeof(uint32_t))) % reader->capacity());
  return result;
}

bool CommandProcessor::ExecutePacketType3_ME_INIT(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  // initialize CP's micro-engine
  me_bin_.clear();
  for (uint32_t i = 0; i < count; i++) {
    me_bin_.push_back(reader->ReadAndSwap<uint32_t>());
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_NOP(memory::RingBuffer* reader, uint32_t packet,
                                              uint32_t count) {
  // skip N 32-bit words to get to the next packet
  // No-op, ignore some data.
  reader->AdvanceRead(count * sizeof(uint32_t));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INTERRUPT(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // generate interrupt from the command stream
  uint32_t cpu_mask = reader->ReadAndSwap<uint32_t>();
  for (int n = 0; n < 6; n++) {
    if (cpu_mask & (1 << n)) {
      GiveToGuest({GuestEffect::Kind::kInterrupt, uint32_t(n), 0});
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_XE_SWAP(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

#ifdef REXGLUE_ENABLE_PERF_COUNTERS
  {
    static uint64_t last_frame_tick = 0;
    uint64_t now = rex::chrono::Clock::QueryHostTickCount();
    if (last_frame_tick) {
      uint64_t freq = rex::chrono::Clock::QueryHostTickFrequency();
      int64_t dt_us = static_cast<int64_t>((now - last_frame_tick) * 1000000 / freq);
      PROFILE_FRAME_TIME_US(dt_us);
      PROFILE_FPS(freq / (now - last_frame_tick));
    }
    last_frame_tick = now;
  }
#endif
  rex::perf::Profiler::Flip();

  // Xenia-specific VdSwap hook.
  // VdSwap will post this to tell us we need to swap the screen/fire an
  // interrupt.
  // 63 words here, but only the first has any data.
  uint32_t magic = reader->ReadAndSwap<memory::fourcc_t>();
  assert_true(magic == kSwapSignature);

  // TODO(benvanik): only swap frontbuffer ptr.
  uint32_t frontbuffer_ptr = reader->ReadAndSwap<uint32_t>();
  uint32_t frontbuffer_width = reader->ReadAndSwap<uint32_t>();
  uint32_t frontbuffer_height = reader->ReadAndSwap<uint32_t>();
  reader->AdvanceRead((count - 4) * sizeof(uint32_t));

  draw_list_.Swap(frontbuffer_width, frontbuffer_height);
  IssueSwap(frontbuffer_ptr, frontbuffer_width, frontbuffer_height);

  ++counter_;
  // Dedicated presented-guest-frame counter for FPS/frametime reporting --
  // deliberately not shared with counter_ above, which also advances on
  // every vblank tick (see GraphicsSystem::MarkVblank) and would otherwise
  // double-count and inflate any FPS computed from it.
  guest_frame_count_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

bool CommandProcessor::ExecutePacketType3_INDIRECT_BUFFER(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  // indirect buffer dispatch
  uint32_t list_ptr = CpuToGpu(reader->ReadAndSwap<uint32_t>());
  uint32_t list_length = reader->ReadAndSwap<uint32_t>();
  assert_zero(list_length & ~0xFFFFF);
  list_length &= 0xFFFFF;
  // False when shutdown stopped the indirect buffer; the primary ring loop then ends quietly.
  return ExecuteIndirectBuffer(GpuToCpu(list_ptr), list_length);
}

bool CommandProcessor::ExecutePacketType3_WAIT_REG_MEM(memory::RingBuffer* reader, uint32_t packet,
                                                       uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // wait until a register or memory location is a specific value

  uint32_t wait_info = reader->ReadAndSwap<uint32_t>();
  uint32_t poll_reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t ref = reader->ReadAndSwap<uint32_t>();
  uint32_t mask = reader->ReadAndSwap<uint32_t>();
  uint32_t wait = reader->ReadAndSwap<uint32_t>();

  bool is_memory = (wait_info & 0x10) != 0;

  bool matched = false;
  GuestWaitTimer wait_timer(guest_waits_.packet_ns, guest_waits_.packet_count);
  do {
    uint32_t value = 0;
    if (is_memory) {
      value = LoadWithGuestEffects(poll_reg_addr & ~uint32_t(0x3));
      value = xenos::GpuSwap(value, static_cast<xenos::Endian>(poll_reg_addr & 0x3));
    } else {
      value = ReadRegisterValue(poll_reg_addr);
      if (poll_reg_addr == XE_GPU_REG_COHER_STATUS_HOST) {
        MakeCoherent();
        value = ReadRegisterValue(poll_reg_addr);
      }
    }
    switch (wait_info & 0x7) {
      case 0x0:  // Never.
        matched = false;
        break;
      case 0x1:  // Less than reference.
        matched = (value & mask) < ref;
        break;
      case 0x2:  // Less than or equal to reference.
        matched = (value & mask) <= ref;
        break;
      case 0x3:  // Equal to reference.
        matched = (value & mask) == ref;
        break;
      case 0x4:  // Not equal to reference.
        matched = (value & mask) != ref;
        break;
      case 0x5:  // Greater than or equal to reference.
        matched = (value & mask) >= ref;
        break;
      case 0x6:  // Greater than reference.
        matched = (value & mask) > ref;
        break;
      case 0x7:  // Always
        matched = true;
        break;
    }
    if (!matched) {
      if (measure_guest_waits_) {
        wait_timer.Start();
      }
      // The value may be the CPU's to write after a read back it is waiting for.
      if (HasReadBackRequest()) {
        ServeReadBackRequest();
      }
      // Wait.
      if (rex::thread::turns::On()) {
        // Guest threads in turn: nothing changes before a guest thread had a turn.
        namespace turns = rex::thread::turns;
        if (!turns::GpuBeside()) {
          GiveReadPointerAtWait();
          turns::GpuStall();
        } else if (turns::GpuMayHandOut(turns::GpuSeen())) {
          GiveReadPointerAtWait();
          HandOutGuestEffects();
          turns::GpuStall();
        }
        rex::thread::SyncMemory();
        if (!worker_running_) {
          return false;
        }
      } else if (wait >= 0x100) {
        PrepareForWait();
        if (!REXCVAR_GET(vsync)) {
          // User wants it fast and dangerous.
          rex::thread::MaybeYield();
        } else {
          rex::thread::Sleep(std::chrono::milliseconds(wait / 0x100));
        }
        rex::thread::SyncMemory();
        ReturnFromWait();

        if (!worker_running_) {
          // Short-circuited exit.
          return false;
        }
      } else {
        rex::thread::MaybeYield();
        // A register only the vblank callback writes never changes once vblanks stop at
        // shutdown, so the short wait has to notice shutdown too.
        if (!worker_running_) {
          return false;
        }
      }
    }
  } while (!matched);

  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_RMW(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  // register read/modify/write
  // ? (used during shader upload and edram setup)
  uint32_t rmw_info = reader->ReadAndSwap<uint32_t>();
  uint32_t and_mask = reader->ReadAndSwap<uint32_t>();
  uint32_t or_mask = reader->ReadAndSwap<uint32_t>();
  uint32_t value = register_file_->values[rmw_info & 0x1FFF];
  if ((rmw_info >> 31) & 0x1) {
    // & reg
    value &= register_file_->values[and_mask & 0x1FFF];
  } else {
    // & imm
    value &= and_mask;
  }
  if ((rmw_info >> 30) & 0x1) {
    // | reg
    value |= register_file_->values[or_mask & 0x1FFF];
  } else {
    // | imm
    value |= or_mask;
  }
  WriteRegister(rmw_info & 0x1FFF, value);
  return true;
}

bool CommandProcessor::ExecutePacketType3_REG_TO_MEM(memory::RingBuffer* reader, uint32_t packet,
                                                     uint32_t count) {
  // Copy Register to Memory (?)
  // Count is 2, assuming a Register Addr and a Memory Addr.

  uint32_t reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t mem_addr = reader->ReadAndSwap<uint32_t>();

  uint32_t reg_val = ReadRegisterValue(reg_addr);

  auto endianness = static_cast<xenos::Endian>(mem_addr & 0x3);
  mem_addr &= ~0x3;
  reg_val = GpuSwap(reg_val, endianness);
  GiveToGuest({GuestEffect::Kind::kStore, mem_addr, reg_val});

  return true;
}

bool CommandProcessor::ExecutePacketType3_MEM_WRITE(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  uint32_t write_addr = reader->ReadAndSwap<uint32_t>();
  for (uint32_t i = 0; i < count - 1; i++) {
    uint32_t write_data = reader->ReadAndSwap<uint32_t>();

    auto endianness = static_cast<xenos::Endian>(write_addr & 0x3);
    auto addr = write_addr & ~0x3;
    write_data = GpuSwap(write_data, endianness);
    GiveToGuest({GuestEffect::Kind::kStore, addr, write_data});
    write_addr += 4;
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3_COND_WRITE(memory::RingBuffer* reader, uint32_t packet,
                                                     uint32_t count) {
  // conditional write to memory or register
  uint32_t wait_info = reader->ReadAndSwap<uint32_t>();
  uint32_t poll_reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t ref = reader->ReadAndSwap<uint32_t>();
  uint32_t mask = reader->ReadAndSwap<uint32_t>();
  uint32_t write_reg_addr = reader->ReadAndSwap<uint32_t>();
  uint32_t write_data = reader->ReadAndSwap<uint32_t>();
  uint32_t value;
  if (wait_info & 0x10) {
    // Memory.
    auto endianness = static_cast<xenos::Endian>(poll_reg_addr & 0x3);
    poll_reg_addr &= ~0x3;
    value = LoadWithGuestEffects(poll_reg_addr);
    value = GpuSwap(value, endianness);
  } else {
    // Register.
    value = ReadRegisterValue(poll_reg_addr);
  }
  bool matched = false;
  switch (wait_info & 0x7) {
    case 0x0:  // Never.
      matched = false;
      break;
    case 0x1:  // Less than reference.
      matched = (value & mask) < ref;
      break;
    case 0x2:  // Less than or equal to reference.
      matched = (value & mask) <= ref;
      break;
    case 0x3:  // Equal to reference.
      matched = (value & mask) == ref;
      break;
    case 0x4:  // Not equal to reference.
      matched = (value & mask) != ref;
      break;
    case 0x5:  // Greater than or equal to reference.
      matched = (value & mask) >= ref;
      break;
    case 0x6:  // Greater than reference.
      matched = (value & mask) > ref;
      break;
    case 0x7:  // Always
      matched = true;
      break;
  }
  if (matched) {
    // Write.
    if (wait_info & 0x100) {
      // Memory.
      auto endianness = static_cast<xenos::Endian>(write_reg_addr & 0x3);
      write_reg_addr &= ~0x3;
      write_data = GpuSwap(write_data, endianness);
      GiveToGuest({GuestEffect::Kind::kStore, write_reg_addr, write_data});
    } else {
      // Register.
      WriteRegister(write_reg_addr, write_data);
    }
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE(memory::RingBuffer* reader, uint32_t packet,
                                                      uint32_t count) {
  // generate an event that creates a write to memory when completed
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  // Writeback initiator.
  WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
  if (count == 1) {
    // Just an event flag? Where does this write?
  } else {
    // Write to an address.
    assert_always();
    reader->AdvanceRead((count - 1) * sizeof(uint32_t));
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_SHD(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  // generate a VS|PS_done event
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  uint32_t address = reader->ReadAndSwap<uint32_t>();
  uint32_t value = reader->ReadAndSwap<uint32_t>();

  // Writeback initiator.
  WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;
  if ((initiator >> 31) & 0x1) {
    // Write counter (GPU vblank counter?).
    GiveToGuest({GuestEffect::Kind::kStoreCounter, address, uint32_t(endianness)});
  } else {
    // Write value.
    GiveToGuest({GuestEffect::Kind::kStore, address, GpuSwap(value, endianness)});
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_EXT(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  // generate a screen extent event
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  uint32_t address = reader->ReadAndSwap<uint32_t>();
  // Writeback initiator.
  WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);
  auto endianness = static_cast<xenos::Endian>(address & 0x3);
  address &= ~0x3;

  assert_true(endianness == xenos::Endian::k8in16);
  GiveToGuest({GuestEffect::Kind::kExtents, address, 0});
  return true;
}

bool CommandProcessor::ExecutePacketType3_EVENT_WRITE_ZPD(memory::RingBuffer* reader,
                                                          uint32_t packet, uint32_t count) {
  assert_true(count == 1);
  uint32_t initiator = reader->ReadAndSwap<uint32_t>();
  // Writeback initiator.
  WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, initiator & 0x3F);

  // Occlusion queries:
  // This command is send on query begin and end.
  // As a workaround report some fixed amount of passed samples.
  auto fake_sample_count = REXCVAR_GET(query_occlusion_fake_sample_count);
  if (fake_sample_count >= 0) {
    GiveToGuest({GuestEffect::Kind::kSampleCounts, register_file_->values[XE_GPU_REG_RB_SAMPLE_COUNT_ADDR],
                 uint32_t(fake_sample_count)});
  }

  return true;
}

bool CommandProcessor::ExecutePacketType3Draw(memory::RingBuffer* reader, uint32_t packet,
                                              const char* opcode_name, uint32_t viz_query_condition,
                                              uint32_t count_remaining) {
  // if viz_query_condition != 0, this is a conditional draw based on viz query.
  // This ID matches the one issued in PM4_VIZ_QUERY
  // uint32_t viz_id = viz_query_condition & 0x3F;
  // when true, render conditionally based on query result
  // uint32_t viz_use = viz_query_condition & 0x100;

  assert_not_zero(count_remaining);
  if (!count_remaining) {
    REXGPU_ERROR("{}: Packet too small, can't read VGT_DRAW_INITIATOR", opcode_name);
    return false;
  }
  reg::VGT_DRAW_INITIATOR vgt_draw_initiator;
  vgt_draw_initiator.value = reader->ReadAndSwap<uint32_t>();
  --count_remaining;
  WriteRegister(XE_GPU_REG_VGT_DRAW_INITIATOR, vgt_draw_initiator.value);

  bool draw_succeeded = true;
  // TODO(Triang3l): Remove IndexBufferInfo and replace handling of all this
  // with PrimitiveProcessor when the old Vulkan renderer is removed.
  bool is_indexed = false;
  IndexBufferInfo index_buffer_info;
  switch (vgt_draw_initiator.source_select) {
    case xenos::SourceSelect::kDMA: {
      // Indexed draw.
      is_indexed = true;

      // Two separate bounds checks so if there's only one missing register
      // value out of two, one uint32_t will be skipped in the command buffer,
      // not two.
      assert_not_zero(count_remaining);
      if (!count_remaining) {
        REXGPU_ERROR("{}: Packet too small, can't read VGT_DMA_BASE", opcode_name);
        return false;
      }
      uint32_t vgt_dma_base = reader->ReadAndSwap<uint32_t>();
      --count_remaining;
      WriteRegister(XE_GPU_REG_VGT_DMA_BASE, vgt_dma_base);
      reg::VGT_DMA_SIZE vgt_dma_size;
      assert_not_zero(count_remaining);
      if (!count_remaining) {
        REXGPU_ERROR("{}: Packet too small, can't read VGT_DMA_SIZE", opcode_name);
        return false;
      }
      vgt_dma_size.value = reader->ReadAndSwap<uint32_t>();
      --count_remaining;
      WriteRegister(XE_GPU_REG_VGT_DMA_SIZE, vgt_dma_size.value);

      uint32_t index_size_bytes = vgt_draw_initiator.index_size == xenos::IndexFormat::kInt16
                                      ? sizeof(uint16_t)
                                      : sizeof(uint32_t);
      // The base address must already be word-aligned according to the R6xx
      // documentation, but for safety.
      index_buffer_info.guest_base = vgt_dma_base & ~(index_size_bytes - 1);
      index_buffer_info.endianness = vgt_dma_size.swap_mode;
      index_buffer_info.format = vgt_draw_initiator.index_size;
      index_buffer_info.length = vgt_dma_size.num_words * index_size_bytes;
      index_buffer_info.count = vgt_draw_initiator.num_indices;
    } break;
    case xenos::SourceSelect::kImmediate: {
      // TODO(Triang3l): VGT_IMMED_DATA.
      REXGPU_ERROR(
          "{}: Using immediate vertex indices, which are not supported yet. "
          "Report the game to Xenia developers!",
          opcode_name, uint32_t(vgt_draw_initiator.source_select));
      draw_succeeded = false;
      assert_always();
    } break;
    case xenos::SourceSelect::kAutoIndex: {
      // Auto draw.
      index_buffer_info.guest_base = 0;
      index_buffer_info.length = 0;
    } break;
    default: {
      // Invalid source selection.
      draw_succeeded = false;
      assert_unhandled_case(vgt_draw_initiator.source_select);
    } break;
  }

  // Skip to the next command, for example, if there are immediate indexes that
  // we don't support yet.
  reader->AdvanceRead(count_remaining * sizeof(uint32_t));

  if (draw_succeeded) {
    auto viz_query = register_file_->Get<reg::PA_SC_VIZ_QUERY>();
    if (!(viz_query.viz_query_ena && viz_query.kill_pix_post_hi_z)) {
      // TODO(Triang3l): Don't drop the draw call completely if the vertex
      // shader has memexport.
      // TODO(Triang3l || JoelLinn): Handle this properly in the render
      // backends.

      bool major_mode_explicit =
          xenos::IsMajorModeExplicit(vgt_draw_initiator.major_mode, vgt_draw_initiator.prim_type);
      MsaaFillAt1x msaa_fill_at_1x(*register_file_);
      if (REXCVAR_GET(gpu_msaa_fill_at_1x) &&
          IsMsaaFillAt1xEligible(*register_file_, active_vertex_shader_, active_pixel_shader_)) {
        const int owner = MsaaFillOwnerSamplesLog2();
        if (owner == 0 || owner == 1) {
          const auto samples = owner == 0 ? xenos::MsaaSamples::k1X : xenos::MsaaSamples::k2X;
          msaa_fill_at_1x.Apply(samples);
          ReportMsaaFillAt1x(samples);
        }
      }
      draw_succeeded = IssueDraw(vgt_draw_initiator.prim_type, vgt_draw_initiator.num_indices,
                                 is_indexed ? &index_buffer_info : nullptr, major_mode_explicit);
      if (draw_list_.running()) {
        draw_list_.Draw(*register_file_, active_vertex_shader_, active_pixel_shader_,
                        uint32_t(vgt_draw_initiator.prim_type), vgt_draw_initiator.num_indices,
                        is_indexed ? index_buffer_info.guest_base : 0, uint32_t(index_buffer_info.format),
                        draw_succeeded);
      }
      if (!draw_succeeded) {
        auto vgt_output_path_cntl = register_file_->Get<reg::VGT_OUTPUT_PATH_CNTL>();
        auto vgt_hos_cntl = register_file_->Get<reg::VGT_HOS_CNTL>();
        auto rb_modecontrol = register_file_->Get<reg::RB_MODECONTROL>();
        REXGPU_ERROR(
            "{}({}, {}, {}): Failed in backend "
            "(major_mode={}, explicit_major={}, path_select={}, tess_mode={}, edram_mode={})",
            opcode_name, static_cast<uint32_t>(vgt_draw_initiator.num_indices),
            uint32_t(vgt_draw_initiator.prim_type), uint32_t(vgt_draw_initiator.source_select),
            uint32_t(vgt_draw_initiator.major_mode), uint32_t(major_mode_explicit),
            uint32_t(vgt_output_path_cntl.path_select), uint32_t(vgt_hos_cntl.tess_mode),
            uint32_t(rb_modecontrol.edram_mode));
      }
    }
  }

  // If read the packed correctly, but merely couldn't execute it (because of,
  // for instance, features not supported by the host), don't terminate command
  // buffer processing as that would leave rendering in a way more inconsistent
  // state than just a single dropped draw command.
  return true;
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  // "initiate fetch of index buffer and draw"
  // Generally used by Xbox 360 Direct3D 9 for kDMA and kAutoIndex sources.
  // With a viz query token as the first one.
  uint32_t count_remaining = count;
  assert_not_zero(count_remaining);
  if (!count_remaining) {
    REXGPU_ERROR("PM4_DRAW_INDX: Packet too small, can't read the viz query token");
    return false;
  }
  uint32_t viz_query_condition = reader->ReadAndSwap<uint32_t>();
  --count_remaining;
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX", viz_query_condition,
                                count_remaining);
}

bool CommandProcessor::ExecutePacketType3_DRAW_INDX_2(memory::RingBuffer* reader, uint32_t packet,
                                                      uint32_t count) {
  // "draw using supplied indices in packet"
  // Generally used by Xbox 360 Direct3D 9 for kAutoIndex source.
  // No viz query token.
  return ExecutePacketType3Draw(reader, packet, "PM4_DRAW_INDX_2", 0, count);
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT(memory::RingBuffer* reader, uint32_t packet,
                                                       uint32_t count) {
  // load constant into chip and to memory
  // PM4_REG(reg) ((0x4 << 16) | (GSL_HAL_SUBBLOCK_OFFSET(reg)))
  //                                     reg - 0x2000
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0x7FF;
  uint32_t type = (offset_type >> 16) & 0xFF;
  uint32_t count_registers = count - 1;
  switch (type) {
    case 0:  // ALU
      WriteALURangeFromRing(reader, index, count_registers);
      break;
    case 1:  // FETCH
      WriteFetchRangeFromRing(reader, index, count_registers);
      break;
    case 2:  // BOOL
      WriteBoolRangeFromRing(reader, index, count_registers);
      break;
    case 3:  // LOOP
      WriteLoopRangeFromRing(reader, index, count_registers);
      break;
    case 4:  // REGISTERS
      WriteREGISTERSRangeFromRing(reader, index, count_registers);
      break;
    default:
      assert_always();
      reader->AdvanceRead((count - 1) * sizeof(uint32_t));
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_CONSTANT2(memory::RingBuffer* reader, uint32_t packet,
                                                        uint32_t count) {
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_LOAD_ALU_CONSTANT(memory::RingBuffer* reader,
                                                            uint32_t packet, uint32_t count) {
  // load constants from memory
  uint32_t address = reader->ReadAndSwap<uint32_t>();
  address &= 0x3FFFFFFF;
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0x7FF;
  uint32_t size_dwords = reader->ReadAndSwap<uint32_t>();
  size_dwords &= 0xFFF;
  uint32_t type = (offset_type >> 16) & 0xFF;
  uint32_t* xlat_address = memory_->TranslatePhysical<uint32_t*>(address);
  switch (type) {
    case 0:  // ALU
      WriteALURangeFromMem(index, xlat_address, size_dwords);
      break;
    case 1:  // FETCH
      WriteFetchRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 2:  // BOOL
      WriteBoolRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 3:  // LOOP
      WriteLoopRangeFromMem(index, xlat_address, size_dwords);
      break;
    case 4:  // REGISTERS
      WriteREGISTERSRangeFromMem(index, xlat_address, size_dwords);
      break;
    default:
      assert_always();
      return true;
  }
  return true;
}

bool CommandProcessor::ExecutePacketType3_SET_SHADER_CONSTANTS(memory::RingBuffer* reader,
                                                               uint32_t packet, uint32_t count) {
  uint32_t offset_type = reader->ReadAndSwap<uint32_t>();
  uint32_t index = offset_type & 0xFFFF;
  WriteRegisterRangeFromRing(reader, index, count - 1);
  return true;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD(memory::RingBuffer* reader, uint32_t packet,
                                                  uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // load sequencer instruction memory (pointer-based)
  uint32_t addr_type = reader->ReadAndSwap<uint32_t>();
  auto shader_type = static_cast<xenos::ShaderType>(addr_type & 0x3);
  uint32_t addr = addr_type & ~0x3;
  uint32_t start_size = reader->ReadAndSwap<uint32_t>();
  uint32_t start = start_size >> 16;
  uint32_t size_dwords = start_size & 0xFFFF;  // dwords
  assert_true(start == 0);

  auto shader =
      LoadShader(shader_type, addr, memory_->TranslatePhysical<uint32_t*>(addr), size_dwords);
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      active_vertex_shader_ = shader;
      g_vertex_shader_embedded = false;
      break;
    case xenos::ShaderType::kPixel:
      active_pixel_shader_ = shader;
      g_pixel_shader_embedded = false;
      break;
    default:
      assert_unhandled_case(shader_type);
      return false;
  }
  return true;
}

// The sample count (log2) of the render targets that own the EDRAM a fill writes, if they all
// agree; -1 when they differ, none is known yet, or there is no render target cache.
int CommandProcessor::MsaaFillOwnerSamplesLog2() {
  const RegisterFile& regs = *register_file_;
  int owner = -1;
  bool mixed = false;
  auto add = [&](uint32_t base_tiles) {
    const int samples = EdramOwnerMsaaSamplesLog2(base_tiles);
    if (samples < 0 || (owner >= 0 && owner != samples)) {
      mixed = true;
    } else {
      owner = samples;
    }
  };
  const auto depth_control = regs.Get<reg::RB_DEPTHCONTROL>();
  if (depth_control.z_enable || depth_control.stencil_enable) {
    add(regs.Get<reg::RB_DEPTH_INFO>().depth_base);
  }
  if (regs.Get<reg::RB_MODECONTROL>().edram_mode == xenos::EdramMode::kColorDepth &&
      active_pixel_shader_) {
    const uint32_t color_mask =
        draw_util::GetNormalizedColorMask(regs, active_pixel_shader_->writes_color_targets());
    for (uint32_t i = 0; i < xenos::kMaxColorRenderTargets; ++i) {
      if ((color_mask >> (4 * i)) & 0b1111) {
        add(regs.Get<reg::RB_COLOR_INFO>(reg::RB_COLOR_INFO::rt_register_indices[i]).color_base);
      }
    }
  }
  return mixed ? -1 : owner;
}

bool CommandProcessor::ExecutePacketType3_IM_LOAD_IMMEDIATE(memory::RingBuffer* reader,
                                                            uint32_t packet, uint32_t count) {
  SCOPE_profile_cpu_f("gpu");

  // load sequencer instruction memory (code embedded in packet)
  uint32_t dword0 = reader->ReadAndSwap<uint32_t>();
  uint32_t dword1 = reader->ReadAndSwap<uint32_t>();
  auto shader_type = static_cast<xenos::ShaderType>(dword0);
  uint32_t start_size = dword1;
  uint32_t start = start_size >> 16;
  uint32_t size_dwords = start_size & 0xFFFF;  // dwords
  assert_true(start == 0);
  assert_true(reader->read_count() >= size_dwords * 4);
  assert_true(count - 2 >= size_dwords);
  auto shader = LoadShader(shader_type, uint32_t(reader->read_ptr()),
                           reinterpret_cast<uint32_t*>(reader->read_ptr()), size_dwords);
  switch (shader_type) {
    case xenos::ShaderType::kVertex:
      active_vertex_shader_ = shader;
      g_vertex_shader_embedded = true;
      break;
    case xenos::ShaderType::kPixel:
      active_pixel_shader_ = shader;
      g_pixel_shader_embedded = true;
      break;
    default:
      assert_unhandled_case(shader_type);
      return false;
  }
  reader->AdvanceRead(size_dwords * sizeof(uint32_t));
  return true;
}

bool CommandProcessor::ExecutePacketType3_INVALIDATE_STATE(memory::RingBuffer* reader,
                                                           uint32_t packet, uint32_t count) {
  // selective invalidation of state pointers
  /*uint32_t mask =*/reader->ReadAndSwap<uint32_t>();
  // driver_->InvalidateState(mask);
  return true;
}

bool CommandProcessor::ExecutePacketType3_VIZ_QUERY(memory::RingBuffer* reader, uint32_t packet,
                                                    uint32_t count) {
  // begin/end initiator for viz query extent processing
  // https://www.google.com/patents/US20050195186
  assert_true(count == 1);

  uint32_t dword0 = reader->ReadAndSwap<uint32_t>();

  uint32_t id = dword0 & 0x3F;
  uint32_t end = dword0 & 0x100;
  if (!end) {
    // begin a new viz query @ id
    // On hardware this clears the internal state of the scan converter (which
    // is different to the register)
    WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, VIZQUERY_START);
    REXGPU_INFO("Begin viz query ID {:02X}", id);
  } else {
    // end the viz query
    WriteRegister(XE_GPU_REG_VGT_EVENT_INITIATOR, VIZQUERY_END);
    REXGPU_INFO("End viz query ID {:02X}", id);
    // The scan converter writes the internal result back to the register here.
    // We just fake it and say it was visible in case it is read back.
    if (id < 32) {
      register_file_->values[XE_GPU_REG_PA_SC_VIZ_QUERY_STATUS_0] |= uint32_t(1) << id;
    } else {
      register_file_->values[XE_GPU_REG_PA_SC_VIZ_QUERY_STATUS_1] |= uint32_t(1) << (id - 32);
    }
  }

  return true;
}

}  // namespace rex::graphics
