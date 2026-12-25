#include <rex/graphics/util/draw_list.h>

#include <atomic>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/register_file.h>
#include <rex/logging.h>

// Asked for with a new number after the file's name is set; a number and not the name alone, as the GPU thread looks
// at it once per frame and must not read a string that is being written.
REXCVAR_DEFINE_UINT32(gpu_draw_list, 0, "GPU", "A new number writes one frame's list of draws to gpu_draw_list_file");
REXCVAR_DEFINE_STRING(gpu_draw_list_file, "", "GPU", "The file for gpu_draw_list");

namespace rex::graphics {
namespace {

struct Listed {
  const char* name;
  uint32_t index;
};

// What decides where and how a draw lands. In this order in every list.
constexpr Listed kListed[] = {
    {"mode", XE_GPU_REG_RB_MODECONTROL},
    {"surface", XE_GPU_REG_RB_SURFACE_INFO},
    {"color0", XE_GPU_REG_RB_COLOR_INFO},
    {"color1", XE_GPU_REG_RB_COLOR1_INFO},
    {"color2", XE_GPU_REG_RB_COLOR2_INFO},
    {"color3", XE_GPU_REG_RB_COLOR3_INFO},
    {"depth", XE_GPU_REG_RB_DEPTH_INFO},
    {"colormask", XE_GPU_REG_RB_COLOR_MASK},
    {"depthcontrol", XE_GPU_REG_RB_DEPTHCONTROL},
    {"stencil", XE_GPU_REG_RB_STENCILREFMASK},
    {"stencilback", XE_GPU_REG_RB_STENCILREFMASK_BF},
    {"blend0", XE_GPU_REG_RB_BLENDCONTROL0},
    {"blend1", XE_GPU_REG_RB_BLENDCONTROL1},
    {"colorcontrol", XE_GPU_REG_RB_COLORCONTROL},
    {"alpharef", XE_GPU_REG_RB_ALPHA_REF},
    {"raster", XE_GPU_REG_PA_SU_SC_MODE_CNTL},
    {"offset", XE_GPU_REG_PA_SC_WINDOW_OFFSET},
    {"scissortl", XE_GPU_REG_PA_SC_WINDOW_SCISSOR_TL},
    {"scissorbr", XE_GPU_REG_PA_SC_WINDOW_SCISSOR_BR},
    {"xscale", XE_GPU_REG_PA_CL_VPORT_XSCALE},
    {"xoffset", XE_GPU_REG_PA_CL_VPORT_XOFFSET},
    {"yscale", XE_GPU_REG_PA_CL_VPORT_YSCALE},
    {"yoffset", XE_GPU_REG_PA_CL_VPORT_YOFFSET},
    {"zscale", XE_GPU_REG_PA_CL_VPORT_ZSCALE},
    {"zoffset", XE_GPU_REG_PA_CL_VPORT_ZOFFSET},
};
// Only of a copy (mode 6), left over from the last one in the others.
constexpr Listed kCopy[] = {
    {"copycontrol", XE_GPU_REG_RB_COPY_CONTROL},   {"copyto", XE_GPU_REG_RB_COPY_DEST_BASE},
    {"copypitch", XE_GPU_REG_RB_COPY_DEST_PITCH},  {"copyinfo", XE_GPU_REG_RB_COPY_DEST_INFO},
    {"cleardepth", XE_GPU_REG_RB_DEPTH_CLEAR},     {"clearcolor", XE_GPU_REG_RB_COLOR_CLEAR},
    {"clearcolorlo", XE_GPU_REG_RB_COLOR_CLEAR_LO},
};
constexpr size_t kListedCount = std::size(kListed), kCopyCount = std::size(kCopy);
static_assert(kListedCount + kCopyCount <= 64);
constexpr uint32_t kCopyMode = 6;
std::atomic<bool> g_requested{false};  // looked at once per frame, without the lock
std::mutex g_request_lock;
std::filesystem::path g_request_file;

constexpr size_t kLongest = 8 * 1024 * 1024;  // a frame of these games is far below 1 MB

}  // namespace

void RequestDrawList(std::filesystem::path file) {
  std::lock_guard lock(g_request_lock);
  g_request_file = std::move(file);
  g_requested.store(true, std::memory_order_release);
}

void DrawList::Swap(uint32_t width, uint32_t height) {
  if (running_) {
    running_ = false;
    text_ += fmt::format("end draws={}\n", draws_);
    Write();
    text_.clear();
    text_.shrink_to_fit();
    return;
  }
  if (g_requested.load(std::memory_order_acquire)) {
    std::lock_guard lock(g_request_lock);
    file_ = std::move(g_request_file);
    g_request_file.clear();
    g_requested.store(false, std::memory_order_relaxed);
  } else {
    const uint32_t wanted = REXCVAR_GET(gpu_draw_list);
    if (wanted == asked_) return;
    asked_ = wanted;
    if (!wanted) return;
    file_ = rex::to_path(REXCVAR_GET(gpu_draw_list_file));
  }
  if (file_.empty()) return;
  running_ = true;
  draws_ = 0;
  std::memset(registers_, 0xFF, sizeof(registers_));
  std::memset(fetches_, 0xFF, sizeof(fetches_));
  // Every line has what changed since the line before, the first one everything.
  text_ = fmt::format("drawlist 1 picture={}x{}\n", width, height);
}

void DrawList::Draw(const RegisterFile& regs, const Shader* vertex_shader, const Shader* pixel_shader,
                    uint32_t prim_type, uint32_t count, uint32_t index_base, uint32_t index_format, bool succeeded) {
  if (text_.size() > kLongest) return;
  ++draws_;
  auto out = std::back_inserter(text_);
  fmt::format_to(out, "{} prim={} count={}", draws_, prim_type, count);
  if (index_base) fmt::format_to(out, " index={:08X}/{}", index_base, index_format);
  fmt::format_to(out, " vs={:016X} ps={:016X}", vertex_shader ? vertex_shader->ucode_data_hash() : 0,
                 pixel_shader ? pixel_shader->ucode_data_hash() : 0);
  if (!succeeded) text_ += " FAILED";
  const auto add = [&](const Listed& listed, size_t place) {
    const uint32_t value = regs.values[listed.index];
    if (registers_[place] == value && draws_ > 1) return;
    registers_[place] = value;
    fmt::format_to(std::back_inserter(text_), " {}={:X}", listed.name, value);
  };
  for (size_t i = 0; i < kListedCount; ++i) add(kListed[i], i);
  if ((regs.values[XE_GPU_REG_RB_MODECONTROL] & 7) == kCopyMode) {
    for (size_t i = 0; i < kCopyCount; ++i) {
      fmt::format_to(std::back_inserter(text_), " {}={:X}", kCopy[i].name, regs.values[kCopy[i].index]);
    }
  } else {
    for (const Shader* shader : {vertex_shader, pixel_shader}) {
      if (!shader || !shader->is_ucode_analyzed()) continue;
      for (const Shader::TextureBinding& binding : shader->texture_bindings()) {
        const uint32_t slot = binding.fetch_constant & 31;
        const uint32_t* fetch = &regs.values[XE_GPU_REG_SHADER_CONSTANT_FETCH_00_0 + 6 * slot];
        if (!std::memcmp(fetches_[slot], fetch, sizeof(fetches_[slot]))) continue;
        std::memcpy(fetches_[slot], fetch, sizeof(fetches_[slot]));
        fmt::format_to(std::back_inserter(text_), " tex{}={:X},{:X},{:X},{:X},{:X},{:X}", slot, fetch[0], fetch[1],
                       fetch[2], fetch[3], fetch[4], fetch[5]);
      }
    }
  }
  text_ += '\n';
}

void DrawList::Write() {
  std::ofstream out(file_, std::ios::binary);
  out.write(text_.data(), std::streamsize(text_.size()));
  out.close();
  const bool written = !out.fail();
  REXGPU_INFO("Draw list: {} draws, {} KB{}", draws_, text_.size() / 1024, written ? "" : ", but the file could not be written");
}

}  // namespace rex::graphics
