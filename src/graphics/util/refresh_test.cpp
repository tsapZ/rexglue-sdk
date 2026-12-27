#include <rex/graphics/util/refresh_test.h>

#include <algorithm>
#include <cstring>

#include <fmt/format.h>

#include <rex/cvar.h>
#include <rex/graphics/command_processor.h>
#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/graphics/register_file.h>
#include <rex/graphics/xenos.h>
#include <rex/logging.h>

// For testing the refresh test: the biggest vertex buffer and one texture of the next frame are loaded wrong on purpose and stay so on the card.
REXCVAR_DEFINE_UINT32(gpu_refresh_spoil, 0, "GPU",
                      "Test only: a new number makes one texture and one vertex buffer on the graphics card wrong");

namespace rex::graphics {

// The old data of a report's first picture must be gone from the second: the reload happens at the next use, a frame or two later.
constexpr uint32_t kSettleFrames = 4;

bool RefreshPages::Compare(uint32_t address, const uint8_t* card, const uint8_t* memory) {
  if (!std::memcmp(card, memory, 4096)) return false;
  Page page{0, 4095, std::all_of(card, card + 4096, [](uint8_t byte) { return !byte; })};
  while (card[page.first] == memory[page.first]) ++page.first;
  while (card[page.last] == memory[page.last]) --page.last;
  pages_[address >> 12] = page;
  return true;
}

void RefreshPages::Name(const std::vector<RefreshRange>& ranges, RefreshResult& result) const {
  static constexpr const char* kNames[] = {"vertices", "indices", "texture"};
  for (const RefreshRange& range : ranges) {
    const uint64_t end = uint64_t(range.address) + range.size;
    uint32_t count = 0, zero = 0;
    for (auto it = pages_.lower_bound(range.address >> 12); it != pages_.end() && (uint64_t(it->first) << 12) < end; ++it) {
      const uint64_t base = uint64_t(it->first) << 12;
      if (base + it->second.first >= end || base + it->second.last < range.address) continue;
      ++count;
      zero += it->second.zero;
    }
    if (!count) continue;
    const uint32_t all = ((range.address & 4095) + range.size + 4095) >> 12;
    result.Old(fmt::format("{} at {:08X}, {} bytes: {} of {} pages old{}", kNames[range.kind], range.address, range.size, count, all,
                           zero == count ? " (only zeros on the card)" : ""));
  }
}

void RefreshTest::Draw(const RegisterFile& regs, const Shader* vertex_shader, uint32_t index_base, uint32_t index_bytes, bool succeeded) {
  ++draws_;
  if (!succeeded) ++failed_;
  if (what_ != GpuRefresh::kCompareAndReload) return;
  if (index_base && index_bytes) ranges_.try_emplace({RefreshRange::kIndices, index_base & 0x1FFFFFFF, index_bytes});
  if (!vertex_shader || !vertex_shader->is_ucode_analyzed()) return;
  for (const Shader::VertexBinding& binding : vertex_shader->vertex_bindings()) {
    const auto fetch = regs.GetVertexFetch(binding.fetch_constant);
    if (fetch.type != xenos::FetchConstantType::kVertex || !fetch.size) continue;
    ranges_.try_emplace({RefreshRange::kVertices, uint32_t(fetch.address) << 2, uint32_t(fetch.size) << 2});
  }
}

// Off but for tests. The data is made wrong in the game's memory for the one frame that loads it, then put back unseen (these writes
// don't tell the caches), which leaves exactly what the test looks for: a card that holds something else than the memory.
void RefreshTest::SpoilForTest(CommandProcessor& processor) {
  if (spoil_state_ == 2) {
    spoil_state_ = 0;
    for (const auto& [range, bytes] : spoil_kept_) {
      std::memcpy(processor.guest_memory()->TranslatePhysical(range.address), bytes.data(), bytes.size());
      if (range.kind == RefreshRange::kTexture) processor.RefreshSpoiled(range);
    }
    spoil_kept_.clear();
    return;
  }
  if (spoil_state_ == 1) {
    spoil_state_ = 0;
    state_ = State::kIdle;
    std::vector<RefreshRange> found = Ranges();
    std::erase_if(found, [](const RefreshRange& r) { return r.kind != RefreshRange::kVertices || r.size > 4 * 1024 * 1024; });
    std::sort(found.begin(), found.end(), [](const auto& x, const auto& y) { return x.size > y.size; });
    RefreshRange texture{};
    for (const RefreshRange& vertices : found) {
      if (!processor.RefreshSpoil(mark_, vertices, texture)) continue;
      for (const RefreshRange& range : {vertices, texture}) {
        const uint8_t* bytes = processor.guest_memory()->TranslatePhysical(range.address);
        spoil_kept_.emplace_back(range, std::vector<uint8_t>(bytes, bytes + range.size));
        REXGPU_WARN("Refresh test: spoiled {} at {:08X}, {} bytes", range.kind == RefreshRange::kTexture ? "texture" : "vertices",
                    range.address, range.size);
      }
      for (const auto& [range, bytes] : spoil_kept_) {
        uint8_t* to = processor.guest_memory()->TranslatePhysical(range.address);
        for (uint32_t i = 0; i < range.size; ++i) to[i] = bytes[i] ^ 0x35;
      }
      spoil_state_ = 2;
      return;
    }
    REXGPU_WARN("Refresh test: nothing to spoil in this frame");
    return;
  }
  const uint32_t wanted = REXCVAR_GET(gpu_refresh_spoil);
  if (wanted == spoiled_ || state_ != State::kIdle) return;
  spoiled_ = wanted;
  if (!wanted) return;
  what_ = GpuRefresh::kCompareAndReload;
  mark_ = processor.RefreshMark();
  state_ = State::kFrame;
  spoil_state_ = 1;
}

std::vector<RefreshRange> RefreshTest::Ranges() {
  std::vector<RefreshRange> ranges;
  for (const auto& [range, unused] : ranges_) {
    ranges.push_back({RefreshRange::Kind(std::get<0>(range)), std::get<1>(range), std::get<2>(range)});
  }
  ranges_.clear();
  return ranges;
}

void RefreshTest::AfterSwap(uint64_t left_out) {
  if (std::exchange(starting_, false)) left_out_at_start_ = left_out;
  if (!std::exchange(counted_, false)) return;
  state_ = State::kIdle;
  FinishGpuRefresh(request_, fmt::format("Draws in the frame of the picture: {}, left out because they weren't ready: {}, failed: {}\n",
                                         draws_, left_out - left_out_at_start_, failed_));
}

void RefreshTest::Swap(CommandProcessor& processor) {
  CountGpuRefreshFrame();
  const bool spoiling = spoil_state_ != 0;
  SpoilForTest(processor);
  if (spoiling || spoil_state_) return;
  if (state_ == State::kFrame) {
    if (what_ == GpuRefresh::kCount) {
      counted_ = true;
      return;
    } else {
      const std::vector<RefreshRange> ranges = Ranges();
      result_ = {};
      processor.RefreshCompareAndReload(what_ == GpuRefresh::kCompareAndReload, mark_, ranges, result_);
      state_ = State::kSettling;
      settle_ = kSettleFrames;
    }
  } else if (state_ == State::kSettling && !--settle_) {
    state_ = State::kIdle;
    processor.RefreshFinish(result_);
    std::string text;
    if (what_ == GpuRefresh::kCompareAndReload) {
      text = fmt::format("Old data on the graphics card: {}\n", result_.old_count ? std::to_string(result_.old_count) : "none found");
      for (const std::string& line : result_.old) text += "  " + line + "\n";
      if (result_.old_count > result_.old.size()) text += fmt::format("  and {} more\n", result_.old_count - result_.old.size());
      text += fmt::format("Compared: {} buffers, {} textures; not comparable: {}\n", result_.buffers, result_.textures, result_.skipped);
    }
    if (!result_.cannot.empty()) text += "This renderer can't: " + result_.cannot + "\n";
    REXGPU_INFO("Refresh test: {} old, {} buffers and {} textures compared", result_.old_count, result_.buffers, result_.textures);
    FinishGpuRefresh(request_, std::move(text));
  }
  if (state_ != State::kIdle) return;
  what_ = TakeGpuRefresh(request_);
  if (what_ == GpuRefresh::kNothing) return;
  state_ = State::kFrame;
  draws_ = failed_ = 0;
  starting_ = true;
  mark_ = processor.RefreshMark();
}

}  // namespace rex::graphics
