#include <rex/graphics/util/copy_steps.h>

#include <algorithm>

#include <fmt/format.h>

namespace rex::graphics {
namespace {

constexpr std::array<const char*, size_t(CopyStep::kCount)> kStepNames = {
    "game memory to card", "memory to textures", "drawn pictures to memory", "drawn pictures back to the game",
    "shader results back to the game"};
constexpr std::array<const char*, size_t(CopySkip::kCount)> kSkipNames = {
    "failed",
    "no room on the card",
    "no shader for the format",
    "a kind this renderer can't copy",
    "nothing there",
    "the game's memory can't be written there",
    "the copies before weren't ready",
    "changed again meanwhile",
    "put off until needed",
    "not wanted by the settings"};

std::string Size(uint64_t bytes) {
  if (bytes < (uint64_t(1) << 20)) return fmt::format("{} KB", (bytes + 1023) >> 10);
  if (bytes < (uint64_t(1) << 30)) return fmt::format("{:.1f} MB", double(bytes) / (1 << 20));
  return fmt::format("{:.1f} GB", double(bytes) / (1 << 30));
}

}  // namespace

void CopySteps::Swap(uint64_t now_ms) {
  if (!started_) {
    started_ = true;
    slot_start_ms_ = now_ms;
  }
  now_.ms = now_ms - slot_start_ms_;
  if (now_.ms < kSlotMs) return;
  ring_[next_] = now_;
  next_ = (next_ + 1) % kSlots;
  now_ = {};
  slot_start_ms_ = now_ms;
}

std::string CopySteps::Text() const {
  // The newest seconds first, until it is ten.
  Slot sum = now_;
  for (size_t i = 0; i < kSlots && sum.ms < kSlots * kSlotMs; ++i) {
    const Slot& slot = ring_[(next_ + kSlots - 1 - i) % kSlots];
    sum.ms += slot.ms;
    for (size_t s = 0; s < sum.steps.size(); ++s) {
      Step& to = sum.steps[s];
      const Step& from = slot.steps[s];
      to.done += from.done;
      to.current += from.current;
      to.bytes += from.bytes;
      for (size_t why = 0; why < to.skipped.size(); ++why) to.skipped[why] += from.skipped[why];
    }
  }

  std::string text = fmt::format("Copies in the last {} s: ", std::max<uint64_t>((sum.ms + 500) / 1000, 1));
  std::string left_out;
  for (size_t s = 0; s < sum.steps.size(); ++s) {
    const Step& step = sum.steps[s];
    text += fmt::format("{}{} {}", s ? ", " : "", kStepNames[s], step.done);
    if (step.done) text += fmt::format(" ({})", Size(step.bytes));
    if (step.current) text += fmt::format(" and {} times nothing new", step.current);

    uint64_t skipped = 0;
    std::array<size_t, size_t(CopySkip::kCount)> order;
    for (size_t why = 0; why < order.size(); ++why) {
      order[why] = why;
      skipped += step.skipped[why];
    }
    if (!skipped) continue;
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) { return step.skipped[a] > step.skipped[b]; });
    left_out += fmt::format("  Left out, {}: {} of {}", kStepNames[s], skipped, skipped + step.done);
    const char* separator = " (";
    for (size_t why : order) {
      if (!step.skipped[why]) break;
      left_out += fmt::format("{}{}: {}", separator, kSkipNames[why], step.skipped[why]);
      separator = ", ";
    }
    left_out += ")\n";
  }
  return text + "\n" + left_out;
}

}  // namespace rex::graphics
