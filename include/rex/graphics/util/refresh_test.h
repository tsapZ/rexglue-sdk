#pragma once
/**
 * For reports about a wrong picture (Core of Light): is the fault old data on the graphics card? What the last frame drew with is compared
 * with what the game's memory holds now, then everything that came from the game's memory is loaded again. The answer is text: kinds,
 * addresses, sizes and formats of what was old, never its contents. The same reload without the comparing is there for the player.
 * Nothing here runs before it is asked for, but for one look at a flag per frame.
 */

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <tuple>
#include <vector>

namespace rex::graphics {

class RegisterFile;
class Shader;
class SharedMemory;
class TextureCache;
class CommandProcessor;

enum class GpuRefresh : uint32_t {
  kNothing,
  kCount,             // one whole frame's draws, and the ones that were left out
  kCompareAndReload,  // one more frame, what it drew with compared, then all loaded again
  kReload,            // only loaded again
};

// Any thread. One at a time: a new request takes the place of one that isn't done yet, which then ends without a text. The number is for
// GpuRefreshDone; never 0.
uint32_t RequestGpuRefresh(GpuRefresh what);
// Whether that request is over, and its lines (empty when another one took its place).
bool GpuRefreshDone(uint32_t request, std::string& text);
// Counts up with every frame the game shows.
uint64_t GpuRefreshFrames();

// For the GPU thread.
void CountGpuRefreshFrame();
GpuRefresh TakeGpuRefresh(uint32_t& request);
void FinishGpuRefresh(uint32_t request, std::string text);

// A buffer or texture the frame drew with.
struct RefreshRange {
  enum Kind : uint32_t { kVertices, kIndices, kTexture } kind;
  uint32_t address;
  uint32_t size;
};

struct RefreshResult {
  std::vector<std::string> old;  // a line for each thing whose data on the card was old, the first kMostNamed
  uint32_t old_count = 0;
  uint32_t buffers = 0, textures = 0;  // compared
  uint32_t skipped = 0;  // not comparable: written by the card itself, changed that very moment, or over the limit
  std::string cannot;    // what this renderer can't do, for the report
  static constexpr size_t kMostNamed = 12;
  void Old(std::string line) {
    ++old_count;
    if (old.size() < kMostNamed) old.push_back(std::move(line));
  }
};

// The pages of a piece of memory whose bytes on the card differ from the game's, and naming the ranges that have them.
class RefreshPages {
 public:
  // `card` and `memory`: the 4 KB page at `address`. Whether they differ.
  bool Compare(uint32_t address, const uint8_t* card, const uint8_t* memory);
  void Drop(uint32_t address) { pages_.erase(address >> 12); }
  void Name(const std::vector<RefreshRange>& ranges, RefreshResult& result) const;

 private:
  struct Page {
    uint32_t first, last;  // the first and last byte that differ
    bool zero;             // the card has only zeros there
  };
  std::map<uint32_t, Page> pages_;
};

// The part of the two renderers with a SharedMemory and a TextureCache, over what each has to do itself.
class RefreshCard {
 public:
  struct Rows {  // of one level of a texture in the buffer
    uint64_t offset;
    uint32_t row_bytes, pitch, rows;
  };
  virtual ~RefreshCard() = default;
  // A buffer of `bytes` the card can copy into, and the recording open.
  virtual bool Begin(uint64_t bytes) = 0;
  virtual void CopyPages(uint32_t address, uint32_t size, uint64_t offset) = 0;
  // The buffer, as the renderer has it (ID3D12Resource*, VkBuffer).
  virtual void* buffer() = 0;
  // Submits, waits, and gives the buffer until the next Begin; null when that failed.
  virtual const uint8_t* End() = 0;
};

// GPU command thread only.
class RefreshTest {
 public:
  bool running() const { return state_ == State::kFrame; }
  // At every swap, before IssueSwap.
  void Swap(CommandProcessor& processor);
  // After IssueSwap, with CommandProcessor::left_out_draws_: New Vulkan leaves a frame's last draws out only in there.
  void AfterSwap(uint64_t left_out);
  // After the backend has had the draw. `succeeded`: IssueDraw's answer.
  void Draw(const RegisterFile& regs, const Shader* vertex_shader, uint32_t index_base, uint32_t index_bytes, bool succeeded);

 private:
  enum class State { kIdle, kFrame, kSettling };
  void SpoilForTest(CommandProcessor& processor);

  State state_ = State::kIdle;
  GpuRefresh what_ = GpuRefresh::kNothing;
  uint32_t request_ = 0;
  uint32_t settle_ = 0;
  uint64_t mark_ = 0;
  uint32_t draws_ = 0, failed_ = 0;
  uint64_t left_out_at_start_ = 0;
  bool starting_ = false;
  bool counted_ = false;  // the frame of a kCount is over
  std::map<std::tuple<uint32_t, uint32_t, uint32_t>, uint32_t> ranges_;
  RefreshResult result_;
  std::vector<RefreshRange> Ranges();  // ranges_ as a list, and empties it
  uint32_t spoiled_ = 0;
  int spoil_state_ = 0;  // 1: the frame that shows what there is to spoil, 2: the one that loads it
  std::vector<std::pair<RefreshRange, std::vector<uint8_t>>> spoil_kept_;
};

// For the renderers with a SharedMemory and a TextureCache: CommandProcessor's RefreshCompareAndReload and RefreshSpoil.
void RefreshShared(SharedMemory& memory, TextureCache& textures, RefreshCard& card, bool compare, uint64_t mark,
                   const std::vector<RefreshRange>& buffers, RefreshResult& result);
bool RefreshSharedSpoil(SharedMemory& memory, TextureCache& textures, uint64_t mark, const RefreshRange& vertices, RefreshRange& texture);

}  // namespace rex::graphics
