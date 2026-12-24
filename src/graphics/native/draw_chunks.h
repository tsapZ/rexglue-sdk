#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

namespace rex::graphics::native {

// Consecutive draws of one render pass, by the index of their passes.
struct DrawChunk {
  size_t first = 0;
  uint32_t count = 0;
};

// Cuts the runs of draws that share a render pass into chunks another thread records while the
// frame is still being issued. Recorded and inline draws cannot be mixed in one render pass, so a
// run is either handed over completely, the last short chunk included, or not at all.
class DrawChunker {
 public:
  // Large enough that beginning, ending and executing a command buffer is small next to its draws,
  // small enough that the thread starts long before the run is over.
  static constexpr uint32_t kChunkDraws = 96;
  // Shorter runs are left to the command processor thread.
  static constexpr uint32_t kMinRunDraws = 32;

  // Whether `pass` can follow the draws added last without a gap.
  bool CanContinue(size_t pass) const { return open_ && pass == chunk_.first + chunk_.count; }

  // Starts a run with `pass`. The previous run must have been closed.
  void Begin(size_t pass) {
    chunk_ = {pass, 1};
    open_ = true;
    run_handed_over_ = false;
  }

  // Adds the next draw of the run; returns a chunk once one is full.
  std::optional<DrawChunk> Continue() {
    if (++chunk_.count < kChunkDraws) {
      return std::nullopt;
    }
    const DrawChunk full = chunk_;
    chunk_ = {full.first + full.count, 0};
    run_handed_over_ = true;
    return full;
  }

  // Ends the run; returns the rest of it if it has to be handed over too.
  std::optional<DrawChunk> Close() {
    const bool rest = open_ && chunk_.count && (run_handed_over_ || chunk_.count >= kMinRunDraws);
    open_ = false;
    return rest ? std::optional<DrawChunk>(chunk_) : std::nullopt;
  }

 private:
  DrawChunk chunk_;
  bool open_ = false;
  bool run_handed_over_ = false;
};

// How many of the chunks from `cursor` on make up exactly the `count` draws starting at pass
// `first`; 0 if they don't. Moves the cursor past chunks of earlier draws. `chunk_at(i)` returns
// chunk i of `chunk_count`, in the order they were cut.
template <typename ChunkAt>
size_t CountRunChunks(ChunkAt&& chunk_at, size_t chunk_count, size_t& cursor, size_t first,
                      size_t count) {
  while (cursor < chunk_count && chunk_at(cursor).first < first) {
    ++cursor;
  }
  const size_t end = first + count;
  size_t next = first;
  size_t chunks = 0;
  while (next < end && cursor + chunks < chunk_count) {
    const DrawChunk& chunk = chunk_at(cursor + chunks);
    if (chunk.first != next) {
      return 0;
    }
    next += chunk.count;
    ++chunks;
  }
  return next == end ? chunks : 0;
}

}  // namespace rex::graphics::native
