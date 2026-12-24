#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <mutex>
#include <span>
#include <vector>

#include <rex/thread.h>

#include "resolve_guest_memory.h"

namespace rex::graphics::native {

// A copy of a resolve on its way into guest memory. The inputs must stay valid until it is done.
struct ResolveConversion {
  // The submission that made the copy.
  uint64_t submission = 0;
  std::span<const uint8_t> pixels;
  std::span<const uint8_t> stencil;
  uint32_t stencil_width = 0;
  uint32_t scale_x = 1;
  uint32_t scale_y = 1;
  uint32_t pitch = 0;
  uint32_t width = 0;
  uint32_t height = 0;
  xenos::Endian128 endian = xenos::Endian128::kNone;
  bool depth = false;
  bool float_depth = false;
  // Where the converted bytes go, from the resolve's address on.
  TiledRows rows;

  // The result: rows.size bytes of guest memory, if `converted`.
  std::vector<uint8_t> guest;
  bool converted = false;
  std::atomic<bool> done{false};

  // Fills `guest`.
  void Convert();
};

// Converts resolves the guest's CPU reads into the guest's tiled layout on its own thread, ahead of
// the moment they have to be in guest memory: that moment stays the command processor thread's,
// which then only copies the bytes.
class ResolveConverter {
 public:
  ResolveConverter() = default;
  ~ResolveConverter();
  ResolveConverter(const ResolveConverter&) = delete;
  ResolveConverter& operator=(const ResolveConverter&) = delete;

  bool Initialize();
  void Push(std::shared_ptr<ResolveConversion> conversion);
  void Wait(const ResolveConversion& conversion);
  void WaitIdle();

 private:
  void Run();

  std::unique_ptr<rex::thread::Thread> thread_;
  std::mutex mutex_;
  std::condition_variable work_cond_;
  std::condition_variable done_cond_;
  std::deque<std::shared_ptr<ResolveConversion>> queue_;
  size_t outstanding_ = 0;
  bool stopping_ = false;
};

}  // namespace rex::graphics::native
