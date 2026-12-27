/**
 * The requests of game code for a refresh test, see rex/graphics/util/refresh_test.h. Here and not beside the test itself, as only the
 * files of this folder are exported from the runtime library (like draw_list_request.cpp).
 */

#include <atomic>
#include <mutex>
#include <utility>

#include <rex/graphics/util/refresh_test.h>

namespace rex::graphics {
namespace {

std::atomic<bool> g_requested{false};  // looked at once per frame, without the lock
std::atomic<uint64_t> g_frames{0};
std::mutex g_lock;
GpuRefresh g_what = GpuRefresh::kNothing;
uint32_t g_last_request = 0;
uint32_t g_done = 0;
std::string g_text;

}  // namespace

uint32_t RequestGpuRefresh(GpuRefresh what) {
  std::lock_guard lock(g_lock);
  g_what = what;
  if (!++g_last_request) ++g_last_request;
  g_requested.store(true, std::memory_order_release);
  return g_last_request;
}

bool GpuRefreshDone(uint32_t request, std::string& text) {
  std::lock_guard lock(g_lock);
  if (request == g_done) {
    text = g_text;
    return true;
  }
  text.clear();
  return request != g_last_request;
}

uint64_t GpuRefreshFrames() { return g_frames.load(std::memory_order_relaxed); }

void CountGpuRefreshFrame() { g_frames.fetch_add(1, std::memory_order_relaxed); }

GpuRefresh TakeGpuRefresh(uint32_t& request) {
  if (!g_requested.load(std::memory_order_acquire)) return GpuRefresh::kNothing;
  std::lock_guard lock(g_lock);
  g_requested.store(false, std::memory_order_relaxed);
  request = g_last_request;
  return std::exchange(g_what, GpuRefresh::kNothing);
}

void FinishGpuRefresh(uint32_t request, std::string text) {
  std::lock_guard lock(g_lock);
  g_done = request;
  g_text = std::move(text);
}

}  // namespace rex::graphics
