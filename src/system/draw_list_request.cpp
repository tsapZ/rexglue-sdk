/**
 * The request of game code for a frame's draw list, see rex/graphics/util/draw_list.h. Here and not beside the list
 * itself, as only the files of this folder are exported from the runtime library (like texture_patch.cpp).
 */

#include <atomic>
#include <mutex>
#include <utility>

#include <rex/graphics/util/draw_list.h>

namespace rex::graphics {
namespace {

std::atomic<bool> g_requested{false};  // looked at once per frame, without the lock
std::mutex g_lock;
std::filesystem::path g_file;

}  // namespace

void RequestDrawList(std::filesystem::path file) {
  std::lock_guard lock(g_lock);
  g_file = std::move(file);
  g_requested.store(true, std::memory_order_release);
}

bool TakeDrawListRequest(std::filesystem::path& file) {
  if (!g_requested.load(std::memory_order_acquire)) return false;
  std::lock_guard lock(g_lock);
  file = std::move(g_file);
  g_file.clear();
  g_requested.store(false, std::memory_order_relaxed);
  return true;
}

}  // namespace rex::graphics
