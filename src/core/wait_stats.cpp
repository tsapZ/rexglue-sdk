/**
 * The guest wait-loop counters per host thread (wait_stats.h): registration and the log lines.
 */

#include <rex/thread/wait_stats.h>

#include <algorithm>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#endif

namespace rex::thread {
namespace {

struct Entry {
  WaitStats stats;
  std::string name;
  // What the last log line saw (only the logger touches these).
  uint64_t seen_step = 0, seen_gap = 0, seen_yield = 0, seen_sleep = 0, seen_waits = 0, seen_poll_yields = 0,
           seen_poll_naps = 0;
};

std::mutex g_mutex;
std::vector<std::unique_ptr<Entry>>* g_entries = nullptr;  // never freed: threads may still wait at exit

std::string CurrentThreadName() {
#if defined(_WIN32)
  // GetThreadDescription: Windows 10 1607 and later, looked up so older systems still start.
  using GetDescription = HRESULT(WINAPI*)(HANDLE, PWSTR*);
  static const auto get = reinterpret_cast<GetDescription>(
      reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription")));
  std::string name;
  PWSTR wide = nullptr;
  if (get && SUCCEEDED(get(GetCurrentThread(), &wide)) && wide) {
    for (const wchar_t* p = wide; *p && name.size() < 40; ++p) name.push_back(*p < 0x80 ? char(*p) : '?');
    LocalFree(wide);
  }
  if (name.empty()) name = "thread " + std::to_string(GetCurrentThreadId());
  return name;
#else
  char buffer[64] = {};
  if (pthread_getname_np(pthread_self(), buffer, sizeof(buffer)) != 0 || buffer[0] == 0) return "a thread";
  return buffer;
#endif
}

}  // namespace

WaitStats* RegisterWaitStats() {
  auto entry = std::make_unique<Entry>();
  entry->name = CurrentThreadName();
  WaitStats* stats = &entry->stats;
  std::lock_guard lock(g_mutex);
  if (!g_entries) g_entries = new std::vector<std::unique_ptr<Entry>>();
  g_entries->push_back(std::move(entry));
  return stats;
}

void LogWaitStats(double window_seconds) {
  struct Line {
    const Entry* entry;
    uint64_t step, gap, yield, sleep, waits, poll_yields, poll_naps;
    uint64_t total_ns() const { return step + gap + yield + sleep; }
  };
  std::vector<Line> lines;
  {
    std::lock_guard lock(g_mutex);
    if (!g_entries) return;
    for (auto& e : *g_entries) {
      const auto load = [](const std::atomic<uint64_t>& c) { return c.load(std::memory_order_relaxed); };
      const uint64_t step = load(e->stats.spin_step_ns), gap = load(e->stats.spin_gap_ns),
                     yield = load(e->stats.spin_yield_ns), sleep = load(e->stats.spin_sleep_ns),
                     waits = load(e->stats.spin_waits), poll_yields = load(e->stats.poll_yields),
                     poll_naps = load(e->stats.poll_naps);
      lines.push_back({e.get(), step - e->seen_step, gap - e->seen_gap, yield - e->seen_yield, sleep - e->seen_sleep,
                       waits - e->seen_waits, poll_yields - e->seen_poll_yields, poll_naps - e->seen_poll_naps});
      e->seen_step = step;
      e->seen_gap = gap;
      e->seen_yield = yield;
      e->seen_sleep = sleep;
      e->seen_waits = waits;
      e->seen_poll_yields = poll_yields;
      e->seen_poll_naps = poll_naps;
    }
  }
  if (window_seconds <= 0) return;  // only the baseline
  // The busiest first: spin time, then polls (a poll's time isn't measured, its count is).
  std::sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) {
    if (a.total_ns() != b.total_ns()) return a.total_ns() > b.total_ns();
    return a.poll_yields + a.poll_naps > b.poll_yields + b.poll_naps;
  });
  const double window_ns = window_seconds * 1e9;
  int shown = 0;
  for (const Line& l : lines) {
    if (shown == 4) break;
    const double share = 100.0 * double(l.total_ns()) / window_ns;
    const double polls_per_s = double(l.poll_yields + l.poll_naps) / window_seconds;
    if (share < 1.0 && polls_per_s < 100.0) continue;
    spdlog::info(
        "Waits on '{}' over {:.0f} s: {:.0f} % of the time in guest wait loops (stepping {:.0f} %, between steps "
        "{:.0f} %, yielding {:.0f} %, sleeping {:.0f} %), {:.0f} waits/s; yield polls {:.0f}/s, of them naps {:.0f}/s",
        l.entry->name, window_seconds, share, 100.0 * double(l.step) / window_ns, 100.0 * double(l.gap) / window_ns,
        100.0 * double(l.yield) / window_ns, 100.0 * double(l.sleep) / window_ns, double(l.waits) / window_seconds,
        polls_per_s, double(l.poll_naps) / window_seconds);
    ++shown;
  }
  if (shown == 0) spdlog::info("Waits over {:.0f} s: no thread spent 1 % of the time in a guest wait loop", window_seconds);
}

}  // namespace rex::thread
