/**
 * The guest wait-loop counters per host thread (wait_stats.h): registration and the log lines.
 */

#include <rex/thread/wait_stats.h>

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>

#include <spdlog/spdlog.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <pthread.h>
#include <unistd.h>
#if defined(__linux__)
#include <sys/syscall.h>
#endif
#endif

namespace rex::thread {
namespace {

struct Entry {
  WaitStats stats;
  std::string name;
  bool alive = true;  // under Mutex(): false once the thread ended
#if defined(_WIN32)
  HANDLE handle = nullptr;  // for the thread's current name; closed with the entry
  DWORD id = 0;
#elif defined(__linux__)
  long tid = 0;  // /proc/self/task/<tid>/comm holds the current name
#endif
  // What the last log line saw (only the logger touches these).
  uint64_t seen_step = 0, seen_gap = 0, seen_yield = 0, seen_sleep = 0, seen_waits = 0;
  uint64_t seen_polls = 0, seen_poll_gap = 0, seen_poll_yield = 0, seen_poll_nap = 0;
};

// Never destroyed: threads may still end after the statics are gone.
std::mutex& Mutex() {
  static auto* mutex = new std::mutex();
  return *mutex;
}
std::vector<Entry*>& Entries() {
  static auto* entries = new std::vector<Entry*>();
  return *entries;
}

// Marks this thread's entry as ended when the thread ends; the logger frees it after its last line.
struct Holder {
  Entry* entry = nullptr;
  ~Holder() {
    if (!entry) return;
    std::lock_guard lock(Mutex());
    entry->alive = false;
  }
};
thread_local Holder t_holder;

// The thread's name as it is now (the guest often names a thread after it already started).
void RefreshName(Entry& e) {
#if defined(_WIN32)
  // GetThreadDescription: Windows 10 1607 and later, looked up so older systems still start.
  using GetDescription = HRESULT(WINAPI*)(HANDLE, PWSTR*);
  static const auto get = reinterpret_cast<GetDescription>(
      reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription")));
  std::string name;
  PWSTR wide = nullptr;
  if (get && e.handle && SUCCEEDED(get(e.handle, &wide)) && wide) {
    for (const wchar_t* p = wide; *p && name.size() < 40; ++p) name.push_back(*p < 0x80 ? char(*p) : '?');
    LocalFree(wide);
  }
  e.name = name.empty() ? "thread " + std::to_string(e.id) : name;
#elif defined(__linux__)
  char path[64];
  std::snprintf(path, sizeof(path), "/proc/self/task/%ld/comm", e.tid);
  std::string name;
  if (FILE* f = std::fopen(path, "r")) {
    char buffer[64] = {};
    if (std::fgets(buffer, sizeof(buffer), f)) name = buffer;
    std::fclose(f);
  }
  while (!name.empty() && (name.back() == '\n' || name.back() == '\r')) name.pop_back();
  e.name = name.empty() ? "thread " + std::to_string(e.tid) : name;
#else
  (void)e;  // named once, at registration
#endif
}

}  // namespace

WaitStats* RegisterWaitStats() {
  if (t_holder.entry) return &t_holder.entry->stats;
  auto* e = new Entry();
#if defined(_WIN32)
  e->id = GetCurrentThreadId();
  DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &e->handle,
                  THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0);
  RefreshName(*e);
#elif defined(__linux__)
  e->tid = long(syscall(SYS_gettid));
  RefreshName(*e);
#else
  char buffer[64] = {};
  if (pthread_getname_np(pthread_self(), buffer, sizeof(buffer)) == 0 && buffer[0]) e->name = buffer;
  if (e->name.empty()) e->name = "thread " + std::to_string(Entries().size());
#endif
  {
    std::lock_guard lock(Mutex());
    Entries().push_back(e);
  }
  t_holder.entry = e;
  return &e->stats;
}

void LogWaitStats(double window_seconds) {
  struct Line {
    std::string name;
    uint64_t step, gap, yield, sleep, waits, polls, poll_gap, poll_yield, poll_nap;
    uint64_t spin_ns() const { return step + gap + yield + sleep; }
    uint64_t poll_ns() const { return poll_gap + poll_yield + poll_nap; }
    uint64_t total_ns() const { return spin_ns() + poll_ns(); }
  };
  std::vector<Line> lines;
  {
    std::lock_guard lock(Mutex());
    auto& entries = Entries();
    for (Entry* e : entries) {
      const auto load = [](const std::atomic<uint64_t>& c) { return c.load(std::memory_order_relaxed); };
      const uint64_t step = load(e->stats.spin_step_ns), gap = load(e->stats.spin_gap_ns),
                     yield = load(e->stats.spin_yield_ns), sleep = load(e->stats.spin_sleep_ns),
                     waits = load(e->stats.spin_waits), polls = load(e->stats.polls),
                     poll_gap = load(e->stats.poll_gap_ns), poll_yield = load(e->stats.poll_yield_ns),
                     poll_nap = load(e->stats.poll_nap_ns);
      if (window_seconds > 0) {
        if (e->alive) RefreshName(*e);
        lines.push_back({e->name, step - e->seen_step, gap - e->seen_gap, yield - e->seen_yield,
                         sleep - e->seen_sleep, waits - e->seen_waits, polls - e->seen_polls,
                         poll_gap - e->seen_poll_gap, poll_yield - e->seen_poll_yield, poll_nap - e->seen_poll_nap});
      }
      e->seen_step = step;
      e->seen_gap = gap;
      e->seen_yield = yield;
      e->seen_sleep = sleep;
      e->seen_waits = waits;
      e->seen_polls = polls;
      e->seen_poll_gap = poll_gap;
      e->seen_poll_yield = poll_yield;
      e->seen_poll_nap = poll_nap;
    }
    // Ended threads: their last counts are in this round, then they go.
    entries.erase(std::remove_if(entries.begin(), entries.end(),
                                 [](Entry* e) {
                                   if (e->alive) return false;
#if defined(_WIN32)
                                   if (e->handle) CloseHandle(e->handle);
#endif
                                   delete e;
                                   return true;
                                 }),
                  entries.end());
  }
  if (window_seconds <= 0) return;  // only the baseline
  std::sort(lines.begin(), lines.end(), [](const Line& a, const Line& b) { return a.total_ns() > b.total_ns(); });
  const double window_ns = window_seconds * 1e9;
  const auto pct = [window_ns](uint64_t ns) { return 100.0 * double(ns) / window_ns; };
  int shown = 0;
  for (const Line& l : lines) {
    if (shown == 4 || pct(l.total_ns()) < 1.0) break;
    spdlog::info(
        "Waits on '{}' over {:.0f} s: {:.0f} % of the time in guest wait loops. Spin waits {:.0f}/s: stepping "
        "{:.0f} %, between steps {:.0f} %, yielding {:.0f} %, sleeping {:.0f} %. Yield polls {:.0f}/s: between "
        "polls {:.0f} %, yielding {:.0f} %, napping {:.0f} %",
        l.name, window_seconds, pct(l.total_ns()), double(l.waits) / window_seconds, pct(l.step), pct(l.gap),
        pct(l.yield), pct(l.sleep), double(l.polls) / window_seconds, pct(l.poll_gap), pct(l.poll_yield),
        pct(l.poll_nap));
    ++shown;
  }
  if (shown == 0) spdlog::info("Waits over {:.0f} s: no thread spent 1 % of the time in a guest wait loop", window_seconds);
}

}  // namespace rex::thread
