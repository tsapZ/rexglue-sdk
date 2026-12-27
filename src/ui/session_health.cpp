/**
 ******************************************************************************
 * ReXGlue SDK: Skylanders fork                                               *
 ******************************************************************************
 * Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors        *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

#include <chrono>
#include <cstdlib>
#include <ctime>
#include <fstream>
#include <iterator>
#include <mutex>
#include <string>

#include <rex/logging.h>
#include <rex/platform.h>
#include <rex/ui/session_health.h>

#if REX_PLATFORM_WIN32
#include <windows.h>

#include <psapi.h>
#include <tlhelp32.h>
#else
#include <filesystem>
#endif

namespace rex::ui {
namespace {

constexpr int64_t kEveryUs = 600000000;

std::mutex g_mutex;
SessionHealth g_health;

int64_t NowUs() {
  return std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}

// The time of day of a moment on the steady clock, as the log's own lines have it.
std::string TimeOfDay(int64_t at_us, int64_t now_us) {
  const std::time_t when = std::time(nullptr) - std::time_t((now_us - at_us) / 1000000);
  std::tm parts = {};
#if REX_PLATFORM_WIN32
  localtime_s(&parts, &when);
#else
  localtime_r(&when, &parts);
#endif
  char text[16];
  return std::strftime(text, sizeof(text), "%H:%M:%S", &parts) ? text : "?";
}

struct Program {
  uint64_t memory_mb = 0;
  uint64_t handles = 0;
  uint64_t threads = 0;
};

Program Measure() {
  Program p;
#if REX_PLATFORM_WIN32
  PROCESS_MEMORY_COUNTERS_EX memory = {};
  if (GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory))) {
    p.memory_mb = memory.PrivateUsage >> 20;
  }
  DWORD handles = 0;
  if (GetProcessHandleCount(GetCurrentProcess(), &handles)) p.handles = handles;
  const HANDLE list = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
  if (list != INVALID_HANDLE_VALUE) {
    PROCESSENTRY32W entry = {};
    entry.dwSize = sizeof(entry);
    for (BOOL more = Process32FirstW(list, &entry); more; more = Process32NextW(list, &entry)) {
      if (entry.th32ProcessID != GetCurrentProcessId()) continue;
      p.threads = entry.cntThreads;
      break;
    }
    CloseHandle(list);
  }
#else
  std::ifstream status("/proc/self/status");
  for (std::string line; std::getline(status, line);) {
    if (line.rfind("RssAnon:", 0) == 0) p.memory_mb = std::strtoull(line.c_str() + 8, nullptr, 10) >> 10;
    if (line.rfind("Threads:", 0) == 0) p.threads = std::strtoull(line.c_str() + 8, nullptr, 10);
  }
  std::error_code ec;
  const std::filesystem::directory_iterator open("/proc/self/fd", ec);
  if (!ec) p.handles = uint64_t(std::distance(begin(open), end(open)));
#endif
  return p;
}

void Write(const SessionHealth::Summary& s, int64_t now_us, const char* why) {
  std::string gaps;
  for (const SessionHealth::Moment& gap : s.gaps) {
    if (gap.at_us) gaps += fmt::format("{}{:.0f} ms at {}", gaps.empty() ? "" : ", ", gap.value, TimeOfDay(gap.at_us, now_us));
  }
  REXLOG_INFO("Session ({}): {:.1f} pictures a second reached the screen over {:.0f} s, longest without a new one {}", why,
              s.pictures_per_second, s.seconds, gaps.empty() ? "none" : gaps);
  const Program p = Measure();
  REXLOG_INFO("Session ({}): slowest ten seconds {}; {} MB of memory, {} handles, {} threads", why,
              s.slowest.at_us ? fmt::format("{:.1f} a second at {}", s.slowest.value, TimeOfDay(s.slowest.at_us, now_us))
                              : std::string("none yet"),
              p.memory_mb, p.handles, p.threads);
}

}  // namespace

void NoteSessionPicture() {
  const int64_t now_us = NowUs();
  SessionHealth::Summary s;
  {
    std::lock_guard lock(g_mutex);
    g_health.Picture(now_us);
    if (g_health.LengthUs(now_us) < kEveryUs) return;
    s = g_health.Summarize(now_us);
    g_health.Reset(now_us);
  }
  Write(s, now_us, "every 10 minutes");
}

void LogSessionHealth(const char* why) {
  const int64_t now_us = NowUs();
  SessionHealth::Summary s;
  {
    std::lock_guard lock(g_mutex);
    s = g_health.Summarize(now_us);
    g_health.Reset(now_us);
  }
  Write(s, now_us, why);
}

}  // namespace rex::ui
