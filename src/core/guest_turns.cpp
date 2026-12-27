/**
 * Guest threads in turn on real threads (guest_turns.h). The decisions are turn_order.cpp's.
 *
 * One mutex guards everything and is a leaf: nothing in here takes another lock while holding it.
 * Whoever gives up the turn picks the next thread itself and wakes it; the keeper thread only does
 * what takes real time (waiting for the clock) and looks for a turn that is stuck.
 */

#include <rex/thread/guest_turns.h>

#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <set>
#include <thread>
#include <unordered_map>
#include <utility>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/thread.h>
#include <rex/thread/spin_pause.h>

#if defined(_WIN32)
#include <windows.h>
#endif

REXCVAR_DEFINE_BOOL(guest_threads_in_turn, false, "Kernel",
                    "Experimental: run the game's threads one at a time in a fixed order and count "
                    "guest time by frames, so the same input gives the same game")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_DOUBLE(guest_turns_fps, 0.0, "Kernel",
                      "guest_threads_in_turn: guest frames in a second of guest time (0 = "
                      "frame_rate_limit, or 30). With a higher frame_rate_limit the game runs that "
                      "much faster than real time")
    .range(0.0, 1000.0);
REXCVAR_DEFINE_BOOL(guest_turns_pin_gpu, true, "Kernel",
                    "guest_threads_in_turn: the GPU's command thread works only while no guest "
                    "thread does, so its results come at fixed places. Off = faster, not exact")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(guest_turns_gpu_beside, true, "Kernel",
                    "guest_turns_pin_gpu: the GPU's command thread works beside the guest threads, only "
                    "what the guest can see of it waits for the fixed places. Off = it does not work "
                    "while a guest thread does")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(guest_turns_stuck_ms, 250, "Kernel",
                     "guest_threads_in_turn: a thread that loops in one place this long without "
                     "giving up its turn loses it, so the game goes on but is no longer exact (0 = "
                     "never)")
    .range(0, 60000);
REXCVAR_DEFINE_INT32(guest_turns_beside, 1, "Kernel",
                     "guest_threads_in_turn: work of the game's threads that may overlap, because it shares nothing "
                     "until it is done; the order stays fixed. A sum of 1 = the job queue's packets, 2 = mixing the "
                     "sound; 0 = never two threads at once. Two linked copies need the same value")
    .range(0, 3)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(guest_turns_beside_jitter, 0, "Kernel",
                     "guest_turns_beside: a test. Every such piece of work is held up by chance for up to this many "
                     "microseconds; two runs with the same input must still be the same")
    .range(0, 100000)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(guest_turns_times, false, "Kernel",
                    "guest_threads_in_turn: every 10 s the log says where a frame's time goes: each "
                    "thread's own work, the hand-overs, the waits for the GPU and for the clock")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_BOOL(guest_turns_places, false, "Kernel",
                    "guest_turns_times: also each thread's atomics, memory barriers and kernel calls, by their "
                    "place in the game's code, and which of them ended its work beside the others. Costs speed")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::thread::turns {
namespace {

using Real = std::chrono::steady_clock;
using Lock = std::unique_lock<std::mutex>;

// 2012-01-01 12:00 UTC as a FILETIME: the same in every run. A session of two copies would agree on
// one instead.
constexpr uint64_t kSystemTimeBase = 129698928000000000ull;
// Not 0, which code takes for "never set".
constexpr uint64_t kStartTicks = 10 * kTicksPerSecond;
// Real time the clock may lag behind before the rest is forgotten: a slow frame is made up for, a
// long load isn't.
constexpr auto kMaxLag = std::chrono::milliseconds(40);

// Clock reads in one turn before a loop on the clock is assumed.
constexpr uint32_t kReadsPerTurn = 1024;
constexpr uint32_t kHintsPerTurn = 64;
constexpr auto kGpuLate = std::chrono::seconds(5);
constexpr auto kHelperLate = std::chrono::seconds(15);  // the graphics card's setup is one of them

std::atomic<bool> g_on{false};
bool g_places = false;  // set before the first guest thread, then only read

struct Record : Thread {
  std::atomic<uint32_t> go{0};
  std::atomic<bool> turn{false};    // has it; written by whoever hands it over
  std::atomic<bool> astray{false};  // lost it while running
  // The rest is the thread's own.
  uint64_t charge = 0;  // guest time used in this turn and not yet on the clock
  uint32_t reads = 0;
  uint32_t looks = 0;
  uint32_t pause_site = 0;  // the last cctpl
  uint32_t spin_count = 0;
  bool arriving = false;  // a helper that isn't at its first wait yet
  // guest_turns_times. resumed: its own; the rest under the lock.
  Real::time_point resumed{};
  Real::duration worked{};
  uint32_t turns = 0;
  bool beside = false;      // its own: from BesideBegin to its next place in the order
  uint32_t jitter = 0;      // its own: the last random number
  Real::time_point left{};  // its own: when it went beside
  Real::duration beside_time{};
  uint32_t besides = 0;
  uint32_t again = 0;         // its own: the kind of work BesideAgain goes on with
  uint64_t beside_now = 0;    // its own: the clock while it is beside
  uint32_t beside_reads = 0;  // its own; not `reads`, which whoever hands it the turn clears at any moment meanwhile
  // guest_turns_places, by InOrder's site. The report clears them from another thread.
  std::mutex places_mutex;
  std::unordered_map<uint32_t, uint32_t> places;
  std::unordered_map<uint32_t, uint32_t> ends;
#if defined(_WIN32)
  HANDLE handle = nullptr;
#endif
};

Record& Of(Thread& t) {
  return static_cast<Record&>(t);
}

struct Baton {
  std::mutex mutex;
  std::condition_variable keeper;  // something for the keeper to do
  std::condition_variable gpu;     // for the GPU's command thread
  TurnOrder order;
  std::vector<Record*> records;  // all there ever were: a waker may still hold one after its end
  bool free = false;             // LetGo
  bool started = false;          // a guest thread has had its turn: the clock may move
  int arriving = 0;
  Real::time_point arrive_until{};
  uint32_t outsiders = 0;

  std::atomic<uint64_t> now{kStartTicks};
  void (*listener)(void*, uint64_t) = nullptr;
  void* listener_context = nullptr;
  Real::time_point anchor_real{};
  uint64_t anchor_ticks = kStartTicks;
  double speed = 1.0;
  uint64_t frame_due = 0;

  bool pin_gpu = false;
  bool gpu_beside = false;  // only with pin_gpu
  Record* gpu_thread = nullptr;
  uint64_t gpu_submitted = 0;
  uint64_t gpu_done = 0;
  uint64_t gpu_round = 0;
  bool gpu_stalled = false;
  bool gpu_open = false;  // it may work
  bool gpu_late = false;  // it took too long: others go on without it
  bool draining = false;
  bool drain_wanted = false;
  Real::time_point drain_start{};

  uint64_t serial = 0;  // of the turns given

  uint32_t beside_kinds = 0;
  int32_t beside_jitter = 0;
  int beside = 0;  // threads running without the turn now
  std::condition_variable all_in;

  // guest_turns_times: since the last report.
  bool times = false;
  Record* holder = nullptr;  // whose turn is being timed
  Real::time_point granted{};
  Real::time_point closed{};  // the end of the last turn
  bool gap_drained = false;   // the GPU was waited for since then
  Real::duration waking{}, gpu_wait{}, clock_wait{}, beside_wait{};
  bool late = false;  // the one timed was still beside when its turn came
  uint64_t times_frames = 0, times_drains = 0;
  Real::time_point times_since{};

  // The turn of the one timed has ended.
  void CloseTurn() {
    const auto time = Real::now();
    // Not resumed yet although it ends: taken away, or ended from outside.
    const auto start = std::max(granted, holder->resumed);
    (late ? beside_wait : waking) += start - granted;
    holder->worked += time - start;
    ++holder->turns;
    holder = nullptr;
    closed = time;
    gap_drained = draining;
  }

  void OpenTurn(Record& r) {
    granted = Real::now();
    if (closed != Real::time_point{}) (gap_drained ? gpu_wait : clock_wait) += granted - closed;
    holder = &r;
    late = false;
  }

  // At the end of a frame, on the thread that has the turn. Empty: not yet.
  std::string TimesReport() {
    if (!times) return {};
    const auto time = Real::now();
    if (times_since == Real::time_point{}) times_since = time;
    ++times_frames;
    const auto passed = time - times_since;
    if (passed < std::chrono::seconds(10)) return {};
    const auto ms = [this](Real::duration d) {
      return std::chrono::duration<double, std::milli>(d).count() / double(times_frames);
    };
    std::vector<Record*> busy;
    Real::duration work{};
    uint32_t given = 0;
    for (Record* r : records) {
      if (!r->turns) continue;
      busy.push_back(r);
      work += r->worked;
      given += r->turns;
    }
    std::sort(busy.begin(), busy.end(), [](const Record* a, const Record* b) { return a->worked > b->worked; });
    std::string text = fmt::format(
        "guest_threads_in_turn: {} frames, {:.2f} ms each: guest work {:.2f}, waking the next thread {:.2f} ({:.1f} turns), "
        "waiting for the GPU {:.2f} ({:.1f} times), for the clock {:.2f}, for work beside {:.2f}",
        times_frames, ms(passed), ms(work), ms(waking), double(given) / double(times_frames), ms(gpu_wait),
        double(stats.drains - times_drains) / double(times_frames), ms(clock_wait), ms(beside_wait));
    for (Record* r : busy) {
      if (ms(r->worked) >= 0.02 || r->besides) {
        text += fmt::format("\n  {:6.2f} ms in {:5.1f} turns: {:X} {}", ms(r->worked), double(r->turns) / double(times_frames), r->id,
                            NameOf(*r));
        if (r->besides) {
          text += fmt::format(", {:.2f} ms beside in {:.1f} pieces", ms(r->beside_time), double(r->besides) / double(times_frames));
        }
        if (g_places) {
          Lock lock(r->places_mutex);
          text += PlacesReport("places", r->places, 30);
          text += PlacesReport("its work beside ended at", r->ends, 10);
        }
      }
      r->beside_time = {};
      r->besides = 0;
      r->worked = {};
      r->turns = 0;
    }
    times_frames = 0;
    times_drains = stats.drains;
    waking = gpu_wait = clock_wait = beside_wait = {};
    times_since = time;
    return text;
  }

  // The most frequent places a frame, then clears them.
  std::string PlacesReport(const char* what, std::unordered_map<uint32_t, uint32_t>& places, size_t most) const {
    if (places.empty()) return {};
    std::vector<std::pair<uint32_t, uint32_t>> list(places.begin(), places.end());
    places.clear();
    std::sort(list.begin(), list.end(),
              [](const auto& a, const auto& b) { return a.second != b.second ? a.second > b.second : a.first < b.first; });
    uint64_t sum = 0;
    for (const auto& [site, count] : list) sum += count;
    std::string text =
        fmt::format("\n      {}: {:.1f} a frame at {} addresses:", what, double(sum) / double(times_frames), list.size());
    if (list.size() > most) list.resize(most);
    for (const auto& [site, count] : list) {
      const std::string name = site == kSiteXma ? "XMA" : site == kSiteGpu ? "GPU" : fmt::format("{:08X}", site);
      text += fmt::format(" {} {:.1f}", name, double(count) / double(times_frames));
    }
    return text;
  }

  // Under the lock, so the handle is still open.
  static std::string NameOf(const Record& r) {
    std::string name;
#if defined(_WIN32)
    // Windows 10 1607 and later, looked up so older systems still start.
    using GetDescription = HRESULT(WINAPI*)(HANDLE, PWSTR*);
    static const auto get = reinterpret_cast<GetDescription>(
        reinterpret_cast<void*>(GetProcAddress(GetModuleHandleW(L"kernel32.dll"), "GetThreadDescription")));
    PWSTR wide = nullptr;
    if (get && r.handle && SUCCEEDED(get(r.handle, &wide)) && wide) {
      for (const wchar_t* p = wide; *p && name.size() < 40; ++p) name.push_back(*p < 0x80 ? char(*p) : '?');
      LocalFree(wide);
    }
#endif
    return name.empty() ? (r.lane == Lane::kHelper ? "helper" : "guest") : name;
  }
  Stats stats;
  bool trace = false;
  std::vector<Handover> handovers;

  // The keeper's look at a turn that doesn't end.
  uint64_t watched_serial = 0;
  Real::time_point watched_since{};
  int keeps = 0;  // KeepTurn scopes open now
  uintptr_t pc_low = 0, pc_high = 0;
  std::set<uintptr_t> told;
  // Its look at frames that do not end (WatchFrames).
  uint64_t still_frame = 0, still_serial = 0, still_now = 0;
  Real::time_point still_since{};
  int still_told = 0;

  void Wake(Record& r) {
    r.go.store(1, std::memory_order_release);
    r.go.notify_one();
  }

  void Grant(Thread& t) {
    Record& r = Of(t);
    if (trace) handovers.push_back({t.id, order.last_reason(), order.now()});
    order.Grant(t);
    ++serial;
    // Not from its creation on: the title's first thread is created suspended, and how long the
    // host then takes to resume it must not count.
    if (!started && t.lane == Lane::kGuest) {
      started = true;
      anchor_real = Real::now();
      anchor_ticks = order.now();
    }
    r.reads = 0;
    r.looks = 0;
    r.turn.store(true, std::memory_order_relaxed);
    if (times) OpenTurn(r);
    Wake(r);
  }

  void Advance(uint64_t when) {
    const uint64_t before = order.now();
    order.AdvanceTo(when);
    now.store(order.now(), std::memory_order_relaxed);
    if (listener && before / kTicksPerMs != order.now() / kTicksPerMs) {
      listener(listener_context, order.now());
    }
  }

  // Real time until the clock may show `when`; zero or less: now.
  Real::duration RealUntil(uint64_t when) {
    const auto real = [this](uint64_t ticks) {
      const double seconds =
          double(int64_t(ticks - anchor_ticks)) / (double(kTicksPerSecond) * speed);
      return anchor_real + std::chrono::duration_cast<Real::duration>(
                               std::chrono::duration<double>(seconds));
    };
    const auto lag = Real::now() - real(order.now());
    if (lag > kMaxLag) anchor_real += lag - kMaxLag;
    return real(when) - Real::now();
  }

  bool GpuBusy() const {
    return pin_gpu && gpu_thread && !gpu_late && gpu_thread->state == State::kOutside &&
           (gpu_submitted != gpu_done || gpu_stalled);
  }

  void StartDrain() {
    draining = true;
    gap_drained = true;
    drain_wanted = false;
    drain_start = Real::now();
    gpu_open = true;
    gpu_stalled = false;
    ++gpu_round;
    ++stats.drains;
    gpu.notify_all();
    keeper.notify_all();  // it watches the time
  }

  // The GPU works and no guest thread has the turn. True: it is through.
  bool StepDrain() {
    Record& g = *gpu_thread;
    if (g.state == State::kReady && !g.passed && !g.suspends) {
      Grant(g);  // its interrupt
      return false;
    }
    // Its interrupt code waits for something: only the others can help.
    const bool blocked = g.state != State::kOutside;
    if (!blocked && gpu_submitted != gpu_done && !gpu_stalled && !gpu_late) return false;
    draining = false;
    if (!gpu_late) gpu_open = false;
    order.NoteDrained();
    return true;
  }

  // After every change: gives the turn to the next thread if nobody has it.
  void Settle() {
    if (holder && order.running() != holder) CloseTurn();
    for (;;) {
      for (Thread* t : order.TakeWoken()) Wake(Of(*t));
      if (order.running() || free || arriving > 0) return;
      // What the GPU did is handed out while nobody runs, not while somebody beside may look at it. Return comes by here again.
      if (beside > 0 && (draining || drain_wanted)) return;
      if (draining && !StepDrain()) return;
      if (drain_wanted) {
        if (GpuBusy()) return StartDrain();
        drain_wanted = false;
      }
      const Choice next = order.Next(GpuBusy());
      switch (next.what) {
        case Choice::What::kThread:
          return Grant(*next.thread);
        case Choice::What::kDrain:
          if (beside > 0) return;
          return StartDrain();
        case Choice::What::kTime:
        case Choice::What::kPollTime:
          if (!started) return;  // no time passes before the title's first thread
          if (RealUntil(next.until) > Real::duration::zero()) {
            keeper.notify_all();
            return;
          }
          Advance(next.until);
          if (next.what == Choice::What::kPollTime) order.NotePollTime();
          break;
        case Choice::What::kIdle:
          return;
      }
    }
  }

  // Waits for the turn, or for the end of a host thread's wait. Unlocks.
  void Sleep(Record& me, Lock& lock) {
    lock.unlock();
    // Most hand-overs come back within microseconds: look for a moment before sleeping.
    for (int i = 0; i < 200 && !me.go.load(std::memory_order_acquire); ++i) CpuRelaxHint();
    while (!me.go.load(std::memory_order_acquire)) me.go.wait(0, std::memory_order_acquire);
    if (times) me.resumed = Real::now();
    me.go.store(0, std::memory_order_relaxed);
  }

  // The end of a thread's work beside the others: it goes on with its turn.
  void Return(Record& me, Lock& lock) {
    me.beside = false;
    --beside;
    if (times) {
      me.beside_time += Real::now() - me.left;
      ++me.besides;
      if (order.running() == &me) late = true;
    }
    if (!beside) all_in.notify_all();
    Settle();
    Sleep(me, lock);  // its turn has come already, or it comes
    lock.lock();
  }

  // The turn was lent while the thread went on: back into line. Every call from outside starts
  // with this.
  void Regain(Record& me, Lock& lock) {
    if (me.beside) Return(me, lock);
    if (me.state != State::kAstray || free) return;
    me.astray.store(false, std::memory_order_relaxed);
    order.MakeReady(me);
    Settle();
    Sleep(me, lock);
    lock.lock();
  }

  void Flush(Record& me) {
    if (order.running() != &me || !me.charge) return;
    const uint64_t charge = me.charge;
    me.charge = 0;
    Advance(order.now() + charge);
  }

  // Unlocks; returns with the turn.
  void Pass(Record& me, Lock& lock, Reason reason) {
    Flush(me);
    me.turn.store(false, std::memory_order_relaxed);
    order.Pass(me, reason);
    Settle();
    Sleep(me, lock);
  }
  void Offer(Record& me, Lock& lock, Reason reason) {
    Flush(me);
    me.turn.store(false, std::memory_order_relaxed);
    order.Offer(me, reason);
    Settle();
    Sleep(me, lock);
  }
  void Acquire(Record& me, Lock& lock) {
    me.wants_turn = true;
    order.MakeReady(me);
    Settle();
    Sleep(me, lock);
  }

  void NoteOutside(const Record& me) {
    if (order.running() != &me && started) ++stats.outside;
  }

  uintptr_t WhereIs(const Record& r) const {
#if defined(_WIN32) && defined(_M_X64)
    if (!r.handle || SuspendThread(r.handle) == DWORD(-1)) return 0;
    // Nothing that may take a lock until it goes on: it could hold that lock.
    CONTEXT context;
    context.ContextFlags = CONTEXT_CONTROL;
    const BOOL ok = GetThreadContext(r.handle, &context);
    ResumeThread(r.handle);
    return ok ? uintptr_t(context.Rip) : 0;
#else
    (void)r;
    return 0;
#endif
  }

  // On the keeper, while somebody has the turn. A loop in one place: its turn is taken after
  // stuck_ms. Anything else gets 20 times as long: a load that computes isn't stuck.
  void Watch(Lock& lock) {
    const int32_t stuck_ms = REXCVAR_GET(guest_turns_stuck_ms);
    Record* r = static_cast<Record*>(order.running());
    const auto time = Real::now();
    if (watched_serial != serial || keeps) {
      watched_serial = serial;
      watched_since = time;
      pc_low = ~uintptr_t(0);
      pc_high = 0;
      return;
    }
    if (stuck_ms <= 0 || !r) return;
    if (const uintptr_t pc = WhereIs(*r)) {
      pc_low = std::min(pc_low, pc);
      pc_high = std::max(pc_high, pc);
    }
    const auto lasted = time - watched_since;
    const bool one_place = pc_high && pc_high - pc_low <= 2048;
    if (lasted < std::chrono::milliseconds(stuck_ms) * (one_place ? 1 : 20)) return;
    ++stats.lent;
    r->turn.store(false, std::memory_order_relaxed);
    r->astray.store(true, std::memory_order_relaxed);
    order.Lend(*r);
    const uint32_t id = r->id;
    const uintptr_t pc = pc_high ? pc_low : 0;
    const bool tell = told.insert(pc >> 11).second;
    Settle();
    if (!tell) return;
    // Without the lock: the module's name takes the loader's lock.
    lock.unlock();
    const auto ms = std::chrono::duration_cast<std::chrono::milliseconds>(lasted).count();
    REXLOG_WARN("guest_threads_in_turn: thread {:X} kept its turn for {} ms {} {}; the others go on, "
                "this run is no longer exact (told once for each place)",
                id, ms, one_place ? "in one place," : "near", Place(pc));
    lock.lock();
  }

  static std::string Place(uintptr_t pc) {
#if defined(_WIN32)
    HMODULE module = nullptr;
    if (pc && GetModuleHandleExA(GET_MODULE_HANDLE_EX_FLAG_FROM_ADDRESS |
                                     GET_MODULE_HANDLE_EX_FLAG_UNCHANGED_REFCOUNT,
                                 reinterpret_cast<LPCSTR>(pc), &module)) {
      char path[MAX_PATH] = {};
      GetModuleFileNameA(module, path, MAX_PATH - 1);
      const std::string_view full(path);
      const std::string_view name = full.substr(full.find_last_of('\\') + 1);
      return fmt::format("{}+0x{:X}", name, pc - reinterpret_cast<uintptr_t>(module));
    }
#endif
    return "an unknown place";
  }

  // Five seconds without the end of a frame: who waits for what, a few times in a run. A hang where nobody keeps the turn has no other sign.
  void WatchFrames(Lock& lock) {
    const auto time = Real::now();
    if (stats.frame != still_frame || !started || keeps) {
      still_frame = stats.frame;
      still_since = time;
      still_serial = serial;
      still_now = order.now();
      return;
    }
    if (time - still_since < std::chrono::seconds(5) || still_told >= 4) return;
    ++still_told;
    std::string text = fmt::format(
        "guest_threads_in_turn: no frame ended for 5 s after frame {}; meanwhile {} turns given, {} ms of guest time; "
        "gpu {} of {} done{}{}{}{}",
        stats.frame, serial - still_serial, (order.now() - still_now) / kTicksPerMs, gpu_done, gpu_submitted,
        gpu_stalled ? ", stalled" : "", gpu_open ? ", open" : "", draining ? ", draining" : "", gpu_late ? ", late" : "");
    for (const Record* r : records) {
      if (r->state == State::kEnded) continue;
      text += fmt::format("\n  thread {:X} lane {} priority {} state {} reason {} suspends {}{}{}", r->id, int(r->lane), r->priority,
                          int(r->state), int(r->reason), r->suspends, r->passed ? " passed" : "", r->alertable ? " alertable" : "");
      if (r->state != State::kWaiting) continue;
      if (r->due != kNever) text += fmt::format(" due in {} ms", int64_t(r->due - order.now()) / int64_t(kTicksPerMs));
      for (const Object* o : r->objects) {
        text += fmt::format(" [kind {} count {} waiters {}{}]", int(o->kind), o->count, o->waiters,
                            o->owner ? fmt::format(" owner {:X}", o->owner->id) : std::string());
      }
    }
    still_since = time;
    still_serial = serial;
    still_now = order.now();
    lock.unlock();
    REXLOG_WARN("{}", text);
    lock.lock();
  }

  void Keep() {
    rex::thread::set_current_thread_name("Guest Turns");
    Lock lock(mutex);
    while (!free) {
      WatchFrames(lock);
      if (order.running()) {
        const int32_t stuck_ms = REXCVAR_GET(guest_turns_stuck_ms);
        const int look_ms = std::clamp(stuck_ms / 5, 10, 50);
        keeper.wait_for(lock, std::chrono::milliseconds(look_ms));
        if (order.running() && !free) Watch(lock);
        continue;
      }
      if (arriving > 0 && Real::now() >= arrive_until) {
        arriving = 0;
        lock.unlock();
        REXLOG_WARN("guest_threads_in_turn: a helper thread didn't start in time");
        lock.lock();
      }
      if (draining && !gpu_late && Real::now() - drain_start >= kGpuLate) {
        gpu_late = true;
        lock.unlock();
        REXLOG_WARN("guest_threads_in_turn: the GPU has worked for {} s; the game goes on meanwhile, "
                    "this run is no longer exact",
                    kGpuLate.count());
        lock.lock();
      }
      Settle();
      if (order.running() || free) continue;
      if (!started || arriving > 0 || draining) {
        keeper.wait_for(lock, std::chrono::milliseconds(50));
        continue;
      }
      const Choice next = order.Next(GpuBusy());
      if (next.what != Choice::What::kTime && next.what != Choice::What::kPollTime) {
        keeper.wait_for(lock, std::chrono::milliseconds(50));
        continue;
      }
      // Short sleeps: a host thread's signal may give somebody the turn meanwhile.
      const auto left = std::min<Real::duration>(RealUntil(next.until), std::chrono::milliseconds(1));
      lock.unlock();
      if (left > std::chrono::microseconds(100)) {
        rex::thread::Nap(std::chrono::duration_cast<std::chrono::microseconds>(left));
      } else {
        std::this_thread::yield();
      }
      lock.lock();
    }
  }
};

// Never destroyed: threads may still be in here when the statics go.
Baton& B() {
  static auto* baton = new Baton();
  return *baton;
}

thread_local Record* t_me = nullptr;
thread_local int t_host_reads = 0;  // HostReads scopes open

// A thread that isn't the guest's, or has no record yet.
struct Outsider {
  Record* record = nullptr;
  ~Outsider() {
    if (!record) return;
    Baton& b = B();
    Lock lock(b.mutex);
    b.order.EndThread(*record);
    b.Settle();
    if (t_me == record) t_me = nullptr;
  }
};
thread_local Outsider t_outsider;

Record& Me() {
  if (t_me) return *t_me;
  Baton& b = B();
  auto* r = new Record();
  {
    Lock lock(b.mutex);
    b.records.push_back(r);
    b.order.AddThread(*r, 0x80000000u + ++b.outsiders, 0, Lane::kHelper);
    r->wants_turn = false;
  }
  t_outsider.record = r;
  t_me = r;
  return *r;
}

// The turn as the thread itself sees it, without the lock. Astray: takes it back first.
bool HasTurnNow(Record* me) {
  if (!me) return false;
  if (me->beside) {
    Baton& b = B();
    Lock lock(b.mutex);
    b.Return(*me, lock);
  }
  if (me->turn.load(std::memory_order_relaxed)) return true;
  if (!me->astray.load(std::memory_order_relaxed)) return false;
  Baton& b = B();
  Lock lock(b.mutex);
  b.Regain(*me, lock);
  return b.order.running() == me;
}

Waited WaitFor(Object* const* objects, size_t n, bool all, bool alertable, uint64_t timeout,
               uint64_t due, bool helper) {
  Baton& b = B();
  Record& me = Me();
  Lock lock(b.mutex);
  b.Regain(me, lock);
  if (b.free) {
    lock.unlock();
    if (!timeout) return {WaitEnd::kTimeout, 0};
    // Not a busy loop for a thread that doesn't look whether the title ends.
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    return {WaitEnd::kSignalled, 0};
  }
  if (me.arriving) {  // counts as there with the end of this call's lock: it waits by then
    me.arriving = false;
    if (b.arriving > 0) --b.arriving;
  }
  const bool had = b.order.running() == &me;
  b.Flush(me);
  if (b.order.TryTake(me, objects, n, all)) {
    const Waited waited{me.end, me.index};
    if (helper && !had) b.Acquire(me, lock);
    return waited;
  }
  if (!timeout) {
    if (alertable && b.order.TakeAlert(me)) return {WaitEnd::kAlerted, 0};
    if (had && (me.looks += kFailedLook) >= kLooksPerTurn) b.Pass(me, lock, Reason::kPoll);
    return {WaitEnd::kTimeout, 0};
  }
  if (timeout != kNever) due = b.order.now() + timeout;
  me.wants_turn = had || helper;
  if (!b.order.StartWait(me, objects, n, all, alertable, due, n ? Reason::kWait : Reason::kDelay)) {
    const Waited waited{me.end, 0};
    if (helper && !had) b.Acquire(me, lock);
    return waited;
  }
  me.turn.store(false, std::memory_order_relaxed);
  b.Settle();
  b.Sleep(me, lock);
  // Without an end: let go.
  return {me.end == WaitEnd::kNone ? WaitEnd::kSignalled : me.end, me.index};
}

template <typename F>
auto WithObject(F&& change) {
  Baton& b = B();
  Record& me = Me();
  Lock lock(b.mutex);
  b.Regain(me, lock);
  b.NoteOutside(me);
  const auto result = change(b.order, me);
  b.Settle();
  return result;
}

}  // namespace

const std::atomic<bool>* OnFlag() {
  return &g_on;
}

void Start() {
  if (!REXCVAR_GET(guest_threads_in_turn) || g_on.load()) return;
  Baton& b = B();
  {
    Lock lock(b.mutex);
    if (b.free) {
      REXLOG_WARN("guest_threads_in_turn: only for the first title of a run");
      return;
    }
    b.order.AdvanceTo(kStartTicks);
    b.pin_gpu = REXCVAR_GET(guest_turns_pin_gpu);
    b.gpu_beside = b.pin_gpu && REXCVAR_GET(guest_turns_gpu_beside);
    b.times = REXCVAR_GET(guest_turns_times);
    b.beside_kinds = uint32_t(REXCVAR_GET(guest_turns_beside));
    b.beside_jitter = REXCVAR_GET(guest_turns_beside_jitter);
    g_places = b.times && REXCVAR_GET(guest_turns_places);
  }
  g_on.store(true);
  std::thread([] { B().Keep(); }).detach();
  REXLOG_INFO("guest_threads_in_turn: on, {} the GPU pinned, {} guest frames a second (0 = as "
              "frame_rate_limit)",
              b.gpu_beside ? "beside" : b.pin_gpu ? "with" : "without", REXCVAR_GET(guest_turns_fps));
}

void LetGo() {
  if (!g_on.exchange(false)) return;
  Baton& b = B();
  Lock lock(b.mutex);
  b.free = true;
  b.listener = nullptr;
  for (Record* r : b.records) {
    // A suspended one stays: it must not start to run the title's code now.
    if (r->state != State::kEnded && !r->suspends) b.Wake(*r);
  }
  b.gpu.notify_all();
  b.keeper.notify_all();
  b.all_in.notify_all();
}

Thread* AddThread(uint32_t id, int32_t priority, Lane lane, bool suspended) {
  Baton& b = B();
  auto* r = new Record();
  Lock lock(b.mutex);
  b.records.push_back(r);
  b.order.AddThread(*r, id, priority, lane);
  if (suspended) b.order.Suspend(*r);
  if (lane == Lane::kGuest) {
    b.order.MakeReady(*r);
    b.Settle();
  } else {
    r->wants_turn = false;
  }
  return r;
}

void Enter(Thread* thread) {
  if (!thread) return;
  Baton& b = B();
  Record& me = Of(*thread);
  t_me = &me;
#if defined(_WIN32)
  DuplicateHandle(GetCurrentProcess(), GetCurrentThread(), GetCurrentProcess(), &me.handle,
                  THREAD_SUSPEND_RESUME | THREAD_GET_CONTEXT | THREAD_QUERY_LIMITED_INFORMATION, FALSE, 0);
#endif
  if (me.lane != Lane::kGuest) return;
  Lock lock(b.mutex);
  if (b.free) return;
  b.Sleep(me, lock);
}

void End() {
  Record* me = t_me;
  if (!me) return;
  InOrder();
  t_me = nullptr;
  Baton& b = B();
  Lock lock(b.mutex);
  b.Flush(*me);
  me->turn.store(false, std::memory_order_relaxed);
  me->astray.store(false, std::memory_order_relaxed);
#if defined(_WIN32)
  // Under the lock: the keeper may be looking at it.
  if (me->handle) CloseHandle(me->handle);
  me->handle = nullptr;
#endif
  b.order.EndThread(*me);
  b.Settle();
}

void EndOther(Thread* thread) {
  if (!thread) return;
  Baton& b = B();
  Lock lock(b.mutex);
  b.order.EndThread(*thread);
  b.Settle();
}

void SetPriority(Thread* thread, int32_t priority) {
  if (!thread) return;
  Baton& b = B();
  Lock lock(b.mutex);
  b.order.SetPriority(*thread, priority);
}

uint32_t Suspend(Thread* thread) {
  if (!thread) return 0;
  Baton& b = B();
  Record& me = Me();
  Lock lock(b.mutex);
  b.Regain(me, lock);
  const uint32_t before = thread->suspends;
  b.order.Suspend(*thread);
  if (thread == &me && b.order.running() == &me) b.Offer(me, lock, Reason::kSuspend);
  return before;
}

uint32_t Resume(Thread* thread) {
  if (!thread) return 0;
  return WithObject([&](TurnOrder& order, Record&) { return order.Resume(*thread); });
}

void Alert(Thread* thread) {
  if (!thread) return;
  WithObject([&](TurnOrder& order, Record&) {
    order.Alert(*thread);
    return 0;
  });
}

void ClearAlert() {
  Record* me = t_me;
  if (!me) return;
  Baton& b = B();
  Lock lock(b.mutex);
  if (me->fired.empty()) b.order.TakeAlert(*me);
}

std::vector<void*> TakeFired() {
  std::vector<void*> cookies;
  Record* me = t_me;
  if (!me) return cookies;
  Baton& b = B();
  Lock lock(b.mutex);
  for (Object* o : me->fired) cookies.push_back(o->cookie);
  me->fired.clear();
  return cookies;
}

bool HasTurn() {
  return HasTurnNow(t_me);
}

Object* NewObject(Kind kind, int32_t count, int32_t limit) {
  auto* o = new Object();
  o->kind = kind;
  o->count = count;
  o->limit = limit;
  return o;
}

void Delete(Object* object) {
  if (!object) return;
  WithObject([&](TurnOrder& order, Record&) {
    order.Forget(*object);
    return 0;
  });
  delete object;
}

bool SetEvent(Object* object) {
  return WithObject([&](TurnOrder& order, Record&) { return order.SetEvent(*object); });
}

bool ResetEvent(Object* object) {
  return WithObject([&](TurnOrder& order, Record&) { return order.ResetEvent(*object); });
}

void PulseEvent(Object* object) {
  WithObject([&](TurnOrder& order, Record&) {
    order.PulseEvent(*object);
    return 0;
  });
}

bool ReleaseSemaphore(Object* object, int32_t units, int32_t* before) {
  return WithObject(
      [&](TurnOrder& order, Record&) { return order.ReleaseSemaphore(*object, units, before); });
}

bool ReleaseMutex(Object* object) {
  return WithObject([&](TurnOrder& order, Record& me) { return order.ReleaseMutex(*object, me); });
}

void TakeMutex(Object* object) {
  WithObject([&](TurnOrder& order, Record& me) { return order.TryTake(me, &object, 1, false); });
}

void SetTimer(Object* object, uint64_t due, uint64_t period, Thread* notify, void* cookie) {
  WithObject([&](TurnOrder& order, Record&) {
    // From the clock's time, not the caller's a little ahead of it: a turn is one moment.
    order.SetTimer(*object, order.now() + due, period, notify, cookie);
    return 0;
  });
}

void CancelTimer(Object* object) {
  WithObject([&](TurnOrder& order, Record&) {
    order.CancelTimer(*object);
    return 0;
  });
}

Waited Wait(Object* const* objects, size_t n, bool all, bool alertable, uint64_t timeout) {
  return WaitFor(objects, n, all, alertable, timeout, kNever, false);
}

uint64_t FromGuestTimeout(const int64_t* timeout_100ns) {
  if (!timeout_100ns) return kNever;
  const int64_t t = *timeout_100ns;
  // The most negative time-out is "for ever" too, and would not fit in ticks.
  constexpr int64_t kLongest = int64_t(1) << 58;
  if (t <= 0) return t < -kLongest ? kNever : uint64_t(-t) * kTicksPer100ns;
  const uint64_t now_100ns = kSystemTimeBase + ReadClock() / kTicksPer100ns;
  if (uint64_t(t) <= now_100ns) return 0;
  if (t > kLongest) return kNever;
  return (uint64_t(t) - now_100ns) * kTicksPer100ns;
}

void Pass(Reason reason) {
  Record* me = t_me;
  if (!HasTurnNow(me)) {
    std::this_thread::yield();
    return;
  }
  Baton& b = B();
  Lock lock(b.mutex);
  if (b.order.running() != me || b.free) return;
  b.Pass(*me, lock, reason);
}

void SpinPause(uint32_t site) {
  Record* me = t_me;
  if (!HasTurnNow(me)) {
    CpuRelaxHint();
    return;
  }
  // The same pause twice in a row is a wait. A lock's delay of several different pauses isn't yet;
  // it yields itself when the lock stays taken.
  // Its own memory of the place: the db16cyc between two rounds of the same wait must not hide it.
  if (site != me->pause_site) {
    me->pause_site = site;
    return;
  }
  Pass(Reason::kSpin);
}

void SpinHint(uint32_t site) {
  Record* me = t_me;
  if (!HasTurnNow(me)) {
    CpuRelaxHint();
    return;
  }
  // Whatever the place: one round of a wait has several of them (SSA's wait for the GPU, sub_822A05F0: a cctpl and eight db16cyc one after
  // the other), so asking for the same one twice in a row never handed the turn over there (first game run, 2026-12-23).
  (void)site;
  if (++me->spin_count % kHintsPerTurn == 0) Pass(Reason::kSpin);
}

void Look(uint32_t weight) {
  Record* me = t_me;
  if (!HasTurnNow(me)) return;
  if ((me->looks += weight) < kLooksPerTurn) return;
  me->looks = 0;
  Pass(Reason::kPoll);
}

void SleepFor(std::chrono::milliseconds time) {
  if (On()) {
    Wait(nullptr, 0, false, false, uint64_t(time.count()) * kTicksPerMs);
  } else {
    rex::thread::Sleep(time);
  }
}

uint64_t ReadClock() {
  Record* me = t_me;
  Baton& b = B();
  // Beside the others: the time the work began at. The reads go onto the clock with its next turn (Flush). A loop on the clock takes its
  // place in the line.
  if (me && me->beside && !t_host_reads && ++me->beside_reads < kReadsPerTurn) return me->beside_now + ++me->charge;
  if (!HasTurnNow(me)) return b.now.load(std::memory_order_relaxed);
  if (t_host_reads) return b.now.load(std::memory_order_relaxed) + me->charge;
  if (++me->reads >= kReadsPerTurn) {
    me->reads = 0;
    Pass(Reason::kPoll);
  }
  // Two reads never give the same time.
  return b.now.load(std::memory_order_relaxed) + ++me->charge;
}

HostReads::HostReads() {
  ++t_host_reads;
}

HostReads::~HostReads() {
  --t_host_reads;
}

void Charge(uint64_t ticks) {
  Record* me = t_me;
  if (!HasTurnNow(me)) return;
  me->charge += ticks;
  if (me->charge < kTicksPerMs) return;
  Baton& b = B();
  Lock lock(b.mutex);
  if (b.order.running() != me || b.free) return;
  b.Offer(*me, lock, Reason::kTime);
}

uint64_t SystemTimeBase() {
  return kSystemTimeBase;
}

void SetClockListener(void (*listener)(void*, uint64_t), void* context) {
  Baton& b = B();
  Lock lock(b.mutex);
  b.listener = b.free ? nullptr : listener;
  b.listener_context = context;
}

void FrameEnd(double fps) {
  Baton& b = B();
  Record& me = Me();
  Lock lock(b.mutex);
  b.Regain(me, lock);
  if (b.free) return;
  ++b.stats.frame;
  if (b.order.running() != &me) return;
  if (const std::string text = b.TimesReport(); !text.empty()) {
    lock.unlock();
    REXLOG_INFO("{}", text);
    lock.lock();
    if (b.free) return;
  }
  b.Flush(me);
  if (fps <= 0) fps = 30;
  const double step_fps = REXCVAR_GET(guest_turns_fps) > 0 ? REXCVAR_GET(guest_turns_fps) : fps;
  const double speed = std::max(1.0, fps / step_fps);
  if (speed != b.speed) {
    b.anchor_real = Real::now() + b.RealUntil(b.order.now());
    b.anchor_ticks = b.order.now();
    b.speed = speed;
  }
  const uint64_t step = uint64_t(double(kTicksPerSecond) / step_fps);
  b.frame_due = b.frame_due ? b.frame_due + step : b.order.now() + step;
  if (b.frame_due <= b.order.now()) {
    // Late in guest time: no wait, and the frames after this one aren't rushed.
    b.frame_due = b.order.now();
    b.Pass(me, lock, Reason::kFrame);
    return;
  }
  me.wants_turn = true;
  b.order.StartWait(me, nullptr, 0, false, false, b.frame_due, Reason::kFrame);
  me.turn.store(false, std::memory_order_relaxed);
  b.Settle();
  b.Sleep(me, lock);
}

void ExpectHelper() {
  Baton& b = B();
  Lock lock(b.mutex);
  ++b.arriving;
  b.arrive_until = Real::now() + kHelperLate;
}

void HelperBegin() {
  Me().arriving = true;
}

void HelperGone() {
  Baton& b = B();
  Lock lock(b.mutex);
  if (b.arriving > 0) --b.arriving;
  b.Settle();
}

void HelperDelayUntil(uint64_t due) {
  WaitFor(nullptr, 0, false, false, kNever, due, true);
}

Waited HelperWait(Object* object, uint64_t timeout) {
  return WaitFor(&object, 1, false, false, timeout, kNever, true);
}

Hold::Hold() {
  if (!On()) return;
  Baton& b = B();
  Record& me = Me();
  Lock lock(b.mutex);
  b.Regain(me, lock);
  if (b.free || b.order.running() == &me) return;
  thread_ = &me;
  b.Acquire(me, lock);
}

Hold::~Hold() {
  if (!thread_) return;
  Baton& b = B();
  Record& me = Of(*thread_);
  Lock lock(b.mutex);
  if (b.free) return;
  b.Flush(me);
  me.turn.store(false, std::memory_order_relaxed);
  me.astray.store(false, std::memory_order_relaxed);
  me.wants_turn = false;
  b.order.Leave(me, Reason::kOutside);
  b.Settle();
  // Its interrupt had to wait for other threads, and the drain it came in is over: the GPU's work
  // goes on with the next one.
  if (b.pin_gpu && &me == b.gpu_thread) {
    b.gpu.wait(lock, [&] { return b.gpu_open || b.free; });
  }
}

void BesideBegin(uint32_t kind, bool again) {
  if (!On()) return;
  Baton& b = B();
  Record* me = t_me;
  if (!(b.beside_kinds & kind) || !HasTurnNow(me)) return;
  {
    Lock lock(b.mutex);
    if (b.free || b.order.running() != me) return;
    b.Flush(*me);
    me->turn.store(false, std::memory_order_relaxed);
    me->beside = true;
    me->again = again ? kind : 0;
    me->beside_now = b.order.now();
    me->beside_reads = 0;
    ++b.beside;
    if (b.times) me->left = Real::now();
    // In line again at once; a turn given from now on is taken up in Return.
    // Behind everybody who has work: the thread that filled the queue helps with its packets and has the highest priority. Behind
    // threads of its own priority only, it got every turn back at once, and the queue's workers never took a packet (measured).
    b.order.Pass(*me, Reason::kOutside);
    b.Settle();
  }
  if (b.beside_jitter > 0) {
    if (!me->jitter) me->jitter = uint32_t(Real::now().time_since_epoch().count()) | 1;
    me->jitter = me->jitter * 1664525u + 1013904223u;
    const auto until = Real::now() + std::chrono::microseconds((me->jitter >> 8) % uint32_t(b.beside_jitter));
    while (Real::now() < until) CpuRelaxHint();
  }
}

void BesideEnd() {
  Record* me = t_me;
  if (!me) return;
  me->again = 0;
  if (me->beside) HasTurnNow(me);
}

void BesideAgain() {
  Record* me = t_me;
  if (me && me->again && !me->beside) BesideBegin(me->again, true);
}

void InOrder(uint32_t site) {
  Record* me = t_me;
  if (!me) return;
  if (g_places) {
    Lock lock(me->places_mutex);
    ++me->places[site];
    if (me->beside) ++me->ends[site];
  }
  if (me->beside) HasTurnNow(me);
}

void AllInOrder() {
  if (!On()) return;
  Record* me = t_me;
  if (!HasTurnNow(me)) return;
  Baton& b = B();
  Lock lock(b.mutex);
  b.all_in.wait(lock, [&] { return !b.beside || b.free; });
}

KeepTurn::KeepTurn() {
  Baton& b = B();
  Lock lock(b.mutex);
  ++b.keeps;
}

KeepTurn::~KeepTurn() {
  Baton& b = B();
  Lock lock(b.mutex);
  --b.keeps;
  b.watched_since = Real::now();  // the wait doesn't count
}

Away::Away() {
  if (!On() || !HasTurn()) return;
  Baton& b = B();
  Record& me = *t_me;
  Lock lock(b.mutex);
  if (b.free || b.order.running() != &me) return;
  thread_ = &me;
  b.Flush(me);
  me.turn.store(false, std::memory_order_relaxed);
  b.order.Leave(me, Reason::kOutside);
  b.Settle();
}

Away::~Away() {
  if (!thread_) return;
  Baton& b = B();
  Lock lock(b.mutex);
  if (b.free) return;
  ++b.stats.outside;
  b.Acquire(Of(*thread_), lock);
}

void GpuAttach() {
  Baton& b = B();
  Record& me = Me();
  Lock lock(b.mutex);
  b.gpu_thread = &me;
  if (b.arriving > 0) --b.arriving;
  b.Settle();
}

void GpuSubmitted() {
  Baton& b = B();
  Lock lock(b.mutex);
  ++b.gpu_submitted;
  if (b.gpu_beside) b.gpu.notify_all();
}

uint64_t GpuSeen() {
  Baton& b = B();
  Lock lock(b.mutex);
  return b.gpu_submitted;
}

void GpuBegin() {
  Baton& b = B();
  Lock lock(b.mutex);
  if (!b.pin_gpu || b.gpu_beside) return;
  b.gpu.wait(lock, [&] { return b.gpu_open || b.free; });
}

bool GpuBeside() {
  static const bool beside = [] {
    Baton& b = B();
    Lock lock(b.mutex);
    return b.gpu_beside;
  }();
  return beside;
}

bool GpuMayHandOut(uint64_t seen) {
  Baton& b = B();
  Lock lock(b.mutex);
  // Now and then back to the caller: a host callback or the end of the game may wait for it.
  b.gpu.wait_for(lock, std::chrono::milliseconds(2),
                 [&] { return b.gpu_open || b.free || b.gpu_submitted != seen; });
  return b.gpu_submitted == seen && (b.gpu_open || b.free);
}

void GpuDone(uint64_t seen) {
  Baton& b = B();
  Lock lock(b.mutex);
  if (b.gpu_done == seen && !b.gpu_late) return;
  b.gpu_done = seen;
  if (b.gpu_late) {
    b.gpu_late = false;
    b.gpu_open = b.draining;
  }
  b.Settle();
}

void GpuStall() {
  Baton& b = B();
  Lock lock(b.mutex);
  if (!b.pin_gpu || b.free) {
    lock.unlock();
    rex::thread::Nap(std::chrono::microseconds(100));
    return;
  }
  b.gpu_stalled = true;
  b.gpu_late = false;
  const uint64_t round = b.gpu_round;
  b.Settle();
  b.gpu.wait(lock, [&] { return b.gpu_round != round || b.free; });
}

void DrainGpu() {
  Baton& b = B();
  Record* me = t_me;
  if (!HasTurnNow(me)) return;
  Lock lock(b.mutex);
  if (b.free || b.order.running() != me || !b.GpuBusy()) return;
  b.drain_wanted = true;
  b.Offer(*me, lock, Reason::kWait);
}

Stats GetStats() {
  Baton& b = B();
  Lock lock(b.mutex);
  Stats s = b.stats;
  s.now = b.order.now();
  s.order_hash = b.order.order_hash();
  s.work_hash = b.order.work_hash();
  s.grants = b.order.grants();
  s.poll_grants = b.order.poll_grants();
  return s;
}

void TraceHandovers(bool on) {
  Baton& b = B();
  Lock lock(b.mutex);
  b.trace = on;
}

std::vector<Handover> TakeHandovers() {
  Baton& b = B();
  Lock lock(b.mutex);
  std::vector<Handover> list;
  list.swap(b.handovers);
  return list;
}

}  // namespace rex::thread::turns
