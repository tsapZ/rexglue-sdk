/**
 * Guest threads in turn (guest_threads_in_turn): only the guest thread that has the turn runs guest
 * code, the next one is chosen by fixed rules (turn_order.h), and guest time is counted instead of
 * measured. The same input then gives the same game, which two copies of a game in lockstep need.
 *
 * A thread gives up its turn where it would block: a wait, a delay, a taken lock, a suspend, its
 * end, a spin loop's pause, the end of a frame. Never anywhere else, so guest code between two such
 * places is never interrupted (the safety net for a loop without any of them: guest_turns_stuck_ms).
 *
 * Host threads (GPU, sound, input, UI) run freely. One that runs guest code takes a turn first
 * (Hold, or a helper wait). Rule against deadlocks: take the turn before any lock, and hold no lock
 * another guest thread may want when giving it up.
 *
 * Off (the default) every place costs one load and a branch.
 */

#pragma once

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <rex/thread/turn_order.h>

namespace rex::thread::turns {

// Through a function: the games' executables are linked against the runtime DLL, which exports
// functions but not variables.
const std::atomic<bool>* OnFlag();
inline const std::atomic<bool>* const g_on_flag = OnFlag();
inline bool On() {
  return g_on_flag && g_on_flag->load(std::memory_order_relaxed);
}

// Before the first guest object is made. Does nothing with the setting off.
void Start();
// The title ends or the runtime goes: every wait returns, nothing is ordered any more.
void LetGo();

// Threads. A record stays valid after its thread's end.
Thread* AddThread(uint32_t id, int32_t priority, Lane lane, bool suspended);
void Enter(Thread* thread);     // on the new host thread; a guest thread waits for its first turn
void End();                     // the calling thread, as its last step: others go on at once
void EndOther(Thread* thread);  // ended from outside
void SetPriority(Thread* thread, int32_t priority);
uint32_t Suspend(Thread* thread);  // the count before; itself: returns when resumed
uint32_t Resume(Thread* thread);
void Alert(Thread* thread);  // ends its alertable wait, or its next one
void ClearAlert();           // the calling thread has nothing left it could be alerted for
std::vector<void*> TakeFired();  // cookies of the calling thread's timers that fired
bool HasTurn();

// Objects.
Object* NewObject(Kind kind, int32_t count, int32_t limit);
void Delete(Object* object);
bool SetEvent(Object* object);
bool ResetEvent(Object* object);
void PulseEvent(Object* object);
bool ReleaseSemaphore(Object* object, int32_t units, int32_t* before);
bool ReleaseMutex(Object* object);
void TakeMutex(Object* object);  // for its first owner: the calling thread
void SetTimer(Object* object, uint64_t due, uint64_t period, Thread* notify, void* cookie);
void CancelTimer(Object* object);

// Waits. timeout: ticks from now, 0 = only look, kNever = none.
struct Waited {
  WaitEnd end = WaitEnd::kNone;
  uint32_t index = 0;
};
Waited Wait(Object* const* objects, size_t n, bool all, bool alertable, uint64_t timeout);
// A guest timeout in 100 ns units (negative: from now, positive: a system time; none: nullptr).
uint64_t FromGuestTimeout(const int64_t* timeout_100ns);

// Nothing to wait for, but nothing to do either.
void Pass(Reason reason);
void SpinPause(uint32_t site);  // cctpl
void SpinHint(uint32_t site);   // db16cyc
// A call a loop may be made of although it never waits (taking a free lock, a failed try): after
// enough of them in one turn the others are let on. weight: kLooksPerTurn = at once.
inline constexpr uint32_t kLooksPerTurn = 4096;
inline constexpr uint32_t kFailedLook = kLooksPerTurn / 32;
void Look(uint32_t weight);
// Sleep for a kernel call's own delay: guest time when the mode is on.
void SleepFor(std::chrono::milliseconds time);

// Time.
uint64_t ReadClock();            // guest ticks; counts a little by itself
// While one is open the calling thread's clock reads are the host's own and leave no trace in guest time: a controller's
// driver that looks at the clock for its key repeat, called from the game's thread. Whether it does depends on what is
// plugged in, so counted like the game's reads it moved the clock on one PC and not on the other.
class HostReads {
 public:
  HostReads();
  ~HostReads();
  HostReads(const HostReads&) = delete;
  HostReads& operator=(const HostReads&) = delete;
};
void Charge(uint64_t ticks);     // work that takes the guest time, such as reading a file
uint64_t SystemTimeBase();       // a fixed date: guest system time = this + the ticks
void SetClockListener(void (*listener)(void* context, uint64_t now), void* context);
// The end of a guest frame: one step of the clock. fps: how many of them a second.
void FrameEnd(double fps);

// Helpers: host threads that only run guest code, at fixed guest times (vblank, sound). They have
// the turn from one helper wait to the next.
void ExpectHelper();             // before starting one: no guest thread runs until it is there
void HelperBegin();              // on it
void HelperGone();               // it could not be started
void HelperDelayUntil(uint64_t due);
Waited HelperWait(Object* object, uint64_t timeout);

// A turn for guest code on a host thread, or nothing when it has one (or the mode is off).
class Hold {
 public:
  Hold();
  ~Hold();
  Hold(const Hold&) = delete;
  Hold& operator=(const Hold&) = delete;

 private:
  Thread* thread_ = nullptr;
};

// Beside the others. From BesideBegin on the calling thread keeps running without the turn and is already in line for its next one; the
// others go on meanwhile. With the first thing it does that another thread can see (a kernel call, an atomic or a memory barrier of the
// guest's: InOrder), at the latest with BesideEnd, it waits until its place in the line comes. When the line gets there earlier,
// everybody waits for it. So who goes when doesn't depend on how long the work takes: it is the order the work would have if it took no
// time at all.
// The clock is not such a thing: meanwhile it shows the time the work began at (and counts its reads), as for work that takes no time.
// Imaginators' sound mixer reads it for its own load meter before it mixes, and so did nearly all its work with the turn. Kernel calls
// about the thread itself or a constant (REX_EXPORT_OWN) aren't either.
// What has to be true of the work, or two copies can differ: memory it shares with other threads it touches only after one of the things
// above, as it would have to on the console's cores. A plain read of something another thread writes at that moment isn't noticed here;
// the reader needs an AllInOrder before it. guest_turns_beside_jitter makes two runs with the same input differ when one was missed.
// kind: one bit of the setting guest_turns_beside; a bit that is off does nothing. The GPU's effects and interrupts wait until nobody is
// beside.
enum : uint32_t {
  kBesideJobs = 1,   // packets of the game's job queue
  kBesideSound = 2,  // mixing
};
// again: long work with a few kernel calls in it goes beside the others anew after each of them (BesideAgain), until BesideEnd. After a
// guest atomic it doesn't: nobody knows where what the atomic guards ends.
void BesideBegin(uint32_t kind, bool again = false);
void BesideEnd();
void BesideAgain();  // a kernel call or a write to the XMA decoder is done
// What comes next has its place in the order: a thread that is beside waits for its turn. site: the guest address (for a kernel call:
// where it returns to), for guest_turns_places.
void InOrder(uint32_t site = 0);
inline constexpr uint32_t kSiteXma = 1;  // a write to the XMA decoder's registers
inline constexpr uint32_t kSiteGpu = 2;  // the GPU's write pointer
void AllInOrder();  // the thread with the turn waits until nobody is beside: what they wrote is there

// The opposite: no turn while the calling thread waits for something of the host's that may need
// the guest or take long (a dialog, a socket). It comes back at host timing.
class Away {
 public:
  Away();
  ~Away();
  Away(const Away&) = delete;
  Away& operator=(const Away&) = delete;

 private:
  Thread* thread_ = nullptr;
};

// For a wait on the host that belongs to the order (the other copy's line, guest_turns_link): the
// calling thread keeps its turn however long it takes, nobody goes on meanwhile, and it isn't taken
// for stuck.
class KeepTurn {
 public:
  KeepTurn();
  ~KeepTurn();
  KeepTurn(const KeepTurn&) = delete;
  KeepTurn& operator=(const KeepTurn&) = delete;
};

// The GPU's command thread. Pinned (guest_turns_pin_gpu), it only works while no guest thread does:
// when all wait or poll, and at DrainGpu(). What it writes, and its interrupts, then come at fixed
// places. Not pinned it runs freely, and only its interrupts wait for a turn.
void GpuAttach();                // on it, after ExpectHelper(): this thread is the GPU's
void GpuSubmitted();             // the guest gave it more
uint64_t GpuSeen();              // before it looks for work
void GpuBegin();                 // before it works: waits until it may
void GpuDone(uint64_t seen);     // it has nothing left of what it saw
void GpuStall();                 // it waits for memory: returns when it may look again
// With guest_turns_gpu_beside it works all the time and keeps what the guest can see (fences, the read
// pointer, interrupts) until it may hand it out: at the same places where a pinned one works.
bool GpuBeside();
// It has nothing to do, or waits for memory. True: hand out what is kept now, then GpuDone() or
// GpuStall(). False: more work came, or it is time to look again.
bool GpuMayHandOut(uint64_t seen);
void DrainGpu();                 // the guest waits for it

// For the log (guest_turns_log.cpp).
struct Handover {
  uint32_t id = 0;
  Reason reason = Reason::kNone;  // why the one before gave up its turn
  uint64_t now = 0;
};
struct Stats {
  uint64_t frame = 0;
  uint64_t now = 0;
  uint64_t order_hash = 0;
  uint64_t work_hash = 0;
  uint64_t grants = 0;
  uint64_t poll_grants = 0;
  uint64_t lent = 0;       // turns taken from a stuck thread: the runs may differ from here
  uint64_t drains = 0;
  uint64_t outside = 0;    // signals from host threads without a turn: at host timing
};
Stats GetStats();
void TraceHandovers(bool on);
std::vector<Handover> TakeHandovers();

}  // namespace rex::thread::turns
