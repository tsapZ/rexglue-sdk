/**
 * Which guest thread runs next, when guest threads run one at a time (guest_threads_in_turn).
 *
 * Only the decisions: no locks, no OS calls, no real time, so the same calls in the same order always
 * give the same result (tests/unit/core/turn_order_test.cpp). guest_turns.h puts it on real threads.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rex::thread::turns {

// Virtual time runs in guest time base ticks.
constexpr uint64_t kTicksPerSecond = 50000000;
constexpr uint64_t kTicksPerMs = kTicksPerSecond / 1000;
constexpr uint64_t kTicksPer100ns = 5;
constexpr uint64_t kNever = ~uint64_t(0);

// Why a thread gave up its turn. In the log: keep the numbers.
enum class Reason : uint8_t {
  kNone = 0,
  kWait = 1,      // an object that wasn't signalled
  kDelay = 2,     // a delay, or a wait with only a time-out left
  kYield = 3,     // NtYieldExecution, a zero delay
  kSpin = 4,      // a spin loop's pause
  kPoll = 5,      // a wait with a zero time-out that failed, or a loop on the clock
  kLock = 6,      // a spin lock another thread holds
  kSuspend = 7,
  kEnd = 8,
  kFrame = 9,     // the end of a frame
  kTime = 10,     // ran for so long (in virtual time) that others get their turn
  kLent = 11,     // stuck: the turn was taken away
  kOutside = 12,  // host code that needs no turn
};

enum class State : uint8_t {
  kOutside,  // host code, or not started: neither runs guest code nor wants to
  kReady,
  kRunning,
  kWaiting,
  kAstray,  // its turn was lent while it went on; ready again with its next call
  kEnded,
};

enum class Lane : uint8_t { kGuest, kHelper };

enum class WaitEnd : uint8_t { kNone, kSignalled, kAbandoned, kTimeout, kAlerted };

struct Thread;

enum class Kind : uint8_t { kManualEvent, kAutoEvent, kSemaphore, kMutex };

// A soft kernel object. A timer is an event with a due time.
struct Object {
  Kind kind = Kind::kManualEvent;
  int32_t count = 0;  // signalled (events), units left (semaphore)
  int32_t limit = 1;
  Thread* owner = nullptr;  // mutex
  uint32_t depth = 0;
  bool abandoned = false;
  uint64_t due = kNever;
  uint64_t period = 0;
  Thread* notify = nullptr;  // told (Thread::fired) when the timer fires
  void* cookie = nullptr;
  uint32_t waiters = 0;
};

struct Thread {
  uint32_t id = 0;
  int32_t priority = 0;
  Lane lane = Lane::kGuest;
  State state = State::kOutside;
  uint32_t suspends = 0;
  bool passed = false;         // gave up its turn with nothing to wait for
  uint64_t ready_seq = 0;      // order of getting ready
  uint64_t wait_seq = 0;       // order of starting to wait
  Reason reason = Reason::kNone;

  // The wait.
  std::vector<Object*> objects;
  bool wait_all = false;
  bool alertable = false;
  bool alerted = false;      // an alert came while it did not wait
  bool wants_turn = true;    // false: host code waits, it goes on without a turn
  uint64_t due = kNever;
  WaitEnd end = WaitEnd::kNone;
  uint32_t index = 0;

  std::vector<Object*> owned;   // mutexes
  std::vector<Object*> fired;   // timers to tell the thread about
  void* host = nullptr;         // guest_turns.cpp's part
};

struct Choice {
  enum class What : uint8_t {
    kThread,    // give `thread` the turn
    kDrain,     // let the GPU finish what it has, then NoteDrained() and ask again
    kTime,      // nobody is ready: move the clock to `until`
    kPollTime,  // everybody only polls: let a little time pass, to `until`
    kIdle,      // nothing will happen without the outside
  };
  What what = What::kIdle;
  Thread* thread = nullptr;
  uint64_t until = 0;
};

class TurnOrder {
 public:
  uint64_t now() const { return now_; }
  Thread* running() const { return running_; }
  Reason last_reason() const { return last_reason_; }  // why the last one gave up its turn

  // Threads. The caller owns the memory. id: the stable order among equals (creation order).
  void AddThread(Thread& t, uint32_t id, int32_t priority, Lane lane);
  void EndThread(Thread& t);  // its mutexes are abandoned
  void SetPriority(Thread& t, int32_t priority) { t.priority = priority; }
  void MakeReady(Thread& t, bool passed = false);
  void Suspend(Thread& t) { ++t.suspends; }
  uint32_t Resume(Thread& t);  // the count before

  // The running thread gives up its turn.
  void Pass(Thread& t, Reason reason);    // ready again, after everybody who has work
  void Offer(Thread& t, Reason reason);   // ready again, behind its equals only
  void Leave(Thread& t, Reason reason);   // to host code
  void Lend(Thread& t);                   // taken away: goes on astray

  // Objects. The caller owns the memory; Forget() before freeing.
  void Forget(Object& o);
  bool SetEvent(Object& o);    // the state before
  bool ResetEvent(Object& o);
  void PulseEvent(Object& o);
  bool ReleaseSemaphore(Object& o, int32_t units, int32_t* before);  // false: over the limit
  bool ReleaseMutex(Object& o, Thread& t);                           // false: not the owner
  void SetTimer(Object& o, uint64_t due, uint64_t period, Thread* notify, void* cookie);
  void CancelTimer(Object& o);

  // Tries to take the objects at once; true = t.end and t.index are set and t keeps its turn.
  bool TryTake(Thread& t, Object* const* objects, size_t n, bool all);
  // Starts to wait (after TryTake failed). due: kNever or a time. Alerted before: ends at once
  // (false).
  bool StartWait(Thread& t, Object* const* objects, size_t n, bool all, bool alertable,
                 uint64_t due, Reason reason);
  void Alert(Thread& t);  // ends an alertable wait, or the next one
  bool TakeAlert(Thread& t);

  // Moves the clock; timers and time-outs up to then happen in the order of their time.
  void AdvanceTo(uint64_t when);
  uint64_t NextDue() const;

  // What to do when nobody runs. gpu_busy: the GPU has work that guest code may be waiting for.
  Choice Next(bool gpu_busy) const;
  void NoteDrained() { drained_ = true; }
  void NotePollTime() { polls_ = 0; }
  void Grant(Thread& t);

  // Everything that decided so far. order: every hand-over; work: without those to threads that only
  // looked again, which differ first when a poll finished sooner.
  uint64_t order_hash() const { return order_hash_; }
  uint64_t work_hash() const { return work_hash_; }
  uint64_t grants() const { return grants_; }
  uint64_t poll_grants() const { return poll_grants_; }

  const std::vector<Thread*>& threads() const { return threads_; }

  // Host threads whose wait ended since the last call: they go on without a turn.
  std::vector<Thread*> TakeWoken();

  static constexpr uint64_t kPollStep = kTicksPerMs / 2;

 private:
  bool Available(const Object& o, const Thread& t) const;
  void Take(Object& o, Thread& t, bool* abandoned);
  void Signalled(Object& o);  // hands it to the threads waiting for it, first come first served
  bool TryFinish(Thread& t);
  void FinishWait(Thread& t, WaitEnd end, uint32_t index);
  void StopRunning(Thread& t, Reason reason);
  void Fire(Object& o);

  uint64_t now_ = 0;
  uint64_t seq_ = 0;
  uint32_t polls_ = 0;  // turns in a row that were given to threads that only look again
  bool drained_ = false;
  Thread* running_ = nullptr;
  Reason last_reason_ = Reason::kNone;
  std::vector<Thread*> threads_;
  std::vector<Object*> timers_;  // armed, in the order of arming
  std::vector<Thread*> woken_;
  uint64_t order_hash_ = 0xCBF29CE484222325ull;
  uint64_t work_hash_ = 0xCBF29CE484222325ull;
  uint64_t grants_ = 0;
  uint64_t poll_grants_ = 0;
};

}  // namespace rex::thread::turns
