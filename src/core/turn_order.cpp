/**
 * Which guest thread runs next (turn_order.h). No locks, no OS calls, no real time in here.
 */

#include <rex/thread/turn_order.h>

#include <algorithm>

namespace rex::thread::turns {
namespace {

uint64_t Mix(uint64_t hash, uint64_t value) {
  // FNV-1a over the whole value, with a shift so that high bits reach the low ones.
  hash = (hash ^ value) * 0x100000001B3ull;
  return hash ^ (hash >> 29);
}

template <typename T>
void Remove(std::vector<T*>& list, const T* item) {
  list.erase(std::remove(list.begin(), list.end(), item), list.end());
}

bool Pickable(const Thread& t) {
  return t.state == State::kReady && t.suspends == 0;
}

}  // namespace

void TurnOrder::AddThread(Thread& t, uint32_t id, int32_t priority, Lane lane) {
  t.id = id;
  t.priority = priority;
  t.lane = lane;
  t.state = State::kOutside;
  threads_.push_back(&t);
}

void TurnOrder::EndThread(Thread& t) {
  if (t.state == State::kEnded) return;
  for (Object* o : t.objects) --o->waiters;
  t.objects.clear();
  if (running_ == &t) StopRunning(t, Reason::kEnd);
  t.state = State::kEnded;
  t.due = kNever;
  Remove(threads_, &t);
  Remove(woken_, &t);
  for (Object* o : timers_) {
    if (o->notify == &t) o->notify = nullptr;
  }
  t.fired.clear();
  std::vector<Object*> owned;
  owned.swap(t.owned);
  for (Object* o : owned) {
    o->owner = nullptr;
    o->depth = 0;
    o->abandoned = true;
    Signalled(*o);
  }
}

void TurnOrder::MakeReady(Thread& t, bool passed) {
  t.state = State::kReady;
  t.passed = passed;
  t.ready_seq = ++seq_;
}

uint32_t TurnOrder::Resume(Thread& t) {
  const uint32_t before = t.suspends;
  if (t.suspends) --t.suspends;
  return before;
}

void TurnOrder::StopRunning(Thread& t, Reason reason) {
  t.reason = reason;
  if (running_ != &t) return;
  running_ = nullptr;
  last_reason_ = reason;
}

void TurnOrder::Pass(Thread& t, Reason reason) {
  StopRunning(t, reason);
  MakeReady(t, true);
}

void TurnOrder::Offer(Thread& t, Reason reason) {
  StopRunning(t, reason);
  MakeReady(t, false);
}

void TurnOrder::Leave(Thread& t, Reason reason) {
  StopRunning(t, reason);
  t.state = State::kOutside;
}

void TurnOrder::Lend(Thread& t) {
  StopRunning(t, Reason::kLent);
  t.state = State::kAstray;
}

void TurnOrder::Forget(Object& o) {
  CancelTimer(o);
  if (o.owner) Remove(o.owner->owned, &o);
  o.owner = nullptr;
  const std::vector<Thread*> threads = threads_;
  for (Thread* t : threads) {
    Remove(t->fired, &o);
    if (t->state != State::kWaiting || !o.waiters) continue;
    const size_t before = t->objects.size();
    Remove(t->objects, &o);
    // Nothing left that could end the wait.
    if (t->objects.size() != before && t->objects.empty()) FinishWait(*t, WaitEnd::kAbandoned, 0);
  }
  o.waiters = 0;
}

bool TurnOrder::SetEvent(Object& o) {
  const bool before = o.count != 0;
  o.count = 1;
  Signalled(o);
  return before;
}

bool TurnOrder::ResetEvent(Object& o) {
  const bool before = o.count != 0;
  o.count = 0;
  return before;
}

void TurnOrder::PulseEvent(Object& o) {
  o.count = 1;
  Signalled(o);
  o.count = 0;
}

bool TurnOrder::ReleaseSemaphore(Object& o, int32_t units, int32_t* before) {
  if (before) *before = o.count;
  if (units < 0 || units > o.limit - o.count) return false;
  o.count += units;
  Signalled(o);
  return true;
}

bool TurnOrder::ReleaseMutex(Object& o, Thread& t) {
  if (o.owner != &t) return false;
  if (--o.depth) return true;
  o.owner = nullptr;
  Remove(t.owned, &o);
  Signalled(o);
  return true;
}

void TurnOrder::SetTimer(Object& o, uint64_t due, uint64_t period, Thread* notify, void* cookie) {
  CancelTimer(o);
  o.count = 0;  // setting a timer takes its signal back
  o.due = due;
  // Shorter than this it would only fire many times inside one step of the clock.
  o.period = period ? std::max<uint64_t>(period, kTicksPerMs / 20) : 0;
  o.notify = notify;
  o.cookie = cookie;
  timers_.push_back(&o);
  if (due <= now_) AdvanceTo(now_);
}

void TurnOrder::CancelTimer(Object& o) {
  if (o.due == kNever) return;
  o.due = kNever;
  Remove(timers_, &o);
}

bool TurnOrder::Available(const Object& o, const Thread& t) const {
  if (o.kind == Kind::kMutex) return !o.owner || o.owner == &t;
  return o.count > 0;
}

void TurnOrder::Take(Object& o, Thread& t, bool* abandoned) {
  switch (o.kind) {
    case Kind::kManualEvent:
      break;
    case Kind::kAutoEvent:
      o.count = 0;
      break;
    case Kind::kSemaphore:
      --o.count;
      break;
    case Kind::kMutex:
      if (!o.depth++) t.owned.push_back(&o);
      o.owner = &t;
      if (o.abandoned) *abandoned = true;
      o.abandoned = false;
      break;
  }
}

bool TurnOrder::TryTake(Thread& t, Object* const* objects, size_t n, bool all) {
  if (!n) return false;
  bool abandoned = false;
  if (all) {
    for (size_t i = 0; i < n; ++i) {
      if (!Available(*objects[i], t)) return false;
    }
    for (size_t i = 0; i < n; ++i) Take(*objects[i], t, &abandoned);
    t.index = 0;
  } else {
    size_t i = 0;
    while (i < n && !Available(*objects[i], t)) ++i;
    if (i == n) return false;
    Take(*objects[i], t, &abandoned);
    t.index = uint32_t(i);
  }
  t.end = abandoned ? WaitEnd::kAbandoned : WaitEnd::kSignalled;
  return true;
}

bool TurnOrder::StartWait(Thread& t, Object* const* objects, size_t n, bool all, bool alertable,
                          uint64_t due, Reason reason) {
  t.end = WaitEnd::kNone;
  t.index = 0;
  if (alertable && TakeAlert(t)) {
    t.end = WaitEnd::kAlerted;
    return false;
  }
  if (due != kNever && due <= now_) {
    t.end = WaitEnd::kTimeout;
    return false;
  }
  StopRunning(t, reason);
  t.state = State::kWaiting;
  t.objects.assign(objects, objects + n);
  for (Object* o : t.objects) ++o->waiters;
  t.wait_all = all;
  t.alertable = alertable;
  t.due = due;
  t.wait_seq = ++seq_;
  return true;
}

void TurnOrder::FinishWait(Thread& t, WaitEnd end, uint32_t index) {
  for (Object* o : t.objects) --o->waiters;
  t.objects.clear();
  t.due = kNever;
  t.end = end;
  t.index = index;
  if (t.wants_turn) {
    MakeReady(t);
  } else {
    t.state = State::kOutside;
    woken_.push_back(&t);
  }
}

bool TurnOrder::TryFinish(Thread& t) {
  if (!TryTake(t, t.objects.data(), t.objects.size(), t.wait_all)) return false;
  FinishWait(t, t.end, t.index);
  return true;
}

void TurnOrder::Signalled(Object& o) {
  uint64_t tried = 0;
  while (o.waiters) {
    Thread* first = nullptr;
    for (Thread* t : threads_) {
      if (t->state != State::kWaiting || t->wait_seq <= tried) continue;
      if (first && first->wait_seq < t->wait_seq) continue;
      if (std::find(t->objects.begin(), t->objects.end(), &o) != t->objects.end()) first = t;
    }
    if (!first) return;
    tried = first->wait_seq;
    TryFinish(*first);  // false: it waits for others too, or the object is used up
  }
}

void TurnOrder::Alert(Thread& t) {
  if (t.state == State::kWaiting && t.alertable) {
    FinishWait(t, WaitEnd::kAlerted, 0);
  } else if (t.state != State::kEnded) {
    t.alerted = true;
  }
}

bool TurnOrder::TakeAlert(Thread& t) {
  const bool alerted = t.alerted;
  t.alerted = false;
  return alerted;
}

void TurnOrder::Fire(Object& o) {
  if (o.period) {
    o.due += o.period;
  } else {
    CancelTimer(o);
  }
  if (o.notify) {
    o.notify->fired.push_back(&o);
    Alert(*o.notify);
  }
  SetEvent(o);
}

uint64_t TurnOrder::NextDue() const {
  uint64_t due = kNever;
  for (const Object* o : timers_) due = std::min(due, o->due);
  for (const Thread* t : threads_) {
    if (t->state == State::kWaiting) due = std::min(due, t->due);
  }
  return due;
}

void TurnOrder::AdvanceTo(uint64_t when) {
  if (when < now_) return;
  if (when > now_) drained_ = false;  // the GPU may wait for something the time brings
  for (;;) {
    const uint64_t due = NextDue();
    if (due == kNever || due > when) break;
    now_ = std::max(now_, due);
    // At the same time: timers in the order they were set, then time-outs in the order of waiting.
    const auto timer =
        std::find_if(timers_.begin(), timers_.end(), [due](Object* o) { return o->due == due; });
    if (timer != timers_.end()) {
      Fire(**timer);
      continue;
    }
    Thread* first = nullptr;
    for (Thread* t : threads_) {
      if (t->state != State::kWaiting || t->due != due) continue;
      if (!first || t->wait_seq < first->wait_seq) first = t;
    }
    if (!first) break;
    FinishWait(*first, WaitEnd::kTimeout, 0);
  }
  now_ = when;
}

Choice TurnOrder::Next(bool gpu_busy) const {
  const Thread* work = nullptr;
  const Thread* poll = nullptr;
  uint32_t polling = 0;
  for (const Thread* t : threads_) {
    if (!Pickable(*t)) continue;
    if (t->passed) {
      ++polling;
      if (!poll || t->ready_seq < poll->ready_seq) poll = t;
      continue;
    }
    if (work) {
      if (work->lane != t->lane) {
        if (t->lane != Lane::kHelper) continue;
      } else if (work->priority != t->priority) {
        if (t->priority < work->priority) continue;
      } else if (t->ready_seq > work->ready_seq) {
        continue;
      }
    }
    work = t;
  }
  using What = Choice::What;
  if (work) return {What::kThread, const_cast<Thread*>(work), 0};
  // Before threads look again, or the clock moves: what the GPU has may be all they wait for.
  if (gpu_busy && !drained_) return {What::kDrain, nullptr, 0};
  const uint64_t due = NextDue();
  if (poll) {
    // Everybody looked twice and nothing came of it: only time can help.
    if (polls_ >= 2 * polling) return {What::kPollTime, nullptr, std::min(now_ + kPollStep, due)};
    return {What::kThread, const_cast<Thread*>(poll), 0};
  }
  if (due != kNever) return {What::kTime, nullptr, due};
  return {What::kIdle, nullptr, 0};
}

void TurnOrder::Grant(Thread& t) {
  running_ = &t;
  t.state = State::kRunning;
  drained_ = false;
  const uint64_t what = uint64_t(t.id) << 8 | uint64_t(last_reason_);
  order_hash_ = Mix(Mix(order_hash_, what), now_);
  ++grants_;
  if (t.passed) {
    ++polls_;
    ++poll_grants_;
  } else {
    polls_ = 0;
    work_hash_ = Mix(work_hash_, t.id);
  }
}

std::vector<Thread*> TurnOrder::TakeWoken() {
  std::vector<Thread*> woken;
  woken.swap(woken_);
  return woken;
}

}  // namespace rex::thread::turns
