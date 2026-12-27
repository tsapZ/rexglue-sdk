/**
 * The decisions of guest threads in turn (turn_order.h): who runs next, waits, the clock.
 */

#include <rex/thread/turn_order.h>

#include <deque>
#include <vector>

#include <catch2/catch_test_macros.hpp>

using namespace rex::thread::turns;
using What = Choice::What;

namespace {

struct Setup {
  TurnOrder order;
  std::deque<Thread> threads;

  Thread& Add(int32_t priority = 0, Lane lane = Lane::kGuest) {
    Thread& t = threads.emplace_back();
    order.AddThread(t, uint32_t(threads.size()), priority, lane);
    order.MakeReady(t);
    return t;
  }
  // Gives the turn to whoever is next; nullptr when it isn't a thread's turn.
  Thread* Run(bool gpu_busy = false) {
    const Choice c = order.Next(gpu_busy);
    if (c.what != What::kThread) return nullptr;
    order.Grant(*c.thread);
    return c.thread;
  }
  bool Wait(Thread& t, Object& o, uint64_t due = kNever, bool alertable = false) {
    Object* list[] = {&o};
    if (order.TryTake(t, list, 1, false)) return false;
    return order.StartWait(t, list, 1, false, alertable, due, Reason::kWait);
  }
};

Object Make(Kind kind, int32_t count = 0, int32_t limit = 1) {
  Object o;
  o.kind = kind;
  o.count = count;
  o.limit = limit;
  return o;
}

}  // namespace

TEST_CASE("turns: priority first, then the order of getting ready", "[turns]") {
  Setup s;
  Thread& low = s.Add(0);
  Thread& a = s.Add(5);
  Thread& b = s.Add(5);
  Thread& helper = s.Add(-9, Lane::kHelper);
  CHECK(s.Run() == &helper);
  s.order.Leave(helper, Reason::kOutside);
  CHECK(s.Run() == &a);
  s.order.Offer(a, Reason::kTime);  // behind its equal
  CHECK(s.Run() == &b);
  s.order.EndThread(b);
  CHECK(s.Run() == &a);
  s.order.EndThread(a);
  CHECK(s.Run() == &low);
}

TEST_CASE("turns: who only polls comes after everybody with work, whatever its priority", "[turns]") {
  Setup s;
  Thread& high = s.Add(9);
  Thread& low = s.Add(0);
  CHECK(s.Run() == &high);
  s.order.Pass(high, Reason::kSpin);
  CHECK(s.Run() == &low);
  s.order.Pass(low, Reason::kYield);
  CHECK(s.Run() == &high);
  s.order.Pass(high, Reason::kSpin);
  CHECK(s.Run() == &low);  // round robin: low isn't starved, it may hold what high spins for
}

TEST_CASE("turns: pollers wait for the GPU first, then for time", "[turns]") {
  Setup s;
  Thread& t = s.Add();
  s.Run();
  s.order.Pass(t, Reason::kSpin);
  CHECK(s.order.Next(true).what == What::kDrain);
  s.order.NoteDrained();
  CHECK(s.Run(true) == &t);
  s.order.Pass(t, Reason::kSpin);
  // A GPU that is still busy (it waits for memory) looks again too.
  CHECK(s.order.Next(true).what == What::kDrain);
  s.order.NoteDrained();
  CHECK(s.Run(true) == &t);
  s.order.Pass(t, Reason::kSpin);
  const Choice c = s.order.Next(false);
  CHECK(c.what == What::kPollTime);
  CHECK(c.until == TurnOrder::kPollStep);
  s.order.AdvanceTo(c.until);
  s.order.NotePollTime();
  CHECK(s.Run() == &t);
}

TEST_CASE("turns: an auto-reset event wakes one waiter, first come first served", "[turns]") {
  Setup s;
  Object e = Make(Kind::kAutoEvent);
  Thread& a = s.Add(0);
  REQUIRE(s.Run() == &a);
  REQUIRE(s.Wait(a, e));
  // b waits later: its higher priority doesn't jump the queue.
  Thread& b = s.Add(9);
  REQUIRE(s.Run() == &b);
  REQUIRE(s.Wait(b, e));
  Thread& c = s.Add(0);
  REQUIRE(s.Run() == &c);
  CHECK_FALSE(s.order.SetEvent(e));
  CHECK(a.state == State::kReady);
  CHECK(a.end == WaitEnd::kSignalled);
  CHECK(b.state == State::kWaiting);
  CHECK(e.count == 0);
  CHECK(s.order.running() == &c);  // a signal hands nothing over
  CHECK(e.waiters == 1);
}

TEST_CASE("turns: a wait for all takes nothing until all are there", "[turns]") {
  Setup s;
  Object sem = Make(Kind::kSemaphore, 1, 4);
  Object e = Make(Kind::kManualEvent);
  Thread& all = s.Add();
  Thread& one = s.Add();
  s.Run();
  Object* both[] = {&sem, &e};
  REQUIRE_FALSE(s.order.TryTake(all, both, 2, true));
  REQUIRE(s.order.StartWait(all, both, 2, true, false, kNever, Reason::kWait));
  CHECK(sem.count == 1);
  REQUIRE(s.Run() == &one);
  Object* just[] = {&sem};
  CHECK(s.order.TryTake(one, just, 1, false));
  CHECK(sem.count == 0);
  s.order.SetEvent(e);
  CHECK(all.state == State::kWaiting);
  int32_t before = -1;
  CHECK(s.order.ReleaseSemaphore(sem, 2, &before));
  CHECK(before == 0);
  CHECK(all.state == State::kReady);
  CHECK(sem.count == 1);
  CHECK_FALSE(s.order.ReleaseSemaphore(sem, 4, &before));
  CHECK(sem.count == 1);
}

TEST_CASE("turns: a mutex goes to the next waiter, and is abandoned with its thread", "[turns]") {
  Setup s;
  Object m = Make(Kind::kMutex);
  Thread& a = s.Add();
  Thread& b = s.Add();
  s.Run();
  CHECK_FALSE(s.Wait(a, m));  // free: taken at once
  CHECK_FALSE(s.Wait(a, m));  // its own: again
  CHECK(m.depth == 2);
  s.order.Offer(a, Reason::kTime);
  REQUIRE(s.Run() == &b);
  CHECK_FALSE(s.order.ReleaseMutex(m, b));
  REQUIRE(s.Wait(b, m));
  REQUIRE(s.Run() == &a);
  CHECK(s.order.ReleaseMutex(m, a));
  CHECK(b.state == State::kWaiting);
  s.order.EndThread(a);
  CHECK(b.state == State::kReady);
  CHECK(b.end == WaitEnd::kAbandoned);
  CHECK(m.owner == &b);
}

TEST_CASE("turns: the clock jumps to the next thing due, in the order of the times", "[turns]") {
  Setup s;
  Object timer = Make(Kind::kAutoEvent);
  Object never = Make(Kind::kManualEvent);
  Thread& a = s.Add();
  Thread& b = s.Add();
  s.Run();
  REQUIRE(s.order.StartWait(a, nullptr, 0, false, false, 300, Reason::kDelay));
  REQUIRE(s.Run() == &b);
  s.order.SetTimer(timer, 100, 1000 * 1000, nullptr, nullptr);
  REQUIRE(s.Wait(b, timer, 200));
  Choice c = s.order.Next(false);
  CHECK(c.what == What::kTime);
  CHECK(c.until == 100);
  s.order.AdvanceTo(c.until);
  CHECK(s.Run() == &b);
  CHECK(b.end == WaitEnd::kSignalled);
  REQUIRE(s.Wait(b, never, 250));
  s.order.AdvanceTo(5000);  // both time-outs, b's first
  CHECK(b.end == WaitEnd::kTimeout);
  CHECK(a.end == WaitEnd::kTimeout);
  CHECK(s.Run() == &b);
  CHECK(s.order.now() == 5000);
  CHECK(s.order.NextDue() == 100 + 1000 * 1000);
  s.order.Forget(timer);
  CHECK(s.order.NextDue() == kNever);
}

TEST_CASE("turns: a timer tells its thread, which wakes when alertable", "[turns]") {
  Setup s;
  Object timer = Make(Kind::kManualEvent);
  Thread& a = s.Add();
  s.Run();
  s.order.SetTimer(timer, 10, 0, &a, nullptr);
  REQUIRE(s.order.StartWait(a, nullptr, 0, false, true, kNever, Reason::kDelay));
  s.order.AdvanceTo(10);
  CHECK(a.end == WaitEnd::kAlerted);
  REQUIRE(a.fired.size() == 1);
  CHECK(timer.count == 1);
  a.fired.clear();
  // An alert that comes while the thread runs ends its next alertable wait.
  s.Run();
  s.order.Alert(a);
  CHECK(s.order.StartWait(a, nullptr, 0, false, false, 20, Reason::kDelay));
  s.order.AdvanceTo(20);
  CHECK(a.end == WaitEnd::kTimeout);
  s.Run();
  CHECK_FALSE(s.order.StartWait(a, nullptr, 0, false, true, kNever, Reason::kDelay));
  CHECK(a.end == WaitEnd::kAlerted);
}

TEST_CASE("turns: a suspended thread gets signals but no turn", "[turns]") {
  Setup s;
  Object e = Make(Kind::kAutoEvent);
  Thread& a = s.Add();
  Thread& b = s.Add();
  s.Run();
  REQUIRE(s.Wait(a, e));
  s.Run();
  s.order.Suspend(a);
  s.order.SetEvent(e);
  s.order.Leave(b, Reason::kOutside);
  CHECK(a.state == State::kReady);
  CHECK(s.order.Next(false).what == What::kIdle);
  CHECK(s.order.Resume(a) == 1);
  CHECK(s.order.Resume(a) == 0);
  CHECK(s.Run() == &a);
}

TEST_CASE("turns: a lent turn comes back in line", "[turns]") {
  Setup s;
  Thread& stuck = s.Add(9);
  Thread& other = s.Add(0);
  REQUIRE(s.Run() == &stuck);
  s.order.Lend(stuck);
  CHECK(s.Run() == &other);
  s.order.MakeReady(stuck);
  CHECK(s.order.running() == &other);
  s.order.Pass(other, Reason::kYield);
  CHECK(s.Run() == &stuck);
}

TEST_CASE("turns: host code that waits is woken without a turn", "[turns]") {
  Setup s;
  Object e = Make(Kind::kAutoEvent);
  Thread& host = s.threads.emplace_back();
  s.order.AddThread(host, 77, 0, Lane::kHelper);
  host.wants_turn = false;
  REQUIRE(s.Wait(host, e));
  s.order.SetEvent(e);
  CHECK(host.state == State::kOutside);
  const std::vector<Thread*> woken = s.order.TakeWoken();
  REQUIRE(woken.size() == 1);
  CHECK(woken[0] == &host);
  CHECK(s.order.Next(false).what == What::kIdle);
}

TEST_CASE("turns: an object that goes away ends the waits that had only it", "[turns]") {
  Setup s;
  Object e = Make(Kind::kAutoEvent);
  Object other = Make(Kind::kAutoEvent);
  Thread& a = s.Add();
  Thread& b = s.Add();
  s.Run();
  REQUIRE(s.Wait(a, e));
  s.Run();
  Object* both[] = {&e, &other};
  REQUIRE(s.order.StartWait(b, both, 2, false, false, kNever, Reason::kWait));
  s.order.Forget(e);
  CHECK(a.state == State::kReady);
  CHECK(b.state == State::kWaiting);
  CHECK(other.waiters == 1);
}

// The same made-up game twice: 6 threads with a fixed pseudo-random behaviour.
TEST_CASE("turns: the same calls give the same order", "[turns]") {
  auto play = [](uint32_t salt) {
    Setup s;
    std::deque<Object> objects;
    for (int i = 0; i < 4; ++i) objects.push_back(Make(i & 1 ? Kind::kSemaphore : Kind::kAutoEvent, 0, 100));
    for (int i = 0; i < 6; ++i) s.Add(i % 3);
    uint32_t random = 12345;
    int idle = 0;
    for (int step = 0; step < 20000; ++step) {
      if (Thread* t = s.Run()) {
        random = random * 1664525 + 1013904223 + t->id + (step == 9000 ? salt : 0);
        const uint32_t what = random >> 24;
        Object& o = objects[(random >> 16) & 3];
        if (what < 60) {
          s.order.SetEvent(objects[((random >> 16) & 1) * 2]);
          s.order.Offer(*t, Reason::kTime);
        } else if (what < 120) {
          s.order.ReleaseSemaphore(objects[1], 1, nullptr);
          s.order.Pass(*t, Reason::kYield);
        } else if (what < 180) {
          if (!s.Wait(*t, o, s.order.now() + 1000 + (random & 0xFFF))) s.order.Offer(*t, Reason::kTime);
        } else {
          s.order.StartWait(*t, nullptr, 0, false, false, s.order.now() + 1 + (random & 0xFF), Reason::kDelay);
        }
        continue;
      }
      const Choice c = s.order.Next(false);
      if (c.what == What::kIdle) {
        ++idle;
        break;
      }
      s.order.AdvanceTo(c.until);
      if (c.what == What::kPollTime) s.order.NotePollTime();
    }
    CHECK(idle == 0);
    CHECK(s.order.grants() > 5000);
    return s.order.order_hash();
  };
  const uint64_t first = play(0);
  CHECK(first == play(0));
  CHECK(first != play(1));  // and one different step shows
}
