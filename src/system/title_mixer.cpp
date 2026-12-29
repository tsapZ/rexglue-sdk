/**
 * @file        system/title_mixer.cpp
 * @brief       The title's own mixing thread (MixerWatch): its sleeps, who waits for it, and where its time goes
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/system/title_mixer.h>

#include <atomic>
#include <memory>

#include <rex/logging.h>
#include <rex/system/xthread.h>
#include <rex/thread.h>

namespace rex::system::title_mixer {
namespace {

using Clock = MixerWatch::Clock;

// Looks between two reads of the thread's processor time (about a second; under Wine it is a call to its server).
constexpr uint32_t kLooksPerProcessorRead = 512;
// The caller looks again by itself after this long, should a wake-up get lost.
constexpr std::chrono::milliseconds kCallerLooksAgain{5};

struct State {
  MixerWatch watch;
  std::unique_ptr<rex::thread::Event> mixed = rex::thread::Event::CreateAutoResetEvent(false);
  std::unique_ptr<rex::thread::Event> hurry = rex::thread::Event::CreateAutoResetEvent(false);
  std::atomic<bool> caller_waits{false};
  std::atomic<bool> in_hurry{false};

  // Nanoseconds; written by the mixer, taken by Take().
  std::atomic<uint64_t> looks{0}, mixing{0}, mixing_worst{0}, waiting{0}, decoding{0}, sleeping{0}, sleeping_worst{0};
  std::atomic<uint64_t> processor{0};
};

State& Get() {
  // Never destroyed: the title's threads may still sleep in here while the program ends.
  static State& state = *new State;
  return state;
}

bool (*other_output)(uint32_t start_context) = nullptr;

struct ThisThread {
  MixerWatch::Row row;
  bool asked = false, other = false;  // SetOtherOutput
  bool mixer = false;
  Clock::time_point woke{};
  uint32_t looks = 0;
  uint64_t processor_ns = 0;
};
thread_local ThisThread this_thread;

uint64_t Ns(Clock::duration d) {
  return static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
}

void Add(std::atomic<uint64_t>& sum, uint64_t ns) {
  sum.fetch_add(ns, std::memory_order_relaxed);
}

// Only the mixer raises it; a minute's end between the two lines costs that minute one value.
void Raise(std::atomic<uint64_t>& worst, uint64_t ns) {
  if (ns > worst.load(std::memory_order_relaxed)) worst.store(ns, std::memory_order_relaxed);
}

// Which of the title's threads this is, for the log: what it runs, and with what.
void Name(const char* what) {
  XThread* thread = XThread::GetCurrentThread();
  if (!thread || !thread->creation_params()) return;
  REXSYS_INFO("{}: thread {:08X}, start {:08X}, context {:08X}", what, thread->thread_id(),
              thread->creation_params()->start_address, thread->creation_params()->start_context);
}

double Ms(std::atomic<uint64_t>& ns) {
  return ns.exchange(0, std::memory_order_relaxed) / 1e6;
}

}  // namespace

MixerWatch& Watch() {
  return Get().watch;
}

void SetOtherOutput(bool (*other)(uint32_t start_context)) {
  other_output = other;
}

void Sleep(std::chrono::milliseconds duration) {
  ThisThread& self = this_thread;
  if (!self.asked) {
    self.asked = true;
    XThread* thread = XThread::GetCurrentThread();
    if (other_output && thread && thread->creation_params()) {
      self.other = other_output(thread->creation_params()->start_context);
      if (self.other) Name("Mixes sound for another output");
    }
  }
  if (self.other) {
    rex::thread::Sleep(duration);
    return;
  }
  State& state = Get();
  const Clock::time_point asleep = Clock::now();
  const bool had_two = state.watch.two();
  const bool was_mixer = self.mixer;
  self.mixer = state.watch.Sleeps(self.row, asleep);
  if (!self.mixer) {
    if (!had_two && state.watch.two()) {
      REXSYS_WARN("Two of the game's threads look like its sound mixer; the sound callback waits for neither");
      Name("The second sound mixer");
    }
    rex::thread::Sleep(duration);
    return;
  }

  if (!was_mixer) Name("The sound mixer");
  if (state.caller_waits.load()) state.mixed->Set();
  if (was_mixer) {
    const uint64_t mixing = Ns(asleep - self.woke);
    Add(state.looks, 1);
    Add(state.mixing, mixing);
    Raise(state.mixing_worst, mixing);
  }
  if (self.looks++ % kLooksPerProcessorRead == 0) {
    const uint64_t now = rex::thread::ProcessorTimeNs();
    if (self.processor_ns && now > self.processor_ns) Add(state.processor, now - self.processor_ns);
    self.processor_ns = now;
  }

  // The plain sleep unless sound runs short, so that nothing changes where the mixer keeps up.
  if (state.in_hurry.load()) {
    rex::thread::Wait(state.hurry.get(), false, duration);
  } else {
    rex::thread::Sleep(duration);
  }
  state.watch.Woke(self.row);

  self.woke = Clock::now();
  const uint64_t slept = Ns(self.woke - asleep);
  Add(state.sleeping, slept);
  Raise(state.sleeping_worst, slept);
}

void WaitForMixer(bool hurry) {
  State& state = Get();
  state.in_hurry.store(hurry);
  state.caller_waits.store(true);
  // Asked again after the flag is up: the mixer may have gone to sleep in between without a word.
  if (state.watch.Ask(Clock::now()) == MixerWatch::Answer::kWait) {
    if (hurry) state.hurry->Set();
    rex::thread::Wait(state.mixed.get(), false, kCallerLooksAgain);
  }
  state.caller_waits.store(false);
}

void NoHurry() {
  Get().in_hurry.store(false);
}

PartTimer::PartTimer(Part part) : part_(part), counting_(this_thread.mixer) {
  if (counting_) begin_ = Clock::now();
}

PartTimer::~PartTimer() {
  if (!counting_) return;
  State& state = Get();
  Add(part_ == Part::kWaiting ? state.waiting : state.decoding, Ns(Clock::now() - begin_));
}

Times Take() {
  State& state = Get();
  Times times;
  times.looks = state.looks.exchange(0, std::memory_order_relaxed);
  times.mixing = Ms(state.mixing);
  times.mixing_worst = Ms(state.mixing_worst);
  times.processor = Ms(state.processor);
  times.waiting = Ms(state.waiting);
  times.decoding = Ms(state.decoding);
  times.sleeping = Ms(state.sleeping);
  times.sleeping_worst = Ms(state.sleeping_worst);
  return times;
}

}  // namespace rex::system::title_mixer
