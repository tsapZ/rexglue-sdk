/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2022 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <chrono>

#include <rex/assert.h>
#include <rex/audio/audio_driver.h>
#include <rex/audio/audio_system.h>
#include <rex/audio/callback_pace.h>
#include <rex/audio/flags.h>
#include <rex/audio/xma/decoder.h>
#include <rex/dbg.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/memory/ring_buffer.h>
#include <rex/stream.h>
#include <rex/string/buffer.h>
#include <rex/system/thread_state.h>
#include <rex/system/title_mixer.h>
#include <rex/thread.h>
#include <rex/cvar.h>

REXCVAR_DEFINE_INT32(
    audio_maxqframes, 8, "Audio",
    "Max buffered audio frames (range 4-64). Lower reduces latency but may cause stuttering.");
REXCVAR_DEFINE_BOOL(audio_even_pace, true, "Audio",
                    "Spread the game's sound mixing out evenly when the sound output takes a lot at once (off: a buzz "
                    "or slow, choppy sound on some outputs)");

REXCVAR_DEFINE_BOOL(audio_skip_repeats, true, "Audio",
                    "Leave out the sound a game plays a second time because its own mixer came too late on a slow or "
                    "busy processor (off: it sounds stretched there); only with audio_even_pace");

REXCVAR_DEFINE_BOOL(audio_wait_for_mixer, true, "Audio",
                    "Once the game's own mixer has come too late, ask for sound only as fast as it makes it, and let it go "
                    "on without a pause while little sound is left (off: more gaps on a slow processor); only with "
                    "audio_even_pace");

// As with normal Microsoft, there are like twelve different ways to access
// the audio APIs. Early games use XMA*() methods almost exclusively to touch
// decoders. Later games use XAudio*() and direct memory writes to the XMA
// structures (as opposed to the XMA* calls), meaning that we have to support
// both.
//
// For ease of implementation, most audio related processing is handled in
// AudioSystem, and the functions here call off to it.
// The XMA*() functions just manipulate the audio system in the guest context
// and let the normal AudioSystem handling take it, to prevent duplicate
// implementations. They can be found in xboxkrnl_audio_xma.cc

namespace rex::audio {

namespace {
constexpr std::chrono::milliseconds kWorkerShutdownTimeout{500};

// What a title hands over at a time: 256 samples of 6 channels, 32 bits each.
constexpr size_t kBlockBytes = 256 * 6 * sizeof(float);

// Laps of the title's mix ring a minute from which the log says so. A few happen on a fast PC too.
constexpr uint32_t kRepeatLapsToLog = 5;

// The mixing thread's times go into the log when it needs more than this part of the time, or was waited for so many times
// a minute.
constexpr double kMixingToLog = 0.6;
constexpr uint32_t kWaitsToLog = 60;

// So few queued blocks (of 8, 5.33 ms each) are little sound: then the calls come as soon as something is mixed. At most half
// the queue: a queue made short with audio_maxqframes would count as little sound all the time.
constexpr size_t kFewFrames = 4;

// The frames a client may queue: the audio_maxqframes setting, or more if the output asks for more
// at a time (AudioDriver::wanted_queued_frames), at most `cap` (kMaximumQueuedFrames).
uint32_t QueuedFramesFor(uint32_t setting, const AudioDriver* driver, size_t cap) {
  const uint32_t wanted = driver ? driver->wanted_queued_frames() : 0;
  return std::min(static_cast<uint32_t>(cap), std::max(setting, wanted));
}

// Only with the even pace: a block left out makes room for the next one at once, and without the pace a title whose mixer
// stands still would be called without a pause.
bool SkipRepeats() {
  return REXCVAR_GET(audio_skip_repeats) && REXCVAR_GET(audio_even_pace);
}
}  // namespace

AudioSystem::AudioSystem(runtime::FunctionDispatcher* function_dispatcher)
    : memory_(function_dispatcher->memory()),
      function_dispatcher_(function_dispatcher),
      worker_running_(false) {
  std::memset(clients_, 0, sizeof(clients_));

  queued_frames_ = std::min(
      static_cast<uint32_t>(kMaximumQueuedFrames),
      std::max(static_cast<uint32_t>(REXCVAR_GET(audio_maxqframes)), static_cast<uint32_t>(4)));

  // Room for the most frames any output may want (QueuedFramesFor); each client starts with its own
  // count.
  for (size_t i = 0; i < kMaximumClientCount; ++i) {
    client_semaphores_[i] = rex::thread::Semaphore::Create(0, kMaximumQueuedFrames);
    assert_not_null(client_semaphores_[i]);
    wait_handles_[i] = client_semaphores_[i].get();
  }
  shutdown_event_ = rex::thread::Event::CreateAutoResetEvent(false);
  assert_not_null(shutdown_event_);
  wait_handles_[kMaximumClientCount] = shutdown_event_.get();

  xma_decoder_ = std::make_unique<rex::audio::XmaDecoder>(function_dispatcher_);

  resume_event_ = rex::thread::Event::CreateAutoResetEvent(false);
  assert_not_null(resume_event_);
}

AudioSystem::~AudioSystem() {
  if (xma_decoder_) {
    xma_decoder_->Shutdown();
  }
}

X_STATUS AudioSystem::Setup(system::KernelState* kernel_state) {
  X_STATUS result = xma_decoder_->Setup(kernel_state);
  if (result) {
    return result;
  }

  worker_running_ = true;
  worker_thread_ = system::object_ref<system::XHostThread>(
      new system::XHostThread(kernel_state, 128 * 1024, 0, [this]() {
        WorkerThreadMain();
        return 0;
      }));

  worker_thread_->set_name("Audio Worker");
  worker_thread_->Create();
  // It runs the title's XAudio2 callback, which the console runs at interrupt level: time critical, as the title's mixer is.
  // A few hundredths of a millisecond of work per 5.33 ms block.
  worker_thread_->SetPriority(system::kGuestTimeCritical);

  return X_STATUS_SUCCESS;
}

void AudioSystem::WorkerThreadMain() {
  // Initialize driver and ringbuffer.
  Initialize();

  // How long the guest's mixer takes for one block of sound (256 samples at 48 kHz, 5.33 ms of playing time). The
  // endpoint's gaps alone (sdl_audio_driver.cpp) don't show a mixer that is only just fast enough, which stutters as
  // soon as something else needs the CPU (Core of Light #275, x86 translated on an ARM handheld). This is XAudio2's part
  // alone: FMOD mixes on a thread of its own, and whether that one keeps up shows in the repeated blocks (RingRepeat).
  using MixClock = std::chrono::steady_clock;
  constexpr double kBlockMs = 256.0 * 1000.0 / 48000.0;
  double mix_ms_sum = 0, mix_ms_worst = 0;
  uint32_t mix_blocks = 0, mix_slow = 0;
  bool mix_logged = false, repeats_logged = false, thread_logged = false;
  uint32_t mixer_waits = 0;
  system::MixerWatch& mixer_watch = system::title_mixer::Watch();
  MixClock::time_point mix_since = MixClock::now();
  CallbackPace pace[kMaximumClientCount];

  // Main run loop.
  uint32_t diag_pump_count = 0;
  while (worker_running_) {
    // These handles signify the number of submitted samples. Once we reach
    // 64 samples, we wait until our audio backend releases a semaphore
    // (signaling a sample has finished playing)
    auto result = rex::thread::WaitAny(wait_handles_, rex::countof(wait_handles_), true,
                                       std::chrono::milliseconds(500));
    if (result.first == rex::thread::WaitResult::kFailed) {
      REXAPU_WARN("AudioWorker: WaitAny failed");
      continue;
    }

    if (result.first == rex::thread::WaitResult::kTimeout) {
      if (diag_pump_count < 5) {
        REXAPU_NOISY_DEBUG("AudioWorker: WaitAny timed out (no semaphore signals)");
      }
    }

    if (result.first == thread::WaitResult::kSuccess && result.second == kMaximumClientCount) {
      // Shutdown event signaled.
      if (paused_) {
        pause_fence_.Signal();
        thread::Wait(resume_event_.get(), false);
      }

      continue;
    }

    // Number of clients pumped
    bool pumped = false;
    if (result.first == rex::thread::WaitResult::kSuccess) {
      auto index = result.second;

      // Before the client is looked up: it may be gone after the nap.
      if (REXCVAR_GET(audio_even_pace)) {
        bool waited = false;
        WaitForCall(index, pace[index], &waited);
        if (waited) ++mixer_waits;
      }

      auto global_lock = global_critical_region_.Acquire();
      uint32_t client_callback = clients_[index].callback;
      uint32_t client_callback_arg = clients_[index].wrapped_callback_arg;
      global_lock.unlock();

      if (client_callback) {
        if (diag_pump_count < 10) {
          REXAPU_DEBUG("AudioWorker: dispatching callback {:08X} with arg {:08X} for client {}",
                       client_callback, client_callback_arg, index);
        }
        SCOPE_profile_cpu_i("apu", "rex::audio::AudioSystem->client_callback");
        uint64_t args[] = {client_callback_arg};
        const MixClock::time_point mix_start = MixClock::now();
        mixer_watch.CallBegins();
        function_dispatcher_->Execute(worker_thread_->thread_state(), client_callback, args,
                                      rex::countof(args));
        mixer_watch.CallEnds();
        const MixClock::time_point mix_end = MixClock::now();
        const double mix_ms = std::chrono::duration<double, std::milli>(mix_end - mix_start).count();
        mix_ms_sum += mix_ms;
        mix_ms_worst = std::max(mix_ms_worst, mix_ms);
        ++mix_blocks;
        if (mix_ms > kBlockMs) ++mix_slow;
        if (mix_end - mix_since >= std::chrono::minutes(1)) {
          // The first minute always, as the normal value to compare with; after it only a minute in which more than
          // 1 % of the blocks took longer than they play.
          if (!mix_logged || mix_slow * 100 > mix_blocks) {
            mix_logged = true;
            REXAPU_INFO("audio: the game's mixer took {:.2f} ms per block of {:.2f} ms on average in the last minute, "
                        "{:.1f} ms at worst, {} of {} blocks took longer than they play",
                        mix_ms_sum / mix_blocks, kBlockMs, mix_ms_worst, mix_slow, mix_blocks);
          }
          const uint32_t repeated = blocks_repeated_.exchange(0), submitted = blocks_submitted_.exchange(0);
          const uint32_t laps = repeated / RingRepeat::kRingBlocks;
          if (!repeats_logged || laps >= kRepeatLapsToLog) {
            repeats_logged = true;
            REXAPU_INFO("audio: the game's own mixing thread came too late {} times in the last minute ({} of {} blocks "
                        "were sound it had played before, {})",
                        laps, repeated, submitted, SkipRepeats() ? "left out" : "played again");
          }
          // Where the time of the title's mixing thread goes: is it slow, does it wait for another thread of the title, or
          // for a free processor?
          const system::title_mixer::Times times = system::title_mixer::Take();
          const double minute_ms = std::chrono::duration<double, std::milli>(mix_end - mix_since).count();
          if (times.looks && (!thread_logged || laps >= kRepeatLapsToLog || mixer_waits >= kWaitsToLog ||
                              times.mixing > kMixingToLog * minute_ms)) {
            thread_logged = true;
            const uint32_t fresh = std::max<uint32_t>(submitted - std::min(repeated, submitted), 1);
            REXAPU_INFO("audio: the game's mixing thread was at work {:.0f} % of the last minute, {:.2f} ms per new block of "
                        "{:.2f} ms, {:.1f} ms in one go at worst; on a processor {:.0f} %, waiting for another thread {:.1f} "
                        "%, decoding {:.1f} %; {} looks, its short sleep took {:.2f} ms on average, {:.1f} ms at worst; "
                        "waited for {} times",
                        100 * times.mixing / minute_ms, times.mixing / fresh, kBlockMs, times.mixing_worst,
                        100 * times.processor / minute_ms, 100 * times.waiting / minute_ms, 100 * times.decoding / minute_ms,
                        times.looks, times.sleeping / double(times.looks), times.sleeping_worst, mixer_waits);
          }
          mixer_waits = 0;
          mix_ms_sum = mix_ms_worst = 0;
          mix_blocks = mix_slow = 0;
          mix_since = mix_end;
        }
        if (diag_pump_count < 10) {
          REXAPU_DEBUG("AudioWorker: callback returned for client {}", index);
        }
        diag_pump_count++;
      } else {
        REXAPU_DEBUG("AudioWorker: semaphore signaled for client {} but callback is 0", index);
      }

      pumped = true;
    }

    if (!worker_running_) {
      break;
    }

    if (!pumped) {
      SCOPE_profile_cpu_i("apu", "Sleep");
      rex::thread::Sleep(std::chrono::milliseconds(500));
    }
  }
  worker_running_ = false;

  // TODO(benvanik): call module API to kill?
}

void AudioSystem::WaitForCall(size_t index, CallbackPace& pace, bool* waited) {
  using Answer = system::MixerWatch::Answer;
  while (worker_running_) {
    size_t clients = 0, queued = SIZE_MAX, few_frames = kFewFrames;
    {
      auto global_lock = global_critical_region_.Acquire();
      for (const auto& client : clients_) clients += client.in_use;
      if (clients_[index].in_use && clients_[index].driver) {
        queued = clients_[index].driver->queued_frames();
        few_frames = std::min<size_t>(
            kFewFrames, QueuedFramesFor(queued_frames_, clients_[index].driver, kMaximumQueuedFrames) / 2);
      }
    }
    const bool few = queued < few_frames;
    const auto now = CallbackPace::Clock::now();
    if (few) system::title_mixer::Watch().SoundIsShort(now);
    // The calls are counted together, so with a second client they say nothing about the ring.
    const Answer answer = clients == 1 && REXCVAR_GET(audio_wait_for_mixer) ? system::title_mixer::Watch().Ask(now)
                                                                            : Answer::kNoMixer;
    if (answer == Answer::kWait) {
      *waited = true;
      system::title_mixer::WaitForMixer(few);
      continue;
    }
    if (!few || answer == Answer::kNoMixer) system::title_mixer::NoHurry();

    const auto wait = pace.WaitFor(now);
    if (wait <= CallbackPace::Clock::duration::zero()) {
      pace.Called(now);
      return;
    }
    if (few && answer == Answer::kCall) {
      pace.CalledEarly(now);
      return;
    }
    thread::Nap(std::chrono::ceil<std::chrono::microseconds>(wait));
  }
}

int AudioSystem::FindFreeClient() {
  for (size_t i = 0; i < kMaximumClientCount; i++) {
    auto& client = clients_[i];
    if (!client.in_use) {
      return i;
    }
  }

  return -1;
}

void AudioSystem::Initialize() {}

void AudioSystem::Shutdown() {
  if (!worker_running_) {
    return;
  }

  // Shut down XMA decoder first - its worker can stall in FFmpeg
  if (xma_decoder_) {
    xma_decoder_->Shutdown();
  }

  worker_running_ = false;
  shutdown_event_->Set();
  if (worker_thread_) {
    // The worker may be stuck inside a guest callback that is itself blocked on
    // guest objects (e.g. KeWaitForMultipleObjects), so terminating is the last
    // resort. Give it a chance to unwind first: TerminateThread abandons any
    // lock the thread holds, including the CRT heap lock.
    rex::thread::Thread* host_thread = worker_thread_->thread();
    bool exited = host_thread && rex::thread::Wait(host_thread, false, kWorkerShutdownTimeout) ==
                                     rex::thread::WaitResult::kSuccess;
    if (!exited) {
      REXAPU_WARN("Audio worker did not exit within {} ms; terminating",
                  kWorkerShutdownTimeout.count());
      worker_thread_->Terminate(0);
    }
    worker_thread_.reset();
  }

  // Destroy all active client drivers (closes SDL audio devices, stopping
  // callback threads) before the semaphores they reference are destroyed.
  for (size_t i = 0; i < kMaximumClientCount; i++) {
    if (clients_[i].in_use) {
      DestroyDriver(clients_[i].driver);
      if (clients_[i].wrapped_callback_arg) {
        memory()->SystemHeapFree(clients_[i].wrapped_callback_arg);
      }
      clients_[i] = {nullptr, 0, 0, 0, false};
    }
  }
}

X_STATUS AudioSystem::RegisterClient(uint32_t callback, uint32_t callback_arg, size_t* out_index) {
  REXAPU_DEBUG("AudioSystem::RegisterClient: callback={:08X} callback_arg={:08X}", callback,
               callback_arg);
  auto global_lock = global_critical_region_.Acquire();

  auto index = FindFreeClient();
  assert_true(index >= 0);
  REXAPU_DEBUG("AudioSystem::RegisterClient: using client index={} queued_frames={}", index,
               queued_frames_);

  auto client_semaphore = client_semaphores_[index].get();

  AudioDriver* driver;
  auto result = CreateDriver(index, client_semaphore, &driver);
  if (XFAILED(result)) {
    return result;
  }
  assert_not_null(driver);

  const uint32_t frames = QueuedFramesFor(queued_frames_, driver, kMaximumQueuedFrames);
  if (frames != queued_frames_) {
    REXAPU_INFO("audio: up to {} frames queued for this output (audio_maxqframes {})", frames,
                queued_frames_);
  }
  auto ret = client_semaphore->Release(frames, nullptr);
  assert_true(ret);

  uint32_t ptr = memory()->SystemHeapAlloc(0x4);
  memory::store_and_swap<uint32_t>(memory()->TranslateVirtual(ptr), callback_arg);

  clients_[index] = {driver, callback, callback_arg, ptr, true};

  if (out_index) {
    *out_index = index;
  }

  return X_STATUS_SUCCESS;
}

void AudioSystem::SubmitFrame(size_t index, uint32_t samples_ptr) {
  SCOPE_profile_cpu_f("apu");

  static uint32_t submit_count = 0;
  if (submit_count < 10) {
    REXAPU_DEBUG("AudioSystem::SubmitFrame called: index={} samples_ptr={:08X}", index,
                 samples_ptr);
    submit_count++;
  }

  auto global_lock = global_critical_region_.Acquire();
  assert_true(index < kMaximumClientCount);
  assert_true(clients_[index].driver != NULL);
  ++blocks_submitted_;
  if (ring_repeats_[index].Old(memory()->TranslateVirtual(samples_ptr), kBlockBytes)) {
    ++blocks_repeated_;
    system::title_mixer::Watch().OldSound(system::MixerWatch::Clock::now());
    if (SkipRepeats()) {
      // The place in the queue is free again, as if the output had played it.
      client_semaphores_[index]->Release(1, nullptr);
      return;
    }
  }
  (clients_[index].driver)->SubmitFrame(samples_ptr);
}

void AudioSystem::UnregisterClient(size_t index) {
  SCOPE_profile_cpu_f("apu");

  auto global_lock = global_critical_region_.Acquire();
  assert_true(index < kMaximumClientCount);
  DestroyDriver(clients_[index].driver);
  memory()->SystemHeapFree(clients_[index].wrapped_callback_arg);
  clients_[index] = {nullptr, 0, 0, 0, false};
  ring_repeats_[index].Reset();

  // Drain the semaphore of its count.
  auto client_semaphore = client_semaphores_[index].get();
  rex::thread::WaitResult wait_result;
  do {
    wait_result = rex::thread::Wait(client_semaphore, false, std::chrono::milliseconds(0));
  } while (wait_result == rex::thread::WaitResult::kSuccess);
  assert_true(wait_result == rex::thread::WaitResult::kTimeout);
}

bool AudioSystem::Save(stream::ByteStream* stream) {
  stream->Write(kAudioSaveSignature);

  // Count the number of used clients first.
  // Any gaps should be handled gracefully.
  uint32_t used_clients = 0;
  for (size_t i = 0; i < kMaximumClientCount; i++) {
    if (clients_[i].in_use) {
      used_clients++;
    }
  }

  stream->Write(used_clients);
  for (uint32_t i = 0; i < kMaximumClientCount; i++) {
    auto& client = clients_[i];
    if (!client.in_use) {
      continue;
    }

    stream->Write(i);
    stream->Write(client.callback);
    stream->Write(client.callback_arg);
    stream->Write(client.wrapped_callback_arg);
  }

  return true;
}

bool AudioSystem::Restore(stream::ByteStream* stream) {
  if (stream->Read<uint32_t>() != kAudioSaveSignature) {
    REXAPU_ERROR("AudioSystem::Restore - Invalid magic value!");
    return false;
  }

  uint32_t num_clients = stream->Read<uint32_t>();
  for (uint32_t i = 0; i < num_clients; i++) {
    auto id = stream->Read<uint32_t>();
    assert_true(id < kMaximumClientCount);

    auto& client = clients_[id];

    // Reset the semaphore and recreate the driver ourselves.
    if (client.driver) {
      UnregisterClient(id);
    }

    client.callback = stream->Read<uint32_t>();
    client.callback_arg = stream->Read<uint32_t>();
    client.wrapped_callback_arg = stream->Read<uint32_t>();

    client.in_use = true;

    auto client_semaphore = client_semaphores_[id].get();

    AudioDriver* driver = nullptr;
    auto status = CreateDriver(id, client_semaphore, &driver);
    if (XFAILED(status)) {
      REXAPU_ERROR(
          "AudioSystem::Restore - Call to CreateDriver failed with status "
          "{:08X}",
          status);
      return false;
    }

    assert_not_null(driver);
    client.driver = driver;
    auto ret = client_semaphore->Release(QueuedFramesFor(queued_frames_, driver, kMaximumQueuedFrames), nullptr);
    assert_true(ret);
  }

  return true;
}

void AudioSystem::Pause() {
  if (paused_) {
    return;
  }
  paused_ = true;

  // Kind of a hack, but it works.
  shutdown_event_->Set();
  pause_fence_.Wait();

  xma_decoder_->Pause();
}

void AudioSystem::Resume() {
  if (!paused_) {
    return;
  }
  paused_ = false;

  resume_event_->Set();

  xma_decoder_->Resume();
}

}  // namespace rex::audio
