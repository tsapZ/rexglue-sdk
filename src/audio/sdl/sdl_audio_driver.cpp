/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>

#include <rex/assert.h>
#include <rex/audio/conversion.h>
#include <rex/audio/downmix.h>
#include <rex/audio/flags.h>
#include <rex/audio/output_tap.h>
#include <rex/audio/sdl/sdl_audio_driver.h>
#include <rex/cvar.h>
#include <rex/dbg.h>
#include <rex/logging.h>
#include <rex/perf/counter.h>
#include <SDL3/SDL.h>

REXCVAR_DEFINE_BOOL(audio_mute, false, "Audio", "Mute audio output");
REXCVAR_DEFINE_STRING(audio_channels, "auto", "Audio",
                      "Output channels: auto (5.1 on a surround device, else stereo) or stereo "
                      "(always mixes 5.1 down to two channels, e.g. for headphones on an output "
                      "the system has set up as 5.1 or 7.1, which would lose the center channel)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::audio {
namespace {
std::atomic<OutputTap> g_tap{nullptr};
std::atomic<void*> g_tap_user{nullptr};
}  // namespace

void SetOutputTap(OutputTap tap, void* user) {
  g_tap_user.store(user);
  g_tap.store(tap);
}
}  // namespace rex::audio

namespace rex::audio::sdl {

SDLAudioDriver::SDLAudioDriver(memory::Memory* memory, rex::thread::Semaphore* semaphore)
    : AudioDriver(memory), semaphore_(semaphore) {}

SDLAudioDriver::~SDLAudioDriver() {
  assert_true(frames_queued_.empty());
  assert_true(frames_unused_.empty());
}

bool SDLAudioDriver::Initialize() {
  if (OpenDevice()) return true;
  // A PC with no sound device (nothing plugged in, a monitor without speakers, a container) must not
  // end the game: Spyro's Adventure stops with a trap when its audio client is refused (2026-12-23).
  if (sdl_stream_) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
  }
  return StartSilent();
}

bool SDLAudioDriver::StartSilent() {
  SDL_AudioSpec spec = {};
  spec.freq = frame_frequency_;
  spec.format = SDL_AUDIO_F32LE;
  spec.channels = 2;
  sdl_device_channels_ = 2;
  sdl_stream_ = SDL_CreateAudioStream(&spec, &spec);
  if (!sdl_stream_) {
    REXAPU_ERROR("SDL_CreateAudioStream() for a silent output failed: {}", SDL_GetError());
    return false;
  }
  REXAPU_WARN("audio: no sound device, the game goes on without sound (connect one and start the "
              "game again)");
  silent_running_ = true;
  silent_thread_ = std::thread([this] { SilentLoop(); });
  return true;
}

void SDLAudioDriver::SilentLoop() {
  using Clock = std::chrono::steady_clock;
  const int len = static_cast<int>(sizeof(float) * channel_samples_ * sdl_device_channels_);
  const auto period = std::chrono::nanoseconds(1000000000ull * channel_samples_ / frame_frequency_);
  auto next = Clock::now();
  while (silent_running_) {
    SDLCallback(this, sdl_stream_, len, len);
    SDL_ClearAudioStream(sdl_stream_);
    next += period;
    // After a stop (a debugger, a sleeping PC) go on from now, not with everything missed at once.
    if (Clock::now() - next > std::chrono::milliseconds(100)) next = Clock::now();
    std::this_thread::sleep_until(next);
  }
}

bool SDLAudioDriver::OpenDevice() {
  // Set audio category for proper OS audio handling
  SDL_SetHint(SDL_HINT_AUDIO_CATEGORY, "playback");

  // Set app name for audio device identification
  SDL_SetAppMetadataProperty(SDL_PROP_APP_METADATA_NAME_STRING, "rexglue");

  if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
    REXAPU_ERROR("SDL_InitSubSystem(SDL_INIT_AUDIO) failed: {}", SDL_GetError());
    return false;
  }
  sdl_initialized_ = true;

  SDL_AudioSpec desired_spec = {};
  SDL_AudioSpec obtained_spec = {};
  desired_spec.freq = frame_frequency_;
  desired_spec.format = SDL_AUDIO_F32LE;
  desired_spec.channels = frame_channels_;
  sdl_device_channels_ = frame_channels_;
  sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                          SDLCallback, this);
  if (!sdl_stream_) {
    REXAPU_ERROR("SDL_OpenAudioDeviceStream() failed: {}", SDL_GetError());
    return false;
  }

  SDL_AudioDeviceID sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
  if (!sdl_device) {
    REXAPU_ERROR("SDL_GetAudioStreamDevice() failed: {}", SDL_GetError());
    return false;
  }

  if (!SDL_GetAudioDeviceFormat(sdl_device, &obtained_spec, NULL)) {
    REXAPU_WARN("SDL_GetAudioDeviceFormat() failed: {}", SDL_GetError());
    obtained_spec = desired_spec;
  }

  // A 1-channel device gets the stereo fold too, then SDL collapses to mono.
  // Handing it a 6ch stream instead would use SDL's own downmix.
  // audio_channels = stereo folds for a surround device too: headphones on an
  // output set up as 5.1/7.1 play only front left and right, and a game that
  // puts voices on the center channel alone (Spyro's Adventure's movies) went
  // silent there.
  const bool force_stereo = REXCVAR_GET(audio_channels) == "stereo";
  if (obtained_spec.channels <= 2 || force_stereo) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
    desired_spec.channels = 2;
    sdl_device_channels_ = 2;
    sdl_stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &desired_spec,
                                            SDLCallback, this);
    if (!sdl_stream_) {
      REXAPU_ERROR("SDL_OpenAudioDeviceStream() stereo fallback failed: {}", SDL_GetError());
      return false;
    }
    sdl_device = SDL_GetAudioStreamDevice(sdl_stream_);
    if (!sdl_device) {
      REXAPU_ERROR("SDL_GetAudioStreamDevice() failed after stereo fallback: {}", SDL_GetError());
      return false;
    }
  }

  // How much the endpoint asks for at a time. A large buffer (Wine's and PulseAudio's can be) asks
  // for more than the default queue of guest frames holds, and the rest of every request plays as
  // silence: choppy, slow-sounding audio. The queue is made to cover two requests.
  {
    SDL_AudioSpec device_spec = {};
    int sample_frames = 0;
    if (SDL_GetAudioDeviceFormat(sdl_device, &device_spec, &sample_frames) && sample_frames > 0) {
      device_sample_frames_ = sample_frames;
      const int freq = device_spec.freq > 0 ? device_spec.freq : static_cast<int>(frame_frequency_);
      const double ours = double(sample_frames) * frame_frequency_ / freq;
      wanted_queued_frames_ = static_cast<uint32_t>(std::ceil(2.0 * ours / channel_samples_)) + 1;
    }
  }

  // The endpoint layout decides which mix the callback runs, and it is the
  // first thing worth knowing when a report says the balance is wrong on one
  // speaker setup and right on another.
  // Without the device's name: headphones often carry their owner's.
  REXAPU_INFO("audio endpoint '<name>': {} ch, {} Hz, format 0x{:04X}, {} samples per request; "
              "submitting {} ch, through {}",
              obtained_spec.channels, obtained_spec.freq,
              static_cast<uint32_t>(obtained_spec.format), device_sample_frames_,
              static_cast<int>(sdl_device_channels_),
              SDL_GetCurrentAudioDriver() ? SDL_GetCurrentAudioDriver() : "?");

  if (!SDL_ResumeAudioDevice(sdl_device)) {
    REXAPU_ERROR("SDL_ResumeAudioDevice() failed: {}", SDL_GetError());
    return false;
  }

  return true;
}

void SDLAudioDriver::SubmitFrame(uint32_t frame_ptr) {
  const auto input_frame = memory_->TranslateVirtual<float*>(frame_ptr);
  float* output_frame;
  {
    std::unique_lock<std::mutex> guard(frames_mutex_);
    if (frames_unused_.empty()) {
      output_frame = new float[frame_samples_];
    } else {
      output_frame = frames_unused_.top();
      frames_unused_.pop();
    }
  }

  std::memcpy(output_frame, input_frame, frame_samples_ * sizeof(float));

  static uint32_t sdl_submit_count = 0;
  if (sdl_submit_count < 10) {
    REXAPU_DEBUG("SDLAudioDriver::SubmitFrame: frame_ptr={:08X} queued_count={}", frame_ptr,
                 frames_queued_.size() + 1);
    sdl_submit_count++;
  }

  {
    std::unique_lock<std::mutex> guard(frames_mutex_);
    frames_queued_.push(output_frame);
    PROFILE_BUFFER_QUEUE_DEPTH(static_cast<int64_t>(frames_queued_.size()));
  }
}

uint32_t SDLAudioDriver::wanted_queued_frames() const {
  return wanted_queued_frames_;
}

size_t SDLAudioDriver::queued_frames() {
  std::unique_lock<std::mutex> guard(frames_mutex_);
  return frames_queued_.size();
}

void SDLAudioDriver::Shutdown() {
  silent_running_ = false;
  if (silent_thread_.joinable()) silent_thread_.join();
  if (sdl_stream_) {
    SDL_DestroyAudioStream(sdl_stream_);
    sdl_stream_ = nullptr;
  }
  if (sdl_initialized_) {
    SDL_QuitSubSystem(SDL_INIT_AUDIO);
    sdl_initialized_ = false;
  }
  std::unique_lock<std::mutex> guard(frames_mutex_);
  while (!frames_unused_.empty()) {
    delete[] frames_unused_.top();
    frames_unused_.pop();
  }
  while (!frames_queued_.empty()) {
    delete[] frames_queued_.front();
    frames_queued_.pop();
  }
}

void SDLAudioDriver::SDLCallback(void* userdata, SDL_AudioStream* stream, int additional_amount,
                                 [[maybe_unused]] int total_amount) {
  SCOPE_profile_cpu_f("apu");
  if (!userdata || !stream) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback called with nullptr.");
    return;
  }
  const auto driver = static_cast<SDLAudioDriver*>(userdata);
  const int sample_count =
      static_cast<int>(channel_samples_ * std::max<uint8_t>(driver->sdl_device_channels_, 1));
  const int len = static_cast<int>(sizeof(float) * sample_count);
  float* data = SDL_stack_alloc(float, sample_count);
  if (!data) {
    REXAPU_ERROR("SDLAudioDriver::SDLCallback failed to allocate {} samples", sample_count);
    return;
  }
  if (driver->started_) {
    const uint64_t now_ns = SDL_GetTicksNS();
    driver->largest_request_ =
        std::max(driver->largest_request_, additional_amount / (len / static_cast<int>(channel_samples_)));
    if (driver->last_request_ns_) {
      const uint64_t since = now_ns - driver->last_request_ns_;
      driver->longest_wait_ns_ = std::max(driver->longest_wait_ns_, since);
      if (since < 1000000) ++driver->requests_at_once_;
    }
    driver->last_request_ns_ = now_ns;
  }
  // Snapshot once. A change mid-callback would split the frame across two mixes.
  const StereoFold fold = GetStereoFold();
  const SurroundMix mix = GetSurroundMix();
  const float gain = GetOutputGain();
  bool starved = false;
  while (additional_amount > 0) {
    static uint32_t sdl_callback_count = 0;
    std::unique_lock<std::mutex> guard(driver->frames_mutex_);
    if (driver->frames_queued_.empty()) {
      starved = true;
      if (sdl_callback_count < 10) {
        REXAPU_DEBUG("SDLCallback: no frames queued (silence)");
        sdl_callback_count++;
      }
      std::memset(data, 0, len);
      if (!SDL_PutAudioStreamData(stream, data, len)) {
        REXAPU_ERROR("SDL_PutAudioStreamData() failed while filling silence: {}", SDL_GetError());
        break;
      }
      additional_amount -= len;
    } else {
      driver->started_ = true;
      auto buffer = driver->frames_queued_.front();
      driver->frames_queued_.pop();
      const OutputTap tap = g_tap.load();
      if (REXCVAR_GET(audio_mute) && !tap) {
        std::memset(data, 0, len);
      } else {
        switch (driver->sdl_device_channels_) {
          case 2:
            conversion::sequential_6_BE_to_interleaved_2_LE(data, buffer, channel_samples_, fold,
                                                            gain);
            break;
          case 6:
            conversion::sequential_6_BE_to_interleaved_6_LE(data, buffer, channel_samples_, mix,
                                                            gain);
            break;
          default:
            assert_unhandled_case(driver->sdl_device_channels_);
            break;
        }
        if (tap) {
          tap(driver, data, channel_samples_, driver->sdl_device_channels_, g_tap_user.load());
          if (REXCVAR_GET(audio_mute)) std::memset(data, 0, len);
        }
      }
      if (!SDL_PutAudioStreamData(stream, data, len)) {
        REXAPU_ERROR("SDL_PutAudioStreamData() failed: {}", SDL_GetError());
        driver->frames_unused_.push(buffer);
        break;
      }
      driver->frames_unused_.push(buffer);

      auto ret = driver->semaphore_->Release(1, nullptr);
      assert_true(ret);
      additional_amount -= len;
    }
  }
  SDL_stack_free(data);

  // Once a minute, how often the guest's frames ran out (each such request had a gap of silence):
  // a few at loading screens are normal, many mean the endpoint asks for more than is queued or
  // the guest makes its frames slower than they play.
  if (driver->started_) {
    ++driver->callbacks_;
    if (starved) ++driver->starved_callbacks_;
    const uint64_t now = SDL_GetTicks();
    if (!driver->starved_minute_start_ms_) driver->starved_minute_start_ms_ = now;
    if (now - driver->starved_minute_start_ms_ >= 60000) {
      // One or two at a loading screen are normal (seen on Windows: 1 of 6002), so from 10 on.
      if (driver->starved_callbacks_ >= 10) {
        REXAPU_WARN("audio: {} of {} requests from the endpoint found too few frames queued and "
                    "played silence in the last minute ({} samples per request)",
                    driver->starved_callbacks_, driver->callbacks_, driver->device_sample_frames_);
      }
      // The first minute always, as the normal picture; after it only with a gap line. Pieces that come at once, or a long
      // wait and then many, are what a title's mixer has trouble with (callback_pace.h).
      if (!driver->requests_logged_ || driver->starved_callbacks_ >= 10) {
        driver->requests_logged_ = true;
        REXAPU_INFO("audio: the output asked {} times in the last minute, for {} samples at most, {:.1f} ms apart at most, "
                    "{} times within 1 ms of the time before",
                    driver->callbacks_, driver->largest_request_, driver->longest_wait_ns_ / 1e6,
                    driver->requests_at_once_);
      }
      driver->largest_request_ = 0;
      driver->longest_wait_ns_ = 0;
      driver->requests_at_once_ = 0;
      driver->starved_callbacks_ = 0;
      driver->callbacks_ = 0;
      driver->starved_minute_start_ms_ = now;
    }
  }
}

}  // namespace rex::audio::sdl
