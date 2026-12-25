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

#pragma once

#include <array>
#include <atomic>
#include <mutex>
#include <optional>
#include <vector>

#include <rex/input/input_driver.h>
#include <rex/input/sdl/steam_pairs.h>

#include <SDL3/SDL.h>

#define HID_SDL_THUMB_THRES 0x4E00
#define HID_SDL_TRIGG_THRES 0x1F
#define HID_SDL_REPEAT_DELAY 400
#define HID_SDL_REPEAT_RATE 100

namespace rex::input::sdl {

class SDLInputDriver final : public InputDriver, public rex::ui::WindowListener {
 public:
  explicit SDLInputDriver(rex::ui::Window* window, size_t window_z_order);
  ~SDLInputDriver() override;

  X_STATUS Setup() override;

  void EnumerateDevices(std::vector<DeviceInfo>& out) override;
  X_RESULT GetDeviceState(DeviceId id, X_INPUT_STATE* out_state) override;
  X_RESULT GetDeviceCapabilities(DeviceId id, uint32_t flags,
                                 X_INPUT_CAPABILITIES* out_caps) override;
  X_RESULT SetDeviceVibration(DeviceId id, X_INPUT_VIBRATION* vibration) override;
  X_RESULT GetDeviceKeystroke(DeviceId id, uint32_t flags,
                              X_INPUT_KEYSTROKE* out_keystroke) override;
  void OnWindowAvailable(rex::ui::Window* window) override;

 private:
  enum class RepeatState {
    Idle,       // no buttons pressed or repeating has ended
    Waiting,    // a button is held and the delay is awaited
    Repeating,  // actively repeating at a rate
  };
  struct KeystrokeState {
    uint64_t buttons;
    RepeatState repeat_state;
    // the button number that was pressed last:
    uint8_t repeat_butt_idx;
    // the last time (ms) a down (and/or repeat) event for that button was send:
    uint32_t repeat_time;
  };

  struct ControllerState {
    SDL_Gamepad* sdl;
    X_INPUT_CAPABILITIES caps;
    X_INPUT_STATE state;
    bool state_changed;
    bool is_active;
    DeviceId id;
    // Per pad rather than per guest user, so it survives reassignment.
    KeystrokeState keystroke;
    // How far the left stick has gone each way (right, left, up, down as SDL reports them, 0..32768), logged when it
    // grows (LogStickReach): a stick that falls short of full tilt one way shows in the log (Core of Light #145).
    std::array<int32_t, 4> stick_reach{};
    std::array<int32_t, 4> stick_reach_logged{};
    uint64_t stick_reach_logged_ms = 0;
    int stick_reach_lines = 0;
    // The number its player lights show (0-based): the lowest free one when it connects, kept while others come and go,
    // as InputSystem keeps the guest user.
    int player_light = 0;
    // One controller with another entry (steam_pairs.h). The entry that connected first stands for both: its id is the one
    // the input system knows, `watch` says which of the two feeds it, `fed_by` which one did last.
    SteamPad steam;
    SteamCopyWatch watch;
    uint32_t fed_by = 0;
    // The device it was before presses made it one half of a pair, 0 for none: it is that one again if they were wrong.
    DeviceId own_id{};
  };
  // Sees to the pairs after an entry came or got its data from Steam, after one of the kind `gone` went, or after presses
  // (SteamPresses). A device stays with the entry that feeds it, so nobody's player moves.
  enum class SteamChange { kCame, kGone, kPressed };
  void PairSteamCopiesLocked(SteamChange change, uint32_t gone = 0);
  // Any event of a controller, for SteamPresses.
  void NoteSteamTouchLocked(const SDL_Event& event);
  ControllerState* PartnerOf(const ControllerState& controller);
  // Stands behind the entry that connected first, so the input system doesn't see it.
  bool IsBehindPartner(const ControllerState& controller);
  // The entry whose buttons count for `front` now: itself, or for a pair Steam's copy, or the real one when the copy is
  // dead. `look`: go by what both hold now, else stay with the one from the last look.
  ControllerState& SourceOf(ControllerState& front, bool look);
  X_INPUT_GAMEPAD GamepadOf(const ControllerState& front, const ControllerState& source);
  void LogStickReach(ControllerState& controller, bool force);

  // WindowListener
  void OnClosing(rex::ui::UIEvent& e) override;
  void OnLostFocus(rex::ui::UISetupEvent& e) override;
  void OnGotFocus(rex::ui::UISetupEvent& e) override;

  void HandleEvent(const SDL_Event& event);
  std::unique_lock<std::mutex> DrainAndLock();
  void ProcessEventLocked(const SDL_Event& event);
  void OnControllerDeviceAddedLocked(const SDL_Event& event);
  void OnControllerDeviceRemovedLocked(const SDL_Event& event);
  void OnSteamDataLocked(const SDL_Event& event);
  void OnControllerDeviceAxisMotionLocked(const SDL_Event& event);
  void OnControllerDeviceButtonChangedLocked(const SDL_Event& event);

  inline uint64_t AnalogToKeyfield(const X_INPUT_GAMEPAD& gamepad) const;
  std::optional<size_t> GetControllerIndexFromInstanceID(SDL_JoystickID instance_id);
  ControllerState* FindController(DeviceId id);
  DeviceId AllocateDeviceId();
  bool TestSDLVersion() const;
  void UpdateXCapabilities(ControllerState& state);
  void QueueControllerUpdate();

  rex::ui::Window* attached_window_ = nullptr;
  bool sdl_events_initialized_;
  bool SDL_Gamepad_initialized_;
  std::atomic<int> sdl_events_unflushed_;
  std::atomic<bool> sdl_pumpevents_queued_;
  // When the running SDL_PumpEvents started (steady clock, ms), 0 while none runs, and whether the
  // log has said that it takes long.
  std::atomic<int64_t> sdl_pumpevents_since_{0};
  std::atomic<bool> sdl_pumpevents_slow_{false};
  // Appended in connection order, never re-sorted, and unbounded: the
  // assignment decides how many the guest sees.
  std::vector<ControllerState> controllers_;
  SteamPresses steam_presses_;
  std::mutex controllers_mutex_;
  std::mutex event_queue_mutex_;
  std::vector<SDL_Event> pending_events_;
  // Never rewound, so a handle held past a disconnect resolves to nothing.
  uint64_t next_device_id_ = 1;
};

}  // namespace rex::input::sdl
