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
#include <chrono>
#include <filesystem>
#include <string>

#include <rex/assert.h>
#include <rex/chrono/clock.h>
#include <rex/cvar.h>
#include <rex/filesystem.h>
#include <rex/input/flags.h>
#include <rex/input/sdl/sdl_input_driver.h>
#include <rex/logging.h>
#include <rex/ui/virtual_key.h>

REXCVAR_DEFINE_STRING(hid_mappings_file, "gamecontrollerdb.txt", "Input",
                      "Path to SDL gamecontroller mappings file");
REXCVAR_DEFINE_BOOL(steam_input_one_controller, true, "Input",
                    "A controller that Steam Input shows a second time counts as one: Steam's copy plays, with the "
                    "button layout made in Steam. Off: both play, and one press counts for two players");

namespace rex::input::sdl {

namespace {

// SDL clamps to SDL_MAX_RUMBLE_DURATION_MS, which is not a public constant.
constexpr uint32_t kRumbleDurationMs = 0xFFFF;

// A game's "controller_in_background" setting (when it defines one, e.g. skylanders-portal's F4 > Controller row) put
// into this driver's SDL as SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS. The runtime library carries its own SDL, so a
// hint the game sets in the copy linked into its exe never reaches this one (found 2026-11-18: with the setting on, a
// real pad stopped in the background; with the hint in the environment, which both copies read, it worked). Called on
// the UI thread before the gamepad subsystem starts and then at most once a second while events are pumped, so a
// change in the game's menu takes effect at once. Read by name: the SDK doesn't define the setting itself.
void ApplyBackgroundHint(bool force) {
  static std::string last;
  static auto next_check = std::chrono::steady_clock::time_point{};
  const auto now = std::chrono::steady_clock::now();
  if (!force && now < next_check) return;
  if (force) last.clear();  // at the subsystem start always (code review 2026-11-18: a re-init would skip it)
  next_check = now + std::chrono::seconds(1);
  const std::string value = rex::cvar::GetFlagByName("controller_in_background");
  if (value.empty() || value == last) return;
  last = value;
  const bool on = value == "true" || value == "1";
  SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, on ? "1" : "0");
  REXLOG_INFO("SDL: controller input in the background {}", on ? "on" : "off");
}

constexpr uint16_t kValve = 0x28DE, kSteamVirtualGamepad = 0x11FF;

// Reads whether a controller is Steam Input's copy of a real one, and which kind it is. SDL gives a copy the real one's
// name and ids as soon as it has read Steam's file; the GUID keeps the virtual device's own.
void ReadSteamData(SDL_Gamepad* gamepad, SteamPad& steam) {
  uint16_t vendor = 0, product = 0;
  SDL_GetJoystickGUIDInfo(SDL_GetJoystickGUID(SDL_GetGamepadJoystick(gamepad)), &vendor, &product, nullptr, nullptr);
  steam.copy = steam.copy || SDL_GetGamepadSteamHandle(gamepad) != 0 || (vendor == kValve && product == kSteamVirtualGamepad);
  const uint32_t kind = uint32_t(SDL_GetGamepadVendor(gamepad)) << 16 | SDL_GetGamepadProduct(gamepad);
  // Steam's file can lose the entry while the copy is still there: what it was stays true.
  if (kind && kind != (uint32_t(kValve) << 16 | kSteamVirtualGamepad)) steam.kind = kind;
}

bool AnalogTouched(const X_INPUT_GAMEPAD& pad, int32_t stick) {
  const auto past = [stick](int32_t v) { return v > stick || v < -stick; };
  return pad.left_trigger > HID_SDL_TRIGG_THRES || pad.right_trigger > HID_SDL_TRIGG_THRES || past(int16_t(pad.thumb_lx)) ||
         past(int16_t(pad.thumb_ly)) || past(int16_t(pad.thumb_rx)) || past(int16_t(pad.thumb_ry));
}

// The guide button left out: Steam keeps it for itself, so it never arrives in the copy.
uint16_t PlayButtons(const X_INPUT_GAMEPAD& pad) { return uint16_t(uint16_t(pad.buttons) & ~X_INPUT_GAMEPAD_GUIDE); }

}  // namespace

SDLInputDriver::SDLInputDriver(rex::ui::Window* window, size_t window_z_order)
    : InputDriver(window, window_z_order),
      sdl_events_initialized_(false),
      SDL_Gamepad_initialized_(false),
      sdl_events_unflushed_(0),
      sdl_pumpevents_queued_(false),
      controllers_(),
      controllers_mutex_() {}

SDLInputDriver::~SDLInputDriver() {}

X_STATUS SDLInputDriver::Setup() {
  if (!TestSDLVersion()) {
    return X_STATUS_UNSUCCESSFUL;
  }

  return X_STATUS_SUCCESS;
}

void SDLInputDriver::OnWindowAvailable(rex::ui::Window* window) {
  if (window && !attached_window_) {
    attached_window_ = window;
    window->AddListener(this);
    window->app_context().CallInUIThreadSynchronous([this]() {
      // Initialize SDL events subsystem
      if (!SDL_InitSubSystem(SDL_INIT_EVENTS)) {
        REXLOG_ERROR("SDL: Failed to init events subsystem: {}", SDL_GetError());
        return;
      }
      sdl_events_initialized_ = true;
      pending_events_.reserve(64);

      // With an event watch we will always get notified, even if the event queue
      // is full, which can happen if another subsystem does not clear its events.
      SDL_AddEventWatch(
          [](void* userdata, SDL_Event* event) -> bool {
            if (!userdata || !event) {
              assert_always();
              return false;
            }

            const auto type = event->type;
            if (type < SDL_EVENT_JOYSTICK_AXIS_MOTION || type >= SDL_EVENT_FINGER_DOWN) {
              return false;
            }

            // If another part of rex uses another SDL subsystem that generates
            // events, this may seem like a bad idea. They will however not
            // subscribe to controller events so we get away with that.
            const auto driver = static_cast<SDLInputDriver*>(userdata);
            driver->HandleEvent(*event);

            return false;
          },
          this);

      // Initialize game controller subsystem (the background hint first: SDL reads it when the subsystem starts)
      ApplyBackgroundHint(true);
      if (!SDL_InitSubSystem(SDL_INIT_GAMEPAD)) {
        REXLOG_ERROR("SDL: Failed to init gamecontroller subsystem: {}", SDL_GetError());
        return;
      }
      SDL_Gamepad_initialized_ = true;

      // Load custom controller mappings if available
      if (!REXCVAR_GET(hid_mappings_file).empty()) {
        // UTF-8 settings text: rex::to_path (see rex_app.cpp, the data folders).
        std::filesystem::path mappings_path(rex::to_path(REXCVAR_GET(hid_mappings_file)));
        if (!std::filesystem::exists(mappings_path)) {
          // The file is optional and no setup ships one: SDL's own mappings then do the job. Not a
          // warning, it stood in every log and read like a problem in players' reports.
          REXLOG_INFO("SDL GameControllerDB: no '{}' (optional), using SDL's own mappings.",
                      REXCVAR_GET(hid_mappings_file));
        } else {
          auto mappings_result =
              SDL_AddGamepadMappingsFromFile(REXCVAR_GET(hid_mappings_file).c_str());
          if (mappings_result < 0) {
            REXLOG_ERROR("SDL GameControllerDB: error loading file '{}': {}.",
                         REXCVAR_GET(hid_mappings_file), mappings_result);
          } else {
            REXLOG_INFO("SDL GameControllerDB: loaded {} mappings.", mappings_result);
          }
        }
      }
      REXLOG_INFO("SDL input driver initialized successfully");
    });
  }
}

void SDLInputDriver::OnClosing(rex::ui::UIEvent&) {
  if (attached_window_) {
    attached_window_->RemoveListener(this);
    if (sdl_pumpevents_queued_) {
      attached_window_->app_context().CallInUIThreadSynchronous(
          [this]() { attached_window_->app_context().ExecutePendingFunctionsFromUIThread(); });
    }
    for (auto& controller : controllers_) {
      LogStickReach(controller, true);
      SDL_CloseGamepad(controller.sdl);
    }
    controllers_.clear();
    if (SDL_Gamepad_initialized_) {
      SDL_QuitSubSystem(SDL_INIT_GAMEPAD);
      SDL_Gamepad_initialized_ = false;
    }
    if (sdl_events_initialized_) {
      SDL_QuitSubSystem(SDL_INIT_EVENTS);
      sdl_events_initialized_ = false;
    }
    attached_window_ = nullptr;
  }
}

void SDLInputDriver::OnLostFocus(rex::ui::UISetupEvent&) {}

void SDLInputDriver::OnGotFocus(rex::ui::UISetupEvent&) {}

void SDLInputDriver::EnumerateDevices(std::vector<DeviceInfo>& out) {
  // Polling can start before the window exists and the subsystems are up.
  if (!sdl_events_initialized_ || !SDL_Gamepad_initialized_) {
    return;
  }

  auto guard = DrainAndLock();

  for (const auto& controller : controllers_) {
    if (IsBehindPartner(controller)) {
      continue;
    }
    DeviceInfo info;
    info.id = controller.id;
    const char* name = SDL_GetGamepadName(controller.sdl);
    info.name = name ? name : "";
    char guid_text[33] = {};
    SDL_GUIDToString(SDL_GetJoystickGUID(SDL_GetGamepadJoystick(controller.sdl)), guid_text,
                     static_cast<int>(sizeof(guid_text)));
    info.guid = guid_text;
    info.synthetic = false;
    out.push_back(info);
  }
}

X_RESULT SDLInputDriver::GetDeviceCapabilities(DeviceId id, uint32_t flags,
                                               X_INPUT_CAPABILITIES* out_caps) {
  assert(sdl_events_initialized_ && SDL_Gamepad_initialized_);
  if (!out_caps) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  QueueControllerUpdate();

  auto guard = DrainAndLock();

  auto controller = FindController(id);
  if (!controller) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  // Unfortunately drivers can't present all information immediately (e.g.
  // battery information) so this needs to be refreshed every time.
  UpdateXCapabilities(*controller);

  std::memcpy(out_caps, &controller->caps, sizeof(*out_caps));

  return X_ERROR_SUCCESS;
}

X_RESULT SDLInputDriver::GetDeviceState(DeviceId id, X_INPUT_STATE* out_state) {
  assert(sdl_events_initialized_ && SDL_Gamepad_initialized_);

  auto is_active = this->is_active();

  if (is_active) {
    QueueControllerUpdate();
  }

  auto guard = DrainAndLock();

  auto controller = FindController(id);
  if (!controller) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  // Make sure packet_number is only incremented by 1, even if there have been
  // multiple updates between GetState calls. Also track `is_active` to
  // increment the packet number if it changed.
  ControllerState& source = SourceOf(*controller, true);
  if ((is_active != controller->is_active) ||
      (is_active && (source.state_changed || controller->fed_by != source.steam.instance))) {
    controller->state.packet_number++;
    controller->is_active = is_active;
    controller->fed_by = source.steam.instance;
    source.state_changed = false;
  }
  std::memcpy(out_state, &controller->state, sizeof(*out_state));
  out_state->gamepad = GamepadOf(*controller, source);
  if (!is_active) {
    // Simulate an "untouched" controller. When we become active again the
    // pressed buttons aren't lost and will be visible again.
    std::memset(&out_state->gamepad, 0, sizeof(out_state->gamepad));
  }
  return X_ERROR_SUCCESS;
}

X_RESULT SDLInputDriver::SetDeviceVibration(DeviceId id, X_INPUT_VIBRATION* vibration) {
  assert(sdl_events_initialized_ && SDL_Gamepad_initialized_);

  QueueControllerUpdate();

  auto guard = DrainAndLock();

  auto controller = FindController(id);
  if (!controller) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  // XInput vibration holds until the guest changes it, but SDL rumble expires,
  // and a zero duration expires on the next SDL_UpdateJoysticks. Arm it for
  // SDL's maximum instead; each call cancels the previous effect anyway.
  return SDL_RumbleGamepad(SourceOf(*controller, false).sdl, vibration->left_motor_speed,
                           vibration->right_motor_speed, kRumbleDurationMs)
             ? X_ERROR_SUCCESS
             : X_ERROR_FUNCTION_FAILED;
}

X_RESULT SDLInputDriver::GetDeviceKeystroke(DeviceId id, uint32_t flags,
                                            X_INPUT_KEYSTROKE* out_keystroke) {
  // TODO(JoelLinn): Figure out the flags
  // https://github.com/evilC/UCR/blob/0489929e2a8e39caa3484c67f3993d3fba39e46f/Libraries/XInput.ahk#L85-L98
  assert(sdl_events_initialized_ && SDL_Gamepad_initialized_);
  if (!out_keystroke) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  // The order of this list is also the order in which events are send if
  // multiple buttons change at once.
  static_assert(sizeof(X_INPUT_GAMEPAD::buttons) == 2);
  static constexpr std::array<rex::ui::VirtualKey, 34> kVkLookup = {
      // 00 - True buttons from xinput button field
      rex::ui::VirtualKey::kXInputPadDpadUp,
      rex::ui::VirtualKey::kXInputPadDpadDown,
      rex::ui::VirtualKey::kXInputPadDpadLeft,
      rex::ui::VirtualKey::kXInputPadDpadRight,
      rex::ui::VirtualKey::kXInputPadStart,
      rex::ui::VirtualKey::kXInputPadBack,
      rex::ui::VirtualKey::kXInputPadLThumbPress,
      rex::ui::VirtualKey::kXInputPadRThumbPress,
      rex::ui::VirtualKey::kXInputPadLShoulder,
      rex::ui::VirtualKey::kXInputPadRShoulder,
      rex::ui::VirtualKey::kNone, /* Guide has no VK */
      rex::ui::VirtualKey::kNone, /* Unknown */
      rex::ui::VirtualKey::kXInputPadA,
      rex::ui::VirtualKey::kXInputPadB,
      rex::ui::VirtualKey::kXInputPadX,
      rex::ui::VirtualKey::kXInputPadY,
      // 16 - Fake buttons generated from analog inputs
      rex::ui::VirtualKey::kXInputPadLTrigger,
      rex::ui::VirtualKey::kXInputPadRTrigger,
      // 18
      rex::ui::VirtualKey::kXInputPadLThumbUp,
      rex::ui::VirtualKey::kXInputPadLThumbDown,
      rex::ui::VirtualKey::kXInputPadLThumbRight,
      rex::ui::VirtualKey::kXInputPadLThumbLeft,
      rex::ui::VirtualKey::kXInputPadLThumbUpLeft,
      rex::ui::VirtualKey::kXInputPadLThumbUpRight,
      rex::ui::VirtualKey::kXInputPadLThumbDownRight,
      rex::ui::VirtualKey::kXInputPadLThumbDownLeft,
      // 26
      rex::ui::VirtualKey::kXInputPadRThumbUp,
      rex::ui::VirtualKey::kXInputPadRThumbDown,
      rex::ui::VirtualKey::kXInputPadRThumbRight,
      rex::ui::VirtualKey::kXInputPadRThumbLeft,
      rex::ui::VirtualKey::kXInputPadRThumbUpLeft,
      rex::ui::VirtualKey::kXInputPadRThumbUpRight,
      rex::ui::VirtualKey::kXInputPadRThumbDownRight,
      rex::ui::VirtualKey::kXInputPadRThumbDownLeft,
  };

  auto is_active = this->is_active();

  if (is_active) {
    QueueControllerUpdate();
  }

  auto guard = DrainAndLock();

  auto controller = FindController(id);
  if (!controller) {
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  // If input is not active (e.g. due to a dialog overlay), force buttons to
  // "unpressed". The algorithm will automatically send UP events when
  // 'is_active()' goes low and DOWN events when it goes high again.
  const X_INPUT_GAMEPAD pad = GamepadOf(*controller, SourceOf(*controller, true));
  const uint64_t curr_butts =
      is_active ? (static_cast<uint64_t>(static_cast<uint16_t>(pad.buttons)) | AnalogToKeyfield(pad)) : uint64_t(0);
  KeystrokeState& last = controller->keystroke;

  // Handle repeating
  auto guest_now = rex::chrono::Clock::QueryGuestUptimeMillis();
  static_assert(HID_SDL_REPEAT_DELAY >= HID_SDL_REPEAT_RATE);
  if (last.repeat_state == RepeatState::Waiting &&
      (last.repeat_time + HID_SDL_REPEAT_DELAY < guest_now)) {
    last.repeat_state = RepeatState::Repeating;
  }
  if (last.repeat_state == RepeatState::Repeating &&
      (last.repeat_time + HID_SDL_REPEAT_RATE < guest_now)) {
    last.repeat_time = guest_now;
    rex::ui::VirtualKey vk = kVkLookup.at(last.repeat_butt_idx);
    assert_true(vk != rex::ui::VirtualKey::kNone);
    out_keystroke->virtual_key = uint16_t(vk);
    out_keystroke->unicode = 0;
    // InputSystem stamps the guest user this device is assigned to.
    out_keystroke->user_index = 0;
    out_keystroke->hid_code = 0;
    out_keystroke->flags = X_INPUT_KEYSTROKE_KEYDOWN | X_INPUT_KEYSTROKE_REPEAT;
    return X_ERROR_SUCCESS;
  }

  auto butts_changed = curr_butts ^ last.buttons;
  if (!butts_changed) {
    return X_ERROR_EMPTY;
  }

  // First try to clear buttons with up events. This is to match xinput
  // behavior when transitioning thumb sticks, e.g. so that THUMB_UPLEFT is
  // up before THUMB_LEFT is down.
  for (auto [clear_pass, pass] = std::tuple{true, 0}; pass < 2; clear_pass = false, pass++) {
    for (uint8_t i = 0; i < uint8_t(std::size(kVkLookup)); i++) {
      auto fbutton = uint64_t(1) << i;
      if (!(butts_changed & fbutton)) {
        continue;
      }
      rex::ui::VirtualKey vk = kVkLookup.at(i);
      if (vk == rex::ui::VirtualKey::kNone) {
        continue;
      }

      out_keystroke->virtual_key = uint16_t(vk);
      out_keystroke->unicode = 0;
      out_keystroke->user_index = 0;
      out_keystroke->hid_code = 0;

      bool is_pressed = curr_butts & fbutton;
      if (clear_pass && !is_pressed) {
        // up
        out_keystroke->flags = X_INPUT_KEYSTROKE_KEYUP;
        last.buttons &= ~fbutton;
        last.repeat_state = RepeatState::Idle;
        return X_ERROR_SUCCESS;
      }
      if (!clear_pass && is_pressed) {
        // down
        out_keystroke->flags = X_INPUT_KEYSTROKE_KEYDOWN;
        last.buttons |= fbutton;
        last.repeat_state = RepeatState::Waiting;
        last.repeat_butt_idx = i;
        last.repeat_time = guest_now;
        return X_ERROR_SUCCESS;
      }
    }
  }
  return X_ERROR_EMPTY;
}

void SDLInputDriver::HandleEvent(const SDL_Event& event) {
  // This callback will likely run on the thread that posts the event, which
  // may be a dedicated thread SDL has created for the joystick subsystem.

  // Event queue should never be (this) full
  assert(SDL_PeepEvents(nullptr, 0, SDL_PEEKEVENT, SDL_EVENT_FIRST, SDL_EVENT_LAST) < 0xFFFF);

  // The queue could grow up to 3.5MB since it is never polled.
  if (++sdl_events_unflushed_ > 64) {
    SDL_FlushEvents(SDL_EVENT_JOYSTICK_AXIS_MOTION, SDL_EVENT_FINGER_DOWN - 1);
    sdl_events_unflushed_ = 0;
  }

  // Buffer only - no controllers_mutex_ acquisition here.
  // This breaks the lock ordering inversion between controllers_mutex_ and
  // SDL's internal joystick lock that caused deadlocks.
  std::lock_guard<std::mutex> guard(event_queue_mutex_);
  pending_events_.push_back(event);
}

std::unique_lock<std::mutex> SDLInputDriver::DrainAndLock() {
  std::vector<SDL_Event> events;
  {
    std::lock_guard<std::mutex> guard(event_queue_mutex_);
    events.swap(pending_events_);
  }
  std::unique_lock<std::mutex> guard(controllers_mutex_);
  for (const auto& event : events) {
    ProcessEventLocked(event);
    NoteSteamTouchLocked(event);
  }
  PairSteamCopiesLocked(SteamChange::kPressed);
  return guard;
}

void SDLInputDriver::ProcessEventLocked(const SDL_Event& event) {
  switch (event.type) {
    case SDL_EVENT_GAMEPAD_ADDED:
      OnControllerDeviceAddedLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_REMOVED:
      OnControllerDeviceRemovedLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_STEAM_HANDLE_UPDATED:
      OnSteamDataLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
      OnControllerDeviceAxisMotionLocked(event);
      break;
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP:
      OnControllerDeviceButtonChangedLocked(event);
      break;
    default:
      break;
  }
}

void SDLInputDriver::OnControllerDeviceAddedLocked(const SDL_Event& event) {
  const auto controller = SDL_OpenGamepad(event.gdevice.which);
  if (!controller) {
    assert_always();
    return;
  }
  REXLOG_INFO(
      "SDL OnControllerDeviceAdded: \"{}\", "
      "JoystickType({}), "
      "GameControllerType({}), "
      "VendorID(0x{:04X}), "
      "ProductID(0x{:04X})",
      SDL_GetGamepadName(controller),
      static_cast<int>(SDL_GetJoystickType(SDL_GetGamepadJoystick(controller))),
      static_cast<int>(SDL_GetGamepadType(controller)), SDL_GetGamepadVendor(controller),
      SDL_GetGamepadProduct(controller));

  // SDL_GetGamepadPlayerIndex is deliberately ignored: on Windows it reports
  // the XInput user index the OS assigned, which is unrelated to connection
  // order and leaves non-XInput pads unnumbered.
  ControllerState state = {};
  state.sdl = controller;
  state.id = AllocateDeviceId();
  state.state_changed = true;  // XInput starts with packet_number = 1
  UpdateXCapabilities(state);
  state.steam.instance = event.gdevice.which;
  state.fed_by = state.steam.instance;
  state.steam.arrived_ms = SDL_NS_TO_MS(event.common.timestamp);
  ReadSteamData(controller, state.steam);
  // The lowest free number, not the list's length: a pad that comes back after a dropped connection gets the player it had
  // (InputSystem::RefreshDevices does the same with the guest user).
  while (std::any_of(controllers_.begin(), controllers_.end(),
                     [&](const ControllerState& c) { return c.player_light == state.player_light; })) {
    ++state.player_light;
  }
  controllers_.push_back(state);
  SDL_SetGamepadPlayerIndex(controller, state.player_light);

  REXLOG_INFO("SDL OnControllerDeviceAdded: connection order {}, device {}{}.", state.player_light,
              static_cast<uint64_t>(state.id), state.steam.copy ? ", Steam Input's" : "");
  PairSteamCopiesLocked(SteamChange::kCame);
}

void SDLInputDriver::OnSteamDataLocked(const SDL_Event& event) {
  auto idx = GetControllerIndexFromInstanceID(event.gdevice.which);
  if (!idx) {
    return;
  }
  SteamPad& steam = controllers_.at(*idx).steam;
  const uint32_t kind = steam.kind;
  ReadSteamData(controllers_.at(*idx).sdl, steam);
  if (kind && kind != steam.kind) {
    // Steam has put another controller behind this copy: as if it had just come.
    steam.arrived_ms = SDL_NS_TO_MS(event.common.timestamp);
    steam.settled = false;
    steam_presses_.Forget(steam.instance);
    REXLOG_INFO("SDL: controller {} is a copy of another model now", steam.instance);
  }
  PairSteamCopiesLocked(SteamChange::kCame);
}

void SDLInputDriver::NoteSteamTouchLocked(const SDL_Event& event) {
  // Only while there is a copy: nothing to tell apart without one.
  if (std::none_of(controllers_.begin(), controllers_.end(), [](const ControllerState& c) { return c.steam.copy; })) {
    return;
  }
  SDL_JoystickID which = 0;
  bool pressed = false;
  switch (event.type) {
    case SDL_EVENT_GAMEPAD_BUTTON_DOWN:
    case SDL_EVENT_GAMEPAD_BUTTON_UP:
      which = event.gbutton.which;
      pressed = event.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN;
      break;
    case SDL_EVENT_GAMEPAD_AXIS_MOTION:
      which = event.gaxis.which;
      break;
    case SDL_EVENT_JOYSTICK_BUTTON_DOWN:
    case SDL_EVENT_JOYSTICK_BUTTON_UP:
      which = event.jbutton.which;  // also one that is no gamepad button, but may have a job in Steam
      break;
    case SDL_EVENT_JOYSTICK_HAT_MOTION:
      which = event.jhat.which;
      break;
    case SDL_EVENT_GAMEPAD_TOUCHPAD_DOWN:
    case SDL_EVENT_GAMEPAD_TOUCHPAD_MOTION:
    case SDL_EVENT_GAMEPAD_TOUCHPAD_UP:
      which = event.gtouchpad.which;
      break;
    default:
      return;
  }
  const auto idx = GetControllerIndexFromInstanceID(which);
  if (!idx) {
    return;
  }
  const X_INPUT_GAMEPAD& pad = controllers_[*idx].state.gamepad;
  const bool held = PlayButtons(pad) || AnalogTouched(pad, 8000);
  const uint32_t instance = controllers_[*idx].steam.instance;
  const uint64_t now = SDL_NS_TO_MS(event.common.timestamp);
  if (event.type == SDL_EVENT_GAMEPAD_AXIS_MOTION && !held) {
    steam_presses_.Rest(instance, now);
  } else {
    steam_presses_.Touch(instance, held, pressed && PlayButtons(pad), now);
    if (event.type == SDL_EVENT_GAMEPAD_BUTTON_UP && event.gbutton.button <= SDL_GAMEPAD_BUTTON_DPAD_RIGHT &&
        event.gbutton.button != SDL_GAMEPAD_BUTTON_GUIDE) {
      steam_presses_.Release(instance, now);
    }
  }
}

void SDLInputDriver::PairSteamCopiesLocked(SteamChange change, uint32_t gone) {
  const bool pressed = change == SteamChange::kPressed;
  if (pressed && !steam_presses_.Waiting()) {
    return;
  }
  std::vector<SteamPad> pads;
  for (const auto& controller : controllers_) {
    pads.push_back(controller.steam);
    if (!REXCVAR_GET(steam_input_one_controller)) {
      pads.back().copy = false;
    }
  }
  if (change == SteamChange::kCame) {
    PairSteamCopies(pads, steam_presses_.apart());
  } else if (change == SteamChange::kGone) {
    SteamPadGone(pads, gone);
  } else if (!steam_presses_.Settle(pads, SDL_GetTicks())) {
    return;
  }
  for (size_t i = 0; i < pads.size(); ++i) {
    controllers_[i].steam.settled = pads[i].settled;
  }
  if (std::equal(pads.begin(), pads.end(), controllers_.begin(),
                 [](const SteamPad& pad, const ControllerState& c) { return pad.partner == c.steam.partner; })) {
    return;
  }

  // The devices the input system knows, and the entry that feeds each: the device goes where that entry goes.
  struct Device {
    uint32_t feeder = 0;
    DeviceId id{};
    KeystrokeState keystroke{};
    X_INPUT_STATE state{};
    bool is_active = false;
    int player_light = 0;
    bool taken = false;
  };
  std::vector<Device> devices;  // the first connected first
  for (auto& controller : controllers_) {
    if (IsBehindPartner(controller)) {
      continue;
    }
    const ControllerState* const other = PartnerOf(controller);
    const ControllerState* feeder = &SourceOf(controller, false);
    if (other && other->steam.kind != controller.steam.kind) {
      feeder = controller.steam.copy ? other : &controller;  // the copy is another person's now
    }
    devices.push_back({feeder->steam.instance, controller.id, controller.keystroke, controller.state, controller.is_active,
                       controller.player_light});
  }
  std::vector<uint32_t> before;
  for (size_t i = 0; i < pads.size(); ++i) {
    before.push_back(controllers_[i].steam.partner);
    controllers_[i].steam.partner = pads[i].partner;
    if (pads[i].partner && !before[i]) {
      controllers_[i].own_id = pressed ? controllers_[i].id : DeviceId{};
    }
  }
  // A pair the presses made and now end: the device is again the one's who had it before.
  for (Device& device : devices) {
    for (const auto& controller : controllers_) {
      if (!controller.steam.partner && controller.own_id == device.id) {
        device.feeder = controller.steam.instance;
      }
    }
  }
  for (auto& controller : controllers_) {
    if (!controller.steam.partner) controller.own_id = {};
  }
  // Each changed one's own device first, then what is left for the rest: nobody gets a new device while an old one is free.
  std::vector<Device*> goes_to(controllers_.size(), nullptr);
  const auto changed = [&](size_t i) {
    return controllers_[i].steam.partner != before[i] && !IsBehindPartner(controllers_[i]);
  };
  for (size_t i = 0; i < controllers_.size(); ++i) {
    if (!changed(i) && !IsBehindPartner(controllers_[i])) {
      for (Device& device : devices) {
        device.taken |= device.id == controllers_[i].id;
      }
    }
  }
  for (const bool own : {true, false}) {
    for (size_t i = 0; i < controllers_.size(); ++i) {
      if (!changed(i) || goes_to[i]) {
        continue;
      }
      const ControllerState* const other = PartnerOf(controllers_[i]);
      const auto old = std::find_if(devices.begin(), devices.end(), [&](const Device& device) {
        return !device.taken && (!own || device.feeder == controllers_[i].steam.instance ||
                                 (other && device.feeder == other->steam.instance));
      });
      if (old != devices.end()) {
        old->taken = true;
        goes_to[i] = &*old;
      }
    }
  }
  for (size_t i = 0; i < controllers_.size(); ++i) {
    if (!changed(i)) {
      continue;
    }
    ControllerState& controller = controllers_[i];
    ControllerState* const behind = PartnerOf(controller);
    if (const Device* const old = goes_to[i]) {
      controller.id = old->id;
      controller.keystroke = old->keystroke;
      controller.state.packet_number = old->state.packet_number;
      controller.is_active = old->is_active;
      controller.player_light = old->player_light;
    } else {
      // The other half of a pair that was none: a controller of its own from now on, as if it had just connected.
      controller.id = AllocateDeviceId();
      controller.keystroke = {};
      controller.player_light = 0;
      while (std::any_of(devices.begin(), devices.end(),
                         [&](const Device& device) { return device.player_light == controller.player_light; })) {
        ++controller.player_light;
      }
    }
    controller.state_changed = true;
    controller.watch = {};
    SDL_SetGamepadPlayerIndex(controller.sdl, controller.player_light);
    if (behind) {
      behind->id = AllocateDeviceId();  // nobody asks for it; never the same as a device's
      behind->player_light = controller.player_light;
      behind->state_changed = true;
      SDL_SetGamepadPlayerIndex(behind->sdl, behind->player_light);
    }
  }
  for (size_t i = 0; i < controllers_.size(); ++i) {
    ControllerState& real = controllers_[i];
    if (pads[i].copy || pads[i].partner == before[i]) {
      continue;
    }
    const uint64_t instance = real.steam.instance;
    if (const ControllerState* const copy = PartnerOf(real)) {
      steam_presses_.Paired(real.steam.instance, copy->steam.instance);
      SDL_RumbleGamepad(real.sdl, 0, 0, 0);  // the copy shakes it from now on
      const ControllerState& front = IsBehindPartner(real) ? *copy : real;
      REXLOG_INFO("SDL: controllers {} and {} are one, the real one and Steam Input's copy: device {}, with the layout made "
                  "in Steam{}",
                  instance, copy->steam.instance, static_cast<uint64_t>(front.id),
                  before[i] ? " (what they press says so)" : "");
    } else if (pressed) {
      REXLOG_INFO("SDL: controllers {} and {} are two, each was pressed alone: device {} is a controller of its own",
                  instance, before[i], static_cast<uint64_t>(real.id));
    }
  }
}

SDLInputDriver::ControllerState* SDLInputDriver::PartnerOf(const ControllerState& controller) {
  if (!controller.steam.partner) {
    return nullptr;
  }
  for (auto& other : controllers_) {
    if (other.steam.instance == controller.steam.partner) {
      return &other;
    }
  }
  return nullptr;
}

bool SDLInputDriver::IsBehindPartner(const ControllerState& controller) {
  const ControllerState* partner = PartnerOf(controller);
  return partner && partner < &controller;  // controllers_ is in connection order
}

SDLInputDriver::ControllerState& SDLInputDriver::SourceOf(ControllerState& front, bool look) {
  ControllerState* partner = PartnerOf(front);
  if (!partner) {
    return front;
  }
  ControllerState& copy = front.steam.copy ? front : *partner;
  ControllerState& real = front.steam.copy ? *partner : front;
  if (look) {
    const bool fed = front.watch.feeds();
    const bool copy_touched = std::any_of(controllers_.begin(), controllers_.end(), [&](const ControllerState& c) {
      return c.steam.copy && c.steam.kind == copy.steam.kind &&
             (PlayButtons(c.state.gamepad) || AnalogTouched(c.state.gamepad, 8000));
    });
    if (front.watch.RealFeeds(copy_touched, PlayButtons(real.state.gamepad), AnalogTouched(real.state.gamepad, 16000),
                              SDL_GetTicks()) != fed) {
      REXLOG_INFO("SDL: device {}: {}", static_cast<uint64_t>(front.id),
                  fed ? "Steam Input's copy is back" : "nothing comes from Steam Input's copy, the real controller plays");
    }
  }
  return front.watch.feeds() ? real : copy;
}

X_INPUT_GAMEPAD SDLInputDriver::GamepadOf(const ControllerState& front, const ControllerState& source) {
  X_INPUT_GAMEPAD pad = source.state.gamepad;
  // The guide button opens a game's own menu, and only the real controller has it.
  if (const ControllerState* partner = PartnerOf(front)) {
    pad.buttons = uint16_t(uint16_t(pad.buttons) |
                           ((uint16_t(front.state.gamepad.buttons) | uint16_t(partner->state.gamepad.buttons)) &
                            X_INPUT_GAMEPAD_GUIDE));
  }
  return pad;
}

void SDLInputDriver::OnControllerDeviceRemovedLocked(const SDL_Event& event) {
  auto idx = GetControllerIndexFromInstanceID(event.gdevice.which);
  if (!idx) {
    REXLOG_WARN("SDL OnControllerDeviceRemoved: Ignored. Unknown device.");
    return;
  }
  LogStickReach(controllers_.at(*idx), true);
  ControllerState& gone = controllers_.at(*idx);
  // The other half of a pair goes on as the same device, so its player keeps it.
  if (ControllerState* partner = PartnerOf(gone); partner && !IsBehindPartner(gone)) {
    partner->id = gone.id;
    partner->keystroke = gone.keystroke;
    partner->state.packet_number = gone.state.packet_number;
    partner->state_changed = true;
  }
  SDL_CloseGamepad(gone.sdl);
  steam_presses_.Forget(gone.steam.instance);
  const uint32_t kind = gone.steam.kind;
  controllers_.erase(controllers_.begin() + static_cast<ptrdiff_t>(*idx));
  PairSteamCopiesLocked(SteamChange::kGone, kind);

  // The others keep their lights: InputSystem holds each device's ordinal, so no guest user shifts either.
  REXLOG_INFO("SDL OnControllerDeviceRemoved: {} device(s) remain.", controllers_.size());
}

void SDLInputDriver::OnControllerDeviceAxisMotionLocked(const SDL_Event& event) {
  auto idx = GetControllerIndexFromInstanceID(event.gaxis.which);
  if (!idx) {
    // The pad can be removed between the event being posted and drained.
    return;
  }
  auto& controller = controllers_.at(*idx);
  auto& pad = controller.state.gamepad;
  switch (event.gaxis.axis) {
    case SDL_GAMEPAD_AXIS_LEFTX:
    case SDL_GAMEPAD_AXIS_LEFTY: {
      if (event.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX) {
        pad.thumb_lx = event.gaxis.value;
      } else {
        pad.thumb_ly = ~event.gaxis.value;
      }
      // The reach each way: right/left from x, up/down from y (SDL: negative y is up).
      const int32_t v = event.gaxis.value;
      const size_t way = event.gaxis.axis == SDL_GAMEPAD_AXIS_LEFTX ? (v >= 0 ? 0 : 1) : (v < 0 ? 2 : 3);
      const int32_t reach = v < 0 ? -v : v;
      if (reach > controller.stick_reach[way]) {
        controller.stick_reach[way] = reach;
      }
      // On every move while a reach is newer than the last line, not only when it grows: a growth inside the 20 s
      // gap would otherwise never reach the log once the stick has found its edges (most do in the first seconds).
      if (controller.stick_reach != controller.stick_reach_logged) {
        LogStickReach(controller, false);
      }
      break;
    }
    case SDL_GAMEPAD_AXIS_RIGHTX:
      pad.thumb_rx = event.gaxis.value;
      break;
    case SDL_GAMEPAD_AXIS_RIGHTY:
      pad.thumb_ry = ~event.gaxis.value;
      break;
    case SDL_GAMEPAD_AXIS_LEFT_TRIGGER:
      pad.left_trigger = static_cast<uint8_t>(event.gaxis.value >> 7);
      break;
    case SDL_GAMEPAD_AXIS_RIGHT_TRIGGER:
      pad.right_trigger = static_cast<uint8_t>(event.gaxis.value >> 7);
      break;
    default:
      assert_always();
      break;
  }
  controllers_.at(*idx).state_changed = true;
}

// How far the left stick has gone each way, as a percentage of full tilt (Core of Light #145: a Switch Pro controller
// on Linux walked slowly in some directions, likely a stick that falls short of full tilt there, and nothing in the
// log could say). A line once the stick has been pushed hard one way, then again when a way has grown by 5 % or more,
// at most every 20 s and 12 times per controller (a growth held back by the 20 s is logged on a later move); and once
// more, with whatever is new, when the controller goes away or the game closes. Reads nothing extra.
void SDLInputDriver::LogStickReach(ControllerState& controller, bool force) {
  constexpr int32_t kFull = 32767, kHard = 26000, kStep = 1638;
  const auto& r = controller.stick_reach;
  if (!force && controller.stick_reach_lines >= 12) return;
  const int32_t most = std::max(std::max(r[0], r[1]), std::max(r[2], r[3]));
  if (most < kHard) return;
  if (force) {
    if (r == controller.stick_reach_logged) return;
  } else {
    bool grown = false;
    for (size_t i = 0; i < r.size(); ++i) grown |= r[i] >= controller.stick_reach_logged[i] + kStep;
    if (!grown) return;
  }
  const uint64_t now = SDL_GetTicks();
  if (!force && controller.stick_reach_lines > 0 && now - controller.stick_reach_logged_ms < 20000) return;
  auto pct = [](int32_t v) { return std::min(100, int((int64_t(v) * 100 + kFull / 2) / kFull)); };
  const char* name = controller.sdl ? SDL_GetGamepadName(controller.sdl) : nullptr;
  REXLOG_INFO("SDL \"{}\": left stick reaches right {} %, left {} %, up {} %, down {} %", name ? name : "?",
              pct(r[0]), pct(r[1]), pct(r[2]), pct(r[3]));
  controller.stick_reach_logged = r;
  controller.stick_reach_logged_ms = now;
  ++controller.stick_reach_lines;
}

void SDLInputDriver::OnControllerDeviceButtonChangedLocked(const SDL_Event& event) {
  // Define a lookup table to map between SDL and XInput button codes.
  // These need to be in the order of the SDL_GamepadButton enum.
  static constexpr std::array<std::underlying_type<X_INPUT_GAMEPAD_BUTTON>::type, 21>
      xbutton_lookup = {
          // Standard buttons:
          X_INPUT_GAMEPAD_A,
          X_INPUT_GAMEPAD_B,
          X_INPUT_GAMEPAD_X,
          X_INPUT_GAMEPAD_Y,
          X_INPUT_GAMEPAD_BACK,
          X_INPUT_GAMEPAD_GUIDE,
          X_INPUT_GAMEPAD_START,
          X_INPUT_GAMEPAD_LEFT_THUMB,
          X_INPUT_GAMEPAD_RIGHT_THUMB,
          X_INPUT_GAMEPAD_LEFT_SHOULDER,
          X_INPUT_GAMEPAD_RIGHT_SHOULDER,
          X_INPUT_GAMEPAD_DPAD_UP,
          X_INPUT_GAMEPAD_DPAD_DOWN,
          X_INPUT_GAMEPAD_DPAD_LEFT,
          X_INPUT_GAMEPAD_DPAD_RIGHT,
          // There are additional buttons only available on some controllers.
          // For now just assign sensible defaults
          // Misc:
          X_INPUT_GAMEPAD_GUIDE,
          // Xbox Elite paddles:
          X_INPUT_GAMEPAD_Y,
          X_INPUT_GAMEPAD_B,
          X_INPUT_GAMEPAD_X,
          X_INPUT_GAMEPAD_A,
          // PS touchpad button
          X_INPUT_GAMEPAD_GUIDE,
      };
  static_assert(SDL_GAMEPAD_BUTTON_SOUTH == 0);
  static_assert(SDL_GAMEPAD_BUTTON_DPAD_RIGHT == 14);

  auto idx = GetControllerIndexFromInstanceID(event.gdevice.which);
  if (!idx) {
    // The pad can be removed between the event being posted and drained.
    return;
  }
  auto& controller = controllers_.at(*idx);

  uint16_t xbuttons = controller.state.gamepad.buttons;
  // Lookup the XInput button code.
  if (event.gbutton.button >= xbutton_lookup.size()) {
    // A newer SDL Version may have added new buttons.
    REXLOG_INFO("SDL HID: Unknown button was pressed: {}.", event.gbutton.button);
    return;
  }
  auto xbutton = xbutton_lookup.at(event.gbutton.button);
  // Pressed or released?
  if (event.gbutton.down) {
    if (xbutton == X_INPUT_GAMEPAD_GUIDE && !REXCVAR_GET(guide_button)) {
      return;
    }
    xbuttons |= xbutton;
  } else {
    xbuttons &= ~xbutton;
  }
  controller.state.gamepad.buttons = xbuttons;
  controller.state_changed = true;
}

std::optional<size_t> SDLInputDriver::GetControllerIndexFromInstanceID(SDL_JoystickID instance_id) {
  // Loop through our controllers and try to match the given ID.
  for (size_t i = 0; i < controllers_.size(); i++) {
    auto controller = controllers_.at(i).sdl;
    auto joystick = SDL_GetGamepadJoystick(controller);
    assert(joystick);
    auto joy_instance_id = SDL_GetJoystickID(joystick);
    assert(joy_instance_id >= 0);
    if (joy_instance_id == instance_id) {
      return i;
    }
  }
  return std::nullopt;
}

SDLInputDriver::ControllerState* SDLInputDriver::FindController(DeviceId id) {
  if (id == DeviceId::kInvalid) {
    return nullptr;
  }
  for (auto& controller : controllers_) {
    if (controller.id == id) {
      return &controller;
    }
  }
  return nullptr;
}

DeviceId SDLInputDriver::AllocateDeviceId() {
  return static_cast<DeviceId>(next_device_id_++);
}

bool SDLInputDriver::TestSDLVersion() const {
  REXLOG_DEBUG("SDL: Using version {}.{}.{}", SDL_MAJOR_VERSION, SDL_MINOR_VERSION,
               SDL_MICRO_VERSION);
  return true;
}

void SDLInputDriver::UpdateXCapabilities(ControllerState& state) {
  assert(state.sdl);
  uint16_t cap_flags = 0x0;

  // The RAWINPUT driver combines and enhances input from different APIs. For
  // details, see `SDL_rawinputjoystick.c`. This correlation however has latency
  // which might confuse games calling `GetCapabilities()` (The power level is
  // only available after the controller has been "touched"). Generally that
  // should not be a problem, when in doubt disable the RAWINPUT driver via hint
  // (env var).

  if (SDL_GetJoystickConnectionState(SDL_GetGamepadJoystick(state.sdl)) ==
      SDL_JOYSTICK_CONNECTION_WIRELESS) {
    cap_flags |= X_INPUT_CAPS_WIRELESS;
  }

  // Check if all navigational buttons are present
  static constexpr std::array<SDL_GamepadButton, 6> nav_buttons = {
      SDL_GAMEPAD_BUTTON_START,     SDL_GAMEPAD_BUTTON_BACK,      SDL_GAMEPAD_BUTTON_DPAD_UP,
      SDL_GAMEPAD_BUTTON_DPAD_DOWN, SDL_GAMEPAD_BUTTON_DPAD_LEFT, SDL_GAMEPAD_BUTTON_DPAD_RIGHT,
  };
  for (auto it = nav_buttons.begin(); it < nav_buttons.end(); it++) {
    if (!SDL_GamepadHasButton(state.sdl, *it)) {
      cap_flags |= X_INPUT_CAPS_NO_NAVIGATION;
      break;
    }
  }

  auto& c = state.caps;
  c.type = 0x01;      // XINPUT_DEVTYPE_GAMEPAD
  c.sub_type = 0x01;  // XINPUT_DEVSUBTYPE_GAMEPAD
  c.flags = cap_flags;
  c.gamepad.buttons = 0xF3FF | (REXCVAR_GET(guide_button) ? X_INPUT_GAMEPAD_GUIDE : 0x0);
  c.gamepad.left_trigger = 0xFF;
  c.gamepad.right_trigger = 0xFF;
  c.gamepad.thumb_lx = static_cast<int16_t>(0xFFFFu);
  c.gamepad.thumb_ly = static_cast<int16_t>(0xFFFFu);
  c.gamepad.thumb_rx = static_cast<int16_t>(0xFFFFu);
  c.gamepad.thumb_ry = static_cast<int16_t>(0xFFFFu);
  c.vibration.left_motor_speed = 0xFFFFu;
  c.vibration.right_motor_speed = 0xFFFFu;
}

void SDLInputDriver::QueueControllerUpdate() {
  const auto now = [] {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  };
  // Pump SDL events to ensure controller state is up to date.
  bool is_queued = false;
  sdl_pumpevents_queued_.compare_exchange_strong(is_queued, true);
  if (!is_queued) {
    attached_window_->app_context().CallInUIThread([this, now]() {
      ApplyBackgroundHint(false);
      const int64_t start = now();
      sdl_pumpevents_since_ = start;
      SDL_PumpEvents();
      sdl_pumpevents_since_ = 0;
      sdl_pumpevents_slow_ = false;
      const int64_t took = now() - start;
      if (took > 1500) {
        REXLOG_WARN("SDL: reading the controllers took {} ms, the window goes on", took);
      }
      sdl_pumpevents_queued_ = false;
    });
    return;
  }
  // SDL talks to some controllers right there, on the window's thread: one that drops out can hold
  // the window up ("not responding").
  const int64_t since = sdl_pumpevents_since_;
  if (since && now() - since > 1500 && !sdl_pumpevents_slow_.exchange(true)) {
    REXLOG_WARN("SDL: reading the controllers takes more than 1.5 s, the window waits for it");
  }
}

// Check if the analog inputs exceed their thresholds to become a button press
// and build the bitfield.
inline uint64_t SDLInputDriver::AnalogToKeyfield(const X_INPUT_GAMEPAD& gamepad) const {
  uint64_t f = 0;

  f |= static_cast<uint64_t>(gamepad.left_trigger > HID_SDL_TRIGG_THRES) << 16;
  f |= static_cast<uint64_t>(gamepad.right_trigger > HID_SDL_TRIGG_THRES) << 17;

  auto thumb_x = static_cast<int16_t>(gamepad.thumb_lx);
  auto thumb_y = static_cast<int16_t>(gamepad.thumb_ly);
  for (size_t i = 0; i <= 8; i = i + 8) {
    uint64_t u = thumb_y > HID_SDL_THUMB_THRES;
    uint64_t d = thumb_y < ~HID_SDL_THUMB_THRES;
    uint64_t r = thumb_x > HID_SDL_THUMB_THRES;
    uint64_t l = thumb_x < ~HID_SDL_THUMB_THRES;
    if (u && l) {
      u = l = 0;
      f |= uint64_t(1) << (22 + i);
    }
    if (u && r) {
      u = r = 0;
      f |= uint64_t(1) << (23 + i);
    }
    if (d && r) {
      d = r = 0;
      f |= uint64_t(1) << (24 + i);
    }
    if (d && l) {
      d = l = 0;
      f |= uint64_t(1) << (25 + i);
    }
    f |= u << (18 + i);
    f |= d << (19 + i);
    f |= r << (20 + i);
    f |= l << (21 + i);

    thumb_x = static_cast<int16_t>(gamepad.thumb_rx);
    thumb_y = static_cast<int16_t>(gamepad.thumb_ry);
  }
  return f;
}

}  // namespace rex::input::sdl
