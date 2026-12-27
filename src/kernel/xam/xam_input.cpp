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

#include <atomic>
#include <chrono>
#include <mutex>

#include <rex/input/input.h>
#include <rex/input/input_system.h>
#include <rex/kernel/xam/private.h>
#include <rex/logging.h>
#include <rex/hook.h>
#include <rex/types.h>
#include <rex/runtime.h>
#include <rex/system/guest_turns_log.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xam/profile_users.h>
#include <rex/system/xtypes.h>
#include <rex/thread/guest_turns.h>

#pragma GCC diagnostic ignored "-Wunused-parameter"

namespace rex {
namespace kernel {
namespace xam {
using namespace rex::system;

using rex::input::X_INPUT_CAPABILITIES;
using rex::input::X_INPUT_KEYSTROKE;
using rex::input::X_INPUT_STATE;
using rex::input::X_INPUT_VIBRATION;

constexpr uint32_t XINPUT_FLAG_GAMEPAD = 0x01;
constexpr uint32_t XINPUT_FLAG_ANY_USER = 1 << 30;

rex::input::InputSystem* input_system() {
  auto* is = static_cast<rex::input::InputSystem*>(REX_KERNEL_STATE()->emulator()->input_system());
  // A controller came or went since the last input call: the game hears it as on the console
  // (XN_SYS_INPUTDEVICESCHANGED). The SDK sent it only twice at startup (KernelState::
  // RegisterNotifyListener), so a game that looks for controllers on it (Spyro's Adventure's
  // "press A to join") never saw a pad plugged in later, nor the co-op add-on's network pad.
  static std::atomic<uint32_t> told{0};
  uint32_t now = 0;
  GuestTurnsInput('G', 0, &now, sizeof(now), [&](uint32_t) -> uint32_t {
    now = is->devices_generation();
    return X_ERROR_SUCCESS;
  });
  if (told.exchange(now, std::memory_order_relaxed) != now) {
    REX_KERNEL_STATE()->BroadcastNotification(0x00000012, 0);
  }
  return is;
}

// Through GuestTurnsInput, as every read of the controllers: with guest threads in turn a game gets
// new input once a frame.
static X_RESULT ReadCapabilities(uint32_t user, uint32_t flags, X_INPUT_CAPABILITIES* caps) {
  auto* is = input_system();
  return GuestTurnsInput('C', user, caps, sizeof(*caps),
                         [&](uint32_t pad) -> uint32_t { return is->GetCapabilities(pad, flags, caps); });
}

void XamResetInactivity_entry() {
  // Do we need to do anything?
}

u32 XamEnableInactivityProcessing_entry(u32 unk, u32 enable) {
  return X_ERROR_SUCCESS;
}

// https://msdn.microsoft.com/en-us/library/windows/desktop/microsoft.directx_sdk.reference.xinputgetcapabilities(v=vs.85).aspx
u32 XamInputGetCapabilities_entry(u32 user_index, u32 flags, ppc_ptr_t<X_INPUT_CAPABILITIES> caps) {
  REXKRNL_TRACE("[XAM] XamInputGetCapabilities called: user={}, flags=0x{:X}", (uint32_t)user_index,
                (uint32_t)flags);
  if (!caps) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  if ((flags & 0xFF) && (flags & XINPUT_FLAG_GAMEPAD) == 0) {
    // Ignore any query for other types of devices.
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  uint32_t actual_user_index = user_index;
  if ((actual_user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER)) {
    // Always pin user to 0.
    actual_user_index = 0;
  }

  return ReadCapabilities(actual_user_index, flags, caps);
}

u32 XamInputGetCapabilitiesEx_entry(u32 unk, u32 user_index, u32 flags,
                                    ppc_ptr_t<X_INPUT_CAPABILITIES> caps) {
  if (!caps) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  if ((flags & 0xFF) && (flags & XINPUT_FLAG_GAMEPAD) == 0) {
    // Ignore any query for other types of devices.
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  uint32_t actual_user_index = user_index;
  if ((actual_user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER)) {
    // Always pin user to 0.
    actual_user_index = 0;
  }

  (void)unk;  // Unused in this implementation
  return ReadCapabilities(actual_user_index, flags, caps);
}

// While a system dialog is open (the on-screen keyboard, a message box: xeXamIsUIActive) the title gets neutral
// input, as on a 360, where the dialog has the controller. Core of Light #210: Spyro's Adventure's rename opens the
// keyboard dialog, and the letters typed into it also reached the game as buttons (the keyboard plays a pad): the
// game left its rename screen under the open dialog and froze.
// - XamInputGetState: a neutral pad with one fixed packet number during the dialog; buttons held when it closes stay
//   hidden until released (triggers and sticks come back at once), so the key or button that closed it doesn't also
//   press the game's next screen.
// - Keystrokes: nothing during the dialog but the key-up of a pad key the game saw go down; when it closes, every
//   player's queue is drained once (the keyboard driver queues every key, so a game that read no keystrokes during the
//   dialog got the typed letters as pad keys after it), and a pad key down at the dialog's end is dropped until its
//   key-up.
// xam_ui.cpp calls XamInputDialogOpened / XamInputDialogClosed around each dialog, so this also holds when the game's
// input thread is the one waiting on the dialog.
extern std::atomic<int> xam_dialogs_shown_;  // xam_module.cpp; counted by XamInputDialogOpened / Closed
namespace {
// Reads per call: the keyboard driver's queue has no limit, so a drain goes on until it is empty (this many at most).
constexpr int kMaxKeystrokesRead = 1 << 16;
std::atomic<uint16_t> held_over_dialog[4] = {};
// The time (steady clock, ms) by which a player's first poll after a dialog must come for held_over_dialog to count:
// a player first polled later (player 2 pressing A to join a minute after) has nothing held over any more. 0 = none.
std::atomic<int64_t> held_settle_by[4] = {};
constexpr int64_t kHeldSettleMs = 500;
// What XamInputDialogOpened found, put back by a XamInputDialogClosed(false) (a dialog never shown).
uint16_t held_before_dialog[4] = {};
uint64_t keys_held_before_dialog[4] = {};

int64_t SteadyMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now().time_since_epoch())
      .count();
}
// The packet numbers the game gets (under packet_mutex): the real one + an offset, so the one held during a dialog
// (the last before it + 1) and the ones after it always differ.
struct PacketState {
  std::mutex mutex;
  uint32_t returned = 0;
  uint32_t in_dialog = 0;
  uint32_t offset = 0;
  bool held = false;
};
PacketState packets[4];
// Under keystroke_mutex, per player, as bits of the pad keys VK_PAD_A 0x5800 .. 0x583F: the keys the game saw go down
// and not yet up, the keys down at a dialog's end, and the key-ups a drain took for keys the game saw go down.
std::mutex keystroke_mutex;
uint64_t keys_game_has_down[4] = {};
uint64_t keys_held_over_dialog[4] = {};
uint64_t key_ups_owed[4] = {};

void HideInputDuringDialog(uint32_t user, X_INPUT_STATE& state) {
  if (user >= 4) {
    return;
  }
  PacketState& p = packets[user];
  if (xeXamIsUIActive()) {
    // (held_over_dialog was set by XamInputDialogOpened.)
    state.gamepad = rex::input::X_INPUT_GAMEPAD{};
    // One new packet for the neutral state, then no change: a game that skips repeated packets still sees the
    // release, and one that watches the number for activity sees none.
    std::lock_guard lock(p.mutex);
    if (!p.held) {
      p.held = true;
      p.in_dialog = p.returned + 1;
    }
    state.packet_number = p.in_dialog;
    return;
  }
  {
    std::lock_guard lock(p.mutex);
    const uint32_t real_packet = state.packet_number;
    if (p.held) {
      // The first packet after a dialog is new to the game, whatever the real number did meanwhile.
      p.held = false;
      p.offset = p.in_dialog + 1 - real_packet;
    }
    p.returned = real_packet + p.offset;
    state.packet_number = p.returned;
  }
  const int64_t settle_by = held_settle_by[user].exchange(0);
  if (settle_by && SteadyMs() > settle_by) {
    held_over_dialog[user].store(0);  // first polled long after the close: a button down now is a new press
  }
  const uint16_t buttons = state.gamepad.buttons;
  // A released button is free again.
  const uint16_t held = uint16_t(held_over_dialog[user].fetch_and(buttons) & buttons);
  if (held) {
    state.gamepad.buttons = uint16_t(buttons & ~held);
  }
}

uint64_t PadKeyBit(const X_INPUT_KEYSTROKE& key) {
  const uint16_t vk = key.virtual_key;
  return (vk >= 0x5800 && vk < 0x5840) ? (uint64_t(1) << (vk - 0x5800)) : 0;
}

bool IsKeyUp(const X_INPUT_KEYSTROKE& key) {
  return (uint16_t(key.flags) & rex::input::X_INPUT_KEYSTROKE_KEYUP) != 0;
}

// A keystroke read during a dialog or by the drain after it (keystroke_mutex held). True for the key-up of a key the
// game saw go down: that one goes to the game after all (during the dialog at once, after a drain as an owed key-up).
bool TakeDroppedKey(const X_INPUT_KEYSTROKE& key) {
  const uint64_t bit = PadKeyBit(key);
  if (!bit || key.user_index >= 4) {
    return false;
  }
  const uint32_t user = key.user_index;
  if (IsKeyUp(key)) {
    keys_held_over_dialog[user] &= ~bit;
    if (keys_game_has_down[user] & bit) {
      keys_game_has_down[user] &= ~bit;
      return true;
    }
  } else if (!(keys_game_has_down[user] & bit)) {
    // A key (or a repeat of one) the game already has down isn't held over: its key-up must reach the game.
    keys_held_over_dialog[user] |= bit;
  }
  return false;
}

// A keystroke the game is about to get (keystroke_mutex held): false for one dropped as held over a dialog.
bool PassKey(const X_INPUT_KEYSTROKE& key) {
  const uint64_t bit = PadKeyBit(key);
  if (!bit || key.user_index >= 4) {
    return true;
  }
  const uint32_t user = key.user_index;
  if (keys_held_over_dialog[user] & bit) {
    if (!IsKeyUp(key)) {
      return false;
    }
    keys_held_over_dialog[user] &= ~bit;
    // The key-up of a key the game has down goes through all the same.
    if (!(keys_game_has_down[user] & bit)) {
      return false;
    }
  }
  if (IsKeyUp(key)) {
    keys_game_has_down[user] &= ~bit;
  } else {
    keys_game_has_down[user] |= bit;
  }
  return true;
}

// The read behind XamInputGetKeystroke(Ex): any player or one, with the caller's flags.
X_RESULT ReadKeystroke(bool any, uint32_t user, uint32_t flags, X_INPUT_KEYSTROKE* out) {
  auto* is = input_system();
  auto read = [is, any, user, flags](X_INPUT_KEYSTROKE* key) {
    return any ? is->GetKeystrokeAnyUser(flags, key) : is->GetKeystroke(user, flags, key);
  };
  std::lock_guard lock(keystroke_mutex);
  if (xeXamIsUIActive()) {
    // EMPTY for a player who is there, DEVICE_NOT_CONNECTED as before for one who isn't.
    X_RESULT none = X_ERROR_EMPTY;
    for (int i = 0; i < kMaxKeystrokesRead; ++i) {
      const X_RESULT result = read(out);
      if (result != X_ERROR_SUCCESS) {
        if (i == 0) {
          none = result;
        }
        break;
      }
      if (TakeDroppedKey(*out)) {
        return X_ERROR_SUCCESS;
      }
    }
    *out = X_INPUT_KEYSTROKE{};
    return none;
  }
  // An owed key-up (XamInputDialogClosed's drain) goes out first.
  for (uint32_t u = 0; u < 4; ++u) {
    if ((any || u == user) && key_ups_owed[u]) {
      uint32_t index = 0;
      while (!((key_ups_owed[u] >> index) & 1)) {
        ++index;
      }
      key_ups_owed[u] &= ~(uint64_t(1) << index);
      *out = X_INPUT_KEYSTROKE{};
      out->virtual_key = uint16_t(0x5800 + index);
      out->flags = uint16_t(rex::input::X_INPUT_KEYSTROKE_KEYUP);
      out->user_index = uint8_t(u);
      return X_ERROR_SUCCESS;
    }
  }
  for (int i = 0; i < kMaxKeystrokesRead; ++i) {
    const X_RESULT result = read(out);
    if (result == X_ERROR_SUCCESS && PassKey(*out)) {
      return result;
    }
    if (result != X_ERROR_SUCCESS) {
      if (i > 0) {
        *out = X_INPUT_KEYSTROKE{};  // not the key dropped before
      }
      return result;
    }
  }
  *out = X_INPUT_KEYSTROKE{};
  return X_ERROR_EMPTY;
}

// In two linked copies of a game an input counts some frames after it was read (guest_turns_link_delay): what was
// pressed just before a dialog opened would come to the game under it. A dialog opens and closes in both copies at the
// same guest time (xam_ui.cpp, AskLinked), so both games lose the same input.
bool InputFromBeforeDialog() {
  return rex::thread::turns::On() && GuestTurnsLinked() && xeXamIsUIActive();
}

X_RESULT PinnedKeystroke(bool any, uint32_t user, uint32_t flags, X_INPUT_KEYSTROKE* out) {
  const X_RESULT result =
      GuestTurnsInputQueue('K', any ? 0xFF : user, out, sizeof(*out), [&](uint32_t pad) -> uint32_t {
        return ReadKeystroke(pad == 0xFF, pad, flags, out);
      });
  if (result == X_ERROR_SUCCESS && !IsKeyUp(*out) && InputFromBeforeDialog()) {
    *out = X_INPUT_KEYSTROKE{};
    return X_ERROR_EMPTY;
  }
  return result;
}
}  // namespace

// From xam_ui.cpp's dialog dispatch, right before a dialog is shown and right after it closed. They count the open
// dialogs (xam_dialogs_shown_, xeXamIsUIActive) themselves, under keystroke_mutex: only the first dialog opening and
// the last one closing settle the input, and a keystroke read waits until a close is settled. Opening marks every
// player's held buttons: the dialog takes the controller, so a button held through it counts again only when pressed
// anew (also when the game's input thread is the one waiting on the dialog and never polls during it), if the player
// is polled within kHeldSettleMs of the close. The count goes up before the UI thread shows the dialog, so for a
// dialog it fails to show the game sees a moment of neutral input. shown = false: the marks as before the dialog.
void XamInputDialogOpened() {
  std::lock_guard lock(keystroke_mutex);
  if (xam_dialogs_shown_.fetch_add(1) == 0) {
    for (uint32_t u = 0; u < 4; ++u) {
      held_before_dialog[u] = held_over_dialog[u].exchange(0xFFFF);
      keys_held_before_dialog[u] = keys_held_over_dialog[u];
    }
  }
}

void XamInputDialogClosed(bool shown) {
  auto* is = input_system();
  std::lock_guard lock(keystroke_mutex);
  if (xam_dialogs_shown_.load() == 1) {
    if (!shown) {
      for (uint32_t u = 0; u < 4; ++u) {
        held_over_dialog[u].store(held_before_dialog[u]);
        keys_held_over_dialog[u] = keys_held_before_dialog[u];
      }
    } else {
      const rex::thread::turns::HostReads host;  // the drain below is this PC's own
      const int64_t settle_by = SteadyMs() + kHeldSettleMs;
      for (auto& by : held_settle_by) {
        by.store(settle_by);
      }
      // Every player's queue drained here, at the close, not at the game's next read: a press after the close counts.
      X_INPUT_KEYSTROKE key{};
      for (uint32_t u = 0; u < 4; ++u) {
        for (int i = 0; i < kMaxKeystrokesRead && is->GetKeystroke(u, XINPUT_FLAG_GAMEPAD, &key) == X_ERROR_SUCCESS;
             ++i) {
          if (TakeDroppedKey(key)) {
            key_ups_owed[key.user_index] |= PadKeyBit(key);
          }
        }
      }
    }
  }
  xam_dialogs_shown_.fetch_sub(1);
}

// https://msdn.microsoft.com/en-us/library/windows/desktop/microsoft.directx_sdk.reference.xinputgetstate(v=vs.85).aspx
u32 XamInputGetState_entry(u32 user_index, u32 flags, ppc_ptr_t<X_INPUT_STATE> input_state) {
  // Games call this with a NULL state ptr, probably as a query.
  static int call_count = 0;
  if (++call_count <= 5) {
    REXKRNL_TRACE("[XAM] XamInputGetState called: user={}, flags=0x{:X}", (uint32_t)user_index,
                  (uint32_t)flags);
  }

  if ((flags & 0xFF) && (flags & XINPUT_FLAG_GAMEPAD) == 0) {
    // Ignore any query for other types of devices.
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  uint32_t actual_user_index = user_index;
  if ((actual_user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER)) {
    // Always pin user to 0.
    actual_user_index = 0;
  }

  auto* is = input_system();
  X_INPUT_STATE unused{};
  X_INPUT_STATE* state = input_state;
  if (!input_state) {
    if (!rex::thread::turns::On()) {
      return is->GetState(actual_user_index, nullptr);
    }
    state = &unused;
  }
  const X_RESULT given =
      GuestTurnsInput('S', actual_user_index, state, sizeof(*state), [&](uint32_t pad) -> uint32_t {
        const X_RESULT result = is->GetState(pad, state);
        if (result == X_ERROR_SUCCESS) {
          HideInputDuringDialog(actual_user_index, *state);
        }
        return result;
      });
  if (given == X_ERROR_SUCCESS && InputFromBeforeDialog()) {
    state->gamepad = rex::input::X_INPUT_GAMEPAD{};
  }
  if (given == X_ERROR_SUCCESS && input_state) {
    // What the game gets, not what this PC's controller says: two linked copies sign in the same user.
    rex::system::xam::profile_users().Buttons(actual_user_index, state->gamepad.buttons);
  }
  return given;
}

// https://msdn.microsoft.com/en-us/library/windows/desktop/microsoft.directx_sdk.reference.xinputsetstate(v=vs.85).aspx
u32 XamInputSetState_entry(u32 user_index, u32 unk, ppc_ptr_t<X_INPUT_VIBRATION> vibration) {
  if (!vibration) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  uint32_t actual_user_index = user_index;
  if ((user_index & 0xFF) == 0xFF) {
    // Always pin user to 0.
    actual_user_index = 0;
  }

  (void)unk;  // Unused in this implementation
  auto* is = input_system();
  const X_RESULT result = is->SetState(actual_user_index, vibration);
  return GuestTurnsPadAnswer(actual_user_index, result);
}

// A keystroke from any player's controllers (XUSER_INDEX_ANY / XINPUT_FLAG_ANY_USER), as the console gives it,
// with its user_index (InputSystem::GetKeystrokeAnyUser). It read player 1's only, so a game waiting for any
// pad's A (Spyro's Adventure's "press A to join" for player 2) never saw anyone else.

// https://msdn.microsoft.com/en-us/library/windows/desktop/microsoft.directx_sdk.reference.xinputgetkeystroke(v=vs.85).aspx
u32 XamInputGetKeystroke_entry(u32 user_index, u32 flags, ppc_ptr_t<X_INPUT_KEYSTROKE> keystroke) {
  // https://github.com/CodeAsm/ffplay360/blob/master/Common/AtgXime.cpp
  // user index = index or XUSER_INDEX_ANY
  // flags = XINPUT_FLAG_GAMEPAD (| _ANYUSER | _ANYDEVICE)

  if (!keystroke) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  if ((flags & 0xFF) && (flags & XINPUT_FLAG_GAMEPAD) == 0) {
    // Ignore any query for other types of devices.
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  const bool any = (user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER);
  // Nothing while a system dialog has the controller (see HideInputDuringDialog).
  return PinnedKeystroke(any, user_index, flags, keystroke);
}

// Same as non-ex, just takes a pointer to user index.
u32 XamInputGetKeystrokeEx_entry(mapped_u32 user_index_ptr, u32 flags,
                                 ppc_ptr_t<X_INPUT_KEYSTROKE> keystroke) {
  if (!keystroke) {
    return X_ERROR_BAD_ARGUMENTS;
  }

  if ((flags & 0xFF) && (flags & XINPUT_FLAG_GAMEPAD) == 0) {
    // Ignore any query for other types of devices.
    return X_ERROR_DEVICE_NOT_CONNECTED;
  }

  uint32_t user_index = *user_index_ptr;
  const bool any = (user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER);
  // Nothing while a system dialog has the controller (see HideInputDuringDialog).
  const X_RESULT result = PinnedKeystroke(any, user_index, flags, keystroke);
  // Only a real keystroke names its player: X_ERROR_EMPTY / DEVICE_NOT_CONNECTED pass XSUCCEEDED (plain Win32
  // values), and the user index used to be set from whatever the buffer held then.
  if (result == X_ERROR_SUCCESS) {
    *user_index_ptr = keystroke->user_index;
  }
  return result;
}

i32 XamUserGetDeviceContext_entry(u32 user_index, u32 unk, mapped_u32 out_ptr) {
  // Games check the result - usually with some masking.
  // If this function fails they assume zero, so let's fail AND
  // set zero just to be safe.
  *out_ptr = 0;
  if (!user_index || (user_index & 0xFF) == 0xFF) {
    return X_E_SUCCESS;
  } else {
    return X_E_DEVICE_NOT_CONNECTED;
  }
}

}  // namespace xam
}  // namespace kernel
}  // namespace rex

REX_EXPORT(__imp__XamResetInactivity, rex::kernel::xam::XamResetInactivity_entry)
REX_EXPORT(__imp__XamEnableInactivityProcessing,
           rex::kernel::xam::XamEnableInactivityProcessing_entry)
REX_EXPORT(__imp__XamInputGetCapabilities, rex::kernel::xam::XamInputGetCapabilities_entry)
REX_EXPORT(__imp__XamInputGetCapabilitiesEx, rex::kernel::xam::XamInputGetCapabilitiesEx_entry)
REX_EXPORT(__imp__XamInputGetState, rex::kernel::xam::XamInputGetState_entry)
REX_EXPORT(__imp__XamInputSetState, rex::kernel::xam::XamInputSetState_entry)
REX_EXPORT(__imp__XamInputGetKeystroke, rex::kernel::xam::XamInputGetKeystroke_entry)
REX_EXPORT(__imp__XamInputGetKeystrokeEx, rex::kernel::xam::XamInputGetKeystrokeEx_entry)
REX_EXPORT(__imp__XamUserGetDeviceContext, rex::kernel::xam::XamUserGetDeviceContext_entry)

REX_EXPORT_STUB(__imp__XamInputControl);
REX_EXPORT_STUB(__imp__XamInputEnableAutobind);
REX_EXPORT_STUB(__imp__XamInputGetDeviceStats);
REX_EXPORT_STUB(__imp__XamInputGetFailedConnectionOrBind);
REX_EXPORT_STUB(__imp__XamInputGetKeyLocks);
REX_EXPORT_STUB(__imp__XamInputGetKeystrokeHud);
REX_EXPORT_STUB(__imp__XamInputGetKeystrokeHudEx);
REX_EXPORT_STUB(__imp__XamInputGetUserVibrationLevel);
REX_EXPORT_STUB(__imp__XamInputRawState);
REX_EXPORT_STUB(__imp__XamInputResetLayoutKeyboard);
REX_EXPORT_STUB(__imp__XamInputSendStayAliveRequest);
REX_EXPORT_STUB(__imp__XamInputSendXenonButtonPress);
REX_EXPORT_STUB(__imp__XamInputSetKeyLocks);
REX_EXPORT_STUB(__imp__XamInputSetKeyboardTranslationHud);
REX_EXPORT_STUB(__imp__XamInputSetLayoutKeyboard);
REX_EXPORT_STUB(__imp__XamInputSetMinMaxAuthDelay);
REX_EXPORT_STUB(__imp__XamInputSetTextMessengerIndicator);
REX_EXPORT_STUB(__imp__XamInputToggleKeyLocks);
