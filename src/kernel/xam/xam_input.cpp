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
#include <atomic>

#include <rex/input/input.h>
#include <rex/input/input_system.h>
#include <rex/kernel/xam/private.h>
#include <rex/logging.h>
#include <rex/hook.h>
#include <rex/types.h>
#include <rex/runtime.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xtypes.h>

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
  const uint32_t now = is->devices_generation();
  if (told.exchange(now, std::memory_order_relaxed) != now) {
    REX_KERNEL_STATE()->BroadcastNotification(0x00000012, 0);
  }
  return is;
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

  auto* is = input_system();
  return is->GetCapabilities(actual_user_index, flags, caps);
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
  auto* is = input_system();
  return is->GetCapabilities(actual_user_index, flags, caps);
}

// While a system dialog is open (the on-screen keyboard, a message box: xeXamIsUIActive) the title gets neutral
// input, as on a 360, where the dialog has the controller. Core of Light #210: Spyro's Adventure's rename opens the
// keyboard dialog, and the letters typed into it also reached the game as buttons (the keyboard plays a pad): the
// game left its rename screen under the open dialog and froze. Buttons still held when the dialog closes stay
// hidden until released (triggers and sticks come back at once), so the key or button that closed it doesn't also
// press the game's next screen. Keystrokes: everything queued during the dialog is dropped (the keyboard driver
// queues every key, so a game that reads no keystrokes while the dialog is open would get the typed letters as pad
// keys afterwards), and a pad key down at its end is dropped until its key-up.
namespace {
std::atomic<uint16_t> held_over_dialog[4] = {};
std::atomic<uint32_t> packet_before_dialog[4] = {};
// A dialog seen open by any input call counts one generation; each keystroke caller (players 1-4, 5 = any player)
// drains its queue once after a generation ends.
std::atomic<uint32_t> dialog_generation{0};
std::atomic<bool> dialog_seen_open{false};
std::atomic<uint32_t> keystrokes_drained[5] = {};
// The pad keys (VK_PAD_A 0x5800 .. VK_PAD_RTHUMB_DOWNLEFT 0x5837) down during or at the end of a dialog, per player.
std::atomic<uint64_t> keys_held_over_dialog[4] = {};

bool DialogOpen() {
  const bool open = xeXamIsUIActive();
  if (open) {
    if (!dialog_seen_open.exchange(true)) {
      dialog_generation.fetch_add(1);
    }
  } else {
    dialog_seen_open.store(false);
  }
  return open;
}

void HideInputDuringDialog(uint32_t user, X_INPUT_STATE& state) {
  if (user >= 4) {
    return;
  }
  if (DialogOpen()) {
    held_over_dialog[user].store(0xFFFF);
    state.gamepad = rex::input::X_INPUT_GAMEPAD{};
    // The packet number stays too: a game that watches it for activity sees none in the dialog.
    state.packet_number = packet_before_dialog[user].load();
    return;
  }
  packet_before_dialog[user].store(state.packet_number);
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

void NoteDroppedKey(const X_INPUT_KEYSTROKE& key) {
  const uint64_t bit = PadKeyBit(key);
  if (!bit || key.user_index >= 4) {
    return;
  }
  if (uint16_t(key.flags) & rex::input::X_INPUT_KEYSTROKE_KEYUP) {
    keys_held_over_dialog[key.user_index].fetch_and(~bit);
  } else {
    keys_held_over_dialog[key.user_index].fetch_or(bit);
  }
}

// A key held over the dialog: its down and repeats are dropped, its key-up ends that.
bool HeldOverDialog(const X_INPUT_KEYSTROKE& key) {
  const uint64_t bit = PadKeyBit(key);
  if (!bit || key.user_index >= 4 || !(keys_held_over_dialog[key.user_index].load() & bit)) {
    return false;
  }
  if (uint16_t(key.flags) & rex::input::X_INPUT_KEYSTROKE_KEYUP) {
    keys_held_over_dialog[key.user_index].fetch_and(~bit);
  }
  return true;
}

// read(X_INPUT_KEYSTROKE*) is the caller's own InputSystem read (one player or any player); slot 0-3 / 4 for any.
template <typename Read>
X_RESULT ReadKeystroke(uint32_t slot, X_INPUT_KEYSTROKE* out, Read read) {
  const bool open = DialogOpen();
  const uint32_t generation = dialog_generation.load();
  if (open || keystrokes_drained[slot].load() != generation) {
    // EMPTY for a player who is there, DEVICE_NOT_CONNECTED as before for one who isn't.
    X_RESULT none = X_ERROR_EMPTY;
    X_INPUT_KEYSTROKE key{};
    for (int i = 0; i < 256; ++i) {
      const X_RESULT result = read(&key);
      if (result != X_ERROR_SUCCESS) {
        if (i == 0) {
          none = result;
        }
        break;
      }
      NoteDroppedKey(key);
    }
    if (!open) {
      keystrokes_drained[slot].store(generation);
    }
    *out = X_INPUT_KEYSTROKE{};
    return none;
  }
  for (int i = 0; i < 256; ++i) {
    const X_RESULT result = read(out);
    if (result != X_ERROR_SUCCESS || !HeldOverDialog(*out)) {
      return result;
    }
  }
  *out = X_INPUT_KEYSTROKE{};
  return X_ERROR_EMPTY;
}
}  // namespace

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
  const X_RESULT result = is->GetState(actual_user_index, input_state);
  if (result == X_ERROR_SUCCESS && input_state) {
    HideInputDuringDialog(actual_user_index, *input_state);
  }
  return result;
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
  return is->SetState(actual_user_index, vibration);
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

  auto* is = input_system();
  const bool any = (user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER);
  // Through ReadKeystroke: nothing while a system dialog has the controller (see HideInputDuringDialog).
  return ReadKeystroke(any ? 4u : std::min<uint32_t>(user_index & 0xFF, 4u), keystroke,
                       [is, any, user_index, flags](X_INPUT_KEYSTROKE* key) {
                         return any ? is->GetKeystrokeAnyUser(flags, key)
                                    : is->GetKeystroke(user_index, flags, key);
                       });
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
  auto* is = input_system();
  const bool any = (user_index & 0xFF) == 0xFF || (flags & XINPUT_FLAG_ANY_USER);
  // Through ReadKeystroke: nothing while a system dialog has the controller (see HideInputDuringDialog).
  const X_RESULT result = ReadKeystroke(any ? 4u : std::min<uint32_t>(user_index & 0xFF, 4u), keystroke,
                                        [is, any, user_index, flags](X_INPUT_KEYSTROKE* key) {
                                          return any ? is->GetKeystrokeAnyUser(flags, key)
                                                     : is->GetKeystroke(user_index, flags, key);
                                        });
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
