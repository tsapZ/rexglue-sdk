/**
 * Guest threads in turn (rex/thread/guest_turns.h): the log two runs are compared by, and input
 * that comes once a guest frame and can be saved and played back.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

namespace rex::system {

class KernelState;

// At the end of every guest frame (VdSwap), by the thread that has the turn: writes the log
// (guest_turns_log) and starts the next frame for the input below.
void GuestTurnsFrame(KernelState* kernel_state);

// What the host's input gives, fixed to the guest frame: the first read in a frame asks the host
// (`read` fills `data` and returns the result), the rest of the frame gets the same. Saved with
// guest_turns_input_save, and with guest_turns_input_play from the file instead of the host.
// `read` gets the controller to ask, which is `user` except with guest_turns_link: there each copy
// gives its own first controller to the player it is, and the other copy gives the other player.
// Not in turn: only calls `read`. size: at most 32.
uint32_t GuestTurnsInput(char kind, uint32_t user, void* data, size_t size,
                         const std::function<uint32_t(uint32_t)>& read);
// The same for a queue: every read asks, and one that gave something (0) is given once.
// user 0xFF: any player.
uint32_t GuestTurnsInputQueue(char kind, uint32_t user, void* data, size_t size,
                              const std::function<uint32_t(uint32_t)>& read);

}  // namespace rex::system
