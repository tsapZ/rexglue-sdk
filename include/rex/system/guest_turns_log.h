/**
 * Guest threads in turn (rex/thread/guest_turns.h): the log two runs are compared by, and input
 * that comes once a guest frame and can be saved and played back.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>

namespace rex::system {

class KernelState;

// At the end of every guest frame (VdSwap), by the thread that has the turn: writes the log
// (guest_turns_log) and starts the next frame for the input below.
void GuestTurnsFrame(KernelState* kernel_state);
// The number of the frame now, for a thread that has the turn; in two linked copies the same.
uint64_t GuestTurnsFrameNumber();
// guest_turns_link, when the game draws no frames while a thread waits for an event of GuestTurnsPost:
// that thread, with its turn and at the same guest time in both copies, ends a frame for the link and
// the input. The clock and the log don't count it.
void GuestTurnsFrameForLink();

// What the host's input gives, fixed to the guest frame: the first read in a frame asks the host
// (`read` fills `data` and returns the result), the rest of the frame gets the same. Saved with
// guest_turns_input_save, and with guest_turns_input_play from the file instead of the host.
// `read` gets the controller to ask, which is `user` except with guest_turns_link: there each copy
// gives its own first controller to the player it is, and the other copy gives the other player.
// Not in turn: only calls `read`. size: at most 32.
uint32_t GuestTurnsInput(char kind, uint32_t user, void* data, size_t size,
                         const std::function<uint32_t(uint32_t)>& read);
// What the game hears when it sets a controller's vibration: whether that controller is there, by the last state it got
// ('S'). `real` is what this PC's own controller answered, which another PC doesn't know. Not in turn: `real`.
uint32_t GuestTurnsPadAnswer(uint32_t user, uint32_t real);
// The same for a queue: every read asks, and one that gave something (0) is given once.
// user 0xFF: any player.
uint32_t GuestTurnsInputQueue(char kind, uint32_t user, void* data, size_t size,
                              const std::function<uint32_t(uint32_t)>& read);

// With guest_turns_link, for what reaches the game from outside other than by the controllers (a
// figure on the portal). Whoever changes such a thing posts it instead, and the handler makes the
// change, in both copies at the end of the same guest frame.
// Whether two copies are linked. Which player this copy is: 0 or 1.
bool GuestTurnsLinked();
uint32_t GuestTurnsPlayer();
// From any thread. channel: one word, whose handler gets it; text: no line breaks, it comes to both
// copies as it is.
void GuestTurnsPost(const std::string& channel, const std::string& text);
// Called by the guest thread that ends the frame; player: whose copy posted it. Set it before the
// game runs.
void SetGuestTurnsHandler(const std::string& channel,
                          std::function<void(uint32_t player, const std::string& text)> handler);

}  // namespace rex::system
