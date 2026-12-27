/**
 * Guest threads in turn in two copies of a game (guest_turns_link): bytes both copies need the same,
 * but that every PC works out a little differently, like a picture its graphics card drew.
 */

#pragma once

#include <cstdint>
#include <vector>

namespace rex::system {

// The first player's `data` for both copies. Called by a guest thread that has its turn, at the same
// place of the game in both: the first player's copy sends its bytes, the other one waits for them
// (however long the line needs, nothing goes on meanwhile) and finds them in `data`, whatever was in
// there. At most 4 MB; more counts as nothing, in both copies. False: not linked, or the other copy
// is gone; `data` is then what this copy had.
bool GuestTurnsShare(std::vector<uint8_t>& data);

}  // namespace rex::system
