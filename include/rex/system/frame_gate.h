/**
 * @file        rex/system/frame_gate.h
 * @brief       Holds the game still for a menu
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#pragma once

// Holding the game still for a menu: while held, the guest's next VdSwap waits until it is
// released. VdSwap is where the game hands over a finished frame, so its render thread stops at a
// point where it holds no host lock (unlike suspending threads wherever they are); the threads that
// wait for that frame stop with it. The window, the overlays and the sound output go on.

namespace rex::system {

// Holds (true) or releases (false) the game's frames. Releasing wakes a waiting VdSwap at once.
void SetGuestFramesHeld(bool held);
bool GuestFramesHeld();

// For VdSwap: returns once the frames aren't held (at once when they aren't).
void WaitWhileGuestFramesHeld();

}  // namespace rex::system
