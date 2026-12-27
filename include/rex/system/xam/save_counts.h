/**
 * @file        system/xam/save_counts.h
 * @brief       How often the game made or opened a saved game since it started, and how often that failed.
 *
 * For an app that tells the player when nothing is being saved: a game can play on for hours without a save and say
 * nothing (tsapZ/SkylandersCoreOfLight#262). Only saved games (XContentType::kSavedGame), not add-ons, and not the
 * answers a game asks for on purpose (is there a save? no).
 */

#pragma once

#include <cstdint>

namespace rex::system::xam {

struct SaveCounts {
  uint32_t kept = 0;           // made or opened
  uint32_t failed_in_row = 0;  // tried and failed since the last one that worked
  uint32_t last_error = 0;     // of the last failed one, an X_ERROR_*
  uint32_t incomplete = 0;     // closed with a part missing, since the start: the disk was full. A save that works ends the row
                               // above, also that of another slot, so only this one shows each of them
};

// Any thread, cheap enough for every frame.
SaveCounts save_counts();

// xeXamContentCreate, for each saved game it made, opened or could not; CloseContent, for one that was not written completely.
void CountSave(uint32_t error);

}  // namespace rex::system::xam
