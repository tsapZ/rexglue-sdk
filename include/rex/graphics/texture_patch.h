/**
 * @file        rex/graphics/texture_patch.h
 * @brief       Lets game code redraw a texture when the GPU first loads it
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

// Lets game code redraw a texture when the GPU first loads it (Direct3D 12 and the Native renderer, which
// always runs patches on workers and has no dump or replacement files). A texture is named by
// the hash texture_dump_dir gives its file (its top level's content, format and size). The
// callback gets that top level as such a dump has it (untiled, little-endian: DXT1/3/5 blocks, or
// 8888 texels as B, G, R, A bytes) and may give back a whole DDS file in memory of the same
// format (8888: 32-bit A8R8G8B8 masks), any size, with mips; a patch wins over a texture_replace_dir
// file of the same hash. It runs on a replacement worker (on the GPU thread without
// texture_replace_async), so it must only work on its input. Used for button prompts, also those
// kept in an atlas with other art: only the buttons' cells are redrawn, the rest stays the player's
// own disc's.

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace rex::graphics {

using TexturePatch = bool (*)(uint64_t hash, uint32_t width, uint32_t height, const uint8_t* data,
                              size_t size, std::vector<uint8_t>& dds, void* user);

// `width` x `height`: the texture's size; only textures of a registered size are untiled and hashed
// when nothing else (a dump, replacement files) asks for it. A null `fn` takes the hash's patch away.
// `refresh` false: the patch always gives the same, RefreshTexturePatches leaves its texture alone.
void RegisterTexturePatch(uint64_t hash, uint32_t width, uint32_t height, TexturePatch fn,
                          void* user, bool refresh = true);
void ClearTexturePatches();
// Every texture a patch was looked for loads again at the texture cache's next frame, so its patch
// runs once more (button prompts that follow the controller used last draw another style then).
// Any thread. A texture whose patch gave nothing before gets one now if it gives one.
void RefreshTexturePatches();
// Counts RefreshTexturePatches' requests; the texture cache compares it once a frame.
uint32_t TexturePatchGeneration();
// Without any, the texture cache skips this entirely.
bool HasTexturePatches();
bool HasTexturePatchSize(uint32_t width, uint32_t height);
bool HasTexturePatch(uint64_t hash);
// Whether RefreshTexturePatches concerns the patch registered for `hash`; false when there is none.
bool RefreshesTexturePatch(uint64_t hash);
// Runs the callback registered for `hash`; false when there is none or it gave nothing.
bool ApplyTexturePatch(uint64_t hash, uint32_t width, uint32_t height, const uint8_t* data,
                       size_t size, std::vector<uint8_t>& dds);

}  // namespace rex::graphics
