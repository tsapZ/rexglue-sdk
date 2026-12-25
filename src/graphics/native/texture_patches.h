#pragma once

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include <rex/graphics/xenos.h>

#include "draw_input.h"

namespace rex::graphics::native {

// The CPU side of texture patches (rex/graphics/texture_patch.h) in the Native renderer: a guest
// texture's top level as a patch gets it, its hash, and the threads that run the patches. No Vulkan
// here: the texture cache makes the image from the finished levels on its own thread.

enum class PatchFamily : uint32_t { kBc1 = 0, kBc2 = 1, kBc3 = 2, k8888 = 3 };

// The formats patches know, the ones of the Direct3D 12 texture cache.
std::optional<PatchFamily> GetPatchFamily(xenos::TextureFormat format);

// Whether a 2D texture of this format and size may have a patch, before its data is looked at.
bool IsPatchCandidate(xenos::TextureFormat format, uint32_t width, uint32_t height);

// The top level untiled, in little-endian order, as a DDS file has it. Empty when `guest` is too
// short for it.
std::vector<uint8_t> LinearTopLevel(std::span<const uint8_t> guest, PatchFamily family,
                                    uint32_t width, uint32_t height, uint32_t row_pitch_bytes,
                                    bool tiled, xenos::Endian endian);

// Patches are registered by this hash, which texture_dump_dir of the Direct3D 12 renderer names its
// files with: it must stay the same as there (D3D12TextureCache::DumpOrReplaceTexture).
uint64_t TexturePatchHash(std::span<const uint8_t> linear, PatchFamily family, uint32_t width,
                          uint32_t height);

struct PatchedLevels {
  uint32_t width = 0;
  uint32_t height = 0;
  // Largest first, each its rows of blocks (or texels) without padding.
  std::vector<std::vector<uint8_t>> levels;
};

// A patch's DDS file taken apart. Nothing when it isn't of the guest texture's format, too short, or
// its size or mip count is one no image can have.
std::optional<PatchedLevels> ParsePatchDds(std::span<const uint8_t> file, PatchFamily family);

struct PatchJob {
  GuestTextureKey key;
  uint64_t hash = 0;
  PatchFamily family = PatchFamily::kBc1;
  uint32_t width = 0;
  uint32_t height = 0;
  // TexturePatchGeneration when the texture was read.
  uint32_t generation = 0;
  std::vector<uint8_t> linear;
};

struct PatchResult {
  GuestTextureKey key;
  uint64_t hash = 0;
  uint32_t generation = 0;
  uint32_t guest_width = 0;
  uint32_t guest_height = 0;
  uint64_t make_us = 0;
  PatchedLevels levels;
};

// Runs the patches on two threads, started with the first job: one may wait for a controller to
// announce itself (the games' button prompts) while the other goes on.
class TexturePatchWorkers {
 public:
  ~TexturePatchWorkers();
  void Queue(PatchJob job);
  // What was finished since the last call, for one atomic load when there is nothing.
  std::vector<PatchResult> TakeReady();

 private:
  void Run();

  std::mutex mutex_;
  std::condition_variable wake_;
  std::vector<std::thread> threads_;
  std::deque<PatchJob> jobs_;
  std::vector<PatchResult> results_;
  std::atomic<bool> ready_{false};
  bool stop_ = false;
};

}  // namespace rex::graphics::native
