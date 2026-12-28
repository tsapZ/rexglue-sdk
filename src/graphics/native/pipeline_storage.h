#pragma once

#include <array>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <mutex>
#include <span>
#include <type_traits>
#include <unordered_set>
#include <vector>

#include <rex/graphics/xenos.h>

namespace rex::graphics::native {

// Everything needed to create a draw's graphics pipeline again at the next start: the shaders by
// microcode hash and modification, and the state words of its DrawPipelineKey. Written to disk as
// it is: change PipelineStorage::kVersion with it, or with the meaning of the key's bits.
struct StoredPipeline {
  uint64_t vertex_hash = 0;
  uint64_t vertex_modification = 0;
  // 0 without a pixel shader.
  uint64_t pixel_hash = 0;
  uint64_t pixel_modification = 0;
  uint64_t state0 = 0;
  uint64_t state1 = 0;
  std::array<uint64_t, xenos::kMaxColorRenderTargets> colors{};
  // Vertex images, vertex samplers, pixel images, pixel samplers: the pipeline layout.
  std::array<uint32_t, 4> binding_counts{};
  bool operator==(const StoredPipeline&) const = default;
};
static_assert(sizeof(StoredPipeline) == 96);
static_assert(std::has_unique_object_representations_v<StoredPipeline>);

// Whether this run can draw with a stored pipeline's state0: the same division of the shared memory
// into buffers, a pixel shader of the game's, and a sample count there are targets with.
constexpr bool IsStoredPipelineUsable(uint64_t state0, uint32_t shared_buffer_count,
                                      bool msaa_2x_supported) {
  const uint32_t samples = uint32_t(state0 >> 11) & 0xF;
  const uint32_t color_count = uint32_t(state0 >> 8) & 0x7;
  return (uint32_t(state0 >> 45) & 0x3F) == shared_buffer_count && !((state0 >> 51) & 1) &&
         color_count <= xenos::kMaxColorRenderTargets &&
         (samples == 1 || samples == 4 || (samples == 2 && msaa_2x_supported));
}

struct StoredShader {
  xenos::ShaderType type = xenos::ShaderType::kVertex;
  uint64_t hash = 0;
  // In guest byte order.
  std::vector<uint32_t> ucode;
};

// The pipelines a title has drawn with, kept between starts so they can be created before the
// first draw needs them. The microcode goes to the title's .xsh file, which the D3D12 and Vulkan
// renderers use too, in their format; the pipelines go to a file of this renderer. Both are
// checked record by record: a damaged file is cut off after its last good record, one from another
// version or another graphics card starts over.
class PipelineStorage {
 public:
  static constexpr uint32_t kVersion = 1;

  // What the stored pipelines are only good for: the modifications follow the translator's version,
  // and like the state, what the graphics card can do (clip distances, 2x MSAA, blendable formats).
  struct Compatibility {
    uint32_t modification_version = 0;
    uint32_t vendor_id = 0;
    uint32_t device_id = 0;
  };

  // A shader as the renderer has it: the microcode is in host byte order.
  struct ShaderUcode {
    xenos::ShaderType type = xenos::ShaderType::kVertex;
    uint64_t hash = 0;
    std::span<const uint32_t> ucode;
  };

  struct Contents {
    std::vector<StoredPipeline> pipelines;
    // Those the pipelines use, each once.
    std::vector<StoredShader> shaders;
  };

  PipelineStorage() = default;
  ~PipelineStorage() { Close(); }
  PipelineStorage(const PipelineStorage&) = delete;
  PipelineStorage& operator=(const PipelineStorage&) = delete;

  // Closes the files open now, opens the title's (creating them if needed) and returns what they
  // hold. Pipelines whose microcode is missing are left out. False if nothing can be stored.
  bool Open(const std::filesystem::path& cache_root, uint32_t title_id,
            const Compatibility& compatibility, Contents& contents);
  // Queues a pipeline for the file unless it is there already. Only memory is touched, so this is
  // fit for the thread issuing draws. Nothing is done while no file is open.
  void Add(const StoredPipeline& pipeline, const ShaderUcode& vertex, const ShaderUcode* pixel);
  // Whether something was added since the last Flush. Callable from any thread.
  bool HasPending();
  // Writes what was added since the last call. Callable from any thread.
  void Flush();
  void Close();

 private:
  void AddShaderLocked(const ShaderUcode& shader);
  void CloseFilesLocked();

  // Taken before pending_mutex_ where both are needed.
  std::mutex file_mutex_;
  FILE* shader_file_ = nullptr;
  FILE* pipeline_file_ = nullptr;

  std::mutex pending_mutex_;
  bool open_ = false;
  std::unordered_set<uint64_t> shader_hashes_;
  std::unordered_set<uint64_t> pipeline_hashes_;
  std::vector<uint8_t> pending_shaders_;
  std::vector<uint8_t> pending_pipelines_;
};

}  // namespace rex::graphics::native
