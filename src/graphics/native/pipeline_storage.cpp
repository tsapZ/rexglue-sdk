#include "pipeline_storage.h"

#include <cstring>
#include <system_error>
#include <unordered_map>
#include <utility>

#include <fmt/format.h>
#include <xxhash.h>

#include <rex/filesystem.h>
#include <rex/logging.h>
#include <rex/math.h>
#include <rex/memory/utils.h>
#include <rex/platform.h>

namespace rex::graphics::native {
namespace {

// The .xsh file of the D3D12 and Vulkan pipeline caches (ShaderStoredHeader there): the same
// layout, magic and version, so all renderers add to one file per title.
struct ShaderFileHeader {
  static constexpr uint32_t kMagic = 0x48534558;  // "XESH"
  static constexpr uint32_t kVersion = 0x20201219;
  uint32_t magic = kMagic;
  uint32_t version_swapped = rex::byte_swap(kVersion);
};
REXPACKEDSTRUCT(ShaderRecordHeader, {
  uint64_t ucode_data_hash;
  uint32_t ucode_dword_count : 31;
  xenos::ShaderType type : 1;
});
static_assert(sizeof(ShaderRecordHeader) == 12);

struct PipelineFileHeader {
  static constexpr uint32_t kMagic = 0x53504558;     // "XEPS"
  static constexpr uint32_t kMagicApi = 0x5654414E;  // "NATV"
  uint32_t magic = kMagic;
  uint32_t magic_api = kMagicApi;
  uint32_t version = PipelineStorage::kVersion;
  uint32_t modification_version = 0;
  uint32_t vendor_id = 0;
  uint32_t device_id = 0;
  bool operator==(const PipelineFileHeader&) const = default;
};
static_assert(sizeof(PipelineFileHeader) == 24);

struct PipelineRecord {
  uint64_t hash;
  StoredPipeline pipeline;
};
static_assert(sizeof(PipelineRecord) == 104);

uint64_t HashPipeline(const StoredPipeline& pipeline) {
  return XXH3_64bits(&pipeline, sizeof(pipeline));
}

std::vector<uint8_t> ReadWholeFile(FILE* file) {
  // A title's shaders take a few hundred kilobytes; anything near this is not one of our files.
  constexpr int64_t kMaxSize = int64_t(256) << 20;
  std::vector<uint8_t> bytes;
  if (!rex::filesystem::Seek(file, 0, SEEK_END)) {
    return bytes;
  }
  const int64_t size = rex::filesystem::Tell(file);
  if (size <= 0 || size > kMaxSize || !rex::filesystem::Seek(file, 0, SEEK_SET)) {
    return bytes;
  }
  bytes.resize(size_t(size));
  bytes.resize(fread(bytes.data(), 1, bytes.size(), file));
  return bytes;
}

template <typename T>
T ReadAt(std::span<const uint8_t> bytes, size_t offset) {
  T value;
  std::memcpy(static_cast<void*>(&value), bytes.data() + offset, sizeof(T));
  return value;
}

template <typename T>
void Append(std::vector<uint8_t>& bytes, const T& value) {
  const auto* data = reinterpret_cast<const uint8_t*>(&value);
  bytes.insert(bytes.end(), data, data + sizeof(T));
}

bool WriteAll(FILE* file, std::span<const uint8_t> bytes) {
  return bytes.empty() ||
         (fwrite(bytes.data(), 1, bytes.size(), file) == bytes.size() && fflush(file) == 0);
}

// Cuts the file off after its good records, or starts it over with the header if there are none.
template <typename Header>
bool KeepValidBytes(FILE* file, const Header& header, size_t valid_bytes) {
  if (valid_bytes) {
    // Also moves the stream from reading to writing.
    return rex::filesystem::TruncateStdioFile(file, valid_bytes) &&
           rex::filesystem::Seek(file, 0, SEEK_END);
  }
  return rex::filesystem::TruncateStdioFile(file, 0) &&
         WriteAll(file, std::span(reinterpret_cast<const uint8_t*>(&header), sizeof(header)));
}

}  // namespace

bool PipelineStorage::Open(const std::filesystem::path& cache_root, uint32_t title_id,
                           const Compatibility& compatibility, Contents& contents) {
  contents = {};
  Close();
  const auto directory = cache_root / "shaders" / "shareable";
  std::error_code error;
  std::filesystem::create_directories(directory, error);
  if (error) {
    REXGPU_WARN("Native Vulkan: no pipeline storage, could not create {}: {}",
                rex::path_to_utf8(directory), error.message());
    return false;
  }
  std::lock_guard<std::mutex> file_lock(file_mutex_);
  const auto shader_path = directory / fmt::format("{:08X}.xsh", title_id);
  const auto pipeline_path = directory / fmt::format("{:08X}.native.vk.xpso", title_id);
  shader_file_ = rex::filesystem::OpenFile(shader_path, "a+b");
  pipeline_file_ = rex::filesystem::OpenFile(pipeline_path, "a+b");
  if (!shader_file_ || !pipeline_file_) {
    REXGPU_WARN("Native Vulkan: no pipeline storage, could not open {}",
                rex::path_to_utf8(shader_file_ ? pipeline_path : shader_path));
    CloseFilesLocked();
    return false;
  }

  // Pipelines. All are read before any shader, to know which microcode is needed.
  PipelineFileHeader pipeline_header;
  pipeline_header.modification_version = compatibility.modification_version;
  pipeline_header.vendor_id = compatibility.vendor_id;
  pipeline_header.device_id = compatibility.device_id;
  std::vector<StoredPipeline> pipelines;
  // The stage of each needed shader, by hash.
  std::unordered_map<uint64_t, xenos::ShaderType> needed_shaders;
  size_t valid_pipeline_bytes = 0;
  {
    const std::vector<uint8_t> bytes = ReadWholeFile(pipeline_file_);
    if (bytes.size() >= sizeof(pipeline_header) &&
        ReadAt<PipelineFileHeader>(bytes, 0) == pipeline_header) {
      valid_pipeline_bytes = sizeof(pipeline_header);
      while (bytes.size() - valid_pipeline_bytes >= sizeof(PipelineRecord)) {
        const auto record = ReadAt<PipelineRecord>(bytes, valid_pipeline_bytes);
        if (HashPipeline(record.pipeline) != record.hash) {
          break;
        }
        valid_pipeline_bytes += sizeof(PipelineRecord);
        pipelines.push_back(record.pipeline);
        needed_shaders.emplace(record.pipeline.vertex_hash, xenos::ShaderType::kVertex);
        if (record.pipeline.pixel_hash) {
          needed_shaders.emplace(record.pipeline.pixel_hash, xenos::ShaderType::kPixel);
        }
      }
    }
    if (valid_pipeline_bytes != bytes.size()) {
      const char* reason = "damaged";
      if (!valid_pipeline_bytes && bytes.size() >= sizeof(PipelineFileHeader)) {
        const auto found = ReadAt<PipelineFileHeader>(bytes, 0);
        if (found.magic == pipeline_header.magic && found.magic_api == pipeline_header.magic_api) {
          reason = found.version != pipeline_header.version ||
                           found.modification_version != pipeline_header.modification_version
                       ? "from another version of the renderer"
                       : "from another graphics card";
        }
      }
      REXGPU_INFO(
          "Native Vulkan: {} bytes of the stored pipeline list are {}, starting over after {} "
          "pipelines",
          bytes.size() - valid_pipeline_bytes, reason, pipelines.size());
    }
  }

  // Shaders.
  std::unordered_set<uint64_t> shader_hashes;
  const ShaderFileHeader shader_header;
  size_t valid_shader_bytes = 0;
  {
    const std::vector<uint8_t> bytes = ReadWholeFile(shader_file_);
    if (bytes.size() >= sizeof(shader_header) &&
        !std::memcmp(bytes.data(), &shader_header, sizeof(shader_header))) {
      valid_shader_bytes = sizeof(shader_header);
      while (bytes.size() - valid_shader_bytes >= sizeof(ShaderRecordHeader)) {
        const auto record = ReadAt<ShaderRecordHeader>(bytes, valid_shader_bytes);
        const size_t ucode_offset = valid_shader_bytes + sizeof(record);
        const size_t ucode_bytes = size_t(record.ucode_dword_count) * sizeof(uint32_t);
        if (ucode_bytes > bytes.size() - ucode_offset ||
            XXH3_64bits(bytes.data() + ucode_offset, ucode_bytes) != record.ucode_data_hash) {
          break;
        }
        valid_shader_bytes = ucode_offset + ucode_bytes;
        const uint64_t hash = record.ucode_data_hash;
        const auto needed = needed_shaders.find(hash);
        if (!shader_hashes.insert(hash).second || !ucode_bytes || needed == needed_shaders.end() ||
            needed->second != record.type) {
          continue;
        }
        StoredShader& shader = contents.shaders.emplace_back();
        shader.type = record.type;
        shader.hash = hash;
        shader.ucode.resize(record.ucode_dword_count);
        std::memcpy(shader.ucode.data(), bytes.data() + ucode_offset, ucode_bytes);
        // What is left in the map in the end is missing.
        needed_shaders.erase(needed);
      }
    }
  }

  std::unordered_set<uint64_t> pipeline_hashes;
  for (const StoredPipeline& pipeline : pipelines) {
    // One without its microcode is stored again, with it, when it is drawn with.
    if (!needed_shaders.contains(pipeline.vertex_hash) &&
        (!pipeline.pixel_hash || !needed_shaders.contains(pipeline.pixel_hash)) &&
        pipeline_hashes.insert(HashPipeline(pipeline)).second) {
      contents.pipelines.push_back(pipeline);
    }
  }

  if (!KeepValidBytes(shader_file_, shader_header, valid_shader_bytes) ||
      !KeepValidBytes(pipeline_file_, pipeline_header, valid_pipeline_bytes)) {
    REXGPU_WARN("Native Vulkan: could not write the pipeline storage in {}",
                rex::path_to_utf8(directory));
    // What was read is good, there will just be nothing new.
    CloseFilesLocked();
    return false;
  }
  std::lock_guard<std::mutex> pending_lock(pending_mutex_);
  shader_hashes_ = std::move(shader_hashes);
  pipeline_hashes_ = std::move(pipeline_hashes);
  open_ = true;
  return true;
}

void PipelineStorage::AddShaderLocked(const ShaderUcode& shader) {
  if (!shader_hashes_.insert(shader.hash).second) {
    return;
  }
  ShaderRecordHeader header;
  header.ucode_data_hash = shader.hash;
  header.ucode_dword_count = uint32_t(shader.ucode.size());
  header.type = shader.type;
  Append(pending_shaders_, header);
  // Stored as the guest has it: the hash is of those bytes.
  const size_t offset = pending_shaders_.size();
  pending_shaders_.resize(offset + shader.ucode.size_bytes());
  memory::copy_and_swap_32_unaligned(pending_shaders_.data() + offset, shader.ucode.data(),
                                     shader.ucode.size());
}

void PipelineStorage::Add(const StoredPipeline& pipeline, const ShaderUcode& vertex,
                          const ShaderUcode* pixel) {
  std::lock_guard<std::mutex> pending_lock(pending_mutex_);
  if (!open_) {
    return;
  }
  const PipelineRecord record{HashPipeline(pipeline), pipeline};
  if (!pipeline_hashes_.insert(record.hash).second) {
    return;
  }
  AddShaderLocked(vertex);
  if (pixel) {
    AddShaderLocked(*pixel);
  }
  Append(pending_pipelines_, record);
}

bool PipelineStorage::HasPending() {
  std::lock_guard<std::mutex> pending_lock(pending_mutex_);
  return !pending_pipelines_.empty();
}

void PipelineStorage::Flush() {
  std::lock_guard<std::mutex> file_lock(file_mutex_);
  std::vector<uint8_t> shaders;
  std::vector<uint8_t> pipelines;
  {
    std::lock_guard<std::mutex> pending_lock(pending_mutex_);
    shaders.swap(pending_shaders_);
    pipelines.swap(pending_pipelines_);
  }
  if (!shader_file_ || !pipeline_file_) {
    return;
  }
  // The shaders first: a pipeline in the file has its microcode in the other one.
  if (!WriteAll(shader_file_, shaders) || !WriteAll(pipeline_file_, pipelines)) {
    REXGPU_WARN("Native Vulkan: could not write the pipeline storage, nothing more is stored");
    CloseFilesLocked();
  }
}

void PipelineStorage::Close() {
  Flush();
  std::lock_guard<std::mutex> file_lock(file_mutex_);
  CloseFilesLocked();
}

void PipelineStorage::CloseFilesLocked() {
  for (FILE** file : {&shader_file_, &pipeline_file_}) {
    if (*file) {
      fclose(*file);
      *file = nullptr;
    }
  }
  std::lock_guard<std::mutex> pending_lock(pending_mutex_);
  open_ = false;
  shader_hashes_.clear();
  pipeline_hashes_.clear();
  pending_shaders_.clear();
  pending_pipelines_.clear();
}

}  // namespace rex::graphics::native
