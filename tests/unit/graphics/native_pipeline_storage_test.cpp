// The native renderer's pipelines kept between starts: what comes back from the files, and that a
// damaged file or one from another version is never more than a cold start.

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <system_error>
#include <vector>

#include <catch2/catch_test_macros.hpp>
#include <xxhash.h>

#include <rex/math.h>

#include "../../../src/graphics/native/pipeline_storage.h"

using namespace rex::graphics;
using native::PipelineStorage;
using native::StoredPipeline;

namespace {

constexpr uint32_t kTitle = 0x12345678;
constexpr PipelineStorage::Compatibility kCompatibility{7, 0x10DE, 0x2684};
constexpr size_t kPipelineHeaderBytes = 24;
constexpr size_t kPipelineRecordBytes = 104;

struct StorageDirectory {
  std::filesystem::path root;
  explicit StorageDirectory(const char* name)
      : root(std::filesystem::temp_directory_path() / (std::string("rex_pipeline_storage_") + name)) {
    std::filesystem::remove_all(root);
  }
  ~StorageDirectory() {
    std::error_code error;
    std::filesystem::remove_all(root, error);
  }
  std::filesystem::path shaders() const { return root / "shaders" / "shareable" / "12345678.xsh"; }
  std::filesystem::path pipelines() const {
    return root / "shaders" / "shareable" / "12345678.native.vk.xpso";
  }
};

struct TestShader {
  xenos::ShaderType type;
  std::vector<uint32_t> ucode;  // Host byte order.
  uint64_t hash;
  TestShader(xenos::ShaderType type, uint32_t seed, size_t count) : type(type) {
    std::vector<uint32_t> guest;
    for (size_t i = 0; i < count; ++i) {
      ucode.push_back(seed + uint32_t(i) * 0x01020304u);
      guest.push_back(rex::byte_swap(ucode.back()));
    }
    hash = XXH3_64bits(guest.data(), guest.size() * sizeof(uint32_t));
  }
  PipelineStorage::ShaderUcode view() const { return {type, hash, ucode}; }
};

const TestShader kVertexA(xenos::ShaderType::kVertex, 0x1000, 12);
const TestShader kVertexB(xenos::ShaderType::kVertex, 0x2000, 9);
const TestShader kPixel(xenos::ShaderType::kPixel, 0x3000, 21);

StoredPipeline MakePipeline(const TestShader& vertex, const TestShader* pixel, uint64_t state0) {
  StoredPipeline pipeline;
  pipeline.vertex_hash = vertex.hash;
  pipeline.vertex_modification = 0x55;
  if (pixel) {
    pipeline.pixel_hash = pixel->hash;
    pipeline.pixel_modification = 0x66;
  }
  pipeline.state0 = state0;
  pipeline.state1 = 0x77;
  pipeline.colors = {1, 2, 3, 4};
  pipeline.binding_counts = {0, 0, 5, 6};
  return pipeline;
}

// Three pipelines, two of them with the pixel shader.
std::vector<StoredPipeline> FillStorage(const StorageDirectory& directory) {
  const std::vector<StoredPipeline> pipelines = {MakePipeline(kVertexA, &kPixel, 1),
                                                 MakePipeline(kVertexA, nullptr, 2),
                                                 MakePipeline(kVertexB, &kPixel, 3)};
  PipelineStorage storage;
  PipelineStorage::Contents contents;
  REQUIRE(storage.Open(directory.root, kTitle, kCompatibility, contents));
  CHECK(contents.pipelines.empty());
  const auto pixel = kPixel.view();
  storage.Add(pipelines[0], kVertexA.view(), &pixel);
  storage.Add(pipelines[1], kVertexA.view(), nullptr);
  storage.Flush();
  storage.Add(pipelines[2], kVertexB.view(), &pixel);
  // Drawn with again: not stored twice.
  storage.Add(pipelines[0], kVertexA.view(), &pixel);
  return pipelines;
}

PipelineStorage::Contents ReadStorage(const StorageDirectory& directory,
                                      PipelineStorage::Compatibility compatibility = kCompatibility) {
  PipelineStorage storage;
  PipelineStorage::Contents contents;
  CHECK(storage.Open(directory.root, kTitle, compatibility, contents));
  return contents;
}

std::vector<char> ReadBytes(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  return {std::istreambuf_iterator<char>(file), std::istreambuf_iterator<char>()};
}

void WriteBytes(const std::filesystem::path& path, const std::vector<char>& bytes) {
  std::ofstream file(path, std::ios::binary | std::ios::trunc);
  file.write(bytes.data(), std::streamsize(bytes.size()));
}

}  // namespace

TEST_CASE("Native stored pipelines come back with their microcode", "[gpu][native]") {
  const StorageDirectory directory("round_trip");
  const auto pipelines = FillStorage(directory);
  CHECK(std::filesystem::file_size(directory.pipelines()) ==
        kPipelineHeaderBytes + 3 * kPipelineRecordBytes);
  const auto contents = ReadStorage(directory);
  CHECK(contents.pipelines == pipelines);
  REQUIRE(contents.shaders.size() == 3);
  for (const TestShader* expected : {&kVertexA, &kVertexB, &kPixel}) {
    const auto found =
        std::find_if(contents.shaders.begin(), contents.shaders.end(),
                     [expected](const auto& shader) { return shader.hash == expected->hash; });
    REQUIRE(found != contents.shaders.end());
    CHECK(found->type == expected->type);
    REQUIRE(found->ucode.size() == expected->ucode.size());
    // Guest byte order, as the shaders the game loads.
    CHECK(rex::byte_swap(found->ucode[1]) == expected->ucode[1]);
  }
  // Opening an intact file leaves it as it is.
  CHECK(std::filesystem::file_size(directory.pipelines()) ==
        kPipelineHeaderBytes + 3 * kPipelineRecordBytes);
}

TEST_CASE("Native stored pipelines are in the file without a close once flushed",
          "[gpu][native]") {
  const StorageDirectory directory("killed");
  PipelineStorage storage;
  PipelineStorage::Contents contents;
  CHECK_FALSE(storage.HasPending());
  REQUIRE(storage.Open(directory.root, kTitle, kCompatibility, contents));
  const auto pipeline = MakePipeline(kVertexA, nullptr, 1);
  storage.Add(pipeline, kVertexA.view(), nullptr);
  CHECK(storage.HasPending());
  CHECK(std::filesystem::file_size(directory.pipelines()) == kPipelineHeaderBytes);
  storage.Flush();
  CHECK_FALSE(storage.HasPending());
  // A game that ends without closing leaves this much.
  CHECK(std::filesystem::file_size(directory.pipelines()) ==
        kPipelineHeaderBytes + kPipelineRecordBytes);
  storage.Add(pipeline, kVertexA.view(), nullptr);
  CHECK_FALSE(storage.HasPending());
}

TEST_CASE("Native stored pipelines of another version or card are left behind", "[gpu][native]") {
  for (const PipelineStorage::Compatibility other :
       {PipelineStorage::Compatibility{8, 0x10DE, 0x2684},
        PipelineStorage::Compatibility{7, 0x1002, 0x2684},
        PipelineStorage::Compatibility{7, 0x10DE, 0x2685}}) {
    const StorageDirectory directory("other");
    FillStorage(directory);
    const auto shader_bytes = std::filesystem::file_size(directory.shaders());
    CHECK(ReadStorage(directory, other).pipelines.empty());
    CHECK(std::filesystem::file_size(directory.pipelines()) == kPipelineHeaderBytes);
    // The microcode is not of one version or card, and the other renderers use it too.
    CHECK(std::filesystem::file_size(directory.shaders()) == shader_bytes);
  }
}

TEST_CASE("Native damaged pipeline storage is cut off after its last good record",
          "[gpu][native]") {
  const StorageDirectory directory("damaged");
  const auto pipelines = FillStorage(directory);
  const auto good = ReadBytes(directory.pipelines());
  const std::vector<StoredPipeline> first_only = {pipelines[0]};

  // A write that was interrupted.
  auto bytes = good;
  bytes.resize(kPipelineHeaderBytes + kPipelineRecordBytes + 40);
  WriteBytes(directory.pipelines(), bytes);
  CHECK(ReadStorage(directory).pipelines == first_only);
  CHECK(std::filesystem::file_size(directory.pipelines()) ==
        kPipelineHeaderBytes + kPipelineRecordBytes);

  // A flipped bit in the second record.
  bytes = good;
  bytes[kPipelineHeaderBytes + kPipelineRecordBytes + 50] ^= 4;
  WriteBytes(directory.pipelines(), bytes);
  CHECK(ReadStorage(directory).pipelines == first_only);

  // Not one of ours, shorter than a header, and empty.
  for (const size_t size : {size_t(500), size_t(5), size_t(0)}) {
    WriteBytes(directory.pipelines(), std::vector<char>(size, 'x'));
    CHECK(ReadStorage(directory).pipelines.empty());
    CHECK(std::filesystem::file_size(directory.pipelines()) == kPipelineHeaderBytes);
  }

  // It is usable again afterwards.
  FillStorage(directory);
  CHECK(ReadStorage(directory).pipelines == pipelines);
}

TEST_CASE("Native stored pipelines without their microcode are left out until drawn with again",
          "[gpu][native]") {
  const StorageDirectory directory("no_microcode");
  const auto pipelines = FillStorage(directory);
  // The last shader stored is the second vertex shader; its size claims more than the file has.
  auto bytes = ReadBytes(directory.shaders());
  bytes.resize(bytes.size() - 4);
  WriteBytes(directory.shaders(), bytes);
  const std::vector<StoredPipeline> first_two = {pipelines[0], pipelines[1]};
  {
    PipelineStorage storage;
    PipelineStorage::Contents contents;
    REQUIRE(storage.Open(directory.root, kTitle, kCompatibility, contents));
    CHECK(contents.pipelines == first_two);
    const auto pixel = kPixel.view();
    storage.Add(pipelines[2], kVertexB.view(), &pixel);
  }
  // The record is in the file twice now and comes back once.
  CHECK(ReadStorage(directory).pipelines == pipelines);
}

TEST_CASE("Native pipeline storage ignores what it cannot write", "[gpu][native]") {
  const StorageDirectory directory("no_directory");
  PipelineStorage storage;
  const auto pixel = kPixel.view();
  // Never opened.
  storage.Add(MakePipeline(kVertexA, &kPixel, 1), kVertexA.view(), &pixel);
  storage.Flush();
  // A file where the directory should be.
  std::filesystem::create_directories(directory.root);
  WriteBytes(directory.root / "shaders", {'x'});
  PipelineStorage::Contents contents;
  CHECK_FALSE(storage.Open(directory.root, kTitle, kCompatibility, contents));
  storage.Add(MakePipeline(kVertexA, &kPixel, 1), kVertexA.view(), &pixel);
  storage.Close();
  CHECK(contents.pipelines.empty());
}

TEST_CASE("Native stored pipelines are only used where a draw could make them", "[gpu][native]") {
  const auto state0 = [](uint64_t samples, uint64_t buffers, uint64_t colors) {
    return (samples << 11) | (buffers << 45) | (colors << 8);
  };
  CHECK(native::IsStoredPipelineUsable(state0(1, 4, 1), 4, false));
  CHECK(native::IsStoredPipelineUsable(state0(4, 4, 4), 4, false));
  CHECK(native::IsStoredPipelineUsable(state0(2, 4, 0), 4, true));
  CHECK_FALSE(native::IsStoredPipelineUsable(state0(2, 4, 0), 4, false));
  CHECK_FALSE(native::IsStoredPipelineUsable(state0(0, 4, 1), 4, true));
  CHECK_FALSE(native::IsStoredPipelineUsable(state0(3, 4, 1), 4, true));
  CHECK_FALSE(native::IsStoredPipelineUsable(state0(1, 1, 1), 4, true));
  CHECK_FALSE(native::IsStoredPipelineUsable(state0(1, 4, 5), 4, true));
  CHECK_FALSE(native::IsStoredPipelineUsable(state0(1, 4, 1) | (uint64_t(1) << 51), 4, true));
}
