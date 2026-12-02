// Tests for rexgpu-native units that need a Vulkan device: NativeTargetCache creates real
// ColorImages. They skip when no device can be created; CTest points them at Mesa's lavapipe
// when it is installed.

#include <catch2/catch_test_macros.hpp>

#include <array>
#include <bit>
#include <cstring>
#include <memory>
#include <vector>

#include <rex/graphics/pipeline/shader/shader.h>
#include <rex/ui/temporal_upscaler.h>
#include <rex/ui/vulkan/mem_alloc.h>
#include <rex/ui/vulkan/provider.h>
#include <rex/ui/vulkan/util.h>

#include "color_image.h"
#include "edram_depth_clear_spirv.h"
#include "target_cache.h"

using namespace rex;
using namespace rex::graphics;
using native::ColorImage;
using native::NativeTargetCache;

namespace {

constexpr uint32_t kTileCount = 2048;
// 1280 pixels: 16 EDRAM tiles per row at 1x 32bpp; the D3D9 4x-MSAA clear of such a target
// uses half the pitch (640) at 4x.
constexpr uint32_t kPitch = 1280;
constexpr uint32_t kPitch4x = 640;
constexpr VkFormat kColor = VK_FORMAT_R8G8B8A8_UNORM;
constexpr VkFormat kDepth = VK_FORMAT_D32_SFLOAT_S8_UINT;
constexpr VkImageAspectFlags kDepthAspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;

struct VulkanContext {
  std::unique_ptr<ui::vulkan::VulkanProvider> provider;
  VmaAllocator allocator = VK_NULL_HANDLE;

  VulkanContext() {
    provider = ui::vulkan::VulkanProvider::Create(true, false);
    if (provider && provider->vulkan_device()) {
      allocator = ui::vulkan::CreateVmaAllocator(provider->vulkan_device(), false);
    }
  }
  ~VulkanContext() {
    if (allocator != VK_NULL_HANDLE) {
      vmaDestroyAllocator(allocator);
    }
  }
  bool ok() const { return provider && provider->vulkan_device() && allocator != VK_NULL_HANDLE; }
  const ui::vulkan::VulkanDevice& device() const { return *provider->vulkan_device(); }
};

VulkanContext& Context() {
  static VulkanContext context;
  return context;
}

#define REQUIRE_VULKAN()                                     \
  do {                                                       \
    if (!Context().ok()) {                                   \
      SKIP("no Vulkan device (install Mesa lavapipe)");      \
    }                                                        \
  } while (false)

// What the target cache asked the command processor to queue, in order.
struct Queued {
  enum class Kind { kClear, kTransfer } kind;
  const ColorImage* target;  // Cleared image, or transfer destination.
  const ColorImage* source;  // Transfer source.
  size_t copies;
};

// A vertex shader object for the clear draws; the target cache only passes it on.
struct ClearShader {
  std::array<uint32_t, 3> ucode{};
  Shader shader{xenos::ShaderType::kVertex, 1, ucode.data(), ucode.size(), std::endian::native};
  const Shader::Translation* translation = shader.GetOrCreateTranslation(0);
};

struct Harness {
  native::SubmissionClock clock;
  std::vector<Queued> queued;
  std::shared_ptr<ColorImage> keep;
  ClearShader clear_shader;
  NativeTargetCache cache;

  Harness()
      : cache(Context().device(), Context().allocator, clock, 1, 1, false,
              [this](const native::DrawInput&, std::span<const uint32_t>,
                     const Shader::Translation&, const Shader::Translation*, uint32_t,
                     const std::shared_ptr<ColorImage>& image) {
                queued.push_back({Queued::Kind::kClear, image.get(), nullptr, 0});
              },
              [this](const std::shared_ptr<ColorImage>& source,
                     const std::shared_ptr<ColorImage>& destination,
                     std::vector<VkImageCopy> copies) {
                queued.push_back(
                    {Queued::Kind::kTransfer, destination.get(), source.get(), copies.size()});
              }) {}

  std::shared_ptr<ColorImage> Color(uint32_t tile, uint32_t used_height,
                                    xenos::MsaaSamples samples = xenos::MsaaSamples::k1X,
                                    uint32_t pitch = kPitch) {
    return cache.FindTarget(tile, pitch, samples, kColor, VK_IMAGE_ASPECT_COLOR_BIT, false,
                            kTileCount, keep, used_height, false);
  }
  std::shared_ptr<ColorImage> Depth(uint32_t tile, uint32_t used_height,
                                    xenos::MsaaSamples samples = xenos::MsaaSamples::k1X,
                                    uint32_t pitch = kPitch) {
    return cache.FindTarget(tile, pitch, samples, kDepth, kDepthAspects, false, kTileCount, keep,
                            used_height, false);
  }

  // A D3D9-style 4x-MSAA depth clear of `used_height_4x` rows at `tile`; `depth_write` and the
  // scissor height vary so that a newer clear does or does not cover an older one.
  std::shared_ptr<NativeTargetCache::PendingFastClear> DepthClear(uint32_t scissor_height,
                                                                  bool depth_write = true) {
    auto clear = std::make_shared<NativeTargetCache::PendingFastClear>();
    clear->input.depth_format = kDepth;
    clear->input.depth_stencil.depthTestEnable = VK_TRUE;
    clear->input.depth_stencil.depthWriteEnable = depth_write ? VK_TRUE : VK_FALSE;
    clear->input.depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    clear->input.viewport.xy_extent[0] = kPitch4x;
    clear->input.viewport.xy_extent[1] = 360;
    clear->input.scissor.extent[0] = kPitch4x;
    clear->input.scissor.extent[1] = scissor_height;
    clear->indices = {0, 1, 2};
    clear->vertex = clear_shader.translation;
    clear->depth_format = xenos::DepthRenderTargetFormat::kD24S8;
    return clear;
  }

  size_t Count(Queued::Kind kind, const ColorImage* target) const {
    size_t n = 0;
    for (const auto& q : queued) {
      n += q.kind == kind && q.target == target;
    }
    return n;
  }
};

constexpr uint32_t kPitchTiles4x = 16;  // GetSurfacePitchTiles(640, k4X, false)

// A full-screen triangle whose clip-space z comes from a push constant, so the
// clear's depth24 is exact. The push constant block begins with the members
// edram_depth_clear.frag reads, followed by the depth:
//
//   #version 450
//   layout(push_constant) uniform ClearPush {
//     uvec2 clear;  // stencil and format, read by the fragment stage
//     float depth;  // clip-space z
//   } pc;
//   void main() {
//     vec2 p = vec2(float((gl_VertexIndex << 1) & 2), float(gl_VertexIndex & 2));
//     gl_Position = vec4(p * 2.0 - 1.0, pc.depth, 1.0);
//   }
//
// scripts/build_native_shaders.py builds only the production shaders, so the
// output of `glslangValidator -V -S vert fullscreen_z.vert -o out.spv` is
// embedded here instead.
constexpr uint32_t kFullscreenZVertex[] = {
    0x07230203, 0x00010000, 0x0008000b, 0x00000031, 0x00000000, 0x00020011, 0x00000001, 0x0006000b,
    0x00000001, 0x4c534c47, 0x6474732e, 0x3035342e, 0x00000000, 0x0003000e, 0x00000000, 0x00000001,
    0x0007000f, 0x00000000, 0x00000004, 0x6e69616d, 0x00000000, 0x0000000c, 0x0000001d, 0x00030003,
    0x00000002, 0x000001c2, 0x00040005, 0x00000004, 0x6e69616d, 0x00000000, 0x00030005, 0x00000009,
    0x00000070, 0x00060005, 0x0000000c, 0x565f6c67, 0x65747265, 0x646e4978, 0x00007865, 0x00060005,
    0x0000001b, 0x505f6c67, 0x65567265, 0x78657472, 0x00000000, 0x00060006, 0x0000001b, 0x00000000,
    0x505f6c67, 0x7469736f, 0x006e6f69, 0x00070006, 0x0000001b, 0x00000001, 0x505f6c67, 0x746e696f,
    0x657a6953, 0x00000000, 0x00070006, 0x0000001b, 0x00000002, 0x435f6c67, 0x4470696c, 0x61747369,
    0x0065636e, 0x00070006, 0x0000001b, 0x00000003, 0x435f6c67, 0x446c6c75, 0x61747369, 0x0065636e,
    0x00030005, 0x0000001d, 0x00000000, 0x00050005, 0x00000026, 0x61656c43, 0x73755072, 0x00000068,
    0x00050006, 0x00000026, 0x00000000, 0x61656c63, 0x00000072, 0x00050006, 0x00000026, 0x00000001,
    0x74706564, 0x00000068, 0x00030005, 0x00000028, 0x00006370, 0x00040047, 0x0000000c, 0x0000000b,
    0x0000002a, 0x00030047, 0x0000001b, 0x00000002, 0x00050048, 0x0000001b, 0x00000000, 0x0000000b,
    0x00000000, 0x00050048, 0x0000001b, 0x00000001, 0x0000000b, 0x00000001, 0x00050048, 0x0000001b,
    0x00000002, 0x0000000b, 0x00000003, 0x00050048, 0x0000001b, 0x00000003, 0x0000000b, 0x00000004,
    0x00030047, 0x00000026, 0x00000002, 0x00050048, 0x00000026, 0x00000000, 0x00000023, 0x00000000,
    0x00050048, 0x00000026, 0x00000001, 0x00000023, 0x00000008, 0x00020013, 0x00000002, 0x00030021,
    0x00000003, 0x00000002, 0x00030016, 0x00000006, 0x00000020, 0x00040017, 0x00000007, 0x00000006,
    0x00000002, 0x00040020, 0x00000008, 0x00000007, 0x00000007, 0x00040015, 0x0000000a, 0x00000020,
    0x00000001, 0x00040020, 0x0000000b, 0x00000001, 0x0000000a, 0x0004003b, 0x0000000b, 0x0000000c,
    0x00000001, 0x0004002b, 0x0000000a, 0x0000000e, 0x00000001, 0x0004002b, 0x0000000a, 0x00000010,
    0x00000002, 0x00040017, 0x00000017, 0x00000006, 0x00000004, 0x00040015, 0x00000018, 0x00000020,
    0x00000000, 0x0004002b, 0x00000018, 0x00000019, 0x00000001, 0x0004001c, 0x0000001a, 0x00000006,
    0x00000019, 0x0006001e, 0x0000001b, 0x00000017, 0x00000006, 0x0000001a, 0x0000001a, 0x00040020,
    0x0000001c, 0x00000003, 0x0000001b, 0x0004003b, 0x0000001c, 0x0000001d, 0x00000003, 0x0004002b,
    0x0000000a, 0x0000001e, 0x00000000, 0x0004002b, 0x00000006, 0x00000020, 0x40000000, 0x0004002b,
    0x00000006, 0x00000022, 0x3f800000, 0x00040017, 0x00000025, 0x00000018, 0x00000002, 0x0004001e,
    0x00000026, 0x00000025, 0x00000006, 0x00040020, 0x00000027, 0x00000009, 0x00000026, 0x0004003b,
    0x00000027, 0x00000028, 0x00000009, 0x00040020, 0x00000029, 0x00000009, 0x00000006, 0x00040020,
    0x0000002f, 0x00000003, 0x00000017, 0x00050036, 0x00000002, 0x00000004, 0x00000000, 0x00000003,
    0x000200f8, 0x00000005, 0x0004003b, 0x00000008, 0x00000009, 0x00000007, 0x0004003d, 0x0000000a,
    0x0000000d, 0x0000000c, 0x000500c4, 0x0000000a, 0x0000000f, 0x0000000d, 0x0000000e, 0x000500c7,
    0x0000000a, 0x00000011, 0x0000000f, 0x00000010, 0x0004006f, 0x00000006, 0x00000012, 0x00000011,
    0x0004003d, 0x0000000a, 0x00000013, 0x0000000c, 0x000500c7, 0x0000000a, 0x00000014, 0x00000013,
    0x00000010, 0x0004006f, 0x00000006, 0x00000015, 0x00000014, 0x00050050, 0x00000007, 0x00000016,
    0x00000012, 0x00000015, 0x0003003e, 0x00000009, 0x00000016, 0x0004003d, 0x00000007, 0x0000001f,
    0x00000009, 0x0005008e, 0x00000007, 0x00000021, 0x0000001f, 0x00000020, 0x00050050, 0x00000007,
    0x00000023, 0x00000022, 0x00000022, 0x00050083, 0x00000007, 0x00000024, 0x00000021, 0x00000023,
    0x00050041, 0x00000029, 0x0000002a, 0x00000028, 0x0000000e, 0x0004003d, 0x00000006, 0x0000002b,
    0x0000002a, 0x00050051, 0x00000006, 0x0000002c, 0x00000024, 0x00000000, 0x00050051, 0x00000006,
    0x0000002d, 0x00000024, 0x00000001, 0x00070050, 0x00000017, 0x0000002e, 0x0000002c, 0x0000002d,
    0x0000002b, 0x00000022, 0x00050041, 0x0000002f, 0x00000030, 0x0000001d, 0x0000001e, 0x0003003e,
    0x00000030, 0x0000002e, 0x000100fd, 0x00010038,
};

struct ClearPushConstants {
  uint32_t stencil;
  uint32_t format;
  float depth;
};
static_assert(sizeof(ClearPushConstants) == 12);

// The pending clear the command processor records for a D3D9-style 4x-MSAA
// depth-only rectangle list over a 1x/2x target, in the state
// IsEdramDepthClearToColor accepts, clearing 360 rows at 4x (720 at 1x).
std::shared_ptr<NativeTargetCache::PendingFastClear> MakeDepthClear(
    const Shader::Translation* vertex, uint32_t stencil) {
  reg::RB_DEPTHCONTROL depth_control{};
  depth_control.z_enable = 1;
  depth_control.z_write_enable = 1;
  depth_control.zfunc = xenos::CompareFunction::kAlways;
  depth_control.stencil_enable = 1;
  depth_control.stencilfunc = xenos::CompareFunction::kAlways;
  depth_control.stencilzpass = xenos::StencilOp::kReplace;
  CHECK(native::IsEdramDepthClearToColor(xenos::DepthRenderTargetFormat::kD24S8, depth_control,
                                         0xFF));

  auto clear = std::make_shared<NativeTargetCache::PendingFastClear>();
  native::DrawInput& input = clear->input;
  input.samples = VK_SAMPLE_COUNT_4_BIT;
  input.depth_format = kDepth;
  input.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  input.viewport.xy_extent[0] = kPitch4x;
  input.viewport.xy_extent[1] = 360;
  input.viewport.z_min = 0.0f;
  input.viewport.z_max = 1.0f;
  input.viewport.ndc_scale[0] = 1.0f;
  input.viewport.ndc_scale[1] = 1.0f;
  input.viewport.ndc_scale[2] = 1.0f;
  input.scissor.extent[0] = kPitch4x;
  input.scissor.extent[1] = 360;
  clear->indices = {0, 1, 2};
  clear->vertex = vertex;
  clear->depth_format = xenos::DepthRenderTargetFormat::kD24S8;
  clear->color_clear_capable = true;
  clear->clear_stencil = stencil;
  return clear;
}

// Runs the production path of a clear that arrives before its 1x target exists:
// the cache defers it, FindTarget creates the color image (with its integer view
// when the device supports one) and applying the pending clear queues the
// replay draw recorded here.
struct ClearReplayHarness {
  native::SubmissionClock clock;
  ClearShader clear_shader;
  std::shared_ptr<ColorImage> image;
  native::DrawInput input;
  size_t queued_draws = 0;
  NativeTargetCache cache;

  ClearReplayHarness()
      : cache(Context().device(), Context().allocator, clock, 1, 1, false,
              [this](const native::DrawInput& queued, std::span<const uint32_t> indices,
                     const Shader::Translation&, const Shader::Translation* pixel,
                     uint32_t rt_index, const std::shared_ptr<ColorImage>& target) {
                CHECK(indices.size() == 3);
                CHECK(pixel == nullptr);
                CHECK(rt_index == 0);
                CHECK(queued_draws == 0);
                ++queued_draws;
                input = queued;
                image = target;
              },
              [](const std::shared_ptr<ColorImage>&, const std::shared_ptr<ColorImage>&,
                 std::vector<VkImageCopy>) { FAIL("the clear must not move tiles"); }) {}

  std::shared_ptr<ColorImage> Cleared(VkFormat format, uint32_t stencil) {
    cache.DeferAliasedFastClear(0, kPitchTiles4x,
                                MakeDepthClear(clear_shader.translation, stencil), false);
    return cache.FindTarget(0, kPitch, xenos::MsaaSamples::k1X, format,
                            VK_IMAGE_ASPECT_COLOR_BIT, false, kTileCount, nullptr, 0, false);
  }
};

struct ShaderModuleSource {
  const uint32_t* code;
  size_t size;
};

// The clear fragment shader the production DrawPass selects for an attachment,
// through the same helper it uses.
ShaderModuleSource GetClearFragmentShader(VkFormat attachment_format) {
  switch (native::GetEdramClearColorUintShader(attachment_format)) {
    case native::EdramClearColorUintShader::kRg16f:
      return {native::kEdramDepthClearRg16fUint, sizeof(native::kEdramDepthClearRg16fUint)};
    case native::EdramClearColorUintShader::kR32f:
      return {native::kEdramDepthClearR32fUint, sizeof(native::kEdramDepthClearR32fUint)};
    case native::EdramClearColorUintShader::kNone:
      return {native::kEdramDepthClear, sizeof(native::kEdramDepthClear)};
  }
  return {native::kEdramDepthClear, sizeof(native::kEdramDepthClear)};
}

VkRect2D ClearRect(const native::DrawInput& input) {
  return {{int32_t(input.scissor.offset[0]), int32_t(input.scissor.offset[1])},
          {input.scissor.extent[0], input.scissor.extent[1]}};
}

// Draws the production clear fragment shader over the target's view with the
// clear input's viewport, scissor, attachment format and blend state (as
// DrawPass would), at the given clip-space z, and reads the target back as
// 32-bit words. The guest vertex shader of the actual clear is replaced by
// kFullscreenZVertex; that is the only step not taken from production code.
std::vector<uint32_t> RenderClear(const ClearReplayHarness& replay, float depth) {
  const auto& device = Context().device();
  const auto& vk = device.functions();
  const VkDevice handle = device.device();
  const VkExtent2D extent = replay.image->extent();
  const VkImageView view = replay.image->GetColorAttachmentView(replay.input.color_formats[0]);
  REQUIRE(view != VK_NULL_HANDLE);
  REQUIRE(replay.input.color_count == 1);

  VkPushConstantRange push_range{};
  push_range.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
  push_range.size = sizeof(ClearPushConstants);
  VkPipelineLayoutCreateInfo layout_info{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  layout_info.pushConstantRangeCount = 1;
  layout_info.pPushConstantRanges = &push_range;
  VkPipelineLayout pipeline_layout = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreatePipelineLayout(handle, &layout_info, nullptr, &pipeline_layout) == VK_SUCCESS);

  VkShaderModuleCreateInfo module_info{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
  module_info.codeSize = sizeof(kFullscreenZVertex);
  module_info.pCode = kFullscreenZVertex;
  VkShaderModule vs = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateShaderModule(handle, &module_info, nullptr, &vs) == VK_SUCCESS);
  const ShaderModuleSource clear_shader = GetClearFragmentShader(replay.input.color_formats[0]);
  module_info.codeSize = clear_shader.size;
  module_info.pCode = clear_shader.code;
  VkShaderModule ps = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateShaderModule(handle, &module_info, nullptr, &ps) == VK_SUCCESS);

  const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0, VK_SHADER_STAGE_VERTEX_BIT,
       vs, "main"},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
       VK_SHADER_STAGE_FRAGMENT_BIT, ps, "main"},
  }};
  const VkPipelineVertexInputStateCreateInfo vertex_input{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo input_assembly{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport_state{
      VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport_state.viewportCount = viewport_state.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rasterization{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rasterization.polygonMode = VK_POLYGON_MODE_FILL;
  rasterization.cullMode = VK_CULL_MODE_NONE;
  rasterization.frontFace = VK_FRONT_FACE_CLOCKWISE;
  rasterization.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo multisample{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples = replay.input.samples;
  // What the target cache sets on the replayed clear: no blending, all components.
  VkPipelineColorBlendAttachmentState blend{};
  blend.blendEnable = VK_FALSE;
  blend.colorWriteMask = 0xF;
  VkPipelineColorBlendStateCreateInfo color_blend{
      VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  color_blend.attachmentCount = 1;
  color_blend.pAttachments = &blend;
  const std::array dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = uint32_t(dynamic_states.size());
  dynamic.pDynamicStates = dynamic_states.data();
  VkPipelineRenderingCreateInfo rendering_info{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  rendering_info.colorAttachmentCount = 1;
  rendering_info.pColorAttachmentFormats = &replay.input.color_formats[0];
  VkGraphicsPipelineCreateInfo pipeline_info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  pipeline_info.pNext = &rendering_info;
  pipeline_info.stageCount = uint32_t(stages.size());
  pipeline_info.pStages = stages.data();
  pipeline_info.pVertexInputState = &vertex_input;
  pipeline_info.pInputAssemblyState = &input_assembly;
  pipeline_info.pViewportState = &viewport_state;
  pipeline_info.pRasterizationState = &rasterization;
  pipeline_info.pMultisampleState = &multisample;
  pipeline_info.pDepthStencilState = &replay.input.depth_stencil;
  pipeline_info.pColorBlendState = &color_blend;
  pipeline_info.pDynamicState = &dynamic;
  pipeline_info.layout = pipeline_layout;
  VkPipeline pipeline = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateGraphicsPipelines(handle, VK_NULL_HANDLE, 1, &pipeline_info, nullptr,
                                       &pipeline) == VK_SUCCESS);

  VkCommandPoolCreateInfo pool_info{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pool_info.queueFamilyIndex = device.queue_family_graphics_compute();
  VkCommandPool pool = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateCommandPool(handle, &pool_info, nullptr, &pool) == VK_SUCCESS);
  VkCommandBufferAllocateInfo allocate{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  allocate.commandPool = pool;
  allocate.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  allocate.commandBufferCount = 1;
  VkCommandBuffer commands = VK_NULL_HANDLE;
  REQUIRE(vk.vkAllocateCommandBuffers(handle, &allocate, &commands) == VK_SUCCESS);
  const VkDeviceSize readback_size = VkDeviceSize(extent.width) * extent.height * 4;
  VkBuffer readback = VK_NULL_HANDLE;
  VkDeviceMemory readback_memory = VK_NULL_HANDLE;
  REQUIRE(ui::vulkan::util::CreateDedicatedAllocationBuffer(
      &device, readback_size, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      ui::vulkan::util::MemoryPurpose::kReadback, readback, readback_memory));

  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vk.vkBeginCommandBuffer(commands, &begin) == VK_SUCCESS);
  VkImageMemoryBarrier to_attachment{};
  to_attachment.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_attachment.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  to_attachment.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
  to_attachment.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  to_attachment.srcQueueFamilyIndex = to_attachment.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_attachment.image = replay.image->image();
  to_attachment.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vk.vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                          VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr,
                          1, &to_attachment);
  VkRenderingAttachmentInfo color{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  color.imageView = view;
  color.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  color.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
  color.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  color.clearValue = {};
  VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
  rendering.renderArea = {{0, 0}, extent};
  rendering.layerCount = 1;
  rendering.colorAttachmentCount = 1;
  rendering.pColorAttachments = &color;
  vk.vkCmdBeginRendering(commands, &rendering);
  vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  const VkViewport viewport{float(replay.input.viewport.xy_offset[0]),
                            float(replay.input.viewport.xy_offset[1]),
                            float(replay.input.viewport.xy_extent[0]),
                            float(replay.input.viewport.xy_extent[1]),
                            replay.input.viewport.z_min, replay.input.viewport.z_max};
  const VkRect2D scissor = ClearRect(replay.input);
  vk.vkCmdSetViewport(commands, 0, 1, &viewport);
  vk.vkCmdSetScissor(commands, 0, 1, &scissor);
  const ClearPushConstants push{replay.input.edram_clear_stencil, replay.input.edram_clear_format,
                                depth};
  vk.vkCmdPushConstants(commands, pipeline_layout,
                        VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                        sizeof(push), &push);
  vk.vkCmdDraw(commands, 3, 1, 0, 0);
  vk.vkCmdEndRendering(commands);
  VkImageMemoryBarrier to_transfer{};
  to_transfer.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
  to_transfer.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
  to_transfer.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
  to_transfer.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  to_transfer.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
  to_transfer.srcQueueFamilyIndex = to_transfer.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
  to_transfer.image = replay.image->image();
  to_transfer.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  vk.vkCmdPipelineBarrier(commands, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                          VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1,
                          &to_transfer);
  VkBufferImageCopy copy{};
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  copy.imageExtent = {extent.width, extent.height, 1};
  vk.vkCmdCopyImageToBuffer(commands, replay.image->image(),
                            VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1, &copy);
  REQUIRE(vk.vkEndCommandBuffer(commands) == VK_SUCCESS);
  VkFenceCreateInfo fence_info{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateFence(handle, &fence_info, nullptr, &fence) == VK_SUCCESS);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &commands;
  const auto queue = device.AcquireQueue(device.queue_family_graphics_compute(), 0);
  REQUIRE(vk.vkQueueSubmit(queue.queue(), 1, &submit, fence) == VK_SUCCESS);
  REQUIRE(vk.vkWaitForFences(handle, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);
  void* mapping = nullptr;
  REQUIRE(vk.vkMapMemory(handle, readback_memory, 0, VK_WHOLE_SIZE, 0, &mapping) == VK_SUCCESS);
  std::vector<uint32_t> words(size_t(extent.width) * extent.height);
  std::memcpy(words.data(), mapping, words.size() * sizeof(uint32_t));
  vk.vkUnmapMemory(handle, readback_memory);
  vk.vkDestroyFence(handle, fence, nullptr);
  vk.vkDestroyBuffer(handle, readback, nullptr);
  vk.vkFreeMemory(handle, readback_memory, nullptr);
  vk.vkDestroyCommandPool(handle, pool, nullptr);
  vk.vkDestroyPipeline(handle, pipeline, nullptr);
  vk.vkDestroyShaderModule(handle, ps, nullptr);
  vk.vkDestroyShaderModule(handle, vs, nullptr);
  vk.vkDestroyPipelineLayout(handle, pipeline_layout, nullptr);
  return words;
}

// The clear covers `rect` uniformly; every texel in it must hold `expected`.
void CheckClearWord(const std::vector<uint32_t>& words, VkExtent2D extent, VkRect2D rect,
                    uint32_t expected) {
  REQUIRE(words.size() == size_t(extent.width) * extent.height);
  size_t mismatches = 0;
  uint32_t first_mismatch = 0;
  uint32_t first_x = 0;
  uint32_t first_y = 0;
  for (uint32_t y = uint32_t(rect.offset.y); y < uint32_t(rect.offset.y) + rect.extent.height;
       ++y) {
    for (uint32_t x = uint32_t(rect.offset.x); x < uint32_t(rect.offset.x) + rect.extent.width;
         ++x) {
      const uint32_t word = words[size_t(y) * extent.width + x];
      if (word != expected) {
        if (!mismatches) {
          first_mismatch = word;
          first_x = x;
          first_y = y;
        }
        ++mismatches;
      }
    }
  }
  INFO("first mismatch at (" << first_x << ", " << first_y << "): 0x" << std::hex << first_mismatch
                             << ", expected 0x" << expected << std::dec);
  CHECK(mismatches == 0);
}

// depth 1.0 is 0xFFFFFF; the word with stencil 0 is a NaN as a 32-bit float, and
// 0xFF00 and 0xFFFF are both NaN 16-bit halves.
constexpr uint32_t kDepthOneWord = 0xFFFFFF00u;

}  // namespace

TEST_CASE("Native target cache test device and 4x pitch", "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  CHECK(xenos::GetSurfacePitchTiles(kPitch, xenos::MsaaSamples::k1X, false) == 16);
  CHECK(xenos::GetSurfacePitchTiles(kPitch4x, xenos::MsaaSamples::k4X, false) == kPitchTiles4x);
}

TEST_CASE("Native target cache copies tiles between same-format aliases",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  // A covers 720 rows from tile 0; B starts 10 tile rows lower and takes over 10 rows of them.
  auto a = h.Color(0, 720);
  REQUIRE(a);
  CHECK(h.queued.empty());
  auto b = h.Color(160, 160);
  REQUIRE(b);
  REQUIRE(h.queued.size() == 1);
  CHECK(h.queued[0].kind == Queued::Kind::kTransfer);
  CHECK(h.queued[0].source == a.get());
  CHECK(h.queued[0].target == b.get());
  // A takes its tiles back from B.
  h.queued.clear();
  CHECK(h.Color(0, 720) == a);
  REQUIRE(h.queued.size() == 1);
  CHECK(h.queued[0].source == b.get());
  CHECK(h.queued[0].target == a.get());
  // Unchanged ownership: nothing to copy.
  h.queued.clear();
  CHECK(h.Color(0, 720) == a);
  CHECK(h.queued.empty());
}

TEST_CASE("Native target cache skipped 4x clear releases its tiles", "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  // SuperChargers regression: the dummy 4x clear pass is skipped, so its tiles must stop
  // belonging to B; otherwise A copied B's older contents over the replayed clear.
  Harness h;
  auto a = h.Depth(0, 720);
  auto b = h.Depth(160, 160);
  REQUIRE(a);
  REQUIRE(b);
  h.queued.clear();
  // The clear covers all 720 rows of A (360 rows at 4x).
  h.cache.ReleaseTiles(0, kPitch4x, xenos::MsaaSamples::k4X, false, 360, kTileCount, false);
  h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), true);
  CHECK(h.queued.empty());
  CHECK(h.Depth(0, 720) == a);
  CHECK(h.Count(Queued::Kind::kTransfer, a.get()) == 0);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
}

TEST_CASE("Native target cache replays a deferred clear when the target is next used",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  auto a = h.Depth(0, 720);
  REQUIRE(a);
  h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
  CHECK(h.queued.empty());
  CHECK(h.Depth(0, 720) == a);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
  // Replayed once.
  CHECK(h.Depth(0, 720) == a);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
}

TEST_CASE("Native target cache drops a deferred clear only when a newer one covers it",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  SECTION("identical newer clear") {
    Harness h;
    auto a = h.Depth(0, 720);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
  }
  SECTION("newer clear writes a smaller area") {
    Harness h;
    auto a = h.Depth(0, 720);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(180), false);
    h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 2);
  }
  SECTION("newer clear does not write depth") {
    Harness h;
    auto a = h.Depth(0, 720);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360, false), false);
    h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 2);
  }
}

TEST_CASE("Native target cache flushes deferred clears after four", "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  auto a = h.Depth(0, 720);
  const std::array<uint32_t, 5> heights{360, 300, 240, 180, 120};
  for (uint32_t height : heights) {
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(height), false);
  }
  // The fifth clear found four queued: those replayed, the fifth waits for the next use.
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 4);
  h.Depth(0, 720);
  CHECK(h.Count(Queued::Kind::kClear, a.get()) == 5);
}

TEST_CASE("Native target cache replays a deferred clear before copying tiles out",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  Harness h;
  auto a = h.Depth(0, 720);
  h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
  // B takes over some of A's tiles before A is used again: A's clear lands first.
  auto b = h.Depth(160, 160);
  REQUIRE(h.queued.size() == 2);
  CHECK(h.queued[0].kind == Queued::Kind::kClear);
  CHECK(h.queued[0].target == a.get());
  CHECK(h.queued[1].kind == Queued::Kind::kTransfer);
  CHECK(h.queued[1].source == a.get());
  CHECK(h.queued[1].target == b.get());
}

TEST_CASE("Native target cache starts targets created after a clear cleared",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  SECTION("1x target") {
    Harness h;
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    auto a = h.Depth(0, 720);
    CHECK(h.Count(Queued::Kind::kClear, a.get()) == 1);
  }
  SECTION("4x target only when the 4x pass was skipped") {
    Harness h;
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, h.DepthClear(360), false);
    auto drawn_4x = h.Depth(0, 360, xenos::MsaaSamples::k4X, kPitch4x);
    CHECK(h.Count(Queued::Kind::kClear, drawn_4x.get()) == 0);
  }
  SECTION("4x target of a skipped pass") {
    Harness h;
    auto clear = h.DepthClear(360);
    clear->apply_to_4x = true;
    h.cache.DeferAliasedFastClear(0, kPitchTiles4x, clear, true);
    auto skipped_4x = h.Depth(0, 360, xenos::MsaaSamples::k4X, kPitch4x);
    CHECK(h.Count(Queued::Kind::kClear, skipped_4x.get()) == 1);
  }
}

TEST_CASE("A replayed depth clear keeps NaN words through integer views",
          "[gpu][native][vulkan]") {
  REQUIRE_VULKAN();
  // The premise: the float formats cannot be trusted with this word.
  CHECK(std::isnan(std::bit_cast<float>(kDepthOneWord)));
  CHECK((kDepthOneWord & 0x7C00u) == 0x7C00u);
  CHECK(((kDepthOneWord >> 16) & 0x7C00u) == 0x7C00u);

  SECTION("R32F keeps the whole word") {
    ClearReplayHarness h;
    auto target = h.Cleared(VK_FORMAT_R32_SFLOAT, 0);
    REQUIRE(target);
    CHECK(target->format() == VK_FORMAT_R32_SFLOAT);
    if (target->view_format() != VK_FORMAT_R32_UINT) {
      SKIP("the device cannot view R32F images as R32_UINT color attachments");
    }
    CHECK(h.queued_draws == 1);
    CHECK(h.image == target);
    CHECK(h.input.edram_depth_clear_color);
    CHECK(h.input.color_formats[0] == VK_FORMAT_R32_UINT);
    CHECK(h.input.blend[0].blendEnable == VK_FALSE);
    CHECK(h.input.edram_clear_format == 3);
    CHECK(h.input.samples == VK_SAMPLE_COUNT_1_BIT);
    CHECK(h.input.scissor.extent[0] == kPitch);
    CHECK(h.input.scissor.extent[1] == 720);
    const auto words = RenderClear(h, 1.0f);
    CheckClearWord(words, target->extent(), ClearRect(h.input), kDepthOneWord);
  }

  SECTION("RG16F keeps both NaN halves") {
    ClearReplayHarness h;
    auto target = h.Cleared(VK_FORMAT_R16G16_SFLOAT, 0);
    REQUIRE(target);
    CHECK(target->format() == VK_FORMAT_R16G16_SFLOAT);
    if (target->view_format() != VK_FORMAT_R16G16_UINT) {
      SKIP("the device cannot view RG16F images as R16G16_UINT color attachments");
    }
    CHECK(h.input.color_formats[0] == VK_FORMAT_R16G16_UINT);
    CHECK(h.input.edram_clear_format == 2);
    const auto words = RenderClear(h, 1.0f);
    CheckClearWord(words, target->extent(), ClearRect(h.input), kDepthOneWord);
  }

  SECTION("RG16F keeps a NaN low half beside a finite high half") {
    ClearReplayHarness h;
    auto target = h.Cleared(VK_FORMAT_R16G16_SFLOAT, 0x7F);
    REQUIRE(target);
    CHECK(target->format() == VK_FORMAT_R16G16_SFLOAT);
    if (target->view_format() != VK_FORMAT_R16G16_UINT) {
      SKIP("the device cannot view RG16F images as R16G16_UINT color attachments");
    }
    // gl_FragCoord.z of 0x3F000080 scales to depth24 0x80007F: the high half
    // 0x8000 is -0.0 and the low half 0x7F7F is a NaN.
    constexpr uint32_t kHalfNaNWord = 0x80007F7Fu;
    CHECK((kHalfNaNWord & 0x7C00u) == 0x7C00u);
    CHECK(((kHalfNaNWord >> 16) & 0x7C00u) != 0x7C00u);
    const auto words = RenderClear(h, std::bit_cast<float>(0x3F000080u));
    CheckClearWord(words, target->extent(), ClearRect(h.input), kHalfNaNWord);
  }

  SECTION("RGBA8 stays exact through floats") {
    ClearReplayHarness h;
    auto target = h.Cleared(VK_FORMAT_R8G8B8A8_UNORM, 0x5A);
    REQUIRE(target);
    CHECK(target->format() == VK_FORMAT_R8G8B8A8_UNORM);
    CHECK(target->view_format() == VK_FORMAT_UNDEFINED);
    CHECK(h.input.color_formats[0] == VK_FORMAT_R8G8B8A8_UNORM);
    const auto words = RenderClear(h, 1.0f);
    CheckClearWord(words, target->extent(), ClearRect(h.input), 0xFFFFFF5Au);
  }
}

TEST_CASE("SGSR 2 temporal upscaler runs cleanly and produces upscaled output",
          "[gpu][native][vulkan][upscaler]") {
  REQUIRE_VULKAN();
  const auto& device = Context().device();
  const auto& vk = device.functions();
  const VkDevice handle = device.device();

  constexpr uint32_t kInW = 64;
  constexpr uint32_t kInH = 36;
  constexpr uint32_t kOutW = 128;
  constexpr uint32_t kOutH = 72;
  constexpr VkFormat kFmt = VK_FORMAT_A2B10G10R10_UNORM_PACK32;

  auto upscaler = ui::CreateSgsr2TemporalUpscaler();
  REQUIRE(upscaler != nullptr);
  CHECK(upscaler->kind() == ui::TemporalUpscalerKind::kSgsr2);

  ui::TemporalUpscalerDevice dev_desc{};
  dev_desc.instance = reinterpret_cast<void*>(device.vulkan_instance()->instance());
  dev_desc.physical_device = reinterpret_cast<void*>(device.physical_device());
  dev_desc.device = reinterpret_cast<void*>(handle);
  dev_desc.get_instance_proc_addr =
      reinterpret_cast<void*>(device.vulkan_instance()->functions().vkGetInstanceProcAddr);
  dev_desc.get_device_proc_addr =
      reinterpret_cast<void*>(device.vulkan_instance()->functions().vkGetDeviceProcAddr);

  ui::TemporalUpscalerImage max_in{};
  max_in.width = kInW;
  max_in.height = kInH;
  max_in.format = uint32_t(kFmt);
  ui::TemporalUpscalerImage max_out{};
  max_out.width = kOutW;
  max_out.height = kOutH;
  max_out.format = uint32_t(kFmt);

  REQUIRE(upscaler->Initialize(dev_desc, max_in, max_out));
  CHECK(upscaler->caps().supports_depth);
  CHECK(upscaler->caps().supports_motion_vectors);
  CHECK(upscaler->caps().supports_inverted_depth);
  CHECK(upscaler->caps().supports_jitter);

  struct TestImg {
    VkImage image = VK_NULL_HANDLE;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
  };
  auto make_img = [&](uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) -> TestImg {
    TestImg img{};
    VkImageCreateInfo ci{VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = fmt;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.tiling = VK_IMAGE_TILING_OPTIMAL;
    ci.usage = usage;
    ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    REQUIRE(ui::vulkan::util::CreateDedicatedAllocationImage(
        &device, ci, ui::vulkan::util::MemoryPurpose::kDeviceLocal, img.image, img.mem));
    VkImageViewCreateInfo vi{VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = img.image;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    REQUIRE(vk.vkCreateImageView(handle, &vi, nullptr, &img.view) == VK_SUCCESS);
    return img;
  };
  auto destroy_img = [&](TestImg& img) {
    if (img.view) vk.vkDestroyImageView(handle, img.view, nullptr);
    if (img.image) vk.vkDestroyImage(handle, img.image, nullptr);
    if (img.mem) vk.vkFreeMemory(handle, img.mem, nullptr);
    img = {};
  };

  TestImg color_img = make_img(kInW, kInH, kFmt,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  TestImg depth_img = make_img(kInW, kInH, VK_FORMAT_R32_SFLOAT,
                               VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
  TestImg out_img = make_img(
      kOutW, kOutH, kFmt,
      VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

  VkBuffer readback = VK_NULL_HANDLE;
  VkDeviceMemory readback_mem = VK_NULL_HANDLE;
  const VkDeviceSize readback_bytes = VkDeviceSize(kOutW) * kOutH * sizeof(uint32_t);
  REQUIRE(ui::vulkan::util::CreateDedicatedAllocationBuffer(
      &device, readback_bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
      ui::vulkan::util::MemoryPurpose::kReadback, readback, readback_mem));

  VkCommandPoolCreateInfo pool_ci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
  pool_ci.queueFamilyIndex = device.queue_family_graphics_compute();
  VkCommandPool pool = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateCommandPool(handle, &pool_ci, nullptr, &pool) == VK_SUCCESS);
  VkCommandBufferAllocateInfo alloc{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
  alloc.commandPool = pool;
  alloc.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
  alloc.commandBufferCount = 1;
  VkCommandBuffer cmd = VK_NULL_HANDLE;
  REQUIRE(vk.vkAllocateCommandBuffers(handle, &alloc, &cmd) == VK_SUCCESS);

  VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
  begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
  REQUIRE(vk.vkBeginCommandBuffer(cmd, &begin) == VK_SUCCESS);

  auto barrier = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l, VkAccessFlags src_a,
                     VkAccessFlags dst_a, VkPipelineStageFlags src_s, VkPipelineStageFlags dst_s) {
    VkImageMemoryBarrier b{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER};
    b.srcAccessMask = src_a;
    b.dstAccessMask = dst_a;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vk.vkCmdPipelineBarrier(cmd, src_s, dst_s, 0, 0, nullptr, 0, nullptr, 1, &b);
  };

  // Fill color with mid-teal (0.25, 0.75, 0.5) and depth with 0.5, then transition.
  barrier(color_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
          VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT);
  barrier(depth_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0,
          VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_TRANSFER_BIT);
  const VkImageSubresourceRange subrange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
  const VkClearColorValue color_val = {{0.25f, 0.75f, 0.50f, 1.0f}};
  const VkClearColorValue depth_val = {{0.50f, 0.0f, 0.0f, 0.0f}};
  vk.vkCmdClearColorImage(cmd, color_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color_val, 1,
                          &subrange);
  vk.vkCmdClearColorImage(cmd, depth_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &depth_val, 1,
                          &subrange);
  barrier(color_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  barrier(depth_img.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
          VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT,
          VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
  barrier(out_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, 0,
          VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);

  ui::TemporalUpscalerFrame frame{};
  frame.command_buffer = cmd;
  frame.color = {reinterpret_cast<void*>(color_img.image), reinterpret_cast<void*>(color_img.view),
                 kInW, kInH, uint32_t(kFmt), VK_IMAGE_USAGE_SAMPLED_BIT};
  frame.depth = {reinterpret_cast<void*>(depth_img.image), reinterpret_cast<void*>(depth_img.view),
                 kInW, kInH, uint32_t(VK_FORMAT_R32_SFLOAT), VK_IMAGE_USAGE_SAMPLED_BIT};
  frame.output = {reinterpret_cast<void*>(out_img.image), reinterpret_cast<void*>(out_img.view),
                  kOutW, kOutH, uint32_t(kFmt),
                  VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
  frame.pre_exposure = 1.0f;

  // Run 3 jittered frames covering reset, standard-Z, reverse-Z, and no-depth paths.
  const std::array<std::pair<float, float>, 3> jitters = {
      {{0.0f, 0.0f}, {0.25f, -0.16667f}, {-0.25f, 0.16667f}}};
  for (size_t i = 0; i < jitters.size(); ++i) {
    frame.jitter_x = jitters[i].first;
    frame.jitter_y = jitters[i].second;
    frame.reset = (i == 0);
    frame.inverted_depth = (i == 1);
    if (i == 2) {
      frame.depth = {};
    }
    REQUIRE(upscaler->Record(frame));
    if (i + 1 < jitters.size()) {
      barrier(out_img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
              VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
              VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }
  }

  barrier(out_img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
          VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
  VkBufferImageCopy copy{};
  copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
  copy.imageExtent = {kOutW, kOutH, 1};
  vk.vkCmdCopyImageToBuffer(cmd, out_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback, 1,
                            &copy);
  REQUIRE(vk.vkEndCommandBuffer(cmd) == VK_SUCCESS);

  VkFenceCreateInfo fence_ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
  VkFence fence = VK_NULL_HANDLE;
  REQUIRE(vk.vkCreateFence(handle, &fence_ci, nullptr, &fence) == VK_SUCCESS);
  VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO};
  submit.commandBufferCount = 1;
  submit.pCommandBuffers = &cmd;
  {
    auto q = device.AcquireQueue(device.queue_family_graphics_compute(), 0);
    REQUIRE(vk.vkQueueSubmit(q.queue(), 1, &submit, fence) == VK_SUCCESS);
  }
  REQUIRE(vk.vkWaitForFences(handle, 1, &fence, VK_TRUE, UINT64_MAX) == VK_SUCCESS);

  void* mapped = nullptr;
  REQUIRE(vk.vkMapMemory(handle, readback_mem, 0, VK_WHOLE_SIZE, 0, &mapped) == VK_SUCCESS);
  const auto* pixels = static_cast<const uint32_t*>(mapped);
  // Check interior pixel (64, 36) matches expected R~0.25, G~0.75, B~0.50 in A2B10G10R10.
  const uint32_t center = pixels[36 * kOutW + 64];
  const float r = float(center & 0x3FFu) / 1023.0f;
  const float g = float((center >> 10) & 0x3FFu) / 1023.0f;
  const float b = float((center >> 20) & 0x3FFu) / 1023.0f;
  const uint32_t a = (center >> 30) & 0x3u;
  CHECK(a == 3u);
  CHECK(r > 0.15f);
  CHECK(r < 0.35f);
  CHECK(g > 0.65f);
  CHECK(g < 0.85f);
  CHECK(b > 0.40f);
  CHECK(b < 0.60f);
  vk.vkUnmapMemory(handle, readback_mem);

  upscaler->Destroy();
  vk.vkDestroyFence(handle, fence, nullptr);
  vk.vkDestroyCommandPool(handle, pool, nullptr);
  vk.vkDestroyBuffer(handle, readback, nullptr);
  vk.vkFreeMemory(handle, readback_mem, nullptr);
  destroy_img(color_img);
  destroy_img(depth_img);
  destroy_img(out_img);
}
