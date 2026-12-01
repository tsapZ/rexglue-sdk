#include "edram_transfer.h"

#include <algorithm>
#include <vector>

#include <rex/ui/vulkan/util.h>

#include "draw_input.h"
#include "edram_transfer_spirv.h"
#include "edram_transfer_vert_spirv.h"

namespace rex::graphics::native {
namespace {

struct TransferConstants {
  float rect[4];
  float target_size[2];
  uint32_t address;
  uint32_t formats;
  uint32_t stencil_mask;
  uint32_t tile_mask;
  uint32_t flags;
};

struct ShaderCode {
  const uint32_t* code;
  size_t size;
};

// The UINT format with the same texel bits as a f16 color format, for copying its bits around
// untouched.
VkFormat UintColorFormat(VkFormat format) {
  switch (format) {
    case VK_FORMAT_R16G16_SFLOAT:
      return VK_FORMAT_R16G16_UINT;
    case VK_FORMAT_R16G16B16A16_SFLOAT:
      return VK_FORMAT_R16G16B16A16_UINT;
    default:
      return VK_FORMAT_UNDEFINED;
  }
}

#define REX_EDRAM_TRANSFER_VARIANT(name) ShaderCode{name, sizeof(name)}
#define REX_EDRAM_TRANSFER_OUTPUTS(prefix, suffix)                              \
  REX_EDRAM_TRANSFER_VARIANT(kEdramTransfer##prefix##ToColor##suffix),          \
      REX_EDRAM_TRANSFER_VARIANT(kEdramTransfer##prefix##ToColorUint##suffix),  \
      REX_EDRAM_TRANSFER_VARIANT(kEdramTransfer##prefix##ToDepth##suffix),      \
      REX_EDRAM_TRANSFER_VARIANT(kEdramTransfer##prefix##ToDepthStencil##suffix), \
      REX_EDRAM_TRANSFER_VARIANT(kEdramTransfer##prefix##ToStencilBit##suffix)

// Indexed by source_depth * 40 + source_uint * 20 + source_ms * 10 + dest_ms * 5 + output.
// Depth sources have no uint variant, so the last 20 entries are the depth ones.
const std::array<ShaderCode, 60> kFragmentCode{
    // Source color, then the same through a raw uint scratch image.
    REX_EDRAM_TRANSFER_OUTPUTS(Color, ),     REX_EDRAM_TRANSFER_OUTPUTS(Color, DstMs),
    REX_EDRAM_TRANSFER_OUTPUTS(ColorMs, ),   REX_EDRAM_TRANSFER_OUTPUTS(ColorMs, DstMs),
    REX_EDRAM_TRANSFER_OUTPUTS(ColorUint, ), REX_EDRAM_TRANSFER_OUTPUTS(ColorUint, DstMs),
    REX_EDRAM_TRANSFER_OUTPUTS(ColorUintMs, ),
    REX_EDRAM_TRANSFER_OUTPUTS(ColorUintMs, DstMs),
    // Source depth.
    REX_EDRAM_TRANSFER_OUTPUTS(Depth, ),    REX_EDRAM_TRANSFER_OUTPUTS(Depth, DstMs),
    REX_EDRAM_TRANSFER_OUTPUTS(DepthMs, ),  REX_EDRAM_TRANSFER_OUTPUTS(DepthMs, DstMs),
};

#undef REX_EDRAM_TRANSFER_OUTPUTS
#undef REX_EDRAM_TRANSFER_VARIANT

}  // namespace

EdramTransfer::~EdramTransfer() {
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  depth_before_.clear();
  source_uint_scratch_.clear();
  dest_uint_scratch_.clear();
  for (const auto& [key, pipeline] : pipelines_) {
    vk.vkDestroyPipeline(device, pipeline, nullptr);
  }
  for (VkShaderModule module : fragment_modules_) {
    vk.vkDestroyShaderModule(device, module, nullptr);
  }
  vk.vkDestroyShaderModule(device, vertex_module_, nullptr);
  descriptors_.reset();
  vk.vkDestroySampler(device, sampler_, nullptr);
  vk.vkDestroyPipelineLayout(device, pipeline_layout_, nullptr);
  vk.vkDestroyDescriptorSetLayout(device, set_layout_, nullptr);
}

bool EdramTransfer::Initialize() {
  const auto& vk = device_.functions();
  const VkDevice device = device_.device();
  sample_rate_shading_ = device_.properties().sampleRateShading;
  stencil_export_ = device_.extensions().ext_EXT_shader_stencil_export;
  constexpr VkDescriptorType sampled = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
  constexpr auto fragment = VK_SHADER_STAGE_FRAGMENT_BIT;
  // Binding 0: source color or depth; binding 1: source stencil; binding 2: a depth
  // destination's depth from before the transfer.
  constexpr std::array<VkDescriptorSetLayoutBinding, 3> bindings{
      {{0, sampled, 1, fragment, nullptr},
       {1, sampled, 1, fragment, nullptr},
       {2, sampled, 1, fragment, nullptr}}};
  VkDescriptorSetLayoutCreateInfo layout{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
  layout.bindingCount = uint32_t(bindings.size());
  layout.pBindings = bindings.data();
  if (vk.vkCreateDescriptorSetLayout(device, &layout, nullptr, &set_layout_) != VK_SUCCESS) {
    return false;
  }
  constexpr VkPushConstantRange push{VK_SHADER_STAGE_VERTEX_BIT | fragment, 0,
                                     sizeof(TransferConstants)};
  VkPipelineLayoutCreateInfo pipeline_layout{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
  pipeline_layout.setLayoutCount = 1;
  pipeline_layout.pSetLayouts = &set_layout_;
  pipeline_layout.pushConstantRangeCount = 1;
  pipeline_layout.pPushConstantRanges = &push;
  if (vk.vkCreatePipelineLayout(device, &pipeline_layout, nullptr, &pipeline_layout_) !=
      VK_SUCCESS) {
    return false;
  }
  VkSamplerCreateInfo sampler{VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
  if (vk.vkCreateSampler(device, &sampler, nullptr, &sampler_) != VK_SUCCESS) {
    return false;
  }
  vertex_module_ = ui::vulkan::util::CreateShaderModule(&device_, kEdramTransferVertex,
                                                        sizeof(kEdramTransferVertex));
  if (vertex_module_ == VK_NULL_HANDLE) {
    return false;
  }
  constexpr std::array<VkDescriptorPoolSize, 1> sizes{{{sampled, 3}}};
  descriptors_ = std::make_unique<ui::vulkan::SingleLayoutDescriptorSetPool>(
      &device_, 64, uint32_t(sizes.size()), sizes.data(), set_layout_);
  return true;
}

ColorImage* EdramTransfer::GetDepthBefore(const ColorImage& destination) {
  const VkExtent2D extent = destination.extent();
  const auto key =
      std::make_tuple(destination.format(), destination.samples(), extent.width, extent.height);
  auto& image = depth_before_[key];
  if (!image) {
    image = std::make_unique<ColorImage>(device_, allocator_);
    if (!image->Initialize(extent, destination.format(), destination.samples(),
                           VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 1, false)) {
      image.reset();
      depth_before_.erase(key);
      return nullptr;
    }
  }
  return image.get();
}

ColorImage* EdramTransfer::GetScratch(ScratchImages& scratch, const ColorImage& image,
                                      VkFormat format) {
  const VkExtent2D extent = image.extent();
  const auto key = std::make_tuple(format, image.samples(), extent.width, extent.height);
  auto& image_entry = scratch[key];
  if (!image_entry) {
    image_entry = std::make_unique<ColorImage>(device_, allocator_);
    if (!image_entry->Initialize(extent, format, image.samples(), VK_IMAGE_ASPECT_COLOR_BIT, 1,
                                 false)) {
      image_entry.reset();
      scratch.erase(key);
      return nullptr;
    }
  }
  return image_entry.get();
}

VkShaderModule EdramTransfer::GetFragmentModule(bool source_depth, bool source_uint, bool source_ms,
                                                bool dest_ms, Output output) {
  const size_t index = (size_t(source_depth) * 2 + size_t(source_uint)) * 20 +
                       size_t(source_ms) * 10 + size_t(dest_ms) * 5 + size_t(output);
  VkShaderModule& module = fragment_modules_[index];
  if (module == VK_NULL_HANDLE) {
    module = ui::vulkan::util::CreateShaderModule(&device_, kFragmentCode[index].code,
                                                  kFragmentCode[index].size);
  }
  return module;
}

VkPipeline EdramTransfer::GetPipeline(bool source_depth, bool source_uint, bool source_ms,
                                      Output output, VkFormat dest_format,
                                      VkSampleCountFlagBits dest_samples) {
  const auto key =
      std::make_tuple(source_depth, source_uint, source_ms, output, dest_format, dest_samples);
  if (const auto it = pipelines_.find(key); it != pipelines_.end()) {
    return it->second;
  }
  const bool dest_ms = dest_samples != VK_SAMPLE_COUNT_1_BIT;
  const VkShaderModule fragment_module =
      GetFragmentModule(source_depth, source_uint, source_ms, dest_ms, output);
  if (fragment_module == VK_NULL_HANDLE) {
    return VK_NULL_HANDLE;
  }
  const std::array<VkPipelineShaderStageCreateInfo, 2> stages{{
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
       VK_SHADER_STAGE_VERTEX_BIT, vertex_module_, "main", nullptr},
      {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, nullptr, 0,
       VK_SHADER_STAGE_FRAGMENT_BIT, fragment_module, "main", nullptr},
  }};
  const bool color_output = output == Output::kColor || output == Output::kColorUint;
  VkPipelineRenderingCreateInfo rendering{VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO};
  if (color_output) {
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachmentFormats = &dest_format;
  } else {
    rendering.depthAttachmentFormat = dest_format;
    rendering.stencilAttachmentFormat = dest_format;
  }
  VkPipelineVertexInputStateCreateInfo vertex_input{
      VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
  VkPipelineInputAssemblyStateCreateInfo input_assembly{
      VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO};
  input_assembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
  VkPipelineViewportStateCreateInfo viewport{VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO};
  viewport.viewportCount = 1;
  viewport.scissorCount = 1;
  VkPipelineRasterizationStateCreateInfo rasterization{
      VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
  rasterization.polygonMode = VK_POLYGON_MODE_FILL;
  rasterization.cullMode = VK_CULL_MODE_NONE;
  rasterization.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
  rasterization.lineWidth = 1.0f;
  VkPipelineMultisampleStateCreateInfo multisample{
      VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO};
  multisample.rasterizationSamples = dest_samples;
  // gl_SampleID in the DST_MS variants runs the shader per sample.
  multisample.sampleShadingEnable = dest_ms ? VK_TRUE : VK_FALSE;
  multisample.minSampleShading = 1.0f;
  VkPipelineDepthStencilStateCreateInfo depth_stencil{
      VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
  VkStencilOpState stencil{};
  stencil.failOp = VK_STENCIL_OP_KEEP;
  stencil.passOp = VK_STENCIL_OP_REPLACE;
  stencil.depthFailOp = VK_STENCIL_OP_REPLACE;
  stencil.compareOp = VK_COMPARE_OP_ALWAYS;
  stencil.compareMask = 0xFF;
  stencil.writeMask = 0xFF;
  stencil.reference = 0xFF;
  if (output == Output::kDepth || output == Output::kDepthStencil) {
    depth_stencil.depthTestEnable = VK_TRUE;
    depth_stencil.depthWriteEnable = VK_TRUE;
    depth_stencil.depthCompareOp = VK_COMPARE_OP_ALWAYS;
    // With stencil export the shader replaces the reference; without it the stencil is left
    // for the stencil-bit passes.
    depth_stencil.stencilTestEnable = output == Output::kDepthStencil ? VK_TRUE : VK_FALSE;
  } else if (output == Output::kStencilBit) {
    depth_stencil.stencilTestEnable = VK_TRUE;
  }
  depth_stencil.front = depth_stencil.back = stencil;
  VkPipelineColorBlendAttachmentState blend_attachment{};
  blend_attachment.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                    VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
  VkPipelineColorBlendStateCreateInfo blend{VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO};
  blend.attachmentCount = color_output ? 1 : 0;
  blend.pAttachments = &blend_attachment;
  std::array<VkDynamicState, 3> dynamic_states{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                               VK_DYNAMIC_STATE_STENCIL_WRITE_MASK};
  VkPipelineDynamicStateCreateInfo dynamic{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO};
  dynamic.dynamicStateCount = output == Output::kStencilBit ? 3 : 2;
  dynamic.pDynamicStates = dynamic_states.data();
  VkGraphicsPipelineCreateInfo info{VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO};
  info.pNext = &rendering;
  info.stageCount = uint32_t(stages.size());
  info.pStages = stages.data();
  info.pVertexInputState = &vertex_input;
  info.pInputAssemblyState = &input_assembly;
  info.pViewportState = &viewport;
  info.pRasterizationState = &rasterization;
  info.pMultisampleState = &multisample;
  info.pDepthStencilState = &depth_stencil;
  info.pColorBlendState = &blend;
  info.pDynamicState = &dynamic;
  info.layout = pipeline_layout_;
  VkPipeline pipeline = VK_NULL_HANDLE;
  if (device_.functions().vkCreateGraphicsPipelines(device_.device(), VK_NULL_HANDLE, 1, &info,
                                                     nullptr, &pipeline) != VK_SUCCESS) {
    return VK_NULL_HANDLE;
  }
  pipelines_.emplace(key, pipeline);
  return pipeline;
}

bool EdramTransfer::Record(VkCommandBuffer commands, size_t descriptor, const Draw& draw) {
  if (!draw.source || !draw.destination || draw.rectangles.empty() ||
      !SupportsDestinationSamples(draw.destination->samples())) {
    return false;
  }
  const auto& vk = device_.functions();
  const bool source_depth = (draw.source->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
  const bool source_ms = draw.source->samples() != VK_SAMPLE_COUNT_1_BIT;
  const bool dest_depth = (draw.destination->aspects() & VK_IMAGE_ASPECT_DEPTH_BIT) != 0;
  const VkFormat dest_format = draw.destination->format();
  const VkSampleCountFlagBits dest_samples = draw.destination->samples();
  // f16 color bits go through UINT scratch images in both directions: reading or writing them as
  // floats lets drivers canonicalize NaNs (RADV also turns any NaN written to RG16F into 0xFE00).
  const bool source_uint =
      !source_depth && UintColorFormat(draw.source->format()) != VK_FORMAT_UNDEFINED;
  const bool dest_uint = !dest_depth && UintColorFormat(dest_format) != VK_FORMAT_UNDEFINED;
  const Output output = !dest_depth
                            ? (dest_uint ? Output::kColorUint : Output::kColor)
                            : (stencil_export_ ? Output::kDepthStencil : Output::kDepth);
  const VkFormat pipeline_format = dest_uint ? UintColorFormat(dest_format) : dest_format;
  const VkPipeline pipeline =
      GetPipeline(source_depth, source_uint, source_ms, output, pipeline_format, dest_samples);
  const VkPipeline stencil_bit_pipeline =
      dest_depth && !stencil_export_
          ? GetPipeline(source_depth, source_uint, source_ms, Output::kStencilBit, dest_format,
                        dest_samples)
          : VK_NULL_HANDLE;
  ColorImage* source_scratch =
      source_uint ? GetScratch(source_uint_scratch_, *draw.source,
                               UintColorFormat(draw.source->format()))
                  : nullptr;
  ColorImage* dest_scratch =
      dest_uint ? GetScratch(dest_uint_scratch_, *draw.destination, pipeline_format) : nullptr;
  const VkImageView source_view =
      source_scratch ? source_scratch->GetPlainView() : draw.source->GetPlainView();
  const VkImageView source_stencil = source_depth ? draw.source->GetStencilView() : VK_NULL_HANDLE;
  ColorImage* depth_before = dest_depth ? GetDepthBefore(*draw.destination) : nullptr;
  const VkImageView depth_before_view = depth_before ? depth_before->GetPlainView() : VK_NULL_HANDLE;
  if (pipeline == VK_NULL_HANDLE || (dest_depth && !stencil_export_ && !stencil_bit_pipeline) ||
      (source_uint && !source_scratch) || (dest_uint && !dest_scratch) ||
      source_view == VK_NULL_HANDLE || (source_depth && source_stencil == VK_NULL_HANDLE) ||
      (dest_depth && depth_before_view == VK_NULL_HANDLE)) {
    return false;
  }

  const VkDescriptorSet set = descriptors_->Get(descriptor);
  const std::array<VkDescriptorImageInfo, 3> images{{
      {sampler_, source_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {sampler_, source_stencil, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
      {sampler_, depth_before_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL},
  }};
  std::array<VkWriteDescriptorSet, 3> writes{};
  uint32_t write_count = 0;
  for (uint32_t binding = 0; binding < 3; ++binding) {
    if ((binding == 1 && !source_depth) || (binding == 2 && !dest_depth)) {
      continue;
    }
    writes[write_count++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, set, binding, 0, 1,
                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &images[binding], nullptr,
                             nullptr};
  }
  vk.vkUpdateDescriptorSets(device_.device(), write_count, writes.data(), 0, nullptr);

  if (source_uint) {
    const VkExtent2D source_extent = draw.source->extent();
    draw.source->Transition(commands, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                            VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    source_scratch->Transition(commands, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    if (!draw.source_rectangles.empty()) {
      // The caller knows which source tiles the destination rectangles read: copy only those
      // instead of the whole source.
      std::vector<VkImageCopy> copies;
      copies.reserve(draw.source_rectangles.size());
      for (const VkRect2D& rect : draw.source_rectangles) {
        const int32_t x0 = std::clamp(rect.offset.x, 0, int32_t(source_extent.width));
        const int32_t y0 = std::clamp(rect.offset.y, 0, int32_t(source_extent.height));
        const int32_t x1 =
            std::clamp(rect.offset.x + int32_t(rect.extent.width), 0, int32_t(source_extent.width));
        const int32_t y1 = std::clamp(rect.offset.y + int32_t(rect.extent.height), 0,
                                      int32_t(source_extent.height));
        if (x1 <= x0 || y1 <= y0) {
          continue;
        }
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.srcOffset = copy.dstOffset = {x0, y0, 0};
        copy.extent = {uint32_t(x1 - x0), uint32_t(y1 - y0), 1};
        copies.push_back(copy);
      }
      if (!copies.empty()) {
        vk.vkCmdCopyImage(commands, draw.source->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                          source_scratch->image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                          uint32_t(copies.size()), copies.data());
      }
    } else {
      // The shader can fetch any source texel, so copy the whole source rather than its bounds.
      VkImageCopy copy{};
      copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      copy.extent = {source_extent.width, source_extent.height, 1};
      vk.vkCmdCopyImage(commands, draw.source->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        source_scratch->image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
    }
  }

  const bool dest_initialized = draw.destination->initialized();
  // Keep the destination's depth from before the transfer, over the rectangles the transfer
  // writes, for the shader to compare with.
  uint32_t flags = 0;
  if (depth_before) {
    if (dest_initialized) {
      VkRect2D bounds = draw.rectangles.front();
      for (const VkRect2D& rect : draw.rectangles) {
        const int32_t x0 = std::min(bounds.offset.x, rect.offset.x);
        const int32_t y0 = std::min(bounds.offset.y, rect.offset.y);
        const int32_t x1 = std::max(bounds.offset.x + int32_t(bounds.extent.width),
                                    rect.offset.x + int32_t(rect.extent.width));
        const int32_t y1 = std::max(bounds.offset.y + int32_t(bounds.extent.height),
                                    rect.offset.y + int32_t(rect.extent.height));
        bounds = {{x0, y0}, {uint32_t(x1 - x0), uint32_t(y1 - y0)}};
      }
      const VkExtent2D dest_extent = draw.destination->extent();
      const uint32_t x = uint32_t(std::clamp(bounds.offset.x, 0, int32_t(dest_extent.width)));
      const uint32_t y = uint32_t(std::clamp(bounds.offset.y, 0, int32_t(dest_extent.height)));
      const uint32_t w =
          std::min(uint32_t(std::max(bounds.offset.x + int32_t(bounds.extent.width), 0)),
                   dest_extent.width) - x;
      const uint32_t h =
          std::min(uint32_t(std::max(bounds.offset.y + int32_t(bounds.extent.height), 0)),
                   dest_extent.height) - y;
      if (w && h) {
        draw.destination->Transition(commands, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        depth_before->Transition(commands, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
        VkImageCopy copy{};
        copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
        copy.srcOffset = copy.dstOffset = {int32_t(x), int32_t(y), 0};
        copy.extent = {w, h, 1};
        vk.vkCmdCopyImage(commands, draw.destination->image(),
                          VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, depth_before->image(),
                          VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &copy);
        flags |= 1u;
        ++stats_.depth_before_copies;
        stats_.depth_before_samples += uint64_t(w) * h * uint32_t(draw.destination->samples());
      }
    }
    depth_before->Transition(commands, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  }
  draw.source->Transition(commands, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                          VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  if (source_scratch) {
    source_scratch->Transition(commands, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                               VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
  }
  if (dest_depth) {
    draw.destination->Transition(commands, VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                 VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
  } else if (dest_scratch) {
    // Copying back only the drawn rectangles must not touch the rest of the destination, so a
    // destination that holds nothing yet is cleared here like the draw's loadOp CLEAR did.
    if (!dest_initialized) {
      draw.destination->Clear(commands, {});
    }
    dest_scratch->Transition(commands, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  } else {
    draw.destination->Transition(commands, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
  }
  const VkExtent2D extent = draw.destination->extent();
  VkRenderingAttachmentInfo attachment{VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO};
  attachment.imageView = dest_scratch ? dest_scratch->view() : draw.destination->view();
  attachment.imageLayout = dest_depth ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL
                                      : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
  // A destination that holds nothing yet starts zeroed outside the copied tiles. The scratch
  // image is always cleared: only its drawn rectangles are copied back.
  attachment.loadOp = dest_scratch || !dest_initialized ? VK_ATTACHMENT_LOAD_OP_CLEAR
                                                        : VK_ATTACHMENT_LOAD_OP_LOAD;
  attachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
  VkRenderingInfo rendering{VK_STRUCTURE_TYPE_RENDERING_INFO};
  rendering.renderArea = {{0, 0}, extent};
  rendering.layerCount = 1;
  if (dest_depth) {
    rendering.pDepthAttachment = &attachment;
    rendering.pStencilAttachment = &attachment;
  } else {
    rendering.colorAttachmentCount = 1;
    rendering.pColorAttachments = &attachment;
  }
  vk.vkCmdBeginRendering(commands, &rendering);
  const VkViewport viewport{0.0f, 0.0f, float(extent.width), float(extent.height), 0.0f, 1.0f};
  const VkRect2D scissor{{0, 0}, extent};
  vk.vkCmdSetViewport(commands, 0, 1, &viewport);
  vk.vkCmdSetScissor(commands, 0, 1, &scissor);
  vk.vkCmdBindDescriptorSets(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline_layout_, 0, 1,
                             &set, 0, nullptr);
  TransferConstants constants{};
  constants.target_size[0] = float(extent.width);
  constants.target_size[1] = float(extent.height);
  constants.address = draw.address;
  constants.formats = draw.formats;
  constants.tile_mask = draw.tile_mask;
  constants.flags = flags;
  ++stats_.draws;
  if (source_uint || dest_uint) {
    ++stats_.f16_scratch_copies;
  }
  const auto draw_rectangles = [&](uint32_t stencil_mask) {
    constants.stencil_mask = stencil_mask;
    for (const VkRect2D& rect : draw.rectangles) {
      constants.rect[0] = float(rect.offset.x);
      constants.rect[1] = float(rect.offset.y);
      constants.rect[2] = float(rect.offset.x + int32_t(rect.extent.width));
      constants.rect[3] = float(rect.offset.y + int32_t(rect.extent.height));
      vk.vkCmdPushConstants(commands, pipeline_layout_,
                            VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0,
                            sizeof(constants), &constants);
      vk.vkCmdDraw(commands, 6, 1, 0, 0);
    }
  };
  vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, pipeline);
  draw_rectangles(0);
  if (stencil_bit_pipeline != VK_NULL_HANDLE) {
    // No stencil export: clear the stencil of the rectangles, then set each of its 8 bits where
    // the guest stencil has it.
    std::vector<VkClearRect> clear_rects;
    clear_rects.reserve(draw.rectangles.size());
    for (const VkRect2D& rect : draw.rectangles) {
      clear_rects.push_back({rect, 0, 1});
    }
    VkClearAttachment clear{VK_IMAGE_ASPECT_STENCIL_BIT, 0, {}};
    clear.clearValue.depthStencil = {0.0f, 0};
    vk.vkCmdClearAttachments(commands, 1, &clear, uint32_t(clear_rects.size()),
                             clear_rects.data());
    vk.vkCmdBindPipeline(commands, VK_PIPELINE_BIND_POINT_GRAPHICS, stencil_bit_pipeline);
    for (uint32_t bit = 0; bit < 8; ++bit) {
      vk.vkCmdSetStencilWriteMask(commands, VK_STENCIL_FACE_FRONT_AND_BACK, 1u << bit);
      draw_rectangles(1u << bit);
    }
  }
  vk.vkCmdEndRendering(commands);
  if (dest_scratch) {
    // Copy exactly the drawn rectangles back so pixels outside them keep the destination's bits.
    dest_scratch->Transition(commands, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
    draw.destination->Transition(commands, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT);
    const VkExtent2D dest_extent = draw.destination->extent();
    for (const VkRect2D& rect : draw.rectangles) {
      const int32_t x0 = std::clamp(rect.offset.x, 0, int32_t(dest_extent.width));
      const int32_t y0 = std::clamp(rect.offset.y, 0, int32_t(dest_extent.height));
      const int32_t x1 =
          std::clamp(rect.offset.x + int32_t(rect.extent.width), 0, int32_t(dest_extent.width));
      const int32_t y1 =
          std::clamp(rect.offset.y + int32_t(rect.extent.height), 0, int32_t(dest_extent.height));
      if (x1 <= x0 || y1 <= y0) {
        continue;
      }
      VkImageCopy copy{};
      copy.srcSubresource = copy.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
      copy.srcOffset = copy.dstOffset = {x0, y0, 0};
      copy.extent = {uint32_t(x1 - x0), uint32_t(y1 - y0), 1};
      vk.vkCmdCopyImage(commands, dest_scratch->image(), VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        draw.destination->image(), VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1,
                        &copy);
    }
  }
  return true;
}

}  // namespace rex::graphics::native
