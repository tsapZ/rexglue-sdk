#pragma once

#include <array>
#include <map>
#include <memory>
#include <span>
#include <tuple>

#include <rex/ui/vulkan/single_layout_descriptor_set_pool.h>

#include "color_image.h"

namespace rex::graphics::native {

// Copies EDRAM tiles between render targets of different formats, sample counts or pitches by
// drawing the destination rectangles with edram_transfer.frag, which reinterprets the guest EDRAM
// bits of the source (same-format, same-layout copies are plain image copies instead).
class EdramTransfer {
 public:
  explicit EdramTransfer(const ui::vulkan::VulkanDevice& device) : device_(device) {}
  ~EdramTransfer();
  EdramTransfer(const EdramTransfer&) = delete;
  EdramTransfer& operator=(const EdramTransfer&) = delete;

  bool Initialize();
  // Whether a transfer into a destination with this sample count can be drawn (multisampled
  // destinations need sample rate shading).
  bool SupportsDestinationSamples(VkSampleCountFlagBits samples) const {
    return samples == VK_SAMPLE_COUNT_1_BIT || sample_rate_shading_;
  }
  bool stencil_export() const { return stencil_export_; }
  // Tests: use the 8 stencil-bit passes even where shader stencil export is available.
  void DisableStencilExport() { stencil_export_ = false; }

  size_t Allocate() { return descriptors_->Allocate(); }
  void Free(size_t descriptor) { descriptors_->Free(descriptor); }

  struct Draw {
    ColorImage* source = nullptr;
    ColorImage* destination = nullptr;
    // PackEdramTransferAddress / PackEdramTransferFormats.
    uint32_t address = 0;
    uint32_t formats = 0;
    uint32_t tile_mask = 0;
    std::span<const VkRect2D> rectangles;
  };
  // Records the transfer outside a render pass: transitions both images and draws the
  // rectangles into the destination (cleared first if it holds nothing yet).
  bool Record(VkCommandBuffer commands, size_t descriptor, const Draw& draw);

 private:
  enum class Output : uint32_t { kColor, kDepth, kDepthStencil, kStencilBit };
  VkShaderModule GetFragmentModule(bool source_depth, bool source_ms, bool dest_ms, Output output);
  VkPipeline GetPipeline(bool source_depth, bool source_ms, Output output, VkFormat dest_format,
                         VkSampleCountFlagBits dest_samples);

  const ui::vulkan::VulkanDevice& device_;
  bool sample_rate_shading_ = false;
  bool stencil_export_ = false;
  VkDescriptorSetLayout set_layout_ = VK_NULL_HANDLE;
  std::unique_ptr<ui::vulkan::SingleLayoutDescriptorSetPool> descriptors_;
  VkPipelineLayout pipeline_layout_ = VK_NULL_HANDLE;
  VkSampler sampler_ = VK_NULL_HANDLE;
  VkShaderModule vertex_module_ = VK_NULL_HANDLE;
  // Indexed by (source_depth, source_ms, dest_ms, output).
  std::array<VkShaderModule, 32> fragment_modules_{};
  std::map<std::tuple<bool, bool, Output, VkFormat, VkSampleCountFlagBits>, VkPipeline> pipelines_;
};

}  // namespace rex::graphics::native
