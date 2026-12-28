/**
 * @file        ui/d3d12/d3d12_small_capture.cpp
 * @brief       A small copy of the guest output now and then, without anybody waiting for the GPU
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <memory>
#include <mutex>
#include <utility>

#include <rex/logging.h>
#include <rex/ui/d3d12/d3d12_presenter.h>
#include <rex/ui/d3d12/d3d12_provider.h>
#include <rex/ui/d3d12/d3d12_util.h>

namespace rex::ui::d3d12 {

std::unique_ptr<D3D12Presenter::SmallCapture> D3D12Presenter::CreateSmallCapture() const {
  ID3D12Device* device = provider_.GetDevice();
  auto capture = std::make_unique<SmallCapture>();
  D3D12_DESCRIPTOR_HEAP_DESC rtv_heap_desc = {};
  rtv_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_RTV;
  rtv_heap_desc.NumDescriptors = 1;
  D3D12_DESCRIPTOR_HEAP_DESC view_heap_desc = {};
  view_heap_desc.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
  view_heap_desc.NumDescriptors = 1;
  view_heap_desc.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
  if (FAILED(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT,
                                            IID_PPV_ARGS(&capture->command_allocator))) ||
      FAILED(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT,
                                       capture->command_allocator.Get(), nullptr,
                                       IID_PPV_ARGS(&capture->command_list))) ||
      FAILED(device->CreateDescriptorHeap(&rtv_heap_desc, IID_PPV_ARGS(&capture->rtv_heap))) ||
      FAILED(device->CreateDescriptorHeap(&view_heap_desc, IID_PPV_ARGS(&capture->view_heap))) ||
      !capture->submission_tracker.Initialize(device, provider_.GetDirectQueue())) {
    return nullptr;
  }
  // Command lists are created in an open state.
  capture->command_list->Close();
  return capture;
}

bool D3D12Presenter::ResizeSmallCapture(SmallCapture& capture, uint32_t width,
                                        uint32_t height) const {
  if (capture.texture && capture.width == width && capture.height == height) {
    return true;
  }
  // Nothing is under way here, so the GPU is done with the old ones.
  capture.texture.Reset();
  capture.buffer.Reset();
  ID3D12Device* device = provider_.GetDevice();
  D3D12_RESOURCE_DESC texture_desc = {};
  texture_desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
  texture_desc.Width = width;
  texture_desc.Height = height;
  texture_desc.DepthOrArraySize = 1;
  texture_desc.MipLevels = 1;
  texture_desc.Format = kSwapChainFormat;
  texture_desc.SampleDesc.Count = 1;
  texture_desc.Layout = D3D12_TEXTURE_LAYOUT_UNKNOWN;
  texture_desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET;
  UINT64 buffer_size = 0;
  device->GetCopyableFootprints(&texture_desc, 0, 1, 0, &capture.footprint, nullptr, nullptr,
                                &buffer_size);
  D3D12_RESOURCE_DESC buffer_desc;
  util::FillBufferResourceDesc(buffer_desc, buffer_size, D3D12_RESOURCE_FLAG_NONE);
  if (FAILED(device->CreateCommittedResource(
          &util::kHeapPropertiesDefault, D3D12_HEAP_FLAG_NONE, &texture_desc,
          D3D12_RESOURCE_STATE_COPY_SOURCE, nullptr, IID_PPV_ARGS(&capture.texture))) ||
      FAILED(device->CreateCommittedResource(&util::kHeapPropertiesReadback, D3D12_HEAP_FLAG_NONE,
                                             &buffer_desc, D3D12_RESOURCE_STATE_COPY_DEST, nullptr,
                                             IID_PPV_ARGS(&capture.buffer)))) {
    capture.texture.Reset();
    return false;
  }
  device->CreateRenderTargetView(capture.texture.Get(), nullptr,
                                 capture.rtv_heap->GetCPUDescriptorHandleForHeapStart());
  capture.width = width;
  capture.height = height;
  return true;
}

bool D3D12Presenter::StartSmallCapture(uint32_t max_width) {
  if (small_capture_failed_ || (small_capture_ && small_capture_->submission)) {
    return false;
  }
  Microsoft::WRL::ComPtr<ID3D12Resource> guest_output_resource;
  UINT64 guest_output_submission = 0;
  {
    uint32_t guest_output_mailbox_index;
    std::unique_lock<std::mutex> guest_output_consumer_lock(
        ConsumeGuestOutput(guest_output_mailbox_index, nullptr, nullptr));
    if (guest_output_mailbox_index != UINT32_MAX) {
      guest_output_resource = guest_output_resources_[guest_output_mailbox_index].second;
      guest_output_submission = guest_output_resources_[guest_output_mailbox_index].first;
    }
  }
  if (!guest_output_resource) {
    return false;
  }
  AwaitGuestOutputEnqueued(guest_output_submission);

  if (!small_capture_) {
    small_capture_ = CreateSmallCapture();
  }
  const D3D12_RESOURCE_DESC source_desc = guest_output_resource->GetDesc();
  const std::pair<uint32_t, uint32_t> size =
      SmallCaptureSize(uint32_t(source_desc.Width), uint32_t(source_desc.Height), max_width);
  if (!small_capture_ || !ResizeSmallCapture(*small_capture_, size.first, size.second)) {
    REXLOG_ERROR("D3D12Presenter: No small captures, the objects for them can't be created");
    small_capture_failed_ = true;
    return false;
  }
  SmallCapture& capture = *small_capture_;
  D3D12_SHADER_RESOURCE_VIEW_DESC srv_desc = {};
  srv_desc.Format = kGuestOutputFormat;
  srv_desc.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
  srv_desc.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
  srv_desc.Texture2D.MipLevels = 1;
  provider_.GetDevice()->CreateShaderResourceView(
      guest_output_resource.Get(), &srv_desc,
      capture.view_heap->GetCPUDescriptorHandleForHeapStart());

  ID3D12GraphicsCommandList* command_list = capture.command_list.Get();
  if (FAILED(capture.command_allocator->Reset()) ||
      FAILED(command_list->Reset(capture.command_allocator.Get(), nullptr))) {
    return false;
  }
  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Transition.pResource = capture.texture.Get();
  barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_COPY_SOURCE;
  barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_RENDER_TARGET;
  command_list->ResourceBarrier(1, &barrier);
  // The guest output stays in kGuestOutputInternalState, it is only sampled: as the final painting
  // with bilinear filtering, over the whole small texture.
  const D3D12_CPU_DESCRIPTOR_HANDLE rtv = capture.rtv_heap->GetCPUDescriptorHandleForHeapStart();
  command_list->OMSetRenderTargets(1, &rtv, TRUE, nullptr);
  const D3D12_VIEWPORT viewport = {
      0.0f, 0.0f, float(capture.width), float(capture.height), 0.0f, 1.0f};
  command_list->RSSetViewports(1, &viewport);
  const D3D12_RECT scissor = {0, 0, LONG(capture.width), LONG(capture.height)};
  command_list->RSSetScissorRects(1, &scissor);
  ID3D12DescriptorHeap* view_heap = capture.view_heap.Get();
  command_list->SetDescriptorHeaps(1, &view_heap);
  command_list->SetPipelineState(
      guest_output_paint_final_pipelines_[size_t(GuestOutputPaintEffect::kBilinear)].Get());
  command_list->SetGraphicsRootSignature(
      guest_output_paint_root_signatures_[kGuestOutputPaintRootSignatureIndexBilinear].Get());
  command_list->SetGraphicsRootDescriptorTable(UINT(GuestOutputPaintRootParameter::kSource),
                                               view_heap->GetGPUDescriptorHandleForHeapStart());
  GuestOutputPaintRectangleConstants rectangle;
  rectangle.x = -1.0f;
  rectangle.y = 1.0f;
  rectangle.width = 2.0f;
  rectangle.height = -2.0f;
  command_list->SetGraphicsRoot32BitConstants(UINT(GuestOutputPaintRootParameter::kRectangle),
                                              sizeof(rectangle) / sizeof(uint32_t), &rectangle, 0);
  BilinearConstants bilinear = {};
  bilinear.output_size_inv[0] = 1.0f / float(capture.width);
  bilinear.output_size_inv[1] = 1.0f / float(capture.height);
  command_list->SetGraphicsRoot32BitConstants(UINT(GuestOutputPaintRootParameter::kEffectConstants),
                                              sizeof(bilinear) / sizeof(uint32_t), &bilinear, 0);
  command_list->IASetPrimitiveTopology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLESTRIP);
  command_list->DrawInstanced(4, 1, 0, 0);
  std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
  command_list->ResourceBarrier(1, &barrier);
  D3D12_TEXTURE_COPY_LOCATION copy_dest;
  copy_dest.pResource = capture.buffer.Get();
  copy_dest.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
  copy_dest.PlacedFootprint = capture.footprint;
  D3D12_TEXTURE_COPY_LOCATION copy_source;
  copy_source.pResource = capture.texture.Get();
  copy_source.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
  copy_source.SubresourceIndex = 0;
  command_list->CopyTextureRegion(&copy_dest, 0, 0, 0, &copy_source, nullptr);
  if (FAILED(command_list->Close())) {
    REXLOG_ERROR("D3D12Presenter: No small captures, their command list can't be closed");
    small_capture_failed_ = true;
    return false;
  }
  ID3D12CommandList* execute_command_list = command_list;
  provider_.GetDirectQueue()->ExecuteCommandLists(1, &execute_command_list);
  capture.source = std::move(guest_output_resource);
  capture.submission = capture.submission_tracker.GetCurrentSubmission();
  capture.submission_tracker.NextSubmission();
  return true;
}

bool D3D12Presenter::TakeSmallCapture(RawImage& image_out) {
  if (!small_capture_ || !small_capture_->submission) {
    return false;
  }
  SmallCapture& capture = *small_capture_;
  if (capture.submission_tracker.GetCompletedSubmission() < capture.submission) {
    // Its signal may not have been enqueued: once more, else this one never ends.
    capture.submission_tracker.TrySignalEnqueueing();
    return false;
  }
  capture.submission = 0;
  capture.source.Reset();
  const SIZE_T row_pitch = capture.footprint.Footprint.RowPitch;
  D3D12_RANGE read_range;
  read_range.Begin = SIZE_T(capture.footprint.Offset);
  read_range.End =
      read_range.Begin + row_pitch * (capture.height - 1) + sizeof(uint32_t) * capture.width;
  void* mapping;
  if (FAILED(capture.buffer->Map(0, &read_range, &mapping))) {
    return false;
  }
  image_out.width = capture.width;
  image_out.height = capture.height;
  image_out.stride = sizeof(uint32_t) * image_out.width;
  image_out.data.resize(image_out.stride * image_out.height);
  for (uint32_t y = 0; y < capture.height; ++y) {
    const uint8_t* source =
        reinterpret_cast<const uint8_t*>(mapping) + read_range.Begin + row_pitch * y;
    uint8_t* dest = image_out.data.data() + image_out.stride * y;
    // kSwapChainFormat is B8 G8 R8 A8.
    for (uint32_t x = 0; x < capture.width; ++x, source += 4, dest += 4) {
      dest[0] = source[2];
      dest[1] = source[1];
      dest[2] = source[0];
      dest[3] = 0xFF;
    }
  }
  const D3D12_RANGE written_range = {0, 0};
  capture.buffer->Unmap(0, &written_range);
  return true;
}

}  // namespace rex::ui::d3d12
