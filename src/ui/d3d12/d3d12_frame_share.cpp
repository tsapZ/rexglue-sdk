/**
 * @file        ui/d3d12/d3d12_frame_share.cpp
 * @brief       Hands the presented picture to another program on this PC, on the graphics card
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <algorithm>
#include <atomic>
#include <string>
#include <utility>

#include <rex/logging.h>
#include <rex/ui/d3d12/d3d12_frame_share.h>

namespace rex::ui::d3d12 {

namespace {

constexpr uint64_t kLookEveryMs = 1000;
constexpr uint64_t kReaderGoneMs = 2000;
constexpr uint64_t kRefusedMs = 5000;

int64_t QpcNow() {
  LARGE_INTEGER time;
  QueryPerformanceCounter(&time);
  return time.QuadPart;
}

// The reader's fields change under our feet.
template <typename T>
T ReadShared(const T& value) {
  return *const_cast<const volatile T*>(&value);
}

}  // namespace

D3D12FrameShare::~D3D12FrameShare() {
  ReleaseTextures();
  if (fence_handle_) {
    CloseHandle(fence_handle_);
  }
  CloseBlock();
}

void D3D12FrameShare::CloseBlock() {
  if (event_) {
    CloseHandle(event_);
    event_ = nullptr;
  }
  if (block_) {
    UnmapViewOfFile(block_);
    block_ = nullptr;
  }
  if (mapping_) {
    CloseHandle(mapping_);
    mapping_ = nullptr;
  }
}

bool D3D12FrameShare::ReaderThere() {
  const uint64_t now = GetTickCount64();
  if (!block_) {
    if (now < next_look_ms_) {
      return false;
    }
    next_look_ms_ = now + kLookEveryMs;
    const std::wstring name = L"Local\\ReXGlueFrameShare." +
                              std::to_wstring(GetCurrentProcessId()) + L"." +
                              std::to_wstring(place_);
    mapping_ = OpenFileMappingW(FILE_MAP_READ | FILE_MAP_WRITE, FALSE, name.c_str());
    if (!mapping_) {
      return false;
    }
    block_ = static_cast<FrameShareBlock*>(
        MapViewOfFile(mapping_, FILE_MAP_READ | FILE_MAP_WRITE, 0, 0, sizeof(FrameShareBlock)));
    event_ = OpenEventW(EVENT_MODIFY_STATE, FALSE, (name + L".frame").c_str());
    if (!block_ || !event_ || ReadShared(block_->magic) != kFrameShareMagic ||
        ReadShared(block_->version) != kFrameShareVersion ||
        int64_t(now - ReadShared(block_->heartbeat_ms)) > int64_t(kReaderGoneMs)) {
      CloseBlock();
      return false;
    }
    // A new reader's block holds none of our handles yet, or those of an earlier presenter in this
    // process.
    generation_ = std::max(generation_, ReadShared(block_->generation)) + 1;
    slot_ = kFrameShareNoSlot;
    REXLOG_INFO("Frame share: another program takes the picture (place {})", place_);
  }
  // Signed: the reader may have written its heartbeat a moment after `now` was read.
  if (int64_t(now - ReadShared(block_->heartbeat_ms)) > int64_t(kReaderGoneMs)) {
    REXLOG_INFO("Frame share: the program at place {} is gone after {} pictures", place_, frame_);
    CloseBlock();
    ReleaseTextures();
    return false;
  }
  return true;
}

// The game's part of the block as it is now; slot_ kFrameShareNoSlot: no picture, and no handles.
void D3D12FrameShare::Publish() {
  const bool picture = slot_ != kFrameShareNoSlot;
  auto* sequence = reinterpret_cast<volatile LONG*>(&block_->sequence);
  InterlockedIncrement(sequence);
  block_->generation = generation_;
  block_->width = width_;
  block_->height = height_;
  block_->dxgi_format = uint32_t(format_);
  block_->slot = slot_;
  block_->frame = frame_;
  block_->time_qpc = QpcNow();
  block_->fence_handle = picture ? uint64_t(reinterpret_cast<uintptr_t>(fence_handle_)) : 0;
  for (uint32_t i = 0; i < kFrameShareSlots; ++i) {
    block_->texture_handles[i] =
        picture ? uint64_t(reinterpret_cast<uintptr_t>(texture_handles_[i])) : 0;
  }
  std::atomic_thread_fence(std::memory_order_seq_cst);
  InterlockedIncrement(sequence);
}

void D3D12FrameShare::ReleaseTextures() {
  // The handles in the block end here: a reader that opened them now would get a closed one, or
  // another handle of the game with the same number.
  if (block_ && slot_ != kFrameShareNoSlot) {
    slot_ = kFrameShareNoSlot;
    ++generation_;
    Publish();
  }
  // The graphics card may still copy into them. Rare (a new window size, the reader gone), so wait
  // here.
  bool done = !signal_failed_ && (!fence_ || fence_->GetCompletedValue() >= frame_);
  if (!done && !signal_failed_) {
    if (HANDLE event = CreateEventW(nullptr, TRUE, FALSE, nullptr)) {
      done = SUCCEEDED(fence_->SetEventOnCompletion(frame_, event)) &&
             WaitForSingleObject(event, 2000) == WAIT_OBJECT_0;
      CloseHandle(event);
    }
  }
  for (uint32_t i = 0; i < kFrameShareSlots; ++i) {
    if (texture_handles_[i]) {
      CloseHandle(texture_handles_[i]);
      texture_handles_[i] = nullptr;
    }
    if (!done) {
      // A card that hangs this long or a lost device: freed under a copy, the textures would take
      // the game down with them, so they stay until the process ends.
      (void)textures_[i].Detach();
    }
    textures_[i].Reset();
  }
  if (!done) {
    REXLOG_WARN("Frame share: the graphics card didn't finish the last copy, its textures stay");
    (void)fence_.Detach();
    if (fence_handle_) {
      CloseHandle(fence_handle_);
      fence_handle_ = nullptr;  // EnsureTextures makes a new fence
    }
    frame_ = 0;
    signal_failed_ = false;
  }
  width_ = height_ = 0;
  slot_ = kFrameShareNoSlot;
}

bool D3D12FrameShare::EnsureTextures(ID3D12Device* device,
                                     const D3D12_RESOURCE_DESC& back_buffer_desc) {
  if (textures_[0] && width_ == back_buffer_desc.Width && height_ == back_buffer_desc.Height &&
      format_ == back_buffer_desc.Format) {
    return true;
  }
  if (refused_width_ == back_buffer_desc.Width && refused_height_ == back_buffer_desc.Height &&
      GetTickCount64() < refused_until_ms_) {
    return false;
  }
  ReleaseTextures();
  bool ok = true;
  if (!fence_handle_) {
    fence_.Reset();
    ok = SUCCEEDED(device->CreateFence(0, D3D12_FENCE_FLAG_SHARED, IID_PPV_ARGS(&fence_))) &&
         SUCCEEDED(device->CreateSharedHandle(fence_.Get(), nullptr, GENERIC_ALL, nullptr,
                                              &fence_handle_));
    frame_ = 0;
  }
  D3D12_HEAP_PROPERTIES heap = {};
  heap.Type = D3D12_HEAP_TYPE_DEFAULT;
  D3D12_RESOURCE_DESC desc = back_buffer_desc;
  desc.Alignment = 0;
  desc.MipLevels = 1;
  // Simultaneous access: both queues use the texture in the common state, without barriers. Render
  // target: Direct3D 11 opens it with the bind flags a reader needs.
  desc.Flags =
      D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
  for (uint32_t i = 0; ok && i < kFrameShareSlots; ++i) {
    ok = SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_SHARED, &desc,
                                                   D3D12_RESOURCE_STATE_COMMON, nullptr,
                                                   IID_PPV_ARGS(&textures_[i]))) &&
         SUCCEEDED(device->CreateSharedHandle(textures_[i].Get(), nullptr, GENERIC_ALL, nullptr,
                                              &texture_handles_[i]));
  }
  if (!ok) {
    REXLOG_WARN("Frame share: no shared textures for {}x{}", uint32_t(back_buffer_desc.Width),
                back_buffer_desc.Height);
    ReleaseTextures();
    refused_width_ = back_buffer_desc.Width;
    refused_height_ = back_buffer_desc.Height;
    refused_until_ms_ = GetTickCount64() + kRefusedMs;
    return false;
  }
  refused_width_ = 0;
  width_ = uint32_t(back_buffer_desc.Width);
  height_ = back_buffer_desc.Height;
  format_ = back_buffer_desc.Format;
  ++generation_;
  return true;
}

bool D3D12FrameShare::Record(ID3D12Device* device, ID3D12GraphicsCommandList* command_list,
                             ID3D12Resource* back_buffer) {
  recorded_ = kFrameShareNoSlot;
  if (!ReaderThere()) {
    return false;
  }
  // A game running far faster than the reader's stream copies only what it can use. The pictures
  // keep to a beat of that interval instead of counting from the last one taken: a game at 100 FPS
  // gave 50 pictures for a stream of 60. A picture an eighth of the interval early is taken too, so
  // a game at the stream's own rate loses none to a short frame.
  const int64_t now = QpcNow();
  LARGE_INTEGER frequency;
  QueryPerformanceFrequency(&frequency);
  const int64_t interval = int64_t(ReadShared(block_->interval_us)) * frequency.QuadPart / 1000000;
  const int64_t since = now - last_qpc_;
  if (since < interval - interval / 8) {
    return false;
  }
  if (!EnsureTextures(device, back_buffer->GetDesc())) {
    return false;
  }
  last_qpc_ = since < 2 * interval ? last_qpc_ + interval : now;
  // Neither the newest picture (the reader may be about to take it) nor the one being read: with
  // three there is always one left.
  const uint32_t reading = ReadShared(block_->reader_slot);
  uint32_t slot = 0;
  while (slot == slot_ || slot == reading) {
    ++slot;
  }

  D3D12_RESOURCE_BARRIER barrier = {};
  barrier.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
  barrier.Transition.pResource = back_buffer;
  barrier.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
  barrier.Transition.StateBefore = D3D12_RESOURCE_STATE_RENDER_TARGET;
  barrier.Transition.StateAfter = D3D12_RESOURCE_STATE_COPY_SOURCE;
  command_list->ResourceBarrier(1, &barrier);
  command_list->CopyResource(textures_[slot].Get(), back_buffer);
  std::swap(barrier.Transition.StateBefore, barrier.Transition.StateAfter);
  command_list->ResourceBarrier(1, &barrier);
  recorded_ = slot;
  return true;
}

void D3D12FrameShare::Submitted(ID3D12CommandQueue* queue) {
  if (recorded_ == kFrameShareNoSlot || !block_) {
    return;
  }
  if (FAILED(queue->Signal(fence_.Get(), frame_ + 1))) {
    recorded_ = kFrameShareNoSlot;
    signal_failed_ = true;
    return;
  }
  ++frame_;
  slot_ = recorded_;
  recorded_ = kFrameShareNoSlot;
  Publish();
  SetEvent(event_);
}

}  // namespace rex::ui::d3d12
