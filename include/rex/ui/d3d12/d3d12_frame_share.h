/**
 * @file        rex/ui/d3d12/d3d12_frame_share.h
 * @brief       Hands the presented picture to another program on this PC, on the graphics card
 *
 * A streaming program can take the game's picture with Windows.Graphics.Capture, but for a
 * borderless full screen window in front, Windows delivers far fewer frames than the game presents
 * (measured on a 200 Hz screen: 33 of 60 a second; a normal window 57 to 60). Here the finished
 * picture, the UI drawn over it included, is copied into a small ring of shared textures instead.
 *
 * Nothing happens until a program asks: it creates the named block
 * "Local\ReXGlueFrameShare.<process id of the game>.<place>" (FrameShareBlock) and keeps its
 * heartbeat fresh. There are kFrameSharePlaces places, 0 and up, each for one program with its own
 * ring; a program holds its place with the named mutex "<block name>.reader". Without a block the
 * cost is one look for each a second.
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <array>
#include <cstdint>

#include <rex/ui/d3d12/d3d12_api.h>

namespace rex::ui::d3d12 {

inline constexpr uint32_t kFrameShareMagic = 0x52584653;  // "RXFS"
inline constexpr uint32_t kFrameShareVersion = 1;
inline constexpr uint32_t kFrameSharePlaces = 3;
inline constexpr uint32_t kFrameShareSlots = 3;
inline constexpr uint32_t kFrameShareNoSlot = UINT32_MAX;

// The shared block. The reader creates it, fills the first part and may go away at any time; the
// game fills the second part. The handles are the game's own (DuplicateHandle from its process);
// the event "<block name>.frame", made by the reader, is set after every picture.
struct FrameShareBlock {
  // Written by the reader.
  uint32_t magic;
  uint32_t version;
  uint64_t heartbeat_ms;  // GetTickCount64(); older than two seconds: the game stops copying
  uint32_t reader_slot;   // the texture in use by the reader (kFrameShareNoSlot: none), left alone
  uint32_t interval_us;   // pictures closer together than this are left out (0: all of them)
  // Written by the game, `sequence` odd while it does.
  uint32_t sequence;
  uint32_t generation;  // counts up whenever the textures and their handles are new
  uint32_t width;
  uint32_t height;
  uint32_t dxgi_format;
  uint32_t slot;   // the newest picture's texture (kFrameShareNoSlot: none now, the handles are gone)
  uint64_t frame;  // the newest picture's number: the value the fence reaches when its copy is done
  int64_t time_qpc;       // QueryPerformanceCounter when it was handed to the graphics card
  uint64_t fence_handle;  // a shared ID3D12Fence
  uint64_t texture_handles[kFrameShareSlots];  // shared ID3D12Resource, simultaneous access
};
// The reader is another program with its own copy of this struct.
static_assert(sizeof(FrameShareBlock) == 96);

// One place: the ring for one reader.
class D3D12FrameShare {
 public:
  explicit D3D12FrameShare(uint32_t place) : place_(place) {}
  ~D3D12FrameShare();
  D3D12FrameShare(const D3D12FrameShare&) = delete;
  D3D12FrameShare& operator=(const D3D12FrameShare&) = delete;

  // While painting, when the back buffer (in the render target state, and left in it) is complete:
  // records the copy if a reader wants it. True: call Submitted once the command list is on the
  // queue.
  bool Record(ID3D12Device* device, ID3D12GraphicsCommandList* command_list,
              ID3D12Resource* back_buffer);
  void Submitted(ID3D12CommandQueue* queue);

 private:
  const uint32_t place_;

  bool ReaderThere();
  bool EnsureTextures(ID3D12Device* device, const D3D12_RESOURCE_DESC& back_buffer_desc);
  void Publish();
  void ReleaseTextures();
  void CloseBlock();

  HANDLE mapping_ = nullptr;
  FrameShareBlock* block_ = nullptr;
  HANDLE event_ = nullptr;
  uint64_t next_look_ms_ = 0;
  // The textures could not be made in this size: tried again after a while or when it changes.
  uint64_t refused_width_ = 0;
  uint32_t refused_height_ = 0;
  uint64_t refused_until_ms_ = 0;
  int64_t last_qpc_ = 0;  // the beat the last recorded picture belongs to, for the reader's interval
  bool signal_failed_ = false;  // a recorded copy has no fence value: nobody knows when it is done

  std::array<Microsoft::WRL::ComPtr<ID3D12Resource>, kFrameShareSlots> textures_;
  std::array<HANDLE, kFrameShareSlots> texture_handles_ = {};
  Microsoft::WRL::ComPtr<ID3D12Fence> fence_;
  HANDLE fence_handle_ = nullptr;
  uint32_t width_ = 0;
  uint32_t height_ = 0;
  DXGI_FORMAT format_ = DXGI_FORMAT_UNKNOWN;
  uint32_t generation_ = 0;
  uint64_t frame_ = 0;
  uint32_t slot_ = kFrameShareNoSlot;      // the newest published one
  uint32_t recorded_ = kFrameShareNoSlot;  // between Record and Submitted
};

// All places, for the presenter.
class D3D12FrameShares {
 public:
  bool Record(ID3D12Device* device, ID3D12GraphicsCommandList* command_list,
              ID3D12Resource* back_buffer) {
    bool any = false;
    for (D3D12FrameShare& place : places_) {
      any |= place.Record(device, command_list, back_buffer);
    }
    return any;
  }
  void Submitted(ID3D12CommandQueue* queue) {
    for (D3D12FrameShare& place : places_) {
      place.Submitted(queue);
    }
  }

 private:
  std::array<D3D12FrameShare, kFrameSharePlaces> places_ = {D3D12FrameShare(0), D3D12FrameShare(1),
                                                            D3D12FrameShare(2)};
};

}  // namespace rex::ui::d3d12
