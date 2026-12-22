/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2021 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <rex/kernel/xam/apps/xlivebase_app.h>
#include <rex/logging.h>
#include <rex/system/kernel_state.h>
#include <rex/system/system_link.h>
#include <rex/system/xenumerator.h>
#include <rex/thread.h>

namespace rex {
namespace kernel {
namespace xam {
using namespace rex::system;
using namespace rex::system::xam;
namespace apps {
using namespace rex::system;

namespace {

// XONLINE_FRIEND, 196 bytes (no padding after the 8-byte id).
#pragma pack(push, 4)
struct X_ONLINE_FRIEND {
  enum State : uint32_t { kOnline = 0x1, kPlaying = 0x2, kJoinable = 0x10 };
  rex::be<uint64_t> xuid;
  char gamertag[16];
  rex::be<uint32_t> state;
  uint8_t session_id[8];
  rex::be<uint32_t> title_id;
  rex::be<uint32_t> user_time[2];
  uint8_t invite_session_id[8];
  rex::be<uint32_t> invite_time[2];
  rex::be<uint32_t> rich_presence_length;
  rex::be<uint16_t> rich_presence[64];
};
#pragma pack(pop)
static_assert(sizeof(X_ONLINE_FRIEND) == 196);

// One argument of a call the title's own library packed into a message: a type (4) and a pointer to the value.
struct X_MESSAGE_ARGUMENT {
  rex::be<uint32_t> type;
  rex::be<uint32_t> pad[2];
  rex::be<uint32_t> value_ptr;
};
static_assert(sizeof(X_MESSAGE_ARGUMENT) == 16);

}  // namespace

XLiveBaseApp::XLiveBaseApp(KernelState* kernel_state) : App(kernel_state, 0xFC) {}

// XFriendsCreateEnumerator(user, first friend, most friends, out buffer size, out handle). With LAN play on, whoever is
// at the other addresses is a friend who is online in this game; without it there is no list (the call fails, as before).
X_HRESULT XLiveBaseApp::CreateFriendsEnumerator(uint32_t arguments_ptr) {
  if (!system_link::live() || !arguments_ptr) {
    return X_E_FAIL;
  }
  const auto* arguments = memory_->TranslateVirtual<const X_MESSAGE_ARGUMENT*>(arguments_ptr);
  const auto value = [&](int i) {
    const uint32_t ptr = arguments[i].value_ptr;
    return ptr ? memory::load_and_swap<uint32_t>(memory_->TranslateVirtual(ptr)) : 0;
  };
  const uint32_t user_index = value(0), first = value(1), most = value(2);
  const uint32_t size_ptr = arguments[3].value_ptr, handle_ptr = arguments[4].value_ptr;
  if (!most || most > 100 || !size_ptr || !handle_ptr) {
    return X_E_INVALIDARG;
  }
  auto e = make_object<XStaticEnumerator<X_ONLINE_FRIEND>>(kernel_state_, most);
  const X_STATUS result = e->Initialize(user_index, app_id(), 0x00058021, 0x00058022, 0);
  if (XFAILED(result)) {
    return X_E_FAIL;
  }
  const auto& peers = system_link::peers();
  for (uint32_t i = first; i < peers.size() && i - first < most; ++i) {
    X_ONLINE_FRIEND* item = e->AppendItem();
    std::memset(item, 0, sizeof(*item));
    item->xuid = system_link::player_id(peers[i]);
    std::snprintf(item->gamertag, sizeof(item->gamertag), "LAN player %u", (i + 2) % 100);
    item->state = X_ONLINE_FRIEND::kOnline | X_ONLINE_FRIEND::kPlaying | X_ONLINE_FRIEND::kJoinable;
    item->title_id = kernel_state_->title_id();
  }
  memory::store_and_swap<uint32_t>(memory_->TranslateVirtual(size_ptr), most * uint32_t(sizeof(X_ONLINE_FRIEND)));
  memory::store_and_swap<uint32_t>(memory_->TranslateVirtual(handle_ptr), e->handle());
  REXKRNL_INFO("system link: {} friend(s) for player {}", peers.size(), user_index);
  return X_E_SUCCESS;
}

// http://mb.mirage.org/bugzilla/xliveless/main.c

X_HRESULT XLiveBaseApp::DispatchMessageSync(uint32_t message, uint32_t buffer_ptr,
                                            uint32_t buffer_length) {
  // NOTE: buffer_length may be zero or valid.
  auto buffer = memory_->TranslateVirtual(buffer_ptr);
  switch (message) {
    case 0x00058004: {
      // Called on startup, seems to just return a bool in the buffer.
      assert_true(!buffer_length || buffer_length == 4);
      REXKRNL_DEBUG("XLiveBaseGetLogonId({:08X})", buffer_ptr);
      memory::store_and_swap<uint32_t>(buffer + 0, 1);  // ?
      return X_E_SUCCESS;
    }
    case 0x00058006: {
      assert_true(!buffer_length || buffer_length == 4);
      REXKRNL_DEBUG("XLiveBaseGetNatType({:08X})", buffer_ptr);
      memory::store_and_swap<uint32_t>(buffer + 0, 1);  // XONLINE_NAT_OPEN
      return X_E_SUCCESS;
    }
    case 0x00058007: {
      // Occurs if title calls XOnlineGetServiceInfo, expects dwServiceId
      // and pServiceInfo. pServiceInfo should contain pointer to
      // XONLINE_SERVICE_INFO structure.
      REXKRNL_DEBUG("CXLiveLogon::GetServiceInfo({:08X}, {:08X})", buffer_ptr, buffer_length);
      return 0x80151802;  // ERROR_CONNECTION_INVALID
    }
    case 0x0005800E: {
      // XUserMuteListQuery, once a second and player in a session. There is no mute list here, and no voice.
      REXKRNL_DEBUG("XUserMuteListQuery({:08X}, {:08X}) unimplemented", buffer_ptr, buffer_length);
      return X_E_FAIL;
    }
    case 0x00058020: {
      // 0x00058004 is called right before this. The second parameter points to the call's arguments.
      REXKRNL_DEBUG("CXLiveFriends::Enumerate({:08X}, {:08X})", buffer_ptr, buffer_length);
      return CreateFriendsEnumerator(buffer_length);
    }
    case 0x00058023: {
      REXKRNL_DEBUG(
          "CXLiveMessaging::XMessageGameInviteGetAcceptedInfo({:08X}, {:08X}) "
          "unimplemented",
          buffer_ptr, buffer_length);
      return X_E_FAIL;
    }
    case 0x00058046: {
      // Required to be successful for 4D530910 to detect signed-in profile
      // Doesn't seem to set anything in the given buffer, probably only takes
      // input
      REXKRNL_DEBUG("XLiveBaseUnk58046({:08X}, {:08X}) unimplemented", buffer_ptr, buffer_length);
      return X_E_SUCCESS;
    }
    case 0x00058037: {
      REXKRNL_DEBUG("XPresenceInitialize({:08X}, {:08X})", buffer_ptr, buffer_length);
      return X_E_SUCCESS;
    }
  }
  REXKRNL_ERROR(
      "Unimplemented XLIVEBASE message app={:08X}, msg={:08X}, arg1={:08X}, "
      "arg2={:08X}",
      app_id(), message, buffer_ptr, buffer_length);
  return X_E_FAIL;
}

}  // namespace apps
}  // namespace xam
}  // namespace kernel
}  // namespace rex
