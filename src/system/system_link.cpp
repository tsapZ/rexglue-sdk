/**
 * @file        system/system_link.cpp
 * @brief       System link settings, see system_link.h
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */

#include <rex/system/system_link.h>

#include <algorithm>
#include <random>
#include <string>
#include <string_view>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/thread/guest_turns.h>

REXCVAR_DEFINE_STRING(system_link_address, "", "Kernel",
                      "The IPv4 address this copy uses for the game's own LAN play; empty: no LAN play");
REXCVAR_DEFINE_STRING(system_link_peers, "", "Kernel",
                      "The other copies' IPv4 addresses, with commas between them; a broadcast goes to each of them");
REXCVAR_DEFINE_BOOL(system_link_live, false, "Kernel",
                    "With LAN play on, the player looks signed in to Xbox Live (no server is there)");

REXCVAR_DEFINE_INT32(system_link_loopback_net, 0, "Kernel",
                     "For tests of LAN play on one PC: the sockets use 127.0.<this>.x for the game's 127.0.0.x");

namespace rex::system::system_link {
namespace {

// "1.2.3.4" as 0x01020304, 0 for anything else.
uint32_t ParseAddress(std::string_view text) {
  uint32_t address = 0;
  uint32_t part = 0;
  int digits = 0;
  int dots = 0;
  for (char c : text) {
    if (c >= '0' && c <= '9') {
      part = part * 10 + uint32_t(c - '0');
      if (++digits > 3 || part > 255) {
        return 0;
      }
    } else if (c == '.') {
      if (!digits || ++dots > 3) {
        return 0;
      }
      address = address << 8 | part;
      part = 0;
      digits = 0;
    } else if (c != ' ') {
      return 0;
    }
  }
  return dots == 3 && digits ? address << 8 | part : 0;
}

struct Settings {
  uint32_t address = 0;
  std::vector<uint32_t> peers;

  Settings() {
    const std::string own = REXCVAR_GET(system_link_address);
    if (own.empty()) {
      return;
    }
    address = ParseAddress(own);
    if (!address) {
      REXSYS_WARN("system link: system_link_address is no IPv4 address, LAN play stays off");
      return;
    }
    const std::string all = REXCVAR_GET(system_link_peers);
    for (size_t at = 0; at < all.size();) {
      const size_t end = std::min(all.find(',', at), all.size());
      const uint32_t peer = ParseAddress(std::string_view(all).substr(at, end - at));
      if (peer && peer != address) {
        peers.push_back(peer);
      }
      at = end + 1;
    }
    REXSYS_INFO("system link: on, {} other address(es)", peers.size());
  }
};

// Read once, at the game's first network call: the settings file and the command line are in by then.
const Settings& Get() {
  static const Settings settings;
  return settings;
}

}  // namespace

bool enabled() {
  return Get().address != 0;
}

uint32_t address() {
  return Get().address;
}

const std::vector<uint32_t>& peers() {
  return Get().peers;
}

bool live() {
  return enabled() && REXCVAR_GET(system_link_live);
}

uint32_t on_wire(uint32_t address) {
  const uint32_t net = uint32_t(REXCVAR_GET(system_link_loopback_net)) & 0xFF;
  return net && address >> 8 == 0x7F0000 ? address | net << 8 : address;
}

uint32_t from_wire(uint32_t address) {
  const uint32_t net = uint32_t(REXCVAR_GET(system_link_loopback_net)) & 0xFF;
  return net && address >> 8 == (0x7F0000 | net) ? address & 0xFFFF00FF : address;
}

uint64_t player_id() {
  return player_id(address());
}

uint64_t player_id(uint32_t address) {
  // 0009...: a Live player's id, E000...: one of a player who only exists on the console.
  return (live() ? 0x0009000000000000ull : 0xE000000000000000ull) | address;
}

void fill_random(void* out, uint32_t length) {
  static thread_local std::random_device device;
  auto* bytes = static_cast<uint8_t*>(out);
  if (rex::thread::turns::HasTurn()) {
    // Guest threads in turn: the same numbers in every run (nobody else asks meanwhile).
    static std::mt19937 fixed;
    for (uint32_t i = 0; i < length; ++i) bytes[i] = uint8_t(fixed());
    return;
  }
  for (uint32_t i = 0; i < length; ++i) {
    bytes[i] = uint8_t(device());
  }
}

void ethernet_address(uint32_t ipv4, uint8_t out[6]) {
  // 02: an address given by software, not a real card's.
  out[0] = 0x02;
  out[1] = 0x00;
  out[2] = uint8_t(ipv4 >> 24);
  out[3] = uint8_t(ipv4 >> 16);
  out[4] = uint8_t(ipv4 >> 8);
  out[5] = uint8_t(ipv4);
}

}  // namespace rex::system::system_link
