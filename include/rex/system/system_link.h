/**
 * @file        system/system_link.h
 * @brief       System link: the game's own LAN play between copies of it
 *
 * Off unless the system_link_address setting names an address. Then the XNet calls answer as on a console with a network
 * cable, every socket lives on that address, and a broadcast goes to each address of system_link_peers. With addresses out
 * of 127.0.0.0/8 several copies on one PC see each other as several consoles.
 *
 * @copyright   Copyright (c) 2026 tsapZ and Skylanders: Core of Light contributors
 *
 * @license     BSD 3-Clause License
 *              See LICENSE file in the project root for full license text.
 */
#pragma once

#include <cstdint>
#include <vector>

namespace rex::system::system_link {

// True when system_link_address holds an IPv4 address.
bool enabled();

// This copy's address, 127.0.0.1 as 0x7F000001; 0 when off.
uint32_t address();

// The other copies' addresses, in the same form.
const std::vector<uint32_t>& peers();

// True when the player should look signed in to Live as well (system_link_live): some menus ask for it before they open.
bool live();

// The address a socket really uses for one the game knows, and back: the same one, but with system_link_loopback_net 127.0.0.x is
// 127.0.<net>.x on the wire (two copies with a stand-in for the other one each, on one PC).
uint32_t on_wire(uint32_t address);
uint32_t from_wire(uint32_t address);

// The player's id, one per copy: two copies with the same id would take each other for themselves.
uint64_t player_id();
// The id of the player at one of the other addresses.
uint64_t player_id(uint32_t address);

// Random bytes: keys and session ids must differ between two copies.
void fill_random(void* out, uint32_t length);

// The six bytes of a made-up network card address for an IPv4 address; two copies never share one.
void ethernet_address(uint32_t ipv4, uint8_t out[6]);

}  // namespace rex::system::system_link
