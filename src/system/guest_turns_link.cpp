/**
 * The line between two copies that calculate the same game (guest_turns_link.h): a TCP connection,
 * used only by the guest thread that has the turn, so it needs no lock and no thread of its own.
 */

#include <rex/system/guest_turns_link.h>
#include <rex/thread/guest_turns.h>

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <thread>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/platform.h>

#if REX_PLATFORM_WIN32
#include <WinSock2.h>

#include <WS2tcpip.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/select.h>
#include <sys/socket.h>
#include <unistd.h>
#endif

REXCVAR_DEFINE_STRING(guest_turns_link, "", "Kernel",
                      "guest_threads_in_turn: play with a second copy on this PC that calculates "
                      "the same game: host:<port> in one, join:<port> in the other")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(guest_turns_link_delay, 3, "Kernel",
                     "guest_turns_link: how many frames later an input counts, in both copies the "
                     "same")
    .range(1, 30)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::system {
namespace {

using Clock = std::chrono::steady_clock;
constexpr auto kFindTime = std::chrono::minutes(2);

void CloseSocket(int64_t s) {
#if REX_PLATFORM_WIN32
  closesocket(SOCKET(s));
#else
  close(int(s));
#endif
}

sockaddr_in Loopback(uint16_t port) {
  sockaddr_in address{};
  address.sin_family = AF_INET;
  address.sin_port = htons(port);
  address.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
  return address;
}

// The connection, or -1 after kFindTime.
int64_t Find(bool host, uint16_t port) {
#if REX_PLATFORM_WIN32
  WSADATA data;
  WSAStartup(MAKEWORD(2, 2), &data);
#endif
  const auto until = Clock::now() + kFindTime;
  const sockaddr_in address = Loopback(port);
  int64_t found = -1;
  if (host) {
    const auto listener = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (bind(listener, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) ||
        listen(listener, 1)) {
      CloseSocket(int64_t(listener));
      return -1;
    }
    fd_set waiting;
    FD_ZERO(&waiting);
    FD_SET(listener, &waiting);
    timeval time{};
    time.tv_sec = long(std::chrono::duration_cast<std::chrono::seconds>(kFindTime).count());
    if (select(int(listener) + 1, &waiting, nullptr, nullptr, &time) > 0) {
      found = int64_t(accept(listener, nullptr, nullptr));
    }
    CloseSocket(int64_t(listener));
  } else {
    while (found < 0 && Clock::now() < until) {
      const auto s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
      if (!connect(s, reinterpret_cast<const sockaddr*>(&address), sizeof(address))) {
        found = int64_t(s);
      } else {
        CloseSocket(int64_t(s));
        std::this_thread::sleep_for(std::chrono::milliseconds(200));
      }
    }
  }
  if (found >= 0) {
    const int on = 1;
#if REX_PLATFORM_WIN32
    setsockopt(SOCKET(found), IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&on),
               sizeof(on));
#else
    setsockopt(int(found), IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
#endif
  }
  return found;
}

}  // namespace

GuestTurnsLink::GuestTurnsLink(int64_t socket, uint32_t player, uint64_t delay)
    : socket_(socket), player_(player), delay_(delay) {}

bool GuestTurnsLink::Wanted() { return !REXCVAR_GET(guest_turns_link).empty(); }
bool GuestTurnsLink::WantedAsHost() { return REXCVAR_GET(guest_turns_link).starts_with("host:"); }

GuestTurnsLink* GuestTurnsLink::Get() {
  // Never destroyed: a guest thread may still be in here when the statics go.
  static GuestTurnsLink* link = []() -> GuestTurnsLink* {
    const std::string name = REXCVAR_GET(guest_turns_link);
    if (name.empty()) return nullptr;
    const bool host = name.starts_with("host:");
    const int port = host || name.starts_with("join:") ? std::atoi(name.c_str() + 5) : 0;
    if (port < 1024 || port > 65535) {
      REXSYS_ERROR("guest_turns_link: host:<port> or join:<port>, not '{}'", name);
      return nullptr;
    }
    const rex::thread::turns::KeepTurn keep;
    const int64_t s = Find(host, uint16_t(port));
    if (s < 0) {
      REXSYS_ERROR("guest_turns_link: the other copy did not come");
      return nullptr;
    }
    const uint64_t delay = uint64_t(REXCVAR_GET(guest_turns_link_delay));
    REXSYS_INFO("guest_turns_link: connected, this copy is player {}, {} frames delay",
                host ? 1 : 2, delay);
    return new GuestTurnsLink(s, host ? 0 : 1, delay);
  }();
  return link;
}

void GuestTurnsLink::Send(const std::string& line) {
  if (gone_) return;
  const std::string text = line + '\n';
  for (size_t sent = 0; sent < text.size();) {
#if REX_PLATFORM_WIN32
    const int n = send(SOCKET(socket_), text.data() + sent, int(text.size() - sent), 0);
#else
    const auto n = send(int(socket_), text.data() + sent, text.size() - sent, MSG_NOSIGNAL);
#endif
    if (n <= 0) {
      gone_ = true;
      return;
    }
    sent += size_t(n);
  }
}

std::optional<std::string> GuestTurnsLink::Receive() {
  const auto start = Clock::now();
  for (;;) {
    if (const size_t end = in_.find('\n'); end != std::string::npos) {
      std::string line = in_.substr(0, end);
      in_.erase(0, end + 1);
      waited_ += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      return line;
    }
    if (gone_) return std::nullopt;
    const rex::thread::turns::KeepTurn keep;
    char part[4096];
#if REX_PLATFORM_WIN32
    const int n = recv(SOCKET(socket_), part, sizeof(part), 0);
#else
    const auto n = recv(int(socket_), part, sizeof(part), 0);
#endif
    if (n <= 0) {
      gone_ = true;
      REXSYS_WARN("guest_turns_link: the other copy is gone");
      continue;
    }
    in_.append(part, size_t(n));
  }
}

double GuestTurnsLink::TakeWaited() {
  const double waited = waited_;
  waited_ = 0;
  return waited;
}

}  // namespace rex::system
