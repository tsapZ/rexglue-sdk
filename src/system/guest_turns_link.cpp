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
#include <rex/graphics/edram_layout.h>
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
REXCVAR_DEFINE_STRING(guest_turns_session_except, "", "Kernel",
                      "Developer option, guest_turns_link: settings each copy keeps its own value of, "
                      "separated by commas, to measure whether they may differ. In both copies the "
                      "same list")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::system {
namespace {

using Clock = std::chrono::steady_clock;
constexpr auto kFindTime = std::chrono::minutes(2);
// For the whole of AgreeOnGuestTurnsSession, once the connection is there.
constexpr auto kAgreeTime = std::chrono::seconds(20);
// The longest line there is: a figure is 2 KB of text, the settings some 10 KB.
constexpr size_t kLongestLine = 256 * 1024;

// A setting's value for the log: not a player's name.
std::string ForLog(const std::string& name, const std::string& value) {
  return name == "user_name" ? "<a name>" : value;
}

std::function<void(const GuestTurnsRefusal&)>& RefusalHandler() {
  static auto* handler = new std::function<void(const GuestTurnsRefusal&)>();
  return *handler;
}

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

std::optional<std::string> GuestTurnsLink::Receive(std::optional<Clock::time_point> until) {
  const auto start = Clock::now();
  for (;;) {
    if (const size_t end = in_.find('\n'); end != std::string::npos) {
      std::string line = in_.substr(0, end);
      in_.erase(0, end + 1);
      waited_ += std::chrono::duration<double, std::milli>(Clock::now() - start).count();
      return line;
    }
    if (gone_) return std::nullopt;
    if (in_.size() > kLongestLine) {
      REXSYS_ERROR("guest_turns_link: the other copy sends a line without an end");
      Close();
      continue;
    }
    const rex::thread::turns::KeepTurn keep;
    if (until) {
      const auto left = std::chrono::duration_cast<std::chrono::microseconds>(*until - Clock::now());
      fd_set waiting;
      FD_ZERO(&waiting);
#if REX_PLATFORM_WIN32
      FD_SET(SOCKET(socket_), &waiting);
#else
      FD_SET(int(socket_), &waiting);
#endif
      timeval time{};
      time.tv_sec = decltype(time.tv_sec)(std::max<int64_t>(0, left.count()) / 1000000);
      time.tv_usec = decltype(time.tv_usec)(std::max<int64_t>(0, left.count()) % 1000000);
      if (select(int(socket_) + 1, &waiting, nullptr, nullptr, &time) <= 0) {
        REXSYS_WARN("guest_turns_link: the other copy does not answer");
        Close();
        continue;
      }
    }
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

void GuestTurnsLink::Close() {
  // Only the sending side: the socket itself stays until the process ends, so what is still on its
  // way isn't cut off.
#if REX_PLATFORM_WIN32
  shutdown(SOCKET(socket_), SD_SEND);
#else
  shutdown(int(socket_), SHUT_WR);
#endif
  gone_ = true;
}

GuestTurnsRefusal GuestTurnsLink::Agree(const GuestTurnsSession& session) {
  const auto until = Clock::now() + kAgreeTime;
  const GuestTurnsLine line{[this](const std::string& text) { Send(text); },
                            [this, until] { return Receive(until); }};
  const GuestTurnsRefusal refusal =
      AgreeOverLine(player_ == 0, session, line, [this](const GuestTurnsSetting& s) {
        const std::string before = rex::cvar::GetFlagByName(s.name);
        if (!rex::cvar::HoldForSession({s.name, s.chosen, s.value})) return false;
        const std::string now = rex::cvar::GetFlagByName(s.name);
        if (now != before) {
          REXSYS_INFO("guest_turns_link: {} = {} for this session (here it was {})", s.name,
                      ForLog(s.name, now), ForLog(s.name, before));
        }
        // Held twice when a PC can't do what the host's value needs.
        if (std::none_of(agreed_.begin(), agreed_.end(),
                         [&s](const GuestTurnsSetting& a) { return a.name == s.name; })) {
          agreed_.push_back({s.name});
        }
        return true;
      });
  if (refusal) {
    agreed_.clear();
    Close();
    return refusal;
  }
  delay_ = uint64_t(REXCVAR_GET(guest_turns_link_delay));  // the host's
  REXSYS_INFO("guest_turns_link: both copies agree on {} settings, {} frames delay", agreed_.size(),
              delay_);
  return {};
}

std::vector<GuestTurnsSetting> GuestTurnsLink::Now() const {
  std::vector<GuestTurnsSetting> now = agreed_;
  for (GuestTurnsSetting& s : now) s.value = rex::cvar::GetFlagByName(s.name);
  // Not a setting but what came of it: a renderer that couldn't start leaves another one with less room, and the games
  // lay out their picture by it.
  if (!now.empty()) now.push_back({"edram_tiles", true, std::to_string(rex::graphics::ActiveEdramLayout().tile_count)});
  return now;
}

std::string GuestTurnsLink::State() const { return WriteGuestTurnsState(Now()); }

void GuestTurnsLink::CheckState(std::string_view theirs) {
  const GuestTurnsRefusal refusal = CompareGuestTurnsState(Now(), theirs);
  if (!refusal) {
    REXSYS_INFO("guest_turns_link: the settings are the same in both copies");
    return;
  }
  REXSYS_ERROR("guest_turns_link: not the same setting in both copies, the link ends: {} is '{}' here, "
               "'{}' there",
               refusal.name, ForLog(refusal.name, refusal.here),
               ForLog(refusal.name, refusal.there));
  Close();
  if (RefusalHandler()) RefusalHandler()(refusal);
}

GuestTurnsRefusal AgreeOnGuestTurnsSession(const GuestTurnsSession& session) {
  using Why = GuestTurnsRefusal::Why;
  if (!GuestTurnsLink::Wanted()) return {};
  const auto log = [](const GuestTurnsRefusal& refusal) {
    if (refusal) {
      REXSYS_ERROR("guest_turns_link: no session, reason {} {}, here '{}', there '{}'",
                   int(refusal.why), refusal.name, ForLog(refusal.name, refusal.here),
                   ForLog(refusal.name, refusal.there));
    }
    return refusal;
  };
  // Without it nothing keeps the copies in step, and the link itself would never be asked for.
  if (!rex::cvar::Query<bool>("guest_threads_in_turn")) {
    return log({Why::kSetup, "guest_threads_in_turn"});
  }
  GuestTurnsSession used = session;
  const std::string except = "," + REXCVAR_GET(guest_turns_session_except) + ",";
  const auto is_except = [&except](const GuestTurnsSetting& s) {
    return except.find("," + s.name + ",") != std::string::npos;
  };
  std::erase_if(used.settings, is_except);
  std::erase_if(used.fixed, is_except);
  for (GuestTurnsNeed& need : used.needs) std::erase_if(need.without, is_except);
  GuestTurnsLink* link = GuestTurnsLink::Get();
  if (!link) return log({Why::kNobody});
  return log(link->Agree(used));
}

void SetGuestTurnsRefusalHandler(std::function<void(const GuestTurnsRefusal&)> handler) {
  RefusalHandler() = std::move(handler);
}

double GuestTurnsLink::TakeWaited() {
  const double waited = waited_;
  waited_ = 0;
  return waited;
}

}  // namespace rex::system
