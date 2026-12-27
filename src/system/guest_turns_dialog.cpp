/**
 * The console's own windows in two linked copies of a game (guest_turns_dialog.h).
 */

#include <rex/system/guest_turns_dialog.h>

#include <chrono>
#include <map>
#include <mutex>
#include <thread>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/system/guest_turns_link.h>
#include <rex/system/guest_turns_log.h>
#include <rex/thread/guest_turns.h>

// Each copy's own: the real time it takes is this PC's, as a player's would be.
REXCVAR_DEFINE_STRING(
    guest_turns_window_test, "", "Kernel",
    "Developer option, guest_turns_link: this copy's player answers the console's "
    "windows by itself, without a window: <milliseconds>:<text, or a button's number>");

namespace rex::system {
namespace {

namespace turns = rex::thread::turns;

constexpr const char* kChannel = "window";
// A keyboard window takes a name or a line of text; the rest is nonsense from the other copy.
constexpr size_t kLongestText = 4096;

// Whole UTF-8 without a zero byte: what rex::string::to_utf16 takes without throwing.
bool IsText(std::string_view text) {
  for (size_t i = 0; i < text.size();) {
    const uint8_t first = uint8_t(text[i]);
    const size_t more = first < 0x80       ? 0
                        : first >> 5 == 6  ? 1
                        : first >> 4 == 14 ? 2
                        : first >> 3 == 30 ? 3
                                           : 4;
    if (!first || more > 3 || text.size() - i <= more)
      return false;
    uint32_t c = more ? first & (0x3Fu >> more) : first;
    for (size_t n = 1; n <= more; ++n) {
      const uint8_t next = uint8_t(text[i + n]);
      if (next >> 6 != 2)
        return false;
      c = c << 6 | (next & 0x3F);
    }
    constexpr uint32_t kLeast[] = {0, 0x80, 0x800, 0x10000};
    if (c < kLeast[more] || c > 0x10FFFF || (c >= 0xD800 && c < 0xE000))
      return false;
    i += more + 1;
  }
  return true;
}

std::optional<uint32_t> ReadNumber(std::string_view digits) {
  if (digits.empty() || digits.size() > 9)
    return std::nullopt;
  uint32_t value = 0;
  for (const char c : digits) {
    if (c < '0' || c > '9')
      return std::nullopt;
    value = value * 10 + uint32_t(c - '0');
  }
  return value;
}

int HexDigit(char c) {
  return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
}

// The windows open now, by number. Only touched by the thread that has the turn; the lock is for
// the title's end, when all go on at once.
struct Windows {
  struct Open {
    uint32_t answerer = 0;
    std::optional<GuestTurnsAnswer> answer;
  };
  std::mutex mutex;
  std::map<uint32_t, Open> open;
  uint32_t last = 0;
  bool listening = false;
};
Windows& TheWindows() {
  // Never destroyed: a guest thread may still be in here when the statics go.
  static auto* windows = new Windows();
  return *windows;
}

std::function<void(std::optional<GuestTurnsQuestion>)>& AskedListener() {
  static auto* listener = new std::function<void(std::optional<GuestTurnsQuestion>)>();
  return *listener;
}

void OnEvent(uint32_t player, const std::string& text) {
  const auto read = ReadGuestTurnsAnswer(text);
  if (!read)
    return;
  // After the link's end this copy's own player answers what the other one was asked.
  const GuestTurnsLink* link = GuestTurnsLink::Get();
  const bool alone = !link || link->gone();
  Windows& w = TheWindows();
  std::lock_guard lock(w.mutex);
  const auto window = w.open.find(read->first);
  if (window == w.open.end() || window->second.answer)
    return;
  if (player != window->second.answerer && !alone)
    return;
  window->second.answer = read->second;
}

}  // namespace

uint32_t GuestTurnsAnswerer(uint32_t user) {
  return user == 1 ? 1 : 0;
}

std::string WriteGuestTurnsAnswer(uint32_t number, const GuestTurnsAnswer& answer) {
  std::string line = std::to_string(number) + ' ';
  switch (answer.kind) {
    case GuestTurnsAnswer::Kind::kDefault:
      break;
    case GuestTurnsAnswer::Kind::kCancelled:
      return line + 'c';
    case GuestTurnsAnswer::Kind::kButton:
      return line + 'b' + std::to_string(answer.button);
    case GuestTurnsAnswer::Kind::kText: {
      if (answer.text.size() > kLongestText || !IsText(answer.text))
        break;
      line += 't';
      for (const char c : answer.text) {
        line += "0123456789ABCDEF"[uint8_t(c) >> 4];
        line += "0123456789ABCDEF"[uint8_t(c) & 15];
      }
      return line;
    }
  }
  return line + 'd';
}

std::optional<std::pair<uint32_t, GuestTurnsAnswer>> ReadGuestTurnsAnswer(std::string_view line) {
  const size_t space = line.find(' ');
  const std::optional<uint32_t> number = ReadNumber(line.substr(0, space));
  if (!number || space == std::string_view::npos)
    return std::nullopt;
  const std::string_view what = line.substr(space + 1);
  GuestTurnsAnswer answer;
  if (what == "c") {
    answer.kind = GuestTurnsAnswer::Kind::kCancelled;
  } else if (what.starts_with('b')) {
    if (const std::optional<uint32_t> button = ReadNumber(what.substr(1))) {
      answer.kind = GuestTurnsAnswer::Kind::kButton;
      answer.button = *button;
    }
  } else if (what.starts_with('t') && what.size() % 2 == 1 && what.size() / 2 <= kLongestText) {
    std::string text;
    bool good = true;
    for (size_t i = 1; i < what.size() && good; i += 2) {
      const int high = HexDigit(what[i]), low = HexDigit(what[i + 1]);
      good = high >= 0 && low >= 0;
      text += char(high << 4 | low);
    }
    if (good && IsText(text)) {
      answer.kind = GuestTurnsAnswer::Kind::kText;
      answer.text = std::move(text);
    }
  }
  return std::pair{*number, std::move(answer)};
}

GuestTurnsAskWait::Next GuestTurnsAskWait::Look(uint64_t frame, bool link_gone) {
  if (frame != frame_) {
    frame_ = frame;
    still_ = 0;
  } else if (still_ < kLooksWithoutFrame) {
    ++still_;
  }
  if (link_gone && !here_) {
    if (!gone_since_)
      gone_since_ = frame;
    // The friend's answer may have come before the end and still wait for its frame.
    if (frame > *gone_since_ + delay_) {
      here_ = true;
      return Next::kShowHere;
    }
  }
  if (still_ < kLooksWithoutFrame)
    return Next::kWait;
  // The frame ended for the link isn't one of the game's.
  ++frame_;
  return Next::kEndFrame;
}

bool GuestTurnsAskBoth() {
  // On() first: GuestTurnsLinked() keeps the answer it gave first.
  if (!turns::On() || !turns::HasTurn() || !GuestTurnsLinked())
    return false;
  const GuestTurnsLink* link = GuestTurnsLink::Get();
  return link && !link->gone();
}

std::optional<GuestTurnsAnswer> GuestTurnsAsk(
    GuestTurnsQuestion question, uint32_t user,
    const std::function<bool(std::function<void(const GuestTurnsAnswer&)> done)>& show) {
  GuestTurnsLink* link = GuestTurnsLink::Get();
  if (!link)
    return GuestTurnsAnswer{};
  Windows& w = TheWindows();
  const uint32_t answerer = GuestTurnsAnswerer(user);
  uint32_t number = 0;
  bool listen = false;
  {
    std::lock_guard lock(w.mutex);
    number = ++w.last;
    w.open[number].answerer = answerer;
    listen = !std::exchange(w.listening, true);
  }
  if (listen)
    SetGuestTurnsHandler(kChannel, OnEvent);

  const auto ask_here = [&] {
    const auto done = [number](const GuestTurnsAnswer& answer) {
      GuestTurnsPost(kChannel, WriteGuestTurnsAnswer(number, answer));
    };
    if (const std::string test = REXCVAR_GET(guest_turns_window_test); !test.empty()) {
      const size_t colon = test.find(':');
      const std::string text = colon == std::string::npos ? "" : test.substr(colon + 1);
      const auto time = std::chrono::milliseconds(ReadNumber(test.substr(0, colon)).value_or(0));
      GuestTurnsAnswer answer;
      answer.kind = question == GuestTurnsQuestion::kKeyboard ? GuestTurnsAnswer::Kind::kText
                                                              : GuestTurnsAnswer::Kind::kButton;
      answer.text = text;
      answer.button = ReadNumber(text).value_or(0);
      std::thread([done, answer, time] {
        std::this_thread::sleep_for(time);
        done(answer);
      }).detach();
      return;
    }
    if (!show(done))
      done({});
  };
  const auto tell = [](std::optional<GuestTurnsQuestion> asked) {
    if (AskedListener())
      AskedListener()(asked);
  };
  bool here = answerer == link->player();
  REXSYS_INFO("guest_turns_link: window {} ({}), player {} answers", number,
              question == GuestTurnsQuestion::kKeyboard ? "keyboard" : "message box", answerer + 1);
  if (here) {
    ask_here();
  } else {
    tell(question);
  }

  GuestTurnsAskWait wait(here, GuestTurnsFrameNumber(), link->delay());
  std::optional<GuestTurnsAnswer> answer;
  while (!answer) {
    turns::SleepFor(std::chrono::milliseconds(GuestTurnsAskWait::kLookMs));
    if (!turns::On())
      break;  // the title ends
    {
      std::lock_guard lock(w.mutex);
      answer = w.open[number].answer;
    }
    if (answer)
      break;
    switch (wait.Look(GuestTurnsFrameNumber(), link->gone())) {
      case GuestTurnsAskWait::Next::kWait:
        break;
      case GuestTurnsAskWait::Next::kEndFrame:
        GuestTurnsFrameForLink();
        break;
      case GuestTurnsAskWait::Next::kShowHere:
        REXSYS_INFO(
            "guest_turns_link: window {}, the other copy is gone, its player isn't asked any more",
            number);
        tell(std::nullopt);
        here = true;
        ask_here();
        break;
    }
  }
  if (!here)
    tell(std::nullopt);
  {
    std::lock_guard lock(w.mutex);
    w.open.erase(number);
  }
  if (answer) {
    REXSYS_INFO("guest_turns_link: window {} answered at frame {}", number,
                GuestTurnsFrameNumber());
  }
  return answer;
}

void SetGuestTurnsAskedListener(std::function<void(std::optional<GuestTurnsQuestion>)> listener) {
  AskedListener() = std::move(listener);
}

}  // namespace rex::system
