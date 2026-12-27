/**
 * How two linked copies agree on a session (guest_turns_session.h), as lines of text. Both sides:
 *
 *   SESSION <version>
 *   f <name> =<value>             a fact
 *   s <name> <c|d> =<value>       the host: a setting, chosen by its player or the default
 *   s <name>                      the guest: a setting it has
 *   n <name> <0|1>                whether this PC can do what a setting needs
 *   .
 * and, when the other side's part has been read:
 *   ok | no <p|f|s> <name>
 *
 * Both compare the same things in the same order, so mostly both find the same reason by
 * themselves; the last line is for what only one of them can see (a value that isn't taken).
 */

#include <rex/system/guest_turns_session.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>

namespace rex::system {
namespace {

using Why = GuestTurnsRefusal::Why;

constexpr std::string_view kHello = "SESSION 2";
constexpr size_t kMostLines = 1024;
constexpr size_t kLongestName = 64;
constexpr size_t kLongestValue = 1024;

bool IsName(std::string_view name) {
  return !name.empty() && name.size() <= kLongestName &&
         std::all_of(name.begin(), name.end(), [](char c) {
           return (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_';
         });
}

// A value as one word: '=' in front, and everything but plain characters as %XX.
std::string Encode(std::string_view value) {
  constexpr char kHex[] = "0123456789ABCDEF";
  std::string out = "=";
  for (const char c : value) {
    if (c > ' ' && c < 0x7F && c != '%') {
      out += c;
    } else {
      out += '%';
      out += kHex[uint8_t(c) >> 4];
      out += kHex[uint8_t(c) & 15];
    }
  }
  return out;
}

std::optional<std::string> Decode(std::string_view word) {
  if (word.empty() || word[0] != '=') return std::nullopt;
  const auto digit = [](char c) {
    return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : -1;
  };
  std::string out;
  for (size_t i = 1; i < word.size(); ++i) {
    if (word[i] != '%') {
      out += word[i];
      continue;
    }
    if (i + 2 >= word.size()) return std::nullopt;
    const int high = digit(word[i + 1]), low = digit(word[i + 2]);
    if (high < 0 || low < 0) return std::nullopt;
    out += char(high << 4 | low);
    i += 2;
  }
  if (out.size() > kLongestValue || out.find('\0') != std::string::npos) return std::nullopt;
  return out;
}

std::vector<std::string_view> Words(std::string_view line) {
  std::vector<std::string_view> words;
  while (!line.empty()) {
    const size_t end = line.find(' ');
    words.push_back(line.substr(0, end));
    line.remove_prefix(end == std::string_view::npos ? line.size() : end + 1);
  }
  return words;
}

struct Theirs {
  std::vector<std::pair<std::string, std::string>> facts;
  std::vector<GuestTurnsSetting> settings;
  std::vector<std::pair<std::string, bool>> needs;
};

// The other side's part up to its ".". kNone: read; kGone; else kProtocol.
Why Read(bool from_host, const GuestTurnsLine& line, Theirs& out) {
  std::optional<std::string> text = line.receive();
  if (!text) return Why::kGone;
  // The verdict is read all the same, so the rest of a part in another version is skipped here.
  Why why = *text == kHello ? Why::kNone : Why::kProtocol;
  for (size_t i = 0; i < kMostLines; ++i) {
    text = line.receive();
    if (!text) return Why::kGone;
    if (*text == ".") return why;
    const std::vector<std::string_view> words = Words(*text);
    if (words.size() == 3 && words[0] == "f" && IsName(words[1])) {
      if (std::optional<std::string> value = Decode(words[2])) {
        out.facts.emplace_back(words[1], std::move(*value));
        continue;
      }
    } else if (from_host && words.size() == 4 && words[0] == "s" && IsName(words[1]) &&
               (words[2] == "c" || words[2] == "d")) {
      if (std::optional<std::string> value = Decode(words[3])) {
        out.settings.push_back({std::string(words[1]), words[2] == "c", std::move(*value)});
        continue;
      }
    } else if (!from_host && words.size() == 2 && words[0] == "s" && IsName(words[1])) {
      out.settings.push_back({std::string(words[1])});
      continue;
    } else if (words.size() == 3 && words[0] == "n" && IsName(words[1]) && (words[2] == "0" || words[2] == "1")) {
      out.needs.emplace_back(words[1], words[2] == "1");
      continue;
    }
    why = Why::kProtocol;
  }
  return Why::kProtocol;
}

// Values of the other side go into a message for the player: only plain characters, not too many.
std::string Plain(std::string_view text) {
  std::string out;
  for (const char c : text.substr(0, 80)) out += c >= ' ' && c < 0x7F ? c : '?';
  return out;
}

GuestTurnsRefusal Differs(Why why, std::string name, std::string_view here, std::string_view there) {
  return {why, std::move(name), Plain(here), Plain(there)};
}

GuestTurnsRefusal CompareParts(const GuestTurnsSession& own, const Theirs& theirs) {
  for (size_t i = 0; i < std::max(own.facts.size(), theirs.facts.size()); ++i) {
    // Another name at this place: another version of the game made the list.
    if (i >= own.facts.size() || i >= theirs.facts.size() ||
        own.facts[i].first != theirs.facts[i].first) {
      return {Why::kProtocol};
    }
    if (own.facts[i].second != theirs.facts[i].second) {
      return Differs(Why::kFact, own.facts[i].first, own.facts[i].second, theirs.facts[i].second);
    }
  }
  if (!std::equal(own.needs.begin(), own.needs.end(), theirs.needs.begin(), theirs.needs.end(),
                  [](const GuestTurnsNeed& a, const auto& b) { return a.name == b.first; })) {
    return {Why::kProtocol};
  }
  // The first name by the alphabet that only one of them has: in both copies the same one.
  std::vector<std::string> here, there, only_one;
  for (const GuestTurnsSetting& s : own.settings) here.push_back(s.name);
  for (const GuestTurnsSetting& s : theirs.settings) there.push_back(s.name);
  std::sort(here.begin(), here.end());
  std::sort(there.begin(), there.end());
  std::set_symmetric_difference(here.begin(), here.end(), there.begin(), there.end(),
                                std::back_inserter(only_one));
  if (!only_one.empty()) return {Why::kSetting, only_one.front()};
  return {};
}

}  // namespace

GuestTurnsRefusal AgreeOverLine(bool host, const GuestTurnsSession& own, const GuestTurnsLine& line,
                                const std::function<bool(const GuestTurnsSetting&)>& hold) {
  line.send(std::string(kHello));
  for (const auto& [name, value] : own.facts) line.send("f " + name + " " + Encode(value));
  for (const GuestTurnsSetting& s : own.settings) {
    line.send(host ? "s " + s.name + (s.chosen ? " c " : " d ") + Encode(s.value) : "s " + s.name);
  }
  for (const GuestTurnsNeed& need : own.needs) line.send("n " + need.name + (need.here ? " 1" : " 0"));
  line.send(".");

  Theirs theirs;
  GuestTurnsRefusal refusal{Read(!host, line, theirs)};
  if (refusal.why == Why::kGone) return refusal;
  if (!refusal) refusal = CompareParts(own, theirs);
  if (!refusal) {
    // The host's own ones too: the player can't change them while the other copy has the old value.
    for (const GuestTurnsSetting& s : host ? own.settings : theirs.settings) {
      if (hold(s)) continue;
      refusal = Differs(Why::kSetting, s.name, "", s.value);
      break;
    }
  }
  if (!refusal) {
    for (const GuestTurnsSetting& s : own.fixed) {
      if (hold(s)) continue;
      refusal = {Why::kSetting, s.name};
      break;
    }
  }
  // Last, over the host's own values.
  for (size_t i = 0; !refusal && i < own.needs.size(); ++i) {
    if (own.needs[i].here && theirs.needs[i].second) continue;
    for (const GuestTurnsSetting& s : own.needs[i].without) {
      if (hold(s)) continue;
      refusal = {Why::kSetting, s.name};
      break;
    }
  }

  switch (refusal.why) {
    case Why::kNone:
      line.send("ok");
      break;
    case Why::kFact:
      line.send("no f " + refusal.name);
      break;
    case Why::kSetting:
      line.send("no s " + refusal.name);
      break;
    default:
      line.send("no p -");
      break;
  }
  // Also after an own refusal: a connection closed with something unread in it may take the line just
  // sent with it.
  const std::optional<std::string> verdict = line.receive();
  if (refusal) return refusal;
  if (!verdict) return {Why::kGone};
  if (*verdict == "ok") return {};
  const std::vector<std::string_view> words = Words(*verdict);
  if (words.size() == 3 && words[0] == "no" && IsName(words[2])) {
    if (words[1] == "f") return {Why::kFact, std::string(words[2])};
    if (words[1] == "s") return {Why::kSetting, std::string(words[2])};
  }
  return {Why::kProtocol};
}

std::string WriteGuestTurnsState(const std::vector<GuestTurnsSetting>& settings) {
  std::string out;
  for (const GuestTurnsSetting& s : settings) {
    if (!out.empty()) out += ' ';
    out += s.name + Encode(s.value);
  }
  return out;
}

GuestTurnsRefusal CompareGuestTurnsState(const std::vector<GuestTurnsSetting>& own,
                                         std::string_view line) {
  const std::vector<std::string_view> words = Words(line);
  if (words.size() != own.size()) return {Why::kProtocol};
  for (size_t i = 0; i < words.size(); ++i) {
    const size_t at = words[i].find('=');
    if (at == std::string_view::npos || words[i].substr(0, at) != own[i].name) {
      return {Why::kProtocol};
    }
    const std::optional<std::string> value = Decode(words[i].substr(at));
    if (!value) return {Why::kProtocol};
    if (*value != own[i].value) return Differs(Why::kSetting, own[i].name, own[i].value, *value);
  }
  return {};
}

namespace {

constexpr char kBase64[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
constexpr size_t kBytesPerLine = 48 * 1024;  // 64 KB of text, well below the link's longest line
constexpr size_t kMostWaiting = 16;          // complete ones nobody has asked for yet

int Base64Digit(char c) {
  if (c >= 'A' && c <= 'Z') return c - 'A';
  if (c >= 'a' && c <= 'z') return c - 'a' + 26;
  if (c >= '0' && c <= '9') return c - '0' + 52;
  return c == '+' ? 62 : c == '/' ? 63 : -1;
}

}  // namespace

std::vector<std::string> WriteGuestTurnsBytes(const std::vector<uint8_t>& data) {
  std::vector<std::string> lines;
  size_t at = 0;
  do {
    const size_t end = std::min(data.size(), at + kBytesPerLine);
    const size_t to_come = (data.size() - end + kBytesPerLine - 1) / kBytesPerLine;
    std::string line = "B " + std::to_string(to_come) + " ";
    line.reserve(line.size() + (end - at + 2) / 3 * 4);
    for (; at < end; at += 3) {
      const size_t n = std::min<size_t>(3, end - at);  // 1 and 2 only at the very end
      uint32_t v = uint32_t(data[at]) << 16;
      if (n > 1) v |= uint32_t(data[at + 1]) << 8;
      if (n > 2) v |= data[at + 2];
      for (size_t i = 0; i <= n; ++i) line += kBase64[v >> (18 - 6 * i) & 63];
    }
    at = end;
    lines.push_back(std::move(line));
  } while (at < data.size());
  return lines;
}

bool GuestTurnsBytes::Take(std::string_view line) {
  if (!line.starts_with("B ")) return false;
  line.remove_prefix(2);
  const size_t space = line.find(' ');
  if (space == std::string_view::npos || space == 0 || space > 4) return false;
  size_t more = 0;
  for (const char c : line.substr(0, space)) {
    if (c < '0' || c > '9') return false;
    more = more * 10 + size_t(c - '0');
  }
  line.remove_prefix(space + 1);
  if (to_come_ && more + 1 != *to_come_) return false;
  // The lines still to come are full ones but for the last.
  const size_t least =
      part_.size() + line.size() / 4 * 3 + (more ? (more - 1) * kBytesPerLine + 1 : 0);
  if (least > kMostSharedBytes || line.size() % 4 == 1 || complete_.size() >= kMostWaiting) {
    return false;
  }
  for (size_t at = 0; at < line.size(); at += 4) {
    const std::string_view four = line.substr(at, 4);
    uint32_t v = 0;
    for (size_t i = 0; i < four.size(); ++i) {
      const int digit = Base64Digit(four[i]);
      if (digit < 0) return false;
      v |= uint32_t(digit) << (18 - 6 * i);
    }
    for (size_t i = 0; i + 1 < four.size(); ++i) part_.push_back(uint8_t(v >> (16 - 8 * i)));
  }
  if (part_.size() > kMostSharedBytes) return false;
  if (more) {
    to_come_ = more;
    return true;
  }
  to_come_.reset();
  complete_.push_back(std::exchange(part_, {}));
  return true;
}

std::optional<std::vector<uint8_t>> GuestTurnsBytes::Next() {
  if (complete_.empty()) return std::nullopt;
  std::vector<uint8_t> data = std::move(complete_.front());
  complete_.pop_front();
  return data;
}

}  // namespace rex::system
