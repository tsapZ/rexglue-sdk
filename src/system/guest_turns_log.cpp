/**
 * The log and the input of guest threads in turn (guest_turns_log.h). Everything in here runs on
 * the thread that has the turn, so it needs no lock of its own.
 *
 * The log, one record a line (scripts/compare_guest_turns.py finds the first difference):
 *   C setting value            at the start: every setting that isn't the default (a path: "<path>"), and what else of
 *                              this PC the game may see. Two logs with different ones say nothing about the threads
 *   F frame time order work handovers polls lent drains outside | real ms    every frame
 *   M frame blocks hash        guest memory, every guest_turns_log_every frames
 *   B address hash             a 64 KB block that changed since the last M (P...: physical memory)
 *   H thread reason time       guest_turns_log 2: every hand-over of the frame, before its F
 * order: a running hash of who got the turn why and when. work: the same without the turns in which
 * a thread only looked again, whose number may differ. lent, outside: see turns::Stats.
 */

#include <rex/system/guest_turns_log.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <optional>
#include <sstream>
#include <string>
#include <vector>

#include <fmt/format.h>
#include <rex/cvar.h>
#include <rex/graphics/edram_layout.h>
#include <rex/hash.h>
#include <rex/logging.h>
#include <rex/runtime.h>
#include <rex/system/guest_turns_link.h>
#include <rex/system/guest_turns_share.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xmemory.h>
#include <rex/thread/guest_turns.h>

REXCVAR_DEFINE_INT32(guest_turns_log, 0, "Kernel",
                     "guest_threads_in_turn: write a log to compare two runs by (1 = hashes for "
                     "every frame and of guest memory, 2 = also every hand-over)")
    .range(0, 2)
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(guest_turns_log_file, "", "Kernel",
                      "guest_turns_log: the file (empty = guest_turns.log in the user data folder)")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_INT32(guest_turns_log_every, 30, "Kernel",
                     "guest_turns_log: hash guest memory every so many frames (0 = never)")
    .range(0, 100000);
REXCVAR_DEFINE_STRING(guest_turns_input_save, "", "Kernel",
                      "guest_threads_in_turn: save the controllers' input, by guest frame, to this "
                      "file")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);
REXCVAR_DEFINE_STRING(guest_turns_input_play, "", "Kernel",
                      "guest_threads_in_turn: play the input saved in this file instead of the "
                      "controllers'")
    .lifecycle(rex::cvar::Lifecycle::kRequiresRestart);

namespace rex::system {
namespace {

namespace turns = rex::thread::turns;
using Real = std::chrono::steady_clock;

constexpr uint32_t kBlockShift = 16;
constexpr size_t kVirtualBlocks = size_t(1) << (32 - kBlockShift);
constexpr size_t kPhysicalBlocks = size_t(0x20000000) >> kBlockShift;

uint64_t g_frame = 0;

std::mutex g_posted_mutex;
std::vector<std::string> g_posted;  // GuestTurnsPost, until the end of the frame
std::map<std::string, std::function<void(uint32_t, const std::string&)>> g_handlers;  // by channel

class Log {
 public:
  void Frame(KernelState* kernel_state) {
    const int32_t level = REXCVAR_GET(guest_turns_log);
    if (level <= 0) return;
    if (!opened_) Open(kernel_state, level);
    if (!file_) return;
    const int32_t every = REXCVAR_GET(guest_turns_log_every);
    const bool memory = every > 0 && g_frame % uint64_t(every) == 0;
    // What the GPU still has to write belongs to this frame. Before the stats: it is a hand-over.
    if (memory) {
      turns::DrainGpu();
      turns::AllInOrder();
    }
    std::string out;
    if (level >= 2) {
      for (const turns::Handover& h : turns::TakeHandovers()) {
        out += fmt::format("H {:X} {} {}\n", h.id, int(h.reason), h.now);
      }
    }
    const turns::Stats s = turns::GetStats();
    const auto real = Real::now();
    const double ms = std::chrono::duration<double, std::milli>(real - last_).count();
    last_ = real;
    out += fmt::format("F {} {} {:016X} {:016X} {} {} {} {} {} | {:.1f}\n", g_frame, s.now,
                       s.order_hash, s.work_hash, s.grants, s.poll_grants, s.lent, s.drains,
                       s.outside, ms);
    if (memory) HashMemory(*kernel_state->memory(), out);
    file_ << out;
    if (memory) file_.flush();
  }

 private:
  void Open(KernelState* kernel_state, int32_t level) {
    opened_ = true;
    std::filesystem::path path = REXCVAR_GET(guest_turns_log_file);
    if (path.empty()) path = kernel_state->emulator()->user_data_root() / "guest_turns.log";
    file_.open(path, std::ios::binary | std::ios::trunc);
    if (!file_) {
      REXSYS_ERROR("guest_turns_log: can't write the log file");
      return;
    }
    file_ << "guest_turns 1\n";
    WriteSetup();
    last_ = Real::now();
    turns::TraceHandovers(level >= 2);
  }

  // The first runs on two PCs (2026-12-27) were compared with the game in German on one and in English on the
  // other: other files, so another number of reads, and nothing in the logs said so.
  void WriteSetup() {
    std::vector<std::string> names = rex::cvar::ListFlags();
    std::sort(names.begin(), names.end());
    for (const std::string& name : names) {
      if (!rex::cvar::HasNonDefaultValue(name)) continue;
      std::string value = rex::cvar::GetFlagByName(name);
      if (value.find_first_of("/\\") != std::string::npos) value = "<path>";
      if (value.find_first_of("\r\n") != std::string::npos) value = "<text>";
      file_ << "C " << name << ' ' << (value.empty() ? "<empty>" : value) << '\n';
    }
    // The games draw a larger scene only with the larger EDRAM, which depends on the renderer.
    file_ << "C (edram_tiles) " << rex::graphics::ActiveEdramLayout().tile_count << '\n';
  }

  // Mixes [address, address + size) into the hashes of its blocks.
  void Add(const uint8_t* host, uint32_t address, uint64_t size, size_t first_block) {
    while (size) {
      const uint32_t in_block = address & ((1u << kBlockShift) - 1);
      const uint64_t part = std::min<uint64_t>(size, (1u << kBlockShift) - in_block);
      uint64_t& hash = blocks_[first_block + (address >> kBlockShift)];
      hash = XXH3_64bits_withSeed(host, size_t(part), hash ^ (in_block + 1));
      host += part;
      size -= part;
      address += uint32_t(part);
    }
  }

  template <typename F>
  static void ForCommitted(memory::BaseHeap* heap, F&& region) {
    if (!heap) return;
    const uint64_t end = uint64_t(heap->heap_base()) + heap->heap_size();
    for (uint64_t address = heap->heap_base(); address < end;) {
      memory::HeapAllocationInfo info = {};
      if (!heap->QueryRegionInfo(uint32_t(address), &info) || !info.region_size) return;
      if (info.state & memory::kMemoryAllocationCommit) region(uint32_t(address), info);
      address += info.region_size;
    }
  }

  void HashMemory(memory::Memory& memory, std::string& out) {
    blocks_.assign(kVirtualBlocks + kPhysicalBlocks, 0);
    for (const uint32_t base : {0u, 0x40000000u, 0x80000000u, 0x90000000u}) {
      ForCommitted(memory.LookupHeap(base),
                   [&](uint32_t address, const memory::HeapAllocationInfo& info) {
                     if (!(info.protect & memory::kMemoryProtectRead)) return;
                     // The title's code and constants don't change, and the table of recompiled
                     // functions behind them holds host addresses.
                     if (base >= 0x80000000u && (!(info.protect & memory::kMemoryProtectWrite) ||
                                                 memory.IsFunctionTable(address))) {
                       return;
                     }
                     Add(memory.virtual_membase() + address, address, info.region_size, 0);
                   });
    }
    ForCommitted(memory.GetPhysicalHeap(),
                 [&](uint32_t address, const memory::HeapAllocationInfo& info) {
                   Add(memory.physical_membase() + address, address, info.region_size,
                       kVirtualBlocks);
                 });
    before_.resize(blocks_.size(), 0);
    size_t used = 0;
    std::string changed;
    for (size_t i = 0; i < blocks_.size(); ++i) {
      if (blocks_[i]) ++used;
      if (blocks_[i] == before_[i]) continue;
      const bool physical = i >= kVirtualBlocks;
      const uint32_t address = uint32_t(physical ? i - kVirtualBlocks : i) << kBlockShift;
      changed += fmt::format("B {}{:08X} {:08X}\n", physical ? "P" : "", address,
                             uint32_t(blocks_[i] ^ (blocks_[i] >> 32)));
    }
    out += fmt::format("M {} {} {:016X}\n", g_frame, used,
                       XXH3_64bits(blocks_.data(), blocks_.size() * sizeof(blocks_[0])));
    out += changed;
    before_.swap(blocks_);
  }

  bool opened_ = false;
  std::ofstream file_;
  Real::time_point last_{};
  std::vector<uint64_t> blocks_, before_;
};

// One line of the input file: "frame read kind user result bytes". read: which read of that frame,
// for the queues (0 else).
struct Entry {
  uint64_t frame = 0;
  uint32_t read = 0;
  uint32_t result = 0;
  std::array<uint8_t, 32> bytes{};
};

constexpr uint32_t kNoResult = ~0u;
constexpr uint32_t kNotConnected = 0x048F;  // X_ERROR_DEVICE_NOT_CONNECTED
constexpr uint32_t kNothingNew = 0x10D2;    // X_ERROR_EMPTY
constexpr uint32_t kLinkedPlayers = 2;
constexpr size_t kKeystrokePlayer = 6;  // X_INPUT_KEYSTROKE::user_index

class Input {
 public:
  uint32_t State(char kind, uint32_t user, void* data, size_t size,
                 const std::function<uint32_t(uint32_t)>& read) {
    if (GuestTurnsLink* link = GuestTurnsLink::Get()) {
      return Linked(*link, kind, user, data, size, read);
    }
    Source& s = Get(kind, user);
    if (s.frame != g_frame) {
      s.frame = g_frame;
      if (playing_) {
        while (!s.queue.empty() && s.queue.front().frame <= g_frame) {
          s.now = s.queue.front();
          s.queue.pop_front();
        }
        if (s.now.result == kNoResult) s.now.result = kNotConnected;
      } else {
        Entry e;
        e.frame = g_frame;
        e.result = read(user);
        if (!e.result) std::memcpy(e.bytes.data(), data, size);
        if (e.result != s.now.result || e.bytes != s.now.bytes) Save(kind, user, e, size);
        s.now = e;
      }
    }
    if (!s.now.result) std::memcpy(data, s.now.bytes.data(), size);
    return s.now.result;
  }

  uint32_t Queue(char kind, uint32_t user, void* data, size_t size,
                 const std::function<uint32_t(uint32_t)>& read) {
    if (GuestTurnsLink* link = GuestTurnsLink::Get()) {
      return LinkedQueue(*link, kind, user, data, size, read);
    }
    Source& s = Get(kind, user);
    if (s.frame != g_frame) {
      s.frame = g_frame;
      s.reads = 0;
    }
    const uint32_t number = ++s.reads;
    if (playing_) {
      while (!s.queue.empty()) {
        const Entry e = s.queue.front();
        if (e.frame > g_frame || (e.frame == g_frame && e.read > number)) break;
        s.queue.pop_front();
        if (!e.result) {
          std::memcpy(data, e.bytes.data(), size);
          return 0;
        }
        s.now.result = e.result;
      }
      return s.now.result == kNoResult ? kNotConnected : s.now.result;
    }
    Entry e;
    e.frame = g_frame;
    e.read = number;
    e.result = read(user);
    if (!e.result) std::memcpy(e.bytes.data(), data, size);
    if (!e.result || e.result != s.now.result) Save(kind, user, e, size);
    if (e.result) s.now.result = e.result;
    return e.result;
  }

  // Both copies know the same last state of every player, so they give the same answer.
  uint32_t PadAnswer(uint32_t user) {
    const auto at = sources_.find({'S', user});
    if (at == sources_.end() || at->second.now.result == kNoResult) return kNotConnected;
    return at->second.now.result;
  }

  // The first player's bytes in both copies (GuestTurnsShare).
  bool Share(std::vector<uint8_t>& data) {
    GuestTurnsLink* link = GuestTurnsLink::Get();
    if (!link || link->gone()) return false;
    if (link->player() == 0) {
      if (data.size() > kMostSharedBytes) data.clear();
      const turns::KeepTurn keep;  // a slow line takes the lines as slowly
      for (const std::string& line : WriteGuestTurnsBytes(data)) link->Send(line);
      return !link->gone();
    }
    for (;;) {
      if (std::optional<std::vector<uint8_t>> theirs = shared_.Next()) {
        data = std::move(*theirs);
        return true;
      }
      if (!Read(*link)) return false;
    }
  }

  // The end of a frame, before the next one starts: tells the other copy that every input up to
  // now + delay is on its way, and what this copy has calculated. Once the other copy is gone this one goes on alone:
  // its own events still come, or a figure could never be put on the portal again.
  void EndFrame() {
    GuestTurnsLink* link = GuestTurnsLink::Get();
    if (!link) return;
    const bool alone = link->gone();
    const uint64_t work = turns::GetStats().work_hash;
    std::vector<std::string> posted;
    {
      std::lock_guard lock(g_posted_mutex);
      posted.swap(g_posted);
    }
    for (std::string& text : posted) {
      if (!alone) link->Send(fmt::format("E {} {}", g_frame + link->delay(), text));
      events_[link->player()].emplace_back(g_frame + link->delay(), std::move(text));
    }
    if (!alone) {
      // The settings once more, as the game's start has left them (guest_turns_session.h).
      if (!g_frame) {
        if (const std::string state = link->State(); !state.empty()) link->Send("S " + state);
      }
      link->Send(fmt::format("D {} {} {:X}", g_frame + link->delay(), g_frame, work));
      own_work_.emplace_back(g_frame, work);
      // Also when the game asks for no input (a load): neither copy gets further ahead than the delay.
      while (last_known_ < g_frame + 1 && Take(*link)) {
      }
    }
    // Both copies know all events up to this frame now.
    for (uint32_t player = 0; player < kLinkedPlayers; ++player) {
      auto& events = events_[player];
      while (!events.empty() && events.front().first <= g_frame) {
        const std::string text = std::move(events.front().second);
        events.pop_front();
        const size_t space = text.find(' ');
        const auto handler = g_handlers.find(text.substr(0, space));
        if (handler != g_handlers.end()) handler->second(player, text.substr(space + 1));
      }
    }
    if (alone) return;
    Compare();
    if (g_frame && g_frame % 600 == 0) {
      REXSYS_INFO("guest_turns_link: frame {}, waited {:.0f} ms for the other copy in 600 frames, {}",
                  g_frame, link->TakeWaited(),
                  differs_ ? fmt::format("NOT the same since frame {}", *differs_)
                           : fmt::format("the same up to frame {}", same_));
    }
  }

 private:
  // One player's input in two linked copies. What this copy's own player does counts `delay` frames
  // later, here as in the other copy; for the other player's this waits until it is known.
  uint32_t Linked(GuestTurnsLink& link, char kind, uint32_t user, void* data, size_t size,
                  const std::function<uint32_t(uint32_t)>& read) {
    if (kind == 'G') {  // how often a controller came or went: the players are there from the start
      std::memset(data, 0, size);
      *static_cast<uint8_t*>(data) = 1;
      return 0;
    }
    if (user >= kLinkedPlayers) return kNotConnected;
    Source& s = sources_[{kind, user}];
    if (s.frame != g_frame) {
      s.frame = g_frame;
      if (user == link.player()) {
        Entry e;
        e.frame = g_frame + link.delay();
        e.result = read(0);
        if (!e.result) std::memcpy(e.bytes.data(), data, size);
        if (e.result != s.sent.result || e.bytes != s.sent.bytes) {
          link.Send(Line(kind, user, e, size));
          s.queue.push_back(e);
          s.sent = e;
        }
      } else {
        while (last_known_ < g_frame + 1 && Take(link)) {
        }
        if (link.gone()) {
          s.queue.clear();
          s.now.result = kNotConnected;
        }
      }
      while (!s.queue.empty() && s.queue.front().frame <= g_frame) {
        s.now = s.queue.front();
        s.queue.pop_front();
      }
      if (s.now.result == kNoResult) s.now.result = kNotConnected;
    }
    if (!s.now.result) std::memcpy(data, s.now.bytes.data(), size);
    return s.now.result;
  }

  // The same for a queue, one entry a call: both players', the first one's first.
  uint32_t LinkedQueue(GuestTurnsLink& link, char kind, uint32_t user, void* data, size_t size,
                       const std::function<uint32_t(uint32_t)>& read) {
    const uint32_t me = link.player();
    if (user != 0xFF && user >= kLinkedPlayers) return kNotConnected;
    if (user == 0xFF || user == me) {
      Source& own = sources_[{kind, me}];
      if (own.frame != g_frame) {
        own.frame = g_frame;
        for (uint32_t i = 0; i < 32; ++i) {
          Entry e;
          e.frame = g_frame + link.delay();
          e.read = i;
          e.result = read(0);
          if (e.result) break;
          std::memcpy(e.bytes.data(), data, size);
          if (size > kKeystrokePlayer) e.bytes[kKeystrokePlayer] = uint8_t(me);
          link.Send(Line(kind, me, e, size));
          own.queue.push_back(e);
        }
      }
    }
    while (last_known_ < g_frame + 1 && Take(link)) {
    }
    for (uint32_t player = 0; player < kLinkedPlayers; ++player) {
      if (user != 0xFF && user != player) continue;
      Source& s = sources_[{kind, player}];
      if (s.queue.empty() || s.queue.front().frame > g_frame) continue;
      std::memcpy(data, s.queue.front().bytes.data(), size);
      s.queue.pop_front();
      return 0;
    }
    return kNothingNew;
  }

  // One line of the other copy, unless its input for this frame is known. False: it is gone.
  bool Take(GuestTurnsLink& link) {
    if (!last_known_) last_known_ = link.delay();  // before that nothing can count
    return last_known_ >= g_frame + 1 || Read(link);
  }

  // One line of the other copy, waiting for it. False: it is gone.
  bool Read(GuestTurnsLink& link) {
    const std::optional<std::string> line = link.Receive();
    if (!line) return false;
    if (line->starts_with("D ")) {
      std::istringstream words(line->substr(2));
      uint64_t known = 0, frame = 0, work = 0;
      words >> known >> frame >> std::hex >> work;
      last_known_ = known + 1;
      other_work_.emplace_back(frame, work);
      Compare();
      return true;
    }
    if (line->starts_with("S ")) {
      link.CheckState(std::string_view(*line).substr(2));
      return !link.gone();
    }
    if (line->starts_with("B ")) {
      if (shared_.Take(*line)) return true;
      REXSYS_ERROR("guest_turns_link: the other copy sends bytes this one can't take");
      link.Close();
      return false;
    }
    if (line->starts_with("E ")) {
      const size_t text = line->find(' ', 2);
      if (text != std::string::npos) {
        events_[1 - link.player()].emplace_back(std::strtoull(line->c_str() + 2, nullptr, 10),
                                                line->substr(text + 1));
      }
      return true;
    }
    char kind = 0;
    uint32_t user = 0;
    Entry e;
    if (Parse(*line, kind, user, e)) sources_[{kind, user}].queue.push_back(e);
    return true;
  }

  // Both copies' hashes of what their threads did, frame by frame. The first one that differs is said
  // once, in a line of its own: from it a player's log tells where the two parted.
  void Compare() {
    while (!own_work_.empty() && !other_work_.empty()) {
      const auto own = own_work_.front(), other = other_work_.front();
      own_work_.pop_front();
      other_work_.pop_front();
      if (own == other) {
        if (!differs_) same_ = own.first;
      } else if (!differs_) {
        differs_ = own.first;
        REXSYS_WARN(
            "guest_turns_link: FIRST DIFFERENT FRAME {}: not the same work in both copies "
            "({:016X} here, {:016X} there), the last same frame is {}, noticed in frame {}",
            own.first, own.second, other.second,
            own.first ? fmt::format("{}", same_) : std::string("none"), g_frame);
      }
    }
  }

  struct Source {
    uint64_t frame = ~uint64_t(0);
    uint32_t reads = 0;
    Entry now{.result = kNoResult};
    Entry sent{.result = kNoResult};
    std::deque<Entry> queue;  // still to play
  };

  Source& Get(char kind, uint32_t user) {
    if (!opened_) Open();
    return sources_[{kind, user}];
  }

  void Open() {
    opened_ = true;
    if (const std::string path = REXCVAR_GET(guest_turns_input_play); !path.empty()) {
      std::ifstream in(std::filesystem::path(path), std::ios::binary);
      size_t count = 0;
      for (std::string line; std::getline(in, line);) {
        Entry e;
        char kind = 0;
        uint32_t user = 0;
        if (!Parse(line, kind, user, e)) continue;
        sources_[{kind, user}].queue.push_back(e);
        ++count;
      }
      playing_ = count > 0;
      if (playing_) {
        REXSYS_INFO("guest_turns_input_play: {} entries, the controllers are ignored", count);
      } else {
        REXSYS_ERROR("guest_turns_input_play: nothing in the file, or no file");
      }
      return;
    }
    if (const std::string path = REXCVAR_GET(guest_turns_input_save); !path.empty()) {
      file_.open(std::filesystem::path(path), std::ios::binary | std::ios::trunc);
      if (!file_) REXSYS_ERROR("guest_turns_input_save: can't write the file");
    }
  }

  static bool Parse(const std::string& line, char& kind, uint32_t& user, Entry& e) {
    std::istringstream words(line);
    std::string hex;
    if (!(words >> e.frame >> e.read >> kind >> user >> e.result >> hex)) return false;
    for (size_t i = 0; i + 1 < hex.size() && i / 2 < e.bytes.size(); i += 2) {
      e.bytes[i / 2] = uint8_t(std::strtoul(hex.substr(i, 2).c_str(), nullptr, 16));
    }
    return true;
  }

  static std::string Line(char kind, uint32_t user, const Entry& e, size_t size) {
    std::string hex;
    for (size_t i = 0; i < size; ++i) hex += fmt::format("{:02X}", e.bytes[i]);
    return fmt::format("{} {} {} {} {} {}", e.frame, e.read, kind, user, e.result, hex);
  }

  void Save(char kind, uint32_t user, const Entry& e, size_t size) {
    if (!file_.is_open()) return;
    file_ << Line(kind, user, e, size) << '\n' << std::flush;
  }

  using Work = std::pair<uint64_t, uint64_t>;  // frame, hash
  std::deque<Work> own_work_, other_work_;
  std::array<std::deque<std::pair<uint64_t, std::string>>, kLinkedPlayers> events_;
  GuestTurnsBytes shared_;
  std::optional<uint64_t> differs_;
  uint64_t same_ = 0;
  uint64_t last_known_ = 0;  // the first frame for which the other player's input isn't known yet

  bool opened_ = false;
  bool playing_ = false;
  std::ofstream file_;
  std::map<std::pair<char, uint32_t>, Source> sources_;
};

// Never destroyed: a guest thread may still be in here when the statics go.
Log& TheLog() {
  static auto* log = new Log();
  return *log;
}
Input& TheInput() {
  static auto* input = new Input();
  return *input;
}

}  // namespace

void GuestTurnsFrame(KernelState* kernel_state) {
  if (!turns::HasTurn()) return;
  TheLog().Frame(kernel_state);
  TheInput().EndFrame();
  ++g_frame;
}

uint64_t GuestTurnsFrameNumber() { return g_frame; }

void GuestTurnsFrameForLink() {
  if (!turns::HasTurn()) return;
  TheInput().EndFrame();
  ++g_frame;
}

uint32_t GuestTurnsInput(char kind, uint32_t user, void* data, size_t size,
                         const std::function<uint32_t(uint32_t)>& read) {
  if (!turns::On() || !turns::HasTurn()) return read(user);
  return TheInput().State(kind, user, data, size, [&read](uint32_t pad) {
    const turns::HostReads host;
    return read(pad);
  });
}

uint32_t GuestTurnsPadAnswer(uint32_t user, uint32_t real) {
  if (!turns::On() || !turns::HasTurn()) return real;
  return TheInput().PadAnswer(user);
}

uint32_t GuestTurnsInputQueue(char kind, uint32_t user, void* data, size_t size,
                              const std::function<uint32_t(uint32_t)>& read) {
  if (!turns::On() || !turns::HasTurn()) return read(user);
  return TheInput().Queue(kind, user, data, size, [&read](uint32_t pad) {
    const turns::HostReads host;
    return read(pad);
  });
}

bool GuestTurnsShare(std::vector<uint8_t>& data) {
  if (!turns::On() || !turns::HasTurn()) return false;
  return TheInput().Share(data);
}

bool GuestTurnsLinked() {
  // The settings alone, no waiting for the other copy: any thread may ask.
  static const bool linked = turns::On() && GuestTurnsLink::Wanted();
  return linked;
}

uint32_t GuestTurnsPlayer() { return GuestTurnsLinked() && !GuestTurnsLink::WantedAsHost() ? 1 : 0; }

void GuestTurnsPost(const std::string& channel, const std::string& text) {
  std::lock_guard lock(g_posted_mutex);
  g_posted.push_back(channel + ' ' + text);
}

void SetGuestTurnsHandler(const std::string& channel,
                          std::function<void(uint32_t, const std::string&)> handler) {
  std::lock_guard lock(g_posted_mutex);
  g_handlers[channel] = std::move(handler);
}

}  // namespace rex::system
