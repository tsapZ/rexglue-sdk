#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <map>
#include <span>
#include <vector>

namespace rex::graphics::native {

// Guest bytes whose newest contents are memexport output on the GPU that is not in guest RAM
// yet: the fast memexport readback copies results back to guest memory a few submissions
// later. Each segment names the readback slot holding the newest bytes, so the shared vertex
// buffer can be refilled from it instead of from older guest RAM, and CPU-side decoders can
// bring guest RAM up to date before reading it.
//
// Each segment also keeps a shadow: the guest RAM bytes as the command processor last knew
// them. A guest byte that no longer matches its shadow was written by the guest CPU after the
// GPU output, so the CPU's byte wins over the output (page write watches cannot tell which
// bytes of a page the CPU wrote; the shadow can, except for a write of the same value).
class MemexportTracker {
 public:
  struct Source {
    uint64_t key = 0;
    uint32_t slot = 0;
    // Byte offset of the segment's first byte in the slot buffer.
    uint64_t offset = 0;
    bool operator==(const Source&) const = default;
  };
  struct Segment {
    uint32_t start = 0;
    uint32_t length = 0;
    Source source;
    // `length` bytes: guest RAM as the command processor last wrote or saw it.
    const uint8_t* shadow = nullptr;
  };

  bool empty() const { return segments_.empty(); }
  size_t size() const { return segments_.size(); }
  void clear() { segments_.clear(); }

  // The newest output for [start, start + length) is now `source`; `shadow` holds the guest RAM
  // bytes of the range now. Only bytes with a shadow are tracked: a shorter shadow (the range runs
  // past guest memory) shortens the segment, since a made-up shadow byte would read as a CPU write.
  void Add(uint32_t start, uint32_t length, Source source, std::span<const uint8_t> shadow) {
    length = uint32_t(std::min<size_t>(length, shadow.size()));
    if (!length) {
      return;
    }
    Erase(start, length);
    Value value{uint64_t(start) + length, source,
                std::vector<uint8_t>(shadow.begin(), shadow.begin() + length)};
    segments_.emplace(start, std::move(value));
  }

  bool Overlaps(uint32_t start, uint32_t length) const {
    if (!length || segments_.empty()) {
      return false;
    }
    const uint64_t end = uint64_t(start) + length;
    auto it = segments_.upper_bound(start);
    if (it != segments_.begin() && std::prev(it)->second.end > start) {
      return true;
    }
    return it != segments_.end() && it->first < end;
  }

  // Calls fn(Segment) for each part of a segment inside [start, start + length). The tracker
  // must not change during the calls.
  template <typename Fn>
  void ForEachOverlap(uint32_t start, uint32_t length, Fn&& fn) const {
    if (!length || segments_.empty()) {
      return;
    }
    const uint64_t end = uint64_t(start) + length;
    auto it = FirstOverlap(start);
    for (; it != segments_.end() && it->first < end; ++it) {
      const uint64_t clipped_start = std::max<uint64_t>(it->first, start);
      const uint64_t clipped_end = std::min(it->second.end, end);
      const uint64_t skip = clipped_start - it->first;
      Source source = it->second.source;
      source.offset += skip;
      fn(Segment{uint32_t(clipped_start), uint32_t(clipped_end - clipped_start), source,
                 it->second.shadow.data() + skip});
    }
  }

  // Copies of the overlapping parts, for callers that change the tracker while walking them.
  struct OwnedSegment {
    uint32_t start = 0;
    uint32_t length = 0;
    Source source;
    std::vector<uint8_t> shadow;
  };
  std::vector<OwnedSegment> CopyOverlaps(uint32_t start, uint32_t length) const {
    std::vector<OwnedSegment> out;
    ForEachOverlap(start, length, [&](const Segment& s) {
      out.push_back({s.start, s.length, s.source, {s.shadow, s.shadow + s.length}});
    });
    return out;
  }

  // The command processor wrote `bytes` to guest RAM over [start, start + length): the tracked
  // parts keep their source but their shadow becomes those bytes.
  void UpdateShadow(uint32_t start, uint32_t length, const uint8_t* bytes) {
    if (!length || segments_.empty()) {
      return;
    }
    const uint64_t end = uint64_t(start) + length;
    for (auto it = FirstOverlap(start); it != segments_.end() && it->first < end; ++it) {
      const uint64_t clipped_start = std::max<uint64_t>(it->first, start);
      const uint64_t clipped_end = std::min(it->second.end, end);
      std::memcpy(it->second.shadow.data() + (clipped_start - it->first),
                  bytes + (clipped_start - start), size_t(clipped_end - clipped_start));
    }
  }

  // Guest RAM holds the newest bytes of [start, start + length) again.
  void Erase(uint32_t start, uint32_t length) {
    if (!length || segments_.empty()) {
      return;
    }
    const uint64_t end = uint64_t(start) + length;
    auto it = FirstOverlap(start);
    while (it != segments_.end() && it->first < end) {
      const uint32_t seg_start = it->first;
      Value value = std::move(it->second);
      it = segments_.erase(it);
      if (seg_start < start) {
        Value head{start, value.source,
                   std::vector<uint8_t>(value.shadow.begin(),
                                        value.shadow.begin() + (start - seg_start))};
        segments_.emplace(seg_start, std::move(head));
      }
      if (value.end > end) {
        Source tail_source = value.source;
        tail_source.offset += end - seg_start;
        Value tail{value.end, tail_source,
                   std::vector<uint8_t>(value.shadow.begin() + (end - seg_start),
                                        value.shadow.end())};
        it = segments_.emplace(uint32_t(end), std::move(tail)).first;
        ++it;
      }
    }
  }

  // Drops every segment whose source matches pred(Source).
  template <typename Pred>
  void EraseIf(Pred&& pred) {
    std::erase_if(segments_, [&](const auto& entry) { return pred(entry.second.source); });
  }

  template <typename Fn>
  void ForEach(Fn&& fn) const {
    for (const auto& [start, value] : segments_) {
      fn(Segment{start, uint32_t(value.end - start), value.source, value.shadow.data()});
    }
  }

 private:
  struct Value {
    uint64_t end;
    Source source;
    std::vector<uint8_t> shadow;
  };
  using Map = std::map<uint32_t, Value>;
  Map::const_iterator FirstOverlap(uint32_t start) const {
    auto it = segments_.upper_bound(start);
    if (it != segments_.begin() && std::prev(it)->second.end > start) {
      --it;
    }
    return it;
  }
  Map::iterator FirstOverlap(uint32_t start) {
    auto it = segments_.upper_bound(start);
    if (it != segments_.begin() && std::prev(it)->second.end > start) {
      --it;
    }
    return it;
  }
  Map segments_;
};

// Splits [0, n) into maximal runs where `guest` does or does not still equal `shadow`, calling
// fn(offset, length, cpu_written) for each: cpu_written runs were changed by the guest CPU after
// the shadow was taken.
template <typename Fn>
void ForEachGuestWriteRun(const uint8_t* guest, const uint8_t* shadow, uint32_t n, Fn&& fn) {
  uint32_t i = 0;
  while (i < n) {
    const bool changed = guest[i] != shadow[i];
    uint32_t j = i + 1;
    while (j < n && (guest[j] != shadow[j]) == changed) {
      ++j;
    }
    fn(i, j - i, changed);
    i = j;
  }
}

}  // namespace rex::graphics::native
