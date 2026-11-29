#pragma once

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <map>

namespace rex::graphics::native {

// Guest bytes whose newest contents are memexport output on the GPU that is not in guest RAM
// yet: the fast memexport readback copies results back to guest memory a few submissions
// later. Each segment names the readback slot holding the newest bytes, so the shared vertex
// buffer can be refilled from it instead of from older guest RAM, and CPU-side decoders can
// bring guest RAM up to date before reading it.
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
  };

  bool empty() const { return segments_.empty(); }
  size_t size() const { return segments_.size(); }
  void clear() { segments_.clear(); }

  // The newest output for [start, start + length) is now `source`.
  void Add(uint32_t start, uint32_t length, Source source) {
    if (!length) {
      return;
    }
    Erase(start, length);
    segments_.emplace(start, Value{uint64_t(start) + length, source});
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

  // Calls fn(Segment) for each part of a segment inside [start, start + length).
  template <typename Fn>
  void ForEachOverlap(uint32_t start, uint32_t length, Fn&& fn) const {
    if (!length || segments_.empty()) {
      return;
    }
    const uint64_t end = uint64_t(start) + length;
    auto it = segments_.upper_bound(start);
    if (it != segments_.begin() && std::prev(it)->second.end > start) {
      --it;
    }
    for (; it != segments_.end() && it->first < end; ++it) {
      const uint64_t clipped_start = std::max<uint64_t>(it->first, start);
      const uint64_t clipped_end = std::min(it->second.end, end);
      Source source = it->second.source;
      source.offset += clipped_start - it->first;
      fn(Segment{uint32_t(clipped_start), uint32_t(clipped_end - clipped_start), source});
    }
  }

  // Guest RAM holds the newest bytes of [start, start + length) again.
  void Erase(uint32_t start, uint32_t length) {
    if (!length || segments_.empty()) {
      return;
    }
    const uint64_t end = uint64_t(start) + length;
    auto it = segments_.upper_bound(start);
    if (it != segments_.begin() && std::prev(it)->second.end > start) {
      --it;
    }
    while (it != segments_.end() && it->first < end) {
      const uint32_t seg_start = it->first;
      const Value value = it->second;
      it = segments_.erase(it);
      if (seg_start < start) {
        segments_.emplace(seg_start, Value{start, value.source});
      }
      if (value.end > end) {
        Source tail = value.source;
        tail.offset += end - seg_start;
        it = segments_.emplace(uint32_t(end), Value{value.end, tail}).first;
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
      fn(Segment{start, uint32_t(value.end - start), value.source});
    }
  }

 private:
  struct Value {
    uint64_t end;
    Source source;
  };
  std::map<uint32_t, Value> segments_;
};

}  // namespace rex::graphics::native
