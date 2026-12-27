/**
 * @file        cvar.cpp
 * @brief       Configuration variable system implementation
 *
 * @copyright   Copyright (c) 2026 Tom Clay
 * @license     BSD 3-Clause License
 */

#include <algorithm>
#include <atomic>
#include <cctype>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <optional>
#include <string_view>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <iterator>

#include <CLI/CLI.hpp>

#include <rex/cvar.h>
#include <rex/logging.h>
#include <rex/platform/env.h>

#include <toml++/toml.hpp>
#include <rex/filesystem.h>

namespace rex::cvar {

namespace {

bool g_finalized = false;
bool g_lifecycle_override = false;
std::mutex g_mutex;

// Set once cvar::Init has parsed the command line; later registrations are
// from runtime-loaded modules and drain pending values.
std::atomic<bool> g_init_done = false;

// Recursive: FlagRegistrar chain methods re-enter; change callbacks invoked
// from SetFlagByName must not mutate the registry.
std::recursive_mutex& GetRegistryMutex() {
  static std::recursive_mutex m;
  return m;
}

// Flag registry - use functions to avoid static init order issues
std::vector<FlagEntry>& GetRegistryStorage() {
  static std::vector<FlagEntry> registry;
  return registry;
}

std::unordered_map<std::string, size_t>& GetRegistryIndex() {
  static std::unordered_map<std::string, size_t> index;
  return index;
}

// Values that arrived before their cvar was registered; runtime-loaded
// modules register cvars long after Init/LoadConfig.
struct PendingValues {
  std::optional<std::string> cmdline;
  std::optional<std::string> config;
  std::optional<SessionValue> session;  // HoldForSession
};

std::unordered_map<std::string, PendingValues>& GetPendingValuesStorage() {
  static std::unordered_map<std::string, PendingValues> pending;
  return pending;
}

// Convert flag name to environment variable: gpu_vsync -> REX_GPU_VSYNC
std::string FlagNameToEnvVar(std::string_view name) {
  std::string result = "REX_";
  for (char c : name) {
    result += static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  }
  return result;
}

enum class ApplyResult { kApplied, kSkipped, kRejected };

ApplyResult SetFlagFromSource(std::string_view name, std::string_view value, Source source);

bool Outranks(Source source, const FlagEntry& entry) {
  // Held for a session: only the program's default where the player chose nothing, as without it.
  if (entry.own && source != Source::kProgram) return false;
  return source >= entry.source;
}

bool Hold(FlagEntry& entry, const SessionValue& value);

// Unvalidated apply, for the command line and environment paths.
bool ApplyFromSource(FlagEntry& entry, std::string_view value, Source source) {
  if (!Outranks(source, entry) || !entry.setter(value)) {
    return false;
  }
  entry.source = source;
  return true;
}

// Recursively apply TOML values. A [table] is treated as a purely cosmetic grouping (matching
// how SerializeToTOML() groups saved cvars by category) rather than a namespace: a nested key
// resolves to its own bare cvar name, not a table-prefixed one, so cvars can be organized under
// [Headers] in the file without the app failing to recognize them.
void ApplyTomlTable(const toml::table& table) {
  for (const auto& [key, value] : table) {
    std::string full_key = std::string(key);

    if (value.is_table()) {
      ApplyTomlTable(*value.as_table());
    } else {
      std::string value_str;
      if (value.is_boolean()) {
        value_str = value.as_boolean()->get() ? "true" : "false";
      } else if (value.is_integer()) {
        value_str = std::to_string(value.as_integer()->get());
      } else if (value.is_floating_point()) {
        value_str = std::to_string(value.as_floating_point()->get());
      } else if (value.is_string()) {
        value_str = value.as_string()->get();
      } else {
        REXLOG_WARN("Config: unsupported type for key '{}'", full_key);
        continue;
      }

      if (GetFlagInfo(full_key) == nullptr) {
        std::lock_guard lock(GetRegistryMutex());
        GetPendingValuesStorage()[full_key].config = value_str;
        REXLOG_DEBUG("Config: '{}' deferred (cvar not yet registered)", full_key);
        continue;
      }

      switch (SetFlagFromSource(full_key, value_str, Source::kConfig)) {
        case ApplyResult::kApplied:
          REXLOG_DEBUG("Config: {} = {}", full_key, value_str);
          break;
        case ApplyResult::kSkipped:
          REXLOG_DEBUG("Config: {} ignored, already set by a higher-priority source", full_key);
          break;
        case ApplyResult::kRejected:
          REXLOG_WARN("Config: invalid value for cvar '{}'", full_key);
          break;
      }
    }
  }
}

// todo(tomc): move restart manager to Runtime
std::vector<std::string>& GetPendingRestartStorage() {
  static std::vector<std::string> pending;
  return pending;
}

// Callback storage for change notifications
std::unordered_map<std::string, std::vector<ChangeCallback>>& GetCallbackStorage() {
  static std::unordered_map<std::string, std::vector<ChangeCallback>> callbacks;
  return callbacks;
}

void MarkPendingRestart(std::string_view name) {
  auto& pending = GetPendingRestartStorage();
  std::string name_str(name);
  if (std::find(pending.begin(), pending.end(), name_str) == pending.end()) {
    pending.push_back(name_str);
  }
}

bool ValidateConstraints(const FlagEntry& entry, std::string_view value) {
  const auto& c = entry.constraints;

  // Range validation for numeric types
  if (c.HasRangeConstraint()) {
    double numeric_val = 0;
    if (entry.type == FlagType::String || entry.type == FlagType::Boolean) {
      // These types don't have numeric range constraints
    } else if (entry.type == FlagType::Double) {
      if (!ParseDouble(value, numeric_val))
        return false;
    } else {
      // Integer types
      int64_t int_val = 0;
      auto [ptr, ec] = std::from_chars(value.data(), value.data() + value.size(), int_val);
      if (ec != std::errc())
        return false;
      numeric_val = static_cast<double>(int_val);
    }

    if (c.min.has_value() && numeric_val < *c.min) {
      REXLOG_WARN("Flag '{}': value {} below min ({})", entry.name, value, *c.min);
      return false;
    }
    if (c.max.has_value() && numeric_val > *c.max) {
      REXLOG_WARN("Flag '{}': value {} exceeds max ({})", entry.name, value, *c.max);
      return false;
    }
  }

  // Allowed values validation
  if (c.HasAllowedValues()) {
    bool found = false;
    for (const auto& allowed : c.allowed_values) {
      if (allowed == value) {
        found = true;
        break;
      }
    }
    if (!found) {
      REXLOG_WARN("Flag '{}': '{}' not in allowed values", entry.name, value);
      return false;
    }
  }

  // Custom validator
  if (c.custom_validator && !c.custom_validator(value)) {
    REXLOG_WARN("Flag '{}': custom validation failed for '{}'", entry.name, value);
    return false;
  }

  return true;
}

}  // namespace

//=============================================================================
// Registry
//=============================================================================

std::vector<FlagEntry>& GetRegistry() {
  return GetRegistryStorage();
}

std::optional<size_t> RegisterFlag(FlagEntry entry) {
  std::lock_guard lock(GetRegistryMutex());
  (void)GetCallbackStorage();
  (void)GetPendingRestartStorage();
  auto& index = GetRegistryIndex();
  auto& storage = GetRegistryStorage();
  auto it = index.find(entry.name);
  if (it != index.end()) {
    REXLOG_ERROR("cvar: duplicate registration of '{}'; second registration ignored", entry.name);
    return std::nullopt;
  }
  size_t pos = storage.size();
  index[entry.name] = pos;
  storage.push_back(std::move(entry));

  // Late registration: replay pending values in ascending priority.
  if (g_init_done) {
    FlagEntry& stored = storage[pos];
    auto& pending = GetPendingValuesStorage();
    auto pending_it = pending.find(stored.name);
    if (pending_it != pending.end() && pending_it->second.config) {
      ApplyFromSource(stored, *pending_it->second.config, Source::kConfig);
    }
    auto env_value = rex::platform::env::get(FlagNameToEnvVar(stored.name));
    if (env_value.has_value()) {
      ApplyFromSource(stored, *env_value, Source::kEnvironment);
    }
    if (pending_it != pending.end()) {
      if (pending_it->second.cmdline) {
        ApplyFromSource(stored, *pending_it->second.cmdline, Source::kCommandLine);
      }
      if (pending_it->second.session && !Hold(stored, *pending_it->second.session)) {
        REXLOG_WARN("cvar: '{}' does not take the session's value", stored.name);
      }
      pending.erase(pending_it);
    }
  }
  return pos;
}

void UnregisterFlag(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto& index = GetRegistryIndex();
  auto& storage = GetRegistryStorage();
  std::string key(name);
  auto idx_it = index.find(key);
  if (idx_it == index.end()) {
    return;
  }
  size_t pos = idx_it->second;
  index.erase(idx_it);
  storage.erase(storage.begin() + pos);
  for (auto& [n, i] : index) {
    if (i > pos) {
      --i;
    }
  }
  GetCallbackStorage().erase(key);
  auto& pending = GetPendingRestartStorage();
  pending.erase(std::remove(pending.begin(), pending.end(), key), pending.end());
}

void FlagRegistrar::apply_(std::function<void(FlagEntry&)> fn) {
  if (owned_name_.empty()) {
    return;
  }
  std::lock_guard lock(GetRegistryMutex());
  auto& index = GetRegistryIndex();
  auto it = index.find(owned_name_);
  if (it == index.end()) {
    return;
  }
  fn(GetRegistryStorage()[it->second]);
}

namespace {

ApplyResult SetFlagFromSource(std::string_view name, std::string_view value, Source source) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  if (it == GetRegistryIndex().end()) {
    return ApplyResult::kRejected;
  }

  auto& entry = GetRegistryStorage()[it->second];

  if (!Outranks(source, entry)) {
    if (entry.own && source == Source::kRuntime) {
      REXLOG_INFO("cvar: '{}' can't change while two copies of the game play linked", name);
    }
    return ApplyResult::kSkipped;
  }

  if (!g_lifecycle_override && entry.lifecycle == Lifecycle::kInitOnly && IsFinalized()) {
    REXLOG_WARN("Cannot modify init-only flag '{}' after initialization", name);
    return ApplyResult::kRejected;
  }

  if (!ValidateConstraints(entry, value)) {
    return ApplyResult::kRejected;
  }

  if (!entry.setter(value)) {
    return ApplyResult::kRejected;
  }
  entry.source = source;

  if (entry.lifecycle == Lifecycle::kRequiresRestart) {
    MarkPendingRestart(name);
  }

  auto& callbacks = GetCallbackStorage();
  auto callback_it = callbacks.find(std::string(name));
  if (callback_it != callbacks.end()) {
    for (const auto& callback : callback_it->second) {
      callback(name, value);
    }
  }

  return ApplyResult::kApplied;
}

}  // namespace

bool SetFlagByName(std::string_view name, std::string_view value) {
  return SetFlagFromSource(name, value, Source::kRuntime) == ApplyResult::kApplied;
}

bool SetFlagAsProgramDefault(std::string_view name, std::string_view value) {
  return SetFlagFromSource(name, value, Source::kProgram) == ApplyResult::kApplied;
}

namespace {

// The registry's lock is held.
bool Hold(FlagEntry& entry, const SessionValue& value) {
  if (entry.type == FlagType::Command) return false;
  const bool given = value.chosen || !value.value.empty();
  const std::string text = given ? value.value : entry.default_value;
  // The setter takes any text for a switch and reads what it doesn't know as off.
  if (entry.type == FlagType::Boolean && text != "true" && text != "false" && text != "1" &&
      text != "0") {
    return false;
  }
  // The compiled-in default always counts: some are outside their own flag's constraints.
  if (text != entry.default_value && !ValidateConstraints(entry, text)) return false;
  const HeldOwnValue own = entry.own ? *entry.own : HeldOwnValue{entry.getter(), entry.source};
  if (!entry.setter(text)) return false;
  entry.own = own;
  entry.source = value.chosen                  ? Source::kConfig
                 : text == entry.default_value ? Source::kDefault
                                               : Source::kProgram;
  return true;
}

}  // namespace

SessionValue ReadForSession(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  SessionValue result{std::string(name)};
  if (auto it = GetRegistryIndex().find(result.name); it != GetRegistryIndex().end()) {
    const FlagEntry& entry = GetRegistryStorage()[it->second];
    result.chosen = entry.source >= Source::kConfig;
    result.value = entry.getter();
    return result;
  }
  // As RegisterFlag replays it.
  std::optional<std::string> value;
  const auto pending = GetPendingValuesStorage().find(result.name);
  if (pending != GetPendingValuesStorage().end()) value = pending->second.cmdline;
  if (!value) value = rex::platform::env::get(FlagNameToEnvVar(name));
  if (!value && pending != GetPendingValuesStorage().end()) value = pending->second.config;
  result.chosen = value.has_value();
  result.value = value.value_or(std::string());
  return result;
}

bool HoldForSession(const SessionValue& value) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(value.name);
  if (it == GetRegistryIndex().end()) {
    GetPendingValuesStorage()[value.name].session = value;
    return true;
  }
  FlagEntry& entry = GetRegistryStorage()[it->second];
  if (!Hold(entry, value)) return false;
  auto callbacks = GetCallbackStorage().find(value.name);
  if (callbacks != GetCallbackStorage().end()) {
    const std::string now = entry.getter();
    for (const auto& callback : callbacks->second) callback(value.name, now);
  }
  return true;
}

bool IsHeldForSession(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  return it != GetRegistryIndex().end() && GetRegistryStorage()[it->second].own.has_value();
}

bool SetFlagFromCommandLine(std::string_view name, std::string_view value) {
  return SetFlagFromSource(name, value, Source::kCommandLine) != ApplyResult::kRejected;
}

bool InvokeCommand(std::string_view name, std::string_view args) {
  std::function<void(std::string_view)> cb;
  {
    std::lock_guard lock(GetRegistryMutex());
    auto it = GetRegistryIndex().find(std::string(name));
    if (it == GetRegistryIndex().end()) {
      return false;
    }
    const auto& entry = GetRegistryStorage()[it->second];
    if (entry.type != FlagType::Command) {
      return false;
    }
    // Copy the callback out from under the lock; GetFlagInfo pointers are
    // invalidated by registry mutation and a command may touch the registry.
    cb = entry.command_callback;
  }
  if (!cb) {
    return false;
  }
  cb(args);
  return true;
}

std::string GetFlagByName(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  if (it == GetRegistryIndex().end()) {
    return "";
  }

  return GetRegistryStorage()[it->second].getter();
}

std::optional<std::string> GetWaitingValue(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetPendingValuesStorage().find(std::string(name));
  if (it == GetPendingValuesStorage().end()) {
    return std::nullopt;
  }
  return it->second.cmdline ? it->second.cmdline : it->second.config;
}

Source GetFlagSource(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  if (it == GetRegistryIndex().end()) {
    return Source::kDefault;
  }
  return GetRegistryStorage()[it->second].source;
}

std::vector<std::string> ListFlags() {
  std::lock_guard lock(GetRegistryMutex());
  std::vector<std::string> result;
  result.reserve(GetRegistryStorage().size());
  for (const auto& entry : GetRegistryStorage()) {
    result.push_back(entry.name);
  }
  std::sort(result.begin(), result.end());
  return result;
}

std::vector<std::string> ListFlagsByCategory(std::string_view category) {
  std::lock_guard lock(GetRegistryMutex());
  std::vector<std::string> result;
  for (const auto& entry : GetRegistryStorage()) {
    if (entry.category == category) {
      result.push_back(entry.name);
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

std::vector<std::string> ListFlagsByLifecycle(Lifecycle lc) {
  std::lock_guard lock(GetRegistryMutex());
  std::vector<std::string> result;
  for (const auto& entry : GetRegistryStorage()) {
    if (entry.lifecycle == lc) {
      result.push_back(entry.name);
    }
  }
  std::sort(result.begin(), result.end());
  return result;
}

const FlagEntry* GetFlagInfo(std::string_view name) {
  // Pointer is invalidated by any subsequent registry call.
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  if (it == GetRegistryIndex().end()) {
    return nullptr;
  }
  return &GetRegistryStorage()[it->second];
}

template <>
bool Query<bool>(std::string_view name) {
  std::string v = GetFlagByName(name);
  return rex::string::from_string<bool>(v, false);
}

template <>
int32_t Query<int32_t>(std::string_view name) {
  std::string v = GetFlagByName(name);
  int32_t out = 0;
  std::from_chars(v.data(), v.data() + v.size(), out);
  return out;
}

template <>
int64_t Query<int64_t>(std::string_view name) {
  std::string v = GetFlagByName(name);
  int64_t out = 0;
  std::from_chars(v.data(), v.data() + v.size(), out);
  return out;
}

template <>
uint32_t Query<uint32_t>(std::string_view name) {
  std::string v = GetFlagByName(name);
  uint32_t out = 0;
  std::from_chars(v.data(), v.data() + v.size(), out);
  return out;
}

template <>
uint64_t Query<uint64_t>(std::string_view name) {
  std::string v = GetFlagByName(name);
  uint64_t out = 0;
  std::from_chars(v.data(), v.data() + v.size(), out);
  return out;
}

template <>
double Query<double>(std::string_view name) {
  std::string v = GetFlagByName(name);
  double out = 0.0;
  ParseDouble(v, out);
  return out;
}

template <>
std::string Query<std::string>(std::string_view name) {
  return GetFlagByName(name);
}

std::vector<std::string> GetPendingRestartFlags() {
  std::lock_guard lock(GetRegistryMutex());
  return GetPendingRestartStorage();
}

void ClearPendingRestartFlags() {
  std::lock_guard lock(GetRegistryMutex());
  GetPendingRestartStorage().clear();
}

void ResetToDefault(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  if (it == GetRegistryIndex().end()) {
    return;
  }
  auto& entry = GetRegistryStorage()[it->second];
  if (entry.own) return;  // held for a session
  entry.setter(entry.default_value);
  entry.source = Source::kDefault;
}

void ResetAllToDefaults() {
  std::lock_guard lock(GetRegistryMutex());
  for (auto& entry : GetRegistryStorage()) {
    if (entry.own) continue;  // held for a session
    entry.setter(entry.default_value);
    entry.source = Source::kDefault;
  }
}

bool HasNonDefaultValue(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  auto it = GetRegistryIndex().find(std::string(name));
  if (it == GetRegistryIndex().end()) {
    return false;
  }
  const auto& entry = GetRegistryStorage()[it->second];
  return entry.getter() != entry.default_value;
}

std::vector<std::string> ListModifiedFlags() {
  std::lock_guard lock(GetRegistryMutex());
  std::vector<std::string> result;
  for (const auto& entry : GetRegistryStorage()) {
    if (entry.getter() != entry.default_value) {
      result.push_back(entry.name);
    }
  }
  return result;
}

namespace {

// TOML basic strings treat backslash as an escape character (e.g. a Windows path like
// "C:\Users\..." is invalid TOML -- \U starts an 8-hex-digit unicode escape, and "sers..." isn't
// one). Unescaped, a single saved path could silently break every setting in the file: LoadConfig
// catches the resulting parse error and logs it, but that log call runs before the log file sink
// exists (SetupEnvironment loads config before InitLogging), so the error is invisible in practice.
std::string EscapeTomlBasicString(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 2);
  for (char c : s) {
    switch (c) {
      case '\\': out += "\\\\"; break;
      case '"': out += "\\\""; break;
      case '\n': out += "\\n"; break;
      case '\t': out += "\\t"; break;
      case '\r': out += "\\r"; break;
      default: out += c; break;
    }
  }
  return out;
}

}  // namespace

namespace {

// What belongs in the settings file: while a flag is held for a session, the player's own value.
std::string OwnValue(const FlagEntry& entry) {
  return entry.own ? entry.own->value : entry.getter();
}

// A value the user chose (see SerializeUserSettingsToTOML in cvar.h).
bool IsUserChoice(const FlagEntry& entry) {
  const Source source = entry.own ? entry.own->source : entry.source;
  return source == Source::kConfig || source == Source::kRuntime;
}

std::string SerializeEntries(bool user_only);

}  // namespace

std::string SerializeToTOML() {
  return SerializeEntries(false);
}

std::string SerializeUserSettingsToTOML() {
  return SerializeEntries(true);
}

namespace {

std::string SerializeEntries(bool user_only) {
  std::lock_guard lock(GetRegistryMutex());
  auto skip = [user_only](const FlagEntry& entry) {
    return OwnValue(entry) == entry.default_value || (user_only && !IsUserChoice(entry));
  };

  // Group by each cvar's own category (set where it's REXCVAR_DEFINE'd) so the file reads the
  // same way the console/help grouping does, and so [Headers] written by hand survive a save:
  // the header is regenerated from this same category data, not preserved literally.
  std::vector<std::string> category_order;
  for (const auto& entry : GetRegistryStorage()) {
    if (skip(entry)) continue;
    if (std::find(category_order.begin(), category_order.end(), entry.category) ==
        category_order.end()) {
      category_order.push_back(entry.category);
    }
  }

  std::string result;
  for (const auto& category : category_order) {
    std::string body;
    for (const auto& entry : GetRegistryStorage()) {
      if (entry.category != category || skip(entry)) continue;
      if (entry.type == FlagType::String) {
        body += entry.name + " = \"" + EscapeTomlBasicString(OwnValue(entry)) + "\"\n";
      } else {
        body += entry.name + " = " + OwnValue(entry) + "\n";
      }
    }
    if (body.empty()) continue;
    if (!result.empty()) result += "\n";
    result += "[\"" + EscapeTomlBasicString(category) + "\"]\n" + body;
  }
  return result;
}

}  // namespace

std::string SerializeToTOML(std::string_view category) {
  std::lock_guard lock(GetRegistryMutex());
  std::string result;
  for (const auto& entry : GetRegistryStorage()) {
    if (entry.category == category && OwnValue(entry) != entry.default_value) {
      if (entry.type == FlagType::String) {
        result += entry.name + " = \"" + EscapeTomlBasicString(OwnValue(entry)) + "\"\n";
      } else {
        result += entry.name + " = " + OwnValue(entry) + "\n";
      }
    }
  }
  return result;
}

void RegisterChangeCallback(std::string_view name, ChangeCallback callback) {
  std::lock_guard lock(GetRegistryMutex());
  GetCallbackStorage()[std::string(name)].push_back(std::move(callback));
}

void UnregisterChangeCallbacks(std::string_view name) {
  std::lock_guard lock(GetRegistryMutex());
  GetCallbackStorage().erase(std::string(name));
}

//=============================================================================
// Initialization
//=============================================================================

std::vector<std::string> Init(int argc, char** argv) {
  CLI::App app{"", ""};
  app.allow_extras();

  for (auto& entry : GetRegistryStorage()) {
    if (entry.type == FlagType::Boolean) {
      app.add_flag_function(
          "--" + entry.name + ",!--no-" + entry.name,
          [&entry](int64_t count) {
            ApplyFromSource(entry, count > 0 ? "true" : "false", Source::kCommandLine);
          },
          entry.description);
    } else {
      app.add_option_function<std::string>(
          "--" + entry.name,
          [&entry](const std::string& val) { ApplyFromSource(entry, val, Source::kCommandLine); },
          entry.description);
    }
  }

  // One bad option made CLI11 throw, and then it applied none of the command line: "--scene_size="
  // (nothing after "=") dropped --user_data_root too, and a game ran on its default data folder
  // (2026-10-25). On a parse error every argument goes through the loop below instead, which
  // applies the registered cvars at once and stashes the rest, as for unrecognized options.
  bool parsed = true;
  try {
    app.parse(argc, argv);
  } catch (const CLI::ParseError& e) {
    // TODO(tomc): dumb workaround for the stupid chicken and its egg.
    //             dont call rex logging funcs here for now.
    fprintf(stderr, "cvar: CLI11  parse error: %s; taking each option on its own\n", e.what());
    parsed = false;
  }
  std::vector<std::string> args;
  if (parsed) {
    args = app.remaining();
  } else {
    for (int i = 1; i < argc; ++i) args.emplace_back(argv[i]);
  }

  // Stash unrecognized --options for cvars that register later. Supported
  // forms: --name=value, --name (true), --no-name (false); a separated
  // "--name value" pair is ambiguous with a positional, so never consumed.
  std::vector<std::string> positional;
  for (const auto& arg : args) {
    std::string_view view(arg);
    if (!view.starts_with("--")) {
      positional.push_back(arg);
      continue;
    }
    view.remove_prefix(2);
    std::string name;
    std::string value = "true";
    if (auto eq = view.find('='); eq != std::string_view::npos) {
      name.assign(view.substr(0, eq));
      value.assign(view.substr(eq + 1));
    } else if (view.starts_with("no-")) {
      name.assign(view.substr(3));
      value = "false";
    } else {
      name.assign(view);
    }
    std::lock_guard lock(GetRegistryMutex());
    if (!parsed) {
      auto it = GetRegistryIndex().find(name);
      if (it != GetRegistryIndex().end()) {
        ApplyFromSource(GetRegistryStorage()[it->second], value, Source::kCommandLine);
        continue;
      }
    }
    GetPendingValuesStorage()[name].cmdline = std::move(value);
  }
  g_init_done = true;
  return positional;
}

namespace {
std::mutex g_config_problem_mutex;
std::string g_config_problem;
}  // namespace

std::string CommentOutRepeatedKeys(std::string_view text, std::vector<std::string>* repeated) {
  std::string out;
  out.reserve(text.size() + 64);
  std::string table;
  std::unordered_set<std::string> seen;  // "[table] key"
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t newline = text.find('\n', pos);
    const size_t next = newline == std::string_view::npos ? text.size() : newline + 1;
    const std::string_view line = text.substr(pos, next - pos);
    pos = next;
    const size_t start = line.find_first_not_of(" \t");
    if (start == std::string_view::npos || line[start] == '#') {
      out += line;
      continue;
    }
    if (line[start] == '[') {
      const size_t close = line.find(']', start);
      table = std::string(line.substr(start, close == std::string_view::npos ? line.size() - start
                                                                            : close + 1 - start));
      // An array of tables ([[name]]) starts a new entry each time: its keys may come again.
      if (line.substr(start, 2) == "[[") {
        std::erase_if(seen, [&](const std::string& key) { return key.starts_with(table + " "); });
      }
      out += line;
      continue;
    }
    const size_t eq = line.find('=', start);
    if (eq != std::string_view::npos) {
      std::string key(line.substr(start, eq - start));
      key.erase(key.find_last_not_of(" \t") + 1);
      if (!key.empty() && !seen.insert(table + " " + key).second) {
        if (repeated) repeated->push_back(table + " " + key);
        out += "# ";
      }
    }
    out += line;
  }
  return out;
}

std::string TakeConfigProblem() {
  std::lock_guard lock(g_config_problem_mutex);
  return std::exchange(g_config_problem, {});
}

void LoadConfig(const std::filesystem::path& config_path) {
  if (!std::filesystem::exists(config_path)) {
    REXLOG_DEBUG("Config file not found: {}", rex::path_to_utf8(config_path));
    return;
  }

  try {
    auto config = toml::parse_file(rex::path_to_utf8(config_path));
    ApplyTomlTable(config);
    REXLOG_DEBUG("Loaded config from {}", rex::path_to_utf8(config_path));
  } catch (const toml::parse_error& err) {
    // A key set twice in one table (the settings examples of some games had skip_intro twice)
    // makes the whole file invalid, and every setting in it would be lost. Read it again with each
    // repeat commented out; the file itself is left as it is.
    std::ifstream in(config_path, std::ios::binary);
    const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    std::vector<std::string> repeated;
    const std::string cleaned = CommentOutRepeatedKeys(text, &repeated);
    if (!repeated.empty()) {
      try {
        auto config = toml::parse(cleaned, rex::path_to_utf8(config_path));
        ApplyTomlTable(config);
        std::string keys;
        for (const std::string& key : repeated) keys += (keys.empty() ? "" : ", ") + key;
        std::lock_guard lock(g_config_problem_mutex);
        g_config_problem = "Config " + rex::path_to_utf8(config_path) + " sets " + keys +
                           " more than once; the first one counts (delete the later lines)";
        fprintf(stderr, "cvar: %s\n", g_config_problem.c_str());
        return;
      } catch (const toml::parse_error&) {
        // Something else is wrong with it too: report the first error below.
      }
    }
    {
      std::lock_guard lock(g_config_problem_mutex);
      g_config_problem = "Failed to parse config " + rex::path_to_utf8(config_path) + ": " +
                         std::string(err.description());
    }
    // This runs before InitLogging sets up the log file sink (config loads first so log cvars
    // have final values -- see the caller), so REXLOG_ERROR alone would be invisible here; also
    // print to stderr, matching the CLI11 parse-error workaround below.
    fprintf(stderr, "cvar: failed to parse config %s: %s\n", rex::path_to_utf8(config_path).c_str(), err.what());
    REXLOG_ERROR("Failed to parse config {}: {}", rex::path_to_utf8(config_path), err.what());
  }
}

void ApplyEnvironment() {
  int count = 0;
  for (auto& entry : GetRegistryStorage()) {
    std::string env_name = FlagNameToEnvVar(entry.name);
    auto env_value = rex::platform::env::get(env_name);
    if (!env_value.has_value()) {
      continue;
    }
    if (!Outranks(Source::kEnvironment, entry)) {
      REXLOG_DEBUG("Env: {} ignored, already set on the command line", entry.name);
      continue;
    }
    if (ApplyFromSource(entry, *env_value, Source::kEnvironment)) {
      REXLOG_DEBUG("Env: {} = {} (from {})", entry.name, *env_value, env_name);
      ++count;
    } else {
      REXLOG_WARN("Env: failed to parse {} = {}", env_name, *env_value);
    }
  }

  if (count > 0) {
    REXLOG_INFO("Applied {} environment variable override(s)", count);
  }
}

void FinalizeInit() {
  std::lock_guard lock(g_mutex);
  g_finalized = true;
  for (const auto& [name, values] : GetPendingValuesStorage()) {
    if (!values.cmdline && !values.config) continue;  // only HoldForSession's
    REXLOG_WARN("Config: unknown cvar '{}'", name);
  }
  REXLOG_DEBUG("cvar: initialization finalized");
}

bool IsFinalized() {
  return g_finalized;
}

void SaveConfig(const std::filesystem::path& config_path) {
  // Only what the user chose: derived values, program defaults and one run's switches stay out.
  std::string content = SerializeUserSettingsToTOML();
  if (content.empty()) {
    REXLOG_DEBUG("SaveConfig: no modified flags to save");
    return;
  }

  try {
    std::ofstream file(config_path);
    if (!file) {
      REXLOG_ERROR("SaveConfig: failed to open {}", rex::path_to_utf8(config_path));
      return;
    }
    file << "# Auto-generated cvar configuration\n";
    file << content;
    REXLOG_INFO("Saved config to {}", rex::path_to_utf8(config_path));
  } catch (const std::exception& e) {
    REXLOG_ERROR("SaveConfig: {}", e.what());
  }
}

namespace testing {

ScopedLifecycleOverride::ScopedLifecycleOverride() {
  g_lifecycle_override = true;
}

ScopedLifecycleOverride::~ScopedLifecycleOverride() {
  g_lifecycle_override = false;
}

void ResetAllForTesting() {
  for (auto& entry : GetRegistryStorage()) entry.own.reset();
  ResetAllToDefaults();
  ClearPendingRestartFlags();
  GetPendingValuesStorage().clear();
  g_init_done = false;
  g_finalized = false;
}

}  // namespace testing

}  // namespace rex::cvar
