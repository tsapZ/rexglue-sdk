/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2020 Ben Vanik. All rights reserved.                             *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 *
 * @modified    Tom Clay, 2026 - Adapted for ReXGlue runtime
 */

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <cstring>
#include <fstream>
#include <queue>
#include <string>

#include <fmt/format.h>

#include <rex/filesystem.h>
#include <rex/filesystem/devices/host_path_device.h>
#include <rex/filesystem/devices/stfs_container_device.h>
#include <rex/logging.h>
#include <rex/string.h>
#include <rex/system/kernel_state.h>
#include <rex/system/xam/content_device.h>
#include <rex/system/xam/content_manager.h>
#include <rex/system/xam/save_counts.h>
#include <rex/system/xfile.h>
#include <rex/system/xobject.h>

namespace rex {
namespace system {
namespace xam {

static const char* kThumbnailFileName = "__thumbnail.png";

static const char* kGameUserContentDirName = "profile";

static const char* kGameContentHeaderDirName = "Headers";

static int content_device_id_ = 0;

// ReplaceContent keeps the package it replaces here, next to the content folders.
static const char* kSaveBackupDirName = "save-backup";
static const char* kSaveBackupManifestName = "manifest.txt";

namespace {

// Moves a file or folder: renames it, or copies and deletes it when renaming fails (another
// volume, a file briefly held by a virus scanner). False if it is still where it was.
bool MovePath(const std::filesystem::path& from, const std::filesystem::path& to) {
  std::error_code ec;
  std::filesystem::rename(from, to, ec);
  if (!ec) {
    return true;
  }
  ec.clear();
  std::filesystem::copy(from, to,
                        std::filesystem::copy_options::recursive |
                            std::filesystem::copy_options::overwrite_existing,
                        ec);
  if (ec) {
    std::filesystem::remove_all(to, ec);
    return false;
  }
  std::filesystem::remove_all(from, ec);
  return true;
}

// Whether a package is there and has anything in it. After a power cut its files can be empty or all zeros.
bool HoldsData(const std::filesystem::path& package) {
  std::error_code ec;
  if (!std::filesystem::exists(package, ec) && !ec) {
    return false;  // the loop below ends with an error for it, as for a folder that can't be looked at
  }
  for (std::filesystem::recursive_directory_iterator it(package, ec), end; !ec && it != end; it.increment(ec)) {
    std::error_code file_ec;
    if (!it->is_regular_file(file_ec)) {
      continue;
    }
    std::ifstream file(it->path(), std::ios::binary);
    char block[4096];
    while (file.read(block, sizeof(block)) || file.gcount() > 0) {
      if (std::any_of(block, block + file.gcount(), [](char c) { return c != 0; })) {
        return true;
      }
    }
  }
  return ec ? true : false;  // a folder that can't be looked at is not taken for an empty one
}

// The paths of a package and its header from the package's id (see below), for a backup whose manifest is missing or empty: a full disk
// or a power cut can do that. An id is <xuid>_<title>_<type>_<name>, the numbers with 16, 8 and 8 digits. False for any other id.
bool PathsFromId(const std::string& id, std::string& package, std::string& header) {
  constexpr size_t kNumbers = 16 + 1 + 8 + 1 + 8 + 1;
  if (id.size() <= kNumbers) {
    return false;
  }
  for (size_t i = 0; i < kNumbers; ++i) {
    const bool separator = i == 16 || i == 25 || i == 34;
    if (separator ? id[i] != '_' : !std::isxdigit(static_cast<unsigned char>(id[i]))) {
      return false;
    }
  }
  const std::string title = id.substr(0, 16) + "/" + id.substr(17, 8) + "/", type = id.substr(26, 8), name = id.substr(kNumbers);
  package = title + type + "/" + name;
  header = title + kGameContentHeaderDirName + "/" + type + "/" + name + ".header";
  return true;
}

// A package's id for the backup folders: its path below the content root, '_' for separators.
std::string PackageId(const std::filesystem::path& relative_package_path) {
  std::string id = rex::path_to_utf8(relative_package_path);
  for (char& c : id) {
    if (c == '/' || c == '\\' || c == ':') {
      c = '_';
    }
  }
  return id;
}

std::atomic<uint32_t> saves_kept{0};
std::atomic<uint32_t> saves_failed_in_row{0};
std::atomic<uint32_t> saves_last_error{0};
std::atomic<uint32_t> saves_incomplete{0};

}  // namespace

SaveCounts save_counts() {
  return {saves_kept.load(std::memory_order_relaxed), saves_failed_in_row.load(std::memory_order_relaxed),
          saves_last_error.load(std::memory_order_relaxed), saves_incomplete.load(std::memory_order_relaxed)};
}

void CountSave(uint32_t error) {
  if (error == X_ERROR_SUCCESS) {
    // On a full disk the next save can still be made, only not filled: that row ends with one that is written whole.
    if (saves_last_error.load(std::memory_order_relaxed) != X_ERROR_DISK_FULL) {
      saves_failed_in_row.store(0, std::memory_order_relaxed);
    }
    saves_kept.fetch_add(1, std::memory_order_relaxed);
  } else {
    saves_last_error.store(error, std::memory_order_relaxed);
    saves_failed_in_row.fetch_add(1, std::memory_order_relaxed);
    if (error == X_ERROR_DISK_FULL) {
      saves_incomplete.fetch_add(1, std::memory_order_relaxed);
    }
  }
}

ContentPackage::ContentPackage(KernelState* kernel_state, const std::string_view root_name,
                               const XCONTENT_AGGREGATE_DATA& data,
                               const std::filesystem::path& package_path)
    : kernel_state_(kernel_state), root_name_(root_name), package_path_(package_path), license_(0) {
  device_path_ = fmt::format("\\Device\\Content\\{0}\\", ++content_device_id_);
  content_data_ = data;

  auto fs = kernel_state_->file_system();
  auto device = std::make_unique<rex::filesystem::HostPathDevice>(device_path_, package_path, false,
                                                                  /*allow_share_delete=*/true);
  device->Initialize();
  device_ = device.get();
  fs->RegisterDevice(std::move(device));
  fs->RegisterSymbolicLink(root_name_ + ":", device_path_);
}

ContentPackage::~ContentPackage() {
  auto fs = kernel_state_->file_system();
  fs->UnregisterSymbolicLink(root_name_ + ":");
  fs->UnregisterDevice(device_path_);
}

bool ContentPackage::write_failed() const { return device_->write_failed(); }

void ContentPackage::LoadPackageLicenseMask(const std::filesystem::path header_path) {
  if (!std::filesystem::exists(header_path)) {
    return;
  }

  auto file = rex::filesystem::OpenFile(header_path, "rb");
  if (!file) {
    return;
  }

  auto file_size = std::filesystem::file_size(header_path);
  if (file_size < sizeof(XCONTENT_AGGREGATE_DATA) + sizeof(license_)) {
    fclose(file);
    return;
  }

  fseek(file, sizeof(XCONTENT_AGGREGATE_DATA), SEEK_SET);
  fread(&license_, 1, sizeof(license_), file);
  fclose(file);
}

ContentManager::ContentManager(KernelState* kernel_state, const std::filesystem::path& root_path)
    : kernel_state_(kernel_state), root_path_(root_path) {
  RecoverInterruptedReplacements();
}

ContentManager::~ContentManager() = default;

std::filesystem::path ContentManager::ResolvePackageRoot(uint64_t xuid, XContentType content_type,
                                                         uint32_t title_id) {
  if (title_id == kCurrentlyRunningTitleId) {
    title_id = kernel_state_->title_id();
  }
  auto xuid_str = fmt::format("{:016X}", xuid);
  auto title_id_str = fmt::format("{:08X}", title_id);
  auto content_type_str = fmt::format("{:08X}", uint32_t(content_type));

  // Package root path:
  // content_root/xuid/title_id/content_type/
  return root_path_ / xuid_str / title_id_str / content_type_str;
}

std::filesystem::path ContentManager::ResolvePackagePath(uint64_t xuid,
                                                         const XCONTENT_AGGREGATE_DATA& data) {
  uint64_t used_xuid = (data.xuid != uint64_t(-1) && data.xuid != 0) ? uint64_t(data.xuid) : xuid;

  // DLCs are stored in common directory
  if (data.content_type == XContentType::kMarketplaceContent) {
    used_xuid = 0;
  }

  // Content path:
  // content_root/xuid/title_id/content_type/data_file_name/
  auto package_root = ResolvePackageRoot(used_xuid, data.content_type, data.title_id);
  return package_root / rex::to_path(data.file_name());
}

std::filesystem::path ContentManager::ResolvePackageHeaderPath(const std::string_view file_name,
                                                               uint64_t xuid, uint32_t title_id,
                                                               XContentType content_type) const {
  if (title_id == kCurrentlyRunningTitleId) {
    title_id = kernel_state_->title_id();
  }

  if (content_type == XContentType::kMarketplaceContent) {
    xuid = 0;
  }

  auto xuid_str = fmt::format("{:016X}", xuid);
  auto title_id_str = fmt::format("{:08X}", title_id);
  auto content_type_str = fmt::format("{:08X}", uint32_t(content_type));
  std::string final_name = std::string(file_name) + ".header";

  // Header root path:
  // content_root/xuid/title_id/Headers/content_type/filename.header
  return root_path_ / xuid_str / title_id_str / kGameContentHeaderDirName / content_type_str /
         final_name;
}

std::vector<XCONTENT_AGGREGATE_DATA> ContentManager::ListContent(uint32_t device_id, uint64_t xuid,
                                                                 XContentType content_type,
                                                                 uint32_t title_id) {
  std::vector<XCONTENT_AGGREGATE_DATA> result;

  if (title_id == kCurrentlyRunningTitleId) {
    title_id = kernel_state_->title_id();
  }

  // Search path:
  // content_root/xuid/title_id/type_name/*
  auto package_root = ResolvePackageRoot(xuid, content_type, title_id);
  auto file_infos = rex::filesystem::ListFiles(package_root);
  for (const auto& file_info : file_infos) {
    if (file_info.type != rex::filesystem::FileInfo::Type::kDirectory) {
      // Directories only.
      continue;
    }

    XCONTENT_AGGREGATE_DATA content_data{};
    if (ReadContentHeaderFile(rex::path_to_utf8(file_info.name), xuid, title_id, content_type,
                              content_data) == X_ERROR_SUCCESS) {
      result.emplace_back(std::move(content_data));
    } else {
      content_data.device_id = device_id;
      content_data.content_type = content_type;
      content_data.set_display_name(rex::path_to_utf16(file_info.name));
      content_data.set_file_name(rex::path_to_utf8(file_info.name));
      content_data.title_id = title_id;
      content_data.xuid = xuid;
      result.emplace_back(std::move(content_data));
    }
  }

  return result;
}

std::unique_ptr<ContentPackage> ContentManager::ResolvePackage(
    const std::string_view root_name, uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data) {
  auto package_path = ResolvePackagePath(xuid, data);
  if (!std::filesystem::exists(package_path)) {
    return nullptr;
  }
  auto package = std::make_unique<ContentPackage>(kernel_state_, root_name, data, package_path);
  return package;
}

bool ContentManager::ContentExists(uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data,
                                   bool* unreadable) {
  auto path = ResolvePackagePath(xuid, data);
  std::error_code ec;
  const bool exists = std::filesystem::exists(path, ec);
  if (unreadable) {
    *unreadable = bool(ec);
  }
  return exists;
}

X_RESULT ContentManager::WriteContentHeaderFile(uint64_t xuid, XCONTENT_AGGREGATE_DATA data,
                                                uint32_t license_mask) {
  if (data.title_id == uint32_t(-1)) {
    data.title_id = kernel_state_->title_id();
  }
  if (data.xuid == uint64_t(-1)) {
    data.xuid = xuid;
  }
  uint64_t used_xuid = (data.xuid != uint64_t(-1) && data.xuid != 0) ? uint64_t(data.xuid) : xuid;

  auto header_path =
      ResolvePackageHeaderPath(data.file_name(), used_xuid, data.title_id, data.content_type);
  auto parent_path = header_path.parent_path();

  std::error_code ec;
  if (!std::filesystem::exists(parent_path, ec)) {
    if (!std::filesystem::create_directories(parent_path, ec)) {
      return X_ERROR_ACCESS_DENIED;
    }
  }

  rex::filesystem::CreateEmptyFile(header_path);

  auto file = rex::filesystem::OpenFile(header_path, "wb");
  if (!file) {
    return X_ERROR_FILE_NOT_FOUND;
  }
  fwrite(&data, 1, sizeof(XCONTENT_AGGREGATE_DATA), file);
  if (license_mask != 0) {
    fwrite(&license_mask, 1, sizeof(license_mask), file);
  }
  fclose(file);
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::ReadContentHeaderFile(const std::string_view file_name, uint64_t xuid,
                                               uint32_t title_id, XContentType content_type,
                                               XCONTENT_AGGREGATE_DATA& data) const {
  auto header_file_path = ResolvePackageHeaderPath(file_name, xuid, title_id, content_type);
  constexpr uint32_t header_size = sizeof(XCONTENT_AGGREGATE_DATA);

  if (!std::filesystem::exists(header_file_path)) {
    return X_ERROR_FILE_NOT_FOUND;
  }

  auto file = rex::filesystem::OpenFile(header_file_path, "rb");
  if (!file) {
    return X_ERROR_FILE_NOT_FOUND;
  }

  auto file_size = std::filesystem::file_size(header_file_path);
  if (file_size < header_size) {
    fclose(file);
    return X_ERROR_FILE_NOT_FOUND;
  }

  std::array<uint8_t, header_size> buffer;
  size_t result = fread(buffer.data(), 1, header_size, file);
  fclose(file);

  if (result != header_size) {
    return X_ERROR_FILE_NOT_FOUND;
  }

  std::memcpy(&data, buffer.data(), buffer.size());
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::CreateContent(const std::string_view root_name, uint64_t xuid,
                                       const XCONTENT_AGGREGATE_DATA& data) {
  {
    auto global_lock = global_critical_region_.Acquire();
    if (open_packages_.count(string::string_key_case(root_name))) {
      return X_ERROR_ALREADY_EXISTS;
    }
  }

  auto package_path = ResolvePackagePath(xuid, data);
  // With an error code, not the throwing forms: a folder that can't be made (blocked, a full drive) is the game's to
  // hear about. The exception went through the game's own thread and ended the program.
  std::error_code ec;
  if (std::filesystem::exists(package_path, ec)) {
    return X_ERROR_ALREADY_EXISTS;
  }
  if (!std::filesystem::create_directories(package_path, ec)) {
    return X_ERROR_ACCESS_DENIED;
  }
  auto package = ResolvePackage(root_name, xuid, data);
  assert_not_null(package);

  // An older version of this save may still lie in pending/ when neither its replacement nor the way back worked. This
  // package takes its place, so closing it has to settle that too: else the next start puts the older one over it.
  std::string left_over;
  if (data.content_type == XContentType::kSavedGame) {
    std::string id = PackageId(package_path.lexically_relative(root_path_));
    if (std::filesystem::exists(SaveBackupPath("pending", id) / "package", ec)) {
      left_over = std::move(id);
    }
  }

  {
    auto global_lock = global_critical_region_.Acquire();
    if (open_packages_.count(string::string_key_case(root_name))) {
      return X_ERROR_ALREADY_EXISTS;
    }
    open_packages_.insert({string::string_key_case::create(root_name), package.release()});
    if (!left_over.empty()) {
      pending_replacements_.insert_or_assign(string::string_key_case::create(root_name), left_over);
    }
  }
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::OpenContent(const std::string_view root_name, uint64_t xuid,
                                     const XCONTENT_AGGREGATE_DATA& data,
                                     uint32_t& content_license) {
  {
    auto global_lock = global_critical_region_.Acquire();
    if (open_packages_.count(string::string_key_case(root_name))) {
      return X_ERROR_ALREADY_EXISTS;
    }
  }

  auto package_path = ResolvePackagePath(xuid, data);
  std::error_code ec;
  if (!std::filesystem::exists(package_path, ec)) {
    return X_ERROR_FILE_NOT_FOUND;
  }
  auto package = ResolvePackage(root_name, xuid, data);
  assert_not_null(package);
  package->LoadPackageLicenseMask(ResolvePackageHeaderPath(
      data.file_name(), xuid, kernel_state_->title_id(), data.content_type));
  content_license = package->GetPackageLicense();

  {
    auto global_lock = global_critical_region_.Acquire();
    if (open_packages_.count(string::string_key_case(root_name))) {
      return X_ERROR_ALREADY_EXISTS;
    }
    open_packages_.insert({string::string_key_case::create(root_name), package.release()});
  }
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::CloseContent(const std::string_view root_name) {
  ContentPackage* package = nullptr;
  {
    auto global_lock = global_critical_region_.Acquire();
    // Some games use different casing between Create and Close (e.g. "save" vs "SAVE")
    auto it = open_packages_.find(string::string_key_case(root_name));
    if (it == open_packages_.end()) {
      return X_ERROR_FILE_NOT_FOUND;
    }
    package = DetachPackage(it);
  }
  // The game was told of a write that failed when it happened, so closing succeeds as before. The save it leaves is not a whole one.
  const bool complete = !package->write_failed();
  if (!complete) {
    REXSYS_ERROR("Content: {} could not be written completely, is the disk full?", package->GetPackageContentData().file_name());
    if (package->GetPackageContentData().content_type == XContentType::kSavedGame) {
      CountSave(X_ERROR_DISK_FULL);
    }
  }
  delete package;
  EndReplacement(root_name, complete);
  return X_ERROR_SUCCESS;
}

void ContentManager::EndReplacement(const std::string_view root_name, bool complete) {
  std::string id;
  {
    auto global_lock = global_critical_region_.Acquire();
    auto it = pending_replacements_.find(string::string_key_case(root_name));
    if (it == pending_replacements_.end()) {
      return;
    }
    id = it->second;
    pending_replacements_.erase(it);
  }
  // Without an old package there is nothing to go back to: what the game could write stays, as before.
  std::error_code ec;
  if (complete) {
    saves_failed_in_row.store(0, std::memory_order_relaxed);
  }
  if (complete || !std::filesystem::exists(SaveBackupPath("pending", id) / "package", ec)) {
    CommitReplacement(id);
  } else {
    PutBack(SaveBackupPath("pending", id), "the new version could not be written completely");
  }
}

std::filesystem::path ContentManager::SaveBackupPath(const char* kind,
                                                     const std::string& id) const {
  return root_path_ / kSaveBackupDirName / kind / rex::to_path(id);
}

X_RESULT ContentManager::ReplaceContent(const std::string_view root_name, uint64_t xuid,
                                        const XCONTENT_AGGREGATE_DATA& data) {
  if (data.content_type != XContentType::kSavedGame) {
    return DeleteContent(xuid, data);
  }
  auto global_lock = global_critical_region_.Acquire();
  if (IsContentOpen(data)) {
    return X_ERROR_ACCESS_DENIED;
  }

  const auto package_path = ResolvePackagePath(xuid, data);
  uint64_t used_xuid = (data.xuid != uint64_t(-1) && data.xuid != 0) ? uint64_t(data.xuid) : xuid;
  const auto header_path =
      ResolvePackageHeaderPath(data.file_name(), used_xuid, data.title_id, data.content_type);
  const auto relative_package = package_path.lexically_relative(root_path_);
  const auto relative_header = header_path.lexically_relative(root_path_);
  const std::string id = PackageId(relative_package);
  const auto pending = SaveBackupPath("pending", id);

  std::error_code ec;
  if (std::filesystem::exists(pending / "package", ec)) {
    // An earlier replacement was never closed: its old package is still the last complete one,
    // so it stays, and the unfinished one goes.
    std::filesystem::remove_all(package_path, ec);
    std::filesystem::remove(header_path, ec);
  } else {
    std::filesystem::remove_all(pending, ec);
    std::filesystem::create_directories(pending, ec);
    // The manifest comes first. Without one, on a full disk, PutBack finds the place by the folder's name.
    bool kept = false;
    if (auto file = rex::filesystem::OpenFile(pending / kSaveBackupManifestName, "wb")) {
      const std::string text =
          rex::path_to_utf8(relative_package) + "\n" + rex::path_to_utf8(relative_header) + "\n";
      kept = fwrite(text.data(), 1, text.size(), file) == text.size();
      kept = fclose(file) == 0 && kept;
    }
    std::string package_line, header_line;
    kept = kept || PathsFromId(id, package_line, header_line);
    const bool had_package = std::filesystem::exists(package_path, ec);
    kept = kept && (!had_package || MovePath(package_path, pending / "package"));
    if (kept && std::filesystem::exists(header_path, ec)) {
      kept = MovePath(header_path, pending / "header");
    }
    if (!kept) {
      REXSYS_WARN("Content: could not keep the old {} while the game saves it anew; replacing it "
                  "directly",
                  rex::path_to_utf8(relative_package));
      if (std::filesystem::exists(pending / "package", ec)) {
        MovePath(pending / "package", package_path);
      }
      std::filesystem::remove_all(pending, ec);
      return DeleteContent(xuid, data);
    }
  }
  pending_replacements_.insert_or_assign(string::string_key_case::create(root_name), id);
  REXSYS_INFO("Content: saving {} anew; the old version stays in {} until the game closes it",
              rex::path_to_utf8(relative_package),
              rex::path_to_utf8(pending.lexically_relative(root_path_)));
  return X_ERROR_SUCCESS;
}

void ContentManager::CommitReplacement(const std::string& id) {
  const auto pending = SaveBackupPath("pending", id);
  const auto previous = SaveBackupPath("previous", id);
  std::error_code ec;
  if (std::filesystem::exists(previous / "package", ec) && !HoldsData(pending / "package")) {
    std::filesystem::remove_all(pending, ec);
    REXSYS_WARN("Content: {} saved; the version before it was empty, the one in {} stays", id,
                rex::path_to_utf8(previous.lexically_relative(root_path_)));
    return;
  }
  std::filesystem::remove_all(previous, ec);
  std::filesystem::create_directories(previous.parent_path(), ec);
  if (!MovePath(pending, previous)) {
    std::filesystem::remove_all(pending, ec);
  }
  REXSYS_INFO("Content: {} saved; the version before it is in {}", id,
              rex::path_to_utf8(previous.lexically_relative(root_path_)));
}

void ContentManager::RestoreReplaced(const std::string_view root_name) {
  std::string id;
  {
    auto global_lock = global_critical_region_.Acquire();
    auto it = pending_replacements_.find(string::string_key_case(root_name));
    if (it == pending_replacements_.end()) {
      return;
    }
    id = it->second;
    pending_replacements_.erase(it);
  }
  PutBack(SaveBackupPath("pending", id), "the new version could not be made");
}

bool ContentManager::PutBack(const std::filesystem::path& dir, const char* why) {
  std::error_code ec;
  std::string package_line, header_line;
  {
    std::ifstream manifest(dir / kSaveBackupManifestName);
    std::getline(manifest, package_line);
    std::getline(manifest, header_line);
  }
  // Both lines or neither: after a power cut the file can be there and be empty or zeros.
  if ((package_line.empty() || header_line.empty() || package_line.front() == '\0') &&
      !PathsFromId(rex::path_to_utf8(dir.filename()), package_line, header_line)) {
    package_line.clear();
    if (std::filesystem::exists(dir / "package", ec)) {
      REXSYS_ERROR("Content: nothing says where the save in {} belongs; it stays there", rex::path_to_utf8(dir));
      return false;
    }
  }
  if (!package_line.empty() && std::filesystem::exists(dir / "package", ec)) {
    const auto package_path = root_path_ / rex::to_path(package_line);
    std::filesystem::remove_all(package_path, ec);
    std::filesystem::create_directories(package_path.parent_path(), ec);
    if (!MovePath(dir / "package", package_path)) {
      REXSYS_ERROR("Content: could not put the old {} back; it is still in {}", package_line,
                   rex::path_to_utf8(dir));
      return false;
    }
    if (!header_line.empty()) {
      const auto header_path = root_path_ / rex::to_path(header_line);
      std::filesystem::remove(header_path, ec);
      if (std::filesystem::exists(dir / "header", ec)) {
        std::filesystem::create_directories(header_path.parent_path(), ec);
        MovePath(dir / "header", header_path);
      }
    }
    REXSYS_WARN("Content: {}: {}; the version before it is back", package_line, why);
  }
  std::filesystem::remove_all(dir, ec);
  return true;
}

void ContentManager::RecoverInterruptedReplacements() {
  const auto pending_root = root_path_ / kSaveBackupDirName / "pending";
  std::error_code ec;
  if (!std::filesystem::is_directory(pending_root, ec)) {
    return;
  }
  std::vector<std::filesystem::path> dirs;
  for (const auto& entry : std::filesystem::directory_iterator(pending_root, ec)) {
    dirs.push_back(entry.path());
  }
  for (const auto& dir : dirs) {
    // The game stopped between taking the old package away and closing the new one, as when it crashes while saving: what
    // is in the package's place now is unfinished.
    PutBack(dir, "saving was not finished when the game stopped");
  }
}

X_RESULT ContentManager::GetContentThumbnail(uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data,
                                             std::vector<uint8_t>* buffer) {
  auto global_lock = global_critical_region_.Acquire();
  auto package_path = ResolvePackagePath(xuid, data);
  auto thumb_path = package_path / kThumbnailFileName;
  if (std::filesystem::exists(thumb_path)) {
    auto file = rex::filesystem::OpenFile(thumb_path, "rb");
    fseek(file, 0, SEEK_END);
    size_t file_len = ftell(file);
    fseek(file, 0, SEEK_SET);
    buffer->resize(file_len);
    fread(const_cast<uint8_t*>(buffer->data()), 1, buffer->size(), file);
    fclose(file);
    return X_ERROR_SUCCESS;
  } else {
    return X_ERROR_FILE_NOT_FOUND;
  }
}

X_RESULT ContentManager::SetContentThumbnail(uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data,
                                             std::vector<uint8_t> buffer) {
  auto global_lock = global_critical_region_.Acquire();
  auto package_path = ResolvePackagePath(xuid, data);
  std::filesystem::create_directories(package_path);
  if (std::filesystem::exists(package_path)) {
    auto thumb_path = package_path / kThumbnailFileName;
    auto file = rex::filesystem::OpenFile(thumb_path, "wb");
    fwrite(buffer.data(), 1, buffer.size(), file);
    fclose(file);
    return X_ERROR_SUCCESS;
  } else {
    return X_ERROR_FILE_NOT_FOUND;
  }
}

X_RESULT ContentManager::DeleteContent(uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data) {
  auto global_lock = global_critical_region_.Acquire();

  if (IsContentOpen(data)) {
    // TODO(Gliniak): Get real error code for this case.
    return X_ERROR_ACCESS_DENIED;
  }

  auto package_path = ResolvePackagePath(xuid, data);
  std::error_code ec;
  auto dir_removed = std::filesystem::remove_all(package_path, ec);
  if (ec ||
      std::filesystem::status(package_path, ec).type() != std::filesystem::file_type::not_found) {
    return X_ERROR_ACCESS_DENIED;
  }

  uint64_t used_xuid = (data.xuid != uint64_t(-1) && data.xuid != 0) ? uint64_t(data.xuid) : xuid;
  auto header_path =
      ResolvePackageHeaderPath(data.file_name(), used_xuid, data.title_id, data.content_type);
  std::error_code ec2;
  bool header_removed = std::filesystem::remove(header_path, ec2);

  if (dir_removed > 0 || header_removed) {
    return X_ERROR_SUCCESS;
  }
  return X_ERROR_FILE_NOT_FOUND;
}

X_RESULT ContentManager::UnmountContent(uint64_t xuid, const XCONTENT_AGGREGATE_DATA& data) {
  ContentPackage* package = nullptr;
  {
    auto global_lock = global_critical_region_.Acquire();
    auto it = FindOpenPackageByData(data);
    if (it == open_packages_.end()) {
      return X_ERROR_FILE_NOT_FOUND;
    }
    package = DetachPackage(it);
  }
  delete package;
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::UnmountAndDeleteContent(uint64_t xuid,
                                                 const XCONTENT_AGGREGATE_DATA& data) {
  // Unmount phase: tolerant of not-mounted state
  ContentPackage* package = nullptr;
  {
    auto global_lock = global_critical_region_.Acquire();
    auto it = FindOpenPackageByData(data);
    if (it != open_packages_.end()) {
      package = DetachPackage(it);
    }
  }
  delete package;

  // Delete phase: remove package directory and .header file
  auto package_path = ResolvePackagePath(xuid, data);

  uint64_t used_xuid = (data.xuid != uint64_t(-1) && data.xuid != 0) ? uint64_t(data.xuid) : xuid;
  auto header_path =
      ResolvePackageHeaderPath(data.file_name(), used_xuid, data.title_id, data.content_type);

  std::error_code ec;
  auto dir_removed = std::filesystem::remove_all(package_path, ec);
  if (ec ||
      std::filesystem::status(package_path, ec).type() != std::filesystem::file_type::not_found) {
    return X_ERROR_ACCESS_DENIED;
  }

  std::error_code ec2;
  bool header_removed = std::filesystem::remove(header_path, ec2);

  if (dir_removed > 0 || header_removed) {
    return X_ERROR_SUCCESS;
  }
  return X_ERROR_FILE_NOT_FOUND;
}

std::filesystem::path ContentManager::ResolveGameUserContentPath() {
  auto title_id = fmt::format("{:08X}", kernel_state_->title_id());
  auto user_name = rex::to_path(kernel_state_->user_profile()->name());

  // Per-game per-profile data location:
  // content_root/title_id/profile/user_name
  return root_path_ / title_id / kGameUserContentDirName / user_name;
}

std::unordered_map<string::string_key_case, ContentPackage*,
                   string::string_key_case::Hash>::iterator
ContentManager::FindOpenPackageByData(const XCONTENT_AGGREGATE_DATA& data) {
  // Resolve kCurrentlyRunningTitleId so both sides compare actual title IDs.
  uint32_t query_title = data.title_id;
  if (query_title == kCurrentlyRunningTitleId) {
    query_title = kernel_state_->title_id();
  }

  for (auto it = open_packages_.begin(); it != open_packages_.end(); ++it) {
    const auto& pkg = it->second->GetPackageContentData();

    uint32_t pkg_title = pkg.title_id;
    if (pkg_title == kCurrentlyRunningTitleId) {
      pkg_title = kernel_state_->title_id();
    }

    // Match on content_type + file_name + resolved title_id.
    // device_id is a virtual storage selector, not a content identifier.
    if (data.content_type == pkg.content_type && data.file_name() == pkg.file_name() &&
        query_title == pkg_title) {
      return it;
    }
  }
  return open_packages_.end();
}

ContentPackage* ContentManager::DetachPackage(
    std::unordered_map<string::string_key_case, ContentPackage*,
                       string::string_key_case::Hash>::iterator it) {
  CloseOpenedFilesFromContent(it->first.view());
  ContentPackage* package = it->second;
  open_packages_.erase(it);
  return package;
}

bool ContentManager::IsContentOpen(const XCONTENT_AGGREGATE_DATA& data) const {
  return std::any_of(open_packages_.cbegin(), open_packages_.cend(), [&data](const auto& content) {
    return data == content.second->GetPackageContentData();
  });
}

std::filesystem::path ContentManager::GetOpenPackagePath(const std::string_view root_name) const {
  auto it = open_packages_.find(string::string_key_case(root_name));
  if (it == open_packages_.end()) {
    return {};
  }
  return it->second->package_path();
}

void ContentManager::CloseOpenedFilesFromContent(const std::string_view root_name) {
  // TODO(Gliniak): Cleanup this code to care only about handles
  // related to provided content
  const std::vector<object_ref<XFile>> all_files_handles =
      kernel_state_->object_table()->GetObjectsByType<XFile>(XObject::Type::File);

  std::string resolved_path = "";
  kernel_state_->file_system()->FindSymbolicLink(std::string(root_name) + ':', resolved_path);

  for (const object_ref<XFile>& file : all_files_handles) {
    std::string file_path = file->entry()->absolute_path();
    bool is_file_inside_content = rex::string::utf8_starts_with(file_path, resolved_path);

    if (is_file_inside_content) {
      file->ReleaseHandle();
    }
  }
}

static X_RESULT ExtractEntry(rex::filesystem::Entry* entry,
                             const std::filesystem::path& base_path) {
  auto dest_path = base_path / rex::to_path(rex::string::utf8_fix_path_separators(entry->path()));

  if (entry->attributes() & rex::filesystem::kFileAttributeDirectory) {
    std::error_code ec;
    std::filesystem::create_directories(dest_path, ec);
    if (ec) {
      return X_ERROR_ACCESS_DENIED;
    }
    return X_ERROR_SUCCESS;
  }

  // Ensure parent directory exists
  std::error_code ec;
  std::filesystem::create_directories(dest_path.parent_path(), ec);

  rex::filesystem::File* in_file = nullptr;
  X_STATUS status = entry->Open(rex::filesystem::FileAccess::kFileReadData, &in_file);
  if (status != X_STATUS_SUCCESS) {
    return X_ERROR_ACCESS_DENIED;
  }

  auto out_file = rex::filesystem::OpenFile(dest_path, "wb");
  if (!out_file) {
    in_file->Destroy();
    return X_ERROR_ACCESS_DENIED;
  }

  constexpr size_t kBufferSize = 4 * 1024 * 1024;  // 4 MiB
  auto buffer = std::make_unique<uint8_t[]>(kBufferSize);
  size_t remaining = entry->size();
  size_t offset = 0;

  while (remaining > 0) {
    size_t bytes_read = 0;
    size_t to_read = std::min(remaining, kBufferSize);
    in_file->ReadSync(std::span<uint8_t>(buffer.get(), to_read), offset, &bytes_read);
    if (bytes_read == 0) {
      break;
    }
    fwrite(buffer.get(), 1, bytes_read, out_file);
    offset += bytes_read;
    remaining -= bytes_read;
  }

  fclose(out_file);
  in_file->Destroy();
  return X_ERROR_SUCCESS;
}

X_RESULT ContentManager::InstallContent(const std::filesystem::path& package_path) {
  if (!std::filesystem::exists(package_path)) {
    return X_ERROR_FILE_NOT_FOUND;
  }

  // Mount the STFS package as a virtual filesystem device
  auto device = std::make_unique<rex::filesystem::StfsContainerDevice>("", package_path);
  if (!device->Initialize()) {
    return X_ERROR_ACCESS_DENIED;
  }

  // Derive install destination:
  // root_path_/0000000000000000/{title_id}/00000002/{filename}/
  auto file_name = rex::path_to_utf8(package_path.filename());

  XCONTENT_AGGREGATE_DATA content_data;
  content_data.device_id = static_cast<uint32_t>(DummyDeviceId::HDD);
  content_data.content_type = XContentType::kMarketplaceContent;
  content_data.title_id = kernel_state_->title_id();
  content_data.xuid = 0;
  content_data.set_file_name(file_name);

  // Read display name from STFS metadata
  auto display_name = device->header().metadata.display_name(rex::system::XLanguage::kEnglish);
  if (!display_name.empty()) {
    content_data.set_display_name(display_name);
  } else {
    content_data.set_display_name(rex::path_to_utf16(package_path.filename()));
  }

  auto install_path = ResolvePackagePath(0, content_data);

  // Create destination directory
  std::error_code ec;
  std::filesystem::create_directories(install_path, ec);
  if (ec) {
    return X_ERROR_ACCESS_DENIED;
  }

  // Extract all files breadth-first
  auto* root = device->ResolvePath("");
  if (!root) {
    return X_ERROR_ACCESS_DENIED;
  }

  std::queue<rex::filesystem::Entry*> queue;
  queue.push(root);

  while (!queue.empty()) {
    auto* entry = queue.front();
    queue.pop();

    for (auto& child : entry->children()) {
      queue.push(child.get());
    }

    auto result = ExtractEntry(entry, install_path);
    if (result != X_ERROR_SUCCESS) {
      return result;
    }
  }

  // Compute license mask from STFS header licenses
  uint32_t license_mask = 0;
  for (size_t i = 0; i < 0x10; i++) {
    if (device->header().header.licenses[i].license_flags) {
      license_mask |= device->header().header.licenses[i].license_bits;
    }
  }

  // Write .header file
  return WriteContentHeaderFile(0, content_data, license_mask);
}

}  // namespace xam
}  // namespace system
}  // namespace rex
