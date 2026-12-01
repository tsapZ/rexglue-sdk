#pragma once
/**
 ******************************************************************************
 * Xenia : Xbox 360 Emulator Research Project                                 *
 ******************************************************************************
 * Copyright 2026 Tom Clay. All rights reserved.                              *
 * Released under the BSD license - see LICENSE in the root for more details. *
 ******************************************************************************
 */

// Shared, header-only helpers for the runtime-loaded temporal upscaler
// providers. These only find and validate user-supplied libraries; no vendor
// code or binaries are stored in the repository.

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

#include <rex/cvar.h>
#include <rex/platform.h>
#include <rex/ui/flags.h>

#if REX_PLATFORM_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <unistd.h>
#endif

namespace rex {
namespace ui {
namespace temporal_upscaler_detail {

inline std::string EnvironmentValue(const char* name) {
  const char* value = std::getenv(name);
  return value ? std::string(value) : std::string();
}

inline std::string ExecutableDirectory() {
  namespace fs = std::filesystem;
#if REX_PLATFORM_WIN32
  char path[MAX_PATH];
  DWORD length = GetModuleFileNameA(nullptr, path, MAX_PATH);
  if (!length) {
    return std::string();
  }
  return fs::path(std::string(path, length)).parent_path().string();
#else
  char path[4096];
  ssize_t length = readlink("/proc/self/exe", path, sizeof(path) - 1);
  if (length <= 0) {
    return std::string();
  }
  path[length] = '\0';
  return fs::path(path).parent_path().string();
#endif
}

inline std::string UserUpscalerDirectory() {
  namespace fs = std::filesystem;
#if REX_PLATFORM_WIN32
  const std::string local_app_data = EnvironmentValue("LOCALAPPDATA");
  if (local_app_data.empty()) {
    return std::string();
  }
  return (fs::path(local_app_data) / "rexglue" / "upscalers").string();
#else
  std::string data_home = EnvironmentValue("XDG_DATA_HOME");
  if (data_home.empty()) {
    const std::string home = EnvironmentValue("HOME");
    if (home.empty()) {
      return std::string();
    }
    data_home = (fs::path(home) / ".local" / "share").string();
  }
  return (fs::path(data_home) / "rexglue" / "upscalers").string();
#endif
}

inline std::string ConfiguredUpscalerPath() { return REXCVAR_GET(present_upscaler_path); }

// Directories searched in order. present_upscaler_path may name a file (its
// parent is searched) or a directory (searched first, along with its fsr4/dlss/xess
// provider subdirectories matching tools/setup_upscalers.py).
inline std::vector<std::string> SearchDirectories() {
  namespace fs = std::filesystem;
  std::vector<std::string> directories;
  std::error_code error;

  const auto append_with_provider_subdirs = [&](const std::string& base) {
    if (base.empty()) {
      return;
    }
    directories.emplace_back(base);
    for (const char* sub : {"fsr4", "dlss", "xess"}) {
      const fs::path sub_path = fs::path(base) / sub;
      if (fs::is_directory(sub_path, error)) {
        directories.emplace_back(sub_path.string());
      }
    }
  };

  const std::string configured = ConfiguredUpscalerPath();
  if (!configured.empty()) {
    if (fs::is_directory(configured, error)) {
      append_with_provider_subdirs(configured);
    } else if (fs::is_regular_file(configured, error)) {
      directories.emplace_back(fs::path(configured).parent_path().string());
    } else if (!fs::exists(configured, error)) {
      // Could be a path that does not exist yet or a bare prefix; treat it as
      // a directory so the caller still gets a clear non-found result.
      directories.emplace_back(configured);
    }
  }

  const std::string executable_directory = ExecutableDirectory();
  if (!executable_directory.empty()) {
    directories.emplace_back(executable_directory);
  }
  append_with_provider_subdirs(UserUpscalerDirectory());

  // FSR4_ASSET_DIR is the FidelityFX convention for the signed provider assets.
  const std::string fsr4_asset_dir = EnvironmentValue("FSR4_ASSET_DIR");
  if (!fsr4_asset_dir.empty()) {
    directories.emplace_back(fsr4_asset_dir);
  }

  // De-duplicate while preserving order.
  std::vector<std::string> unique_directories;
  unique_directories.reserve(directories.size());
  for (const std::string& dir : directories) {
    if (std::find(unique_directories.begin(), unique_directories.end(), dir) ==
        unique_directories.end()) {
      unique_directories.push_back(dir);
    }
  }
  return unique_directories;
}

inline bool IsVersionSuffixOf(const std::string& file_name, const std::string& name) {
  if (file_name.size() <= name.size() || file_name.compare(0, name.size(), name) != 0) {
    return false;
  }
  const char next = file_name[name.size()];
  return next == '.' || next == '-' || next == '_';
}

// Finds a library by an exact name first, then by a version suffix (preferring
// the lexicographically highest version) in the searched directories.
inline std::string FindLibrary(const std::vector<std::string>& names) {
  namespace fs = std::filesystem;
  std::error_code error;

  const std::string& configured = ConfiguredUpscalerPath();
  if (!configured.empty() && fs::is_regular_file(configured, error)) {
    const std::string file_name = fs::path(configured).filename().string();
    for (const std::string& name : names) {
      if (file_name == name || IsVersionSuffixOf(file_name, name)) {
        return configured;
      }
    }
  }

  for (const std::string& directory : SearchDirectories()) {
    for (const std::string& name : names) {
      const fs::path exact = fs::path(directory) / name;
      if (fs::is_regular_file(exact, error)) {
        return exact.string();
      }
    }
    // Versioned Linux names: libnvidia-ngx-dlss.so.310.9.16.
    std::vector<std::string> versioned;
    fs::directory_iterator iterator(directory, error);
    if (error) {
      continue;
    }
    for (const fs::directory_entry& entry : iterator) {
      if (!entry.is_regular_file(error)) {
        continue;
      }
      const std::string file_name = entry.path().filename().string();
      for (const std::string& name : names) {
        if (IsVersionSuffixOf(file_name, name)) {
          versioned.emplace_back(entry.path().string());
          break;
        }
      }
    }
    if (!versioned.empty()) {
      std::sort(versioned.begin(), versioned.end());
      return versioned.back();
    }
  }
  return std::string();
}

// Reads exactly count bytes from the current position.
inline bool ReadBytes(std::ifstream& file, void* destination, size_t count) {
  file.read(static_cast<char*>(destination), std::streamsize(count));
  return size_t(file.gcount()) == count;
}

// Cheap preflight for a user-supplied 64-bit ELF shared object or PE32+ DLL.
// Both dlopen and LoadLibrary may mmap the file before returning, so a
// truncated download is rejected here instead of being handed to the loader.
inline bool ValidateBinaryFile(const std::string& path) {
  namespace fs = std::filesystem;
  std::error_code size_error;
  const uintmax_t file_size = fs::file_size(path, size_error);
  if (size_error || file_size < 64) {
    return false;
  }

  std::ifstream file(path, std::ios::binary);
  if (!file) {
    return false;
  }

  unsigned char header[64] = {};
  if (!ReadBytes(file, header, sizeof(header))) {
    return false;
  }

  // ELF.
  if (header[0] == 0x7F && header[1] == 'E' && header[2] == 'L' && header[3] == 'F') {
    if (header[4] != 2 || header[5] != 1) {
      return false;
    }
    uint16_t e_type = 0;
    uint16_t e_machine = 0;
    uint64_t e_phoff = 0;
    uint16_t e_phentsize = 0;
    uint16_t e_phnum = 0;
    std::memcpy(&e_type, header + 16, sizeof(e_type));
    std::memcpy(&e_machine, header + 18, sizeof(e_machine));
    std::memcpy(&e_phoff, header + 32, sizeof(e_phoff));
    std::memcpy(&e_phentsize, header + 54, sizeof(e_phentsize));
    std::memcpy(&e_phnum, header + 56, sizeof(e_phnum));
    if (e_type != 3 /* ET_DYN */ || e_phentsize < 56 || !e_phnum || e_phoff >= file_size) {
      return false;
    }
    if (e_machine != 62 /* x86-64 */ && e_machine != 183 /* AArch64 */) {
      return false;
    }
    bool has_loadable_segment = false;
    for (uint16_t i = 0; i < e_phnum; ++i) {
      const uint64_t offset = e_phoff + uint64_t(i) * e_phentsize;
      if (offset + e_phentsize > file_size) {
        return false;
      }
      file.seekg(std::streamoff(offset));
      unsigned char program_header[56] = {};
      if (!ReadBytes(file, program_header, sizeof(program_header))) {
        return false;
      }
      uint32_t p_type = 0;
      uint64_t p_offset = 0;
      uint64_t p_filesz = 0;
      std::memcpy(&p_type, program_header + 0, sizeof(p_type));
      std::memcpy(&p_offset, program_header + 8, sizeof(p_offset));
      std::memcpy(&p_filesz, program_header + 32, sizeof(p_filesz));
      if (p_type != 1 /* PT_LOAD */) {
        continue;
      }
      if (p_filesz && p_offset <= file_size && p_filesz <= file_size - p_offset) {
        has_loadable_segment = true;
      } else {
        return false;
      }
    }
    return has_loadable_segment;
  }

  // PE (MZ / PE\0\0, PE32+).
  if (header[0] == 'M' && header[1] == 'Z') {
    int32_t pe_offset = 0;
    std::memcpy(&pe_offset, header + 0x3C, sizeof(pe_offset));
    if (pe_offset < 0 || uintmax_t(pe_offset) + 24 > file_size) {
      return false;
    }
    file.seekg(pe_offset);
    unsigned char pe_header[24] = {};
    if (!ReadBytes(file, pe_header, sizeof(pe_header))) {
      return false;
    }
    if (pe_header[0] != 'P' || pe_header[1] != 'E' || pe_header[2] != 0 || pe_header[3] != 0) {
      return false;
    }
    uint16_t machine = 0;
    uint16_t optional_header_size = 0;
    std::memcpy(&machine, pe_header + 4, sizeof(machine));
    std::memcpy(&optional_header_size, pe_header + 20, sizeof(optional_header_size));
    if (machine != 0x8664 /* AMD64 */ && machine != 0xAA64 /* ARM64 */) {
      return false;
    }
    if (optional_header_size < 2) {
      return false;
    }
    file.seekg(pe_offset + 24);
    unsigned char optional_magic[2] = {};
    if (!ReadBytes(file, optional_magic, sizeof(optional_magic))) {
      return false;
    }
    uint16_t magic = 0;
    std::memcpy(&magic, optional_magic, sizeof(magic));
    return magic == 0x20B /* PE32+ */;
  }

  return false;
}

}  // namespace temporal_upscaler_detail
}  // namespace ui
}  // namespace rex
