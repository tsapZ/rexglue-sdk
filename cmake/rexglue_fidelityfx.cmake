# rexglue_fidelityfx.cmake — Optional AMD FidelityFX integration via FetchContent
#
# Expects REXGLUE_ENABLE_FIDELITYFX to be set before inclusion.
# On success, creates amd_fidelityfx_vk and/or amd_fidelityfx_dx12 targets
# and sets REXGLUE_FIDELITYFX_SOURCE_DIR to the fetched SDK root.

# Changes the Vulkan backend's scratch array-size declarations from 4-byte to 16-byte alignment.
# The pattern has to match exactly the declarations at the pinned FidelityFX commit; a pin update
# that renames or reshapes them would otherwise leave the arrays at 4 bytes, silently regressing
# the fault this patch prevents. Kept outside the enable check so the patch logic can be tested.
function(_rexglue_patch_ffx_vk_scratch_arrays text_var)
    set(_text "${${text_var}}")
    set(_array_pattern "(ArraySize *= FFX_ALIGN_UP\\([^\n]*), sizeof\\(uint32_t\\)\\)")
    string(REGEX MATCHALL "${_array_pattern}" _arrays "${_text}")
    list(LENGTH _arrays _array_count)
    if(NOT _array_count EQUAL 12)
        message(FATAL_ERROR
            "FidelityFX ffx_vk.cpp changed; expected 12 scratch arrays aligned to 4 bytes, "
            "found ${_array_count}; update the scratch alignment patch")
    endif()
    string(REGEX REPLACE "${_array_pattern};" "\\1, 16);" _patched "${_text}")
    set(${text_var} "${_patched}" PARENT_SCOPE)
endfunction()

if(NOT REXGLUE_ENABLE_FIDELITYFX)
    return()
endif()

# ── Dependency validation ────────────────────────────────────────────────
if(NOT WIN32)
    find_package(Vulkan QUIET)
    if(NOT Vulkan_FOUND)
        message(WARNING
            "REXGLUE_ENABLE_FIDELITYFX requires the Vulkan SDK but it was not found.\n"
            "Install the LunarG Vulkan SDK: https://vulkan.lunarg.com/sdk/home\n"
            "Disabling FidelityFX.")
        set(REXGLUE_ENABLE_FIDELITYFX OFF CACHE BOOL "" FORCE)
        return()
    elseif(Vulkan_VERSION VERSION_LESS "1.3.250")
        message(WARNING
            "REXGLUE_ENABLE_FIDELITYFX requires Vulkan SDK >= 1.3.250 "
            "(found ${Vulkan_VERSION}).\n"
            "Update via: https://vulkan.lunarg.com/sdk/home\n"
            "Disabling FidelityFX.")
        set(REXGLUE_ENABLE_FIDELITYFX OFF CACHE BOOL "" FORCE)
        return()
    else()
        find_program(_rexglue_glslc glslc)
        find_program(_rexglue_glslang glslangValidator)
        if(NOT _rexglue_glslc AND NOT _rexglue_glslang)
            message(WARNING
                "REXGLUE_ENABLE_FIDELITYFX requires Vulkan shader tools "
                "(glslc or glslangValidator) but neither was found.\n"
                "Install the full LunarG Vulkan SDK: https://vulkan.lunarg.com/sdk/home\n"
                "Disabling FidelityFX.")
            set(REXGLUE_ENABLE_FIDELITYFX OFF CACHE BOOL "" FORCE)
            unset(_rexglue_glslc CACHE)
            unset(_rexglue_glslang CACHE)
            return()
        endif()
        unset(_rexglue_glslc CACHE)
        unset(_rexglue_glslang CACHE)
    endif()
endif()

# ── Fetch FidelityFX SDK ─────────────────────────────────────────────────
include(FetchContent)
FetchContent_Declare(
    fidelityfx
    # AMD's own repository, v1.1.4. The fork used before (rexglue/FidelityFX-SDK) is no longer on GitHub; its one
    # commit on top ("Linux fix") is cmake/patches/fidelityfx-1.1.4-rexglue.patch, applied below.
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/FidelityFX-SDK.git
    GIT_TAG        c6efa6bf7f2027b3ec94f28578bb5965eabb9e55
    GIT_SHALLOW    OFF
    GIT_CONFIG     core.autocrlf=false
)
FetchContent_GetProperties(fidelityfx)
if(NOT fidelityfx_POPULATED)
    FetchContent_Populate(fidelityfx)
endif()

# Once per download: the marker lies beside the files it changed and goes with them when they are fetched again.
set(_rexglue_ffx_patch "${CMAKE_CURRENT_LIST_DIR}/patches/fidelityfx-1.1.4-rexglue.patch")
set(_rexglue_ffx_patched "${fidelityfx_SOURCE_DIR}/rexglue_patched.txt")
if(NOT EXISTS "${_rexglue_ffx_patched}")
    find_package(Git REQUIRED)
    execute_process(
        COMMAND "${GIT_EXECUTABLE}" apply --whitespace=nowarn "${_rexglue_ffx_patch}"
        WORKING_DIRECTORY "${fidelityfx_SOURCE_DIR}"
        RESULT_VARIABLE _rexglue_ffx_patch_result
        ERROR_VARIABLE _rexglue_ffx_patch_error)
    if(NOT _rexglue_ffx_patch_result EQUAL 0)
        message(FATAL_ERROR "FidelityFX: the patch does not apply: ${_rexglue_ffx_patch_error}")
    endif()
    file(WRITE "${_rexglue_ffx_patched}" "fidelityfx-1.1.4-rexglue.patch\n")
endif()

# Ninja runs custom commands through /bin/sh (often bash on Linux), and bash brace-expands
# the shader compiler's "-DX={0,1}" permutation lists into "-DX=0 -DX=1" (glslang:
# "Macro redefined"). Escape the brace so every POSIX shell passes it through literally.
if(NOT WIN32)
    set(_rexglue_ffx_sc_file
        "${fidelityfx_SOURCE_DIR}/sdk/include/FidelityFX/gpu/CMakeCompileShaders.txt")
    file(READ "${_rexglue_ffx_sc_file}" _rexglue_ffx_sc_text)
    string(FIND "${_rexglue_ffx_sc_text}" "Keep {0,1} permutation lists" _rexglue_ffx_sc_done)
    if(_rexglue_ffx_sc_done EQUAL -1)
        set(_rexglue_ffx_sc_anchor "\t\tset(SC_ARGS \${BASE_ARGS} \${API_BASE_ARGS} \${PERMUTATION_ARGS})\n")
        string(FIND "${_rexglue_ffx_sc_text}" "${_rexglue_ffx_sc_anchor}" _rexglue_ffx_sc_pos)
        if(_rexglue_ffx_sc_pos EQUAL -1)
            message(FATAL_ERROR "FidelityFX shader compile script changed; update the brace-escape patch")
        endif()
        string(REPLACE "${_rexglue_ffx_sc_anchor}"
            "${_rexglue_ffx_sc_anchor}\t\t# Keep {0,1} permutation lists away from shell brace expansion.\n\t\tif (NOT WIN32)\n\t\t\tstring(REPLACE \"{\" \"\\\\{\" SC_ARGS \"\${SC_ARGS}\")\n\t\tendif()\n"
            _rexglue_ffx_sc_text "${_rexglue_ffx_sc_text}")
        file(WRITE "${_rexglue_ffx_sc_file}" "${_rexglue_ffx_sc_text}")
    endif()
endif()

# The Vulkan backend carves its scratch buffer into arrays aligned to only 4 bytes, but clang
# vectorizes stores into them with aligned SSE moves; on Linux/POSIX the resulting fault would be
# swallowed by the runtime's guest-memory signal handler and retried forever. Align the arrays
# (and their start) to 16 bytes.
set(_rexglue_ffx_vk_file "${fidelityfx_SOURCE_DIR}/sdk/src/backends/vk/ffx_vk.cpp")
file(READ "${_rexglue_ffx_vk_file}" _rexglue_ffx_vk_text)
string(FIND "${_rexglue_ffx_vk_text}" "FFX_ALIGN_UP((uintptr_t)(backendContext + 1), 16)"
    _rexglue_ffx_vk_done)
if(_rexglue_ffx_vk_done EQUAL -1)
    set(_rexglue_ffx_vk_start "(uint8_t*)((BackendContext_VK*)(backendContext + 1));")
    set(_rexglue_ffx_vk_size "FFX_ALIGN_UP(sizeof(BackendContext_VK) + extensionPropArraySize")
    string(FIND "${_rexglue_ffx_vk_text}" "${_rexglue_ffx_vk_start}" _rexglue_ffx_vk_pos1)
    string(FIND "${_rexglue_ffx_vk_text}" "${_rexglue_ffx_vk_size}" _rexglue_ffx_vk_pos2)
    if(_rexglue_ffx_vk_pos1 EQUAL -1 OR _rexglue_ffx_vk_pos2 EQUAL -1)
        message(FATAL_ERROR "FidelityFX ffx_vk.cpp changed; update the scratch alignment patch")
    endif()
    _rexglue_patch_ffx_vk_scratch_arrays(_rexglue_ffx_vk_text)
    string(REPLACE "${_rexglue_ffx_vk_start}"
        "(uint8_t*)FFX_ALIGN_UP((uintptr_t)(backendContext + 1), 16);"
        _rexglue_ffx_vk_text "${_rexglue_ffx_vk_text}")
    string(REPLACE "${_rexglue_ffx_vk_size}"
        "FFX_ALIGN_UP(sizeof(BackendContext_VK) + 16 + extensionPropArraySize"
        _rexglue_ffx_vk_text "${_rexglue_ffx_vk_text}")
    file(WRITE "${_rexglue_ffx_vk_file}" "${_rexglue_ffx_vk_text}")
endif()

set(REXGLUE_FIDELITYFX_SOURCE_DIR "${fidelityfx_SOURCE_DIR}" CACHE INTERNAL
    "Root of the fetched FidelityFX SDK source tree")

# ── Backend selection ────────────────────────────────────────────────────
set(REXGLUE_FIDELITYFX_BACKEND "auto" CACHE STRING
    "FidelityFX backend to build (auto, vk, dx12)")
set_property(CACHE REXGLUE_FIDELITYFX_BACKEND PROPERTY STRINGS auto vk dx12)
set(_rexglue_fidelityfx_backend "${REXGLUE_FIDELITYFX_BACKEND}")
string(TOLOWER "${_rexglue_fidelityfx_backend}" _rexglue_fidelityfx_backend)

if(_rexglue_fidelityfx_backend STREQUAL "auto")
    if(WIN32 AND REXGLUE_USE_D3D12)
        set(_rexglue_fidelityfx_backend "dx12")
    elseif(REXGLUE_USE_VULKAN)
        set(_rexglue_fidelityfx_backend "vk")
    elseif(REXGLUE_USE_D3D12)
        set(_rexglue_fidelityfx_backend "dx12")
    endif()
endif()

if(_rexglue_fidelityfx_backend STREQUAL "vk")
    if(NOT REXGLUE_USE_VULKAN)
        message(FATAL_ERROR
            "REXGLUE_FIDELITYFX_BACKEND=vk requires REXGLUE_USE_VULKAN=ON")
    endif()
    set(FFX_API_BACKEND VK_X64 CACHE STRING "" FORCE)
elseif(_rexglue_fidelityfx_backend STREQUAL "dx12")
    if(NOT REXGLUE_USE_D3D12)
        message(FATAL_ERROR
            "REXGLUE_FIDELITYFX_BACKEND=dx12 requires REXGLUE_USE_D3D12=ON")
    endif()
    set(FFX_API_BACKEND DX12_X64 CACHE STRING "" FORCE)
elseif(_rexglue_fidelityfx_backend STREQUAL "")
    message(FATAL_ERROR "FidelityFX requires a supported graphics backend")
else()
    message(FATAL_ERROR
        "Invalid REXGLUE_FIDELITYFX_BACKEND='${REXGLUE_FIDELITYFX_BACKEND}' "
        "(expected auto, vk, or dx12)")
endif()

if(REXGLUE_USE_VULKAN AND REXGLUE_USE_D3D12)
    message(STATUS
        "FidelityFX backend selected for this build: ${_rexglue_fidelityfx_backend}")
endif()

# ── Build FidelityFX ─────────────────────────────────────────────────────
set(FFX_API_ENABLE_FRAMEGEN_PROVIDER OFF CACHE BOOL "" FORCE)
if(WIN32)
    set(FFX_API_AUTO_COMPILE_SHADERS ON CACHE BOOL "" FORCE)
else()
    set(FFX_API_AUTO_COMPILE_SHADERS OFF CACHE BOOL "" FORCE)
endif()
add_subdirectory("${fidelityfx_SOURCE_DIR}/ffx-api" "${fidelityfx_BINARY_DIR}/ffx-api" EXCLUDE_FROM_ALL)

# ffx_api_dll.rc is UTF-16. With a clang toolchain CMake preprocesses resource scripts with
# clang first, which rejects UTF-16 input, so the build fails. The script only adds version info to
# the DLL, so drop it from the FidelityFX targets.
foreach(_rexglue_ffx_target amd_fidelityfx_dx12 amd_fidelityfx_vk)
    if(TARGET ${_rexglue_ffx_target})
        get_target_property(_rexglue_ffx_sources ${_rexglue_ffx_target} SOURCES)
        list(FILTER _rexglue_ffx_sources EXCLUDE REGEX "\\.rc$")
        set_target_properties(${_rexglue_ffx_target} PROPERTIES SOURCES "${_rexglue_ffx_sources}")
    endif()
endforeach()

# FidelityFX's CMakeLists sends its DLL, import library and PDB to <top-level source>/bin: one
# folder for all of a project's build folders. A build with other flags (profile-instrumented) left
# its DLL there, and another build folder's ninja took it as up to date and staged it beside its own
# executable (rexglue_configure_target copies $<TARGET_FILE>), a release build too. They go to the
# build folder's own output folder instead, like the SDK's other libraries. Its per-configuration
# variables are set as well, so the per-configuration properties win; both are overridden here.
if(NOT REXGLUE_OUTPUT_DIR)
    set(REXGLUE_OUTPUT_DIR "${CMAKE_BINARY_DIR}/rexglue-out")
endif()
foreach(_rexglue_ffx_target amd_fidelityfx_dx12 amd_fidelityfx_vk)
    if(TARGET ${_rexglue_ffx_target})
        foreach(_rexglue_ffx_kind RUNTIME LIBRARY ARCHIVE PDB)
            set_target_properties(${_rexglue_ffx_target} PROPERTIES
                ${_rexglue_ffx_kind}_OUTPUT_DIRECTORY "${REXGLUE_OUTPUT_DIR}")
            foreach(_rexglue_ffx_config DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
                set_target_properties(${_rexglue_ffx_target} PROPERTIES
                    ${_rexglue_ffx_kind}_OUTPUT_DIRECTORY_${_rexglue_ffx_config} "${REXGLUE_OUTPUT_DIR}")
            endforeach()
        endforeach()
    endif()
endforeach()

# The upstream FidelityFX targets expose source-tree include paths in
# INTERFACE_INCLUDE_DIRECTORIES, which breaks our install export checks.
# We only link against these targets internally, so no public includes are
# needed on the exported interface.
if(TARGET amd_fidelityfx_vk)
    set_target_properties(amd_fidelityfx_vk PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ""
    )
endif()
if(TARGET amd_fidelityfx_dx12)
    set_target_properties(amd_fidelityfx_dx12 PROPERTIES
        INTERFACE_INCLUDE_DIRECTORIES ""
    )
endif()

# FidelityFX's toolchain.cmake force-sets CMAKE_GENERATOR_PLATFORM (for VS generators).
# With Ninja this variable is invalid and poisons every subsequent try_compile() call.
# Clear it from the cache.
unset(CMAKE_GENERATOR_PLATFORM CACHE)
