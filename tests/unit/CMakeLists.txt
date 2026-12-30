# Unit Tests for ReXGlue core components

add_executable(unit_tests
    test_memory.cpp
    audio/callback_pace_test.cpp
    audio/ring_repeat_test.cpp
    memory/heap_allocation_test.cpp
    memory/copy_and_swap_test.cpp
    memory/physical_release_race_test.cpp
    memory/physical_alloc_invalidate_test.cpp
    memory/write_allowed_test.cpp
    kernel/object_table_test.cpp
    kernel/noncontroller_test.cpp
    core/cvar_test.cpp
    core/fiber_test.cpp
    core/filesystem_test.cpp
    core/vfs_overwrite_test.cpp
    core/vfs_overlay_test.cpp
    core/hash_test.cpp
    core/log_redact_test.cpp
    core/stream_test.cpp
    core/chrono_test.cpp
    core/wait_multiple_test.cpp
    ppc/context_test.cpp
    ppc/import_function_test.cpp
    ppc/log2_estimate_test.cpp
    ppc/stack_test.cpp
    system/guest_path_test.cpp
    system/guest_priority_test.cpp
    system/mixer_watch_test.cpp
    system/achievement_manager_test.cpp
    system/function_dispatcher_test.cpp
    system/gpu_start_guard_test.cpp
    system/profile_users_test.cpp
    system/content_replace_test.cpp
    input/input_assignment_test.cpp
    input/steam_pairs_test.cpp
    graphics/shader_constant_overrides_test.cpp
    graphics/blend_constant_test.cpp
    graphics/copy_steps_test.cpp
    graphics/edram_layout_test.cpp
    graphics/index_cache_range_test.cpp
    graphics/frame_pacing_test.cpp
    graphics/session_health_test.cpp
    graphics/graphics_adapters_test.cpp
    graphics/native_helpers_test.cpp
    codegen/codegen_writer_test.cpp
    codegen/memory_order_test.cpp
    codegen/output_partition_test.cpp
    codegen/output_stamp_test.cpp
    codegen/gapfill_split_test.cpp
)

# The native renderer's Vulkan format/swizzle/sampler helpers need the Vulkan headers, which exist
# only with REXGLUE_USE_VULKAN (off by default on Windows). The Vulkan-free helpers are tested
# unconditionally in graphics/native_helpers_test.cpp.
if(REXGLUE_USE_VULKAN)
    target_sources(unit_tests PRIVATE
        graphics/native_draw_test.cpp
        graphics/native_pipeline_creation_test.cpp
        graphics/native_pipeline_storage_test.cpp
        graphics/native_texture_patches_test.cpp
        # The pipeline creation queue and job state are pure thread code. The Vulkan call itself
        # only runs through the queue's creator callback.
        ${PROJECT_SOURCE_DIR}/src/graphics/native/pipeline_creation.cpp
        # File handling only.
        ${PROJECT_SOURCE_DIR}/src/graphics/native/pipeline_storage.cpp
        # The CPU side of texture patches.
        ${PROJECT_SOURCE_DIR}/src/graphics/native/texture_patches.cpp
    )
    # renderdoc_app.h, through the Vulkan device header pipeline_creation.cpp includes; not
    # installed on Windows.
    target_include_directories(unit_tests PRIVATE ${PROJECT_SOURCE_DIR}/thirdparty/renderdoc)
endif()

target_sources(unit_tests PRIVATE
    # In the graphics plugins, which the tests don't link; text and numbers only.
    ${PROJECT_SOURCE_DIR}/src/graphics/util/copy_steps.cpp
    ${PROJECT_SOURCE_DIR}/src/rexglue/ui/ui.cpp
    ${PROJECT_SOURCE_DIR}/src/rexglue/ui/progress.cpp
)

target_include_directories(unit_tests PRIVATE
    ${PROJECT_SOURCE_DIR}/include
    ${PROJECT_SOURCE_DIR}/src
    ${CMAKE_CURRENT_SOURCE_DIR}
)

target_link_libraries(unit_tests PRIVATE
    rexcodegen
    rexruntime
    xxHash::xxhash
    Catch2::Catch2WithMain
)

# ReXApp is shipped as source for recomp projects, rather than compiled into
# rexui. Keep its SDK-consumer compilation path covered by the test build.
add_library(rexapp_compile_test OBJECT
    ${PROJECT_SOURCE_DIR}/src/ui/rex_app.cpp
)
target_link_libraries(rexapp_compile_test PRIVATE
    rexruntime
    rexui
    rexinput
    rexaudio
)
add_dependencies(unit_tests rexapp_compile_test)

# Strip Tracy/profiling instrumentation from test targets
target_compile_options(unit_tests PRIVATE
    -UTRACY_ENABLE -UREXGLUE_ENABLE_PROFILING
    -UREXGLUE_ENABLE_PERF_COUNTERS -UREXGLUE_PROFILE_GUEST_FUNCTIONS
)

set_target_properties(unit_tests PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY $<TARGET_FILE_DIR:rexruntime>
)
if(UNIX AND NOT APPLE)
    set_target_properties(unit_tests PROPERTIES
        INSTALL_RPATH "$ORIGIN"
        BUILD_WITH_INSTALL_RPATH ON
    )
endif()

# Discover tests
include(Catch)
catch_discover_tests(unit_tests
    TEST_PREFIX "unit."
    PROPERTIES
        LABELS "unit"
        TIMEOUT 60
)

# The rexgpu-native SPIR-V headers must match their shader sources. Runs only where both
# shader compilers are installed; regenerate with scripts/build_native_shaders.py.
find_program(REXGLUE_GLSLC glslc)
find_program(REXGLUE_GLSLANG_VALIDATOR glslangValidator)
find_package(Python3 COMPONENTS Interpreter QUIET)
if(REXGLUE_GLSLC AND REXGLUE_GLSLANG_VALIDATOR AND Python3_Interpreter_FOUND)
    add_test(NAME unit.native_shaders_up_to_date
        COMMAND ${Python3_EXECUTABLE} -I ${REXGLUE_ROOT}/scripts/build_native_shaders.py
                --check --root ${REXGLUE_ROOT})
    set_tests_properties(unit.native_shaders_up_to_date PROPERTIES LABELS "unit" TIMEOUT 60)
endif()

# rexgpu-native units that need a Vulkan device (NativeTargetCache, ColorImage). The plugin
# hides its symbols, so the units are compiled into their own test executable. A test skips
# when no Vulkan device is available; where Mesa's lavapipe is installed, the tests run on it
# so results do not depend on the host GPU. Built with the plugin (REXGLUE_BUILD_NATIVE_GPU).
if(REXGLUE_BUILD_NATIVE_GPU)
    add_executable(native_vulkan_tests
        graphics/native_vulkan_test.cpp
        ${PROJECT_SOURCE_DIR}/src/graphics/native/color_image.cpp
        ${PROJECT_SOURCE_DIR}/src/graphics/native/pipeline_creation.cpp
        ${PROJECT_SOURCE_DIR}/src/graphics/native/target_cache.cpp
        ${PROJECT_SOURCE_DIR}/src/graphics/pipeline/shader/shader.cpp
    )
    target_include_directories(native_vulkan_tests PRIVATE
        ${PROJECT_SOURCE_DIR}/include
        ${PROJECT_SOURCE_DIR}/src
        ${PROJECT_SOURCE_DIR}/src/graphics/native
        # renderdoc_app.h, through the Vulkan headers of rex/ui; not installed on Windows.
        ${PROJECT_SOURCE_DIR}/thirdparty/renderdoc
        ${CMAKE_CURRENT_SOURCE_DIR}
    )
    target_link_libraries(native_vulkan_tests PRIVATE
        rexruntime
        xxHash::xxhash
        Vulkan::Headers
        glslang::SPIRV
        GPUOpen::VulkanMemoryAllocator
        Catch2::Catch2WithMain
    )
    target_compile_options(native_vulkan_tests PRIVATE
        -UTRACY_ENABLE -UREXGLUE_ENABLE_PROFILING
        -UREXGLUE_ENABLE_PERF_COUNTERS -UREXGLUE_PROFILE_GUEST_FUNCTIONS
    )
    set_target_properties(native_vulkan_tests PROPERTIES
        RUNTIME_OUTPUT_DIRECTORY $<TARGET_FILE_DIR:rexruntime>
    )
    if(UNIX AND NOT APPLE)
        set_target_properties(native_vulkan_tests PROPERTIES
            INSTALL_RPATH "$ORIGIN"
            BUILD_WITH_INSTALL_RPATH ON
        )
    endif()
    set(REXGLUE_NATIVE_VULKAN_TEST_ENV "")
    foreach(lvp_icd /usr/share/vulkan/icd.d/lvp_icd.x86_64.json
                    /usr/share/vulkan/icd.d/lvp_icd.aarch64.json)
        if(EXISTS ${lvp_icd} AND NOT REXGLUE_NATIVE_VULKAN_TEST_ENV)
            set(REXGLUE_NATIVE_VULKAN_TEST_ENV "VK_DRIVER_FILES=${lvp_icd}")
        endif()
    endforeach()
    # Labels: "unit" plus the test tags (gpu, native, vulkan), so `ctest -L vulkan` selects them.
    catch_discover_tests(native_vulkan_tests
        TEST_PREFIX "vulkan."
        ADD_TAGS_AS_LABELS
        PROPERTIES
            LABELS "unit"
            TIMEOUT 120
            ENVIRONMENT "${REXGLUE_NATIVE_VULKAN_TEST_ENV}"
    )
endif()
