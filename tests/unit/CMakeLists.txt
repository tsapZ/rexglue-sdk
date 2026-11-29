# Unit Tests for ReXGlue core components

add_executable(unit_tests
    test_memory.cpp
    memory/heap_allocation_test.cpp
    memory/copy_and_swap_test.cpp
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
    ppc/import_function_test.cpp
    ppc/stack_test.cpp
    system/guest_path_test.cpp
    system/achievement_manager_test.cpp
    system/function_dispatcher_test.cpp
    input/input_assignment_test.cpp
    graphics/shader_constant_overrides_test.cpp
    graphics/edram_layout_test.cpp
    graphics/native_draw_test.cpp
    codegen/codegen_writer_test.cpp
    codegen/output_partition_test.cpp
    codegen/output_stamp_test.cpp
    codegen/gapfill_split_test.cpp
)

target_sources(unit_tests PRIVATE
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
