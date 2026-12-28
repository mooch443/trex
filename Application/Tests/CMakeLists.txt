if(TREX_WITH_BENCHMARKS)
add_executable(benchmark_find_splitting_point
    ../../tools/benchmark_find_splitting_point.cpp
    ../../tools/benchmark_find_splitting_point_local.cpp
)
target_link_libraries(benchmark_find_splitting_point PRIVATE commons)
target_compile_definitions(benchmark_find_splitting_point PRIVATE
    TREX_BENCHMARK_FONT="${CMAKE_CURRENT_SOURCE_DIR}/../src/fonts/Quicksand.ttf"
)
set_target_properties(benchmark_find_splitting_point PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION FALSE
    RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/benchmarks"
    RUNTIME_OUTPUT_DIRECTORY_RELEASE "${CMAKE_BINARY_DIR}/benchmarks"
    XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES"
)
if(MSVC)
    target_compile_options(benchmark_find_splitting_point PRIVATE /GL-)
else()
    target_compile_options(benchmark_find_splitting_point PRIVATE -fno-lto)
endif()

add_executable(bench_dyngui_parser bench_dyngui_parser.cpp
    parser_benchmark/head.cpp parser_benchmark/older.cpp
    parser_benchmark/StringDecoding.cpp parser_benchmark/previous_string_decoding.cpp
    "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(bench_dyngui_parser PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")
target_include_directories(bench_dyngui_parser PRIVATE ../src/tracker ../src/ProcessedVideo)
target_link_libraries(bench_dyngui_parser PUBLIC
        commons
        pv)
set_target_properties(bench_dyngui_parser PROPERTIES
    XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES"
    INTERPROCEDURAL_OPTIMIZATION FALSE
)
if(MSVC)
    target_compile_options(bench_dyngui_parser PRIVATE /GL-)
else()
    target_compile_options(bench_dyngui_parser PRIVATE -fno-lto)
endif()

if(APPLE AND CMAKE_GENERATOR STREQUAL "Xcode")
    # Profiling needs symbols from the production parser/decoder libraries as well as the harness.
    foreach(_trex_parser_profile_target bench_dyngui_parser commons commons_gui commons_misc)
        if(TARGET ${_trex_parser_profile_target})
            get_target_property(_trex_parser_profile_type ${_trex_parser_profile_target} TYPE)
            if(NOT _trex_parser_profile_type STREQUAL "INTERFACE_LIBRARY")
                target_compile_options(${_trex_parser_profile_target} PRIVATE "$<$<NOT:$<CONFIG:Release>>:-g>")
                set_target_properties(${_trex_parser_profile_target} PROPERTIES
                    XCODE_ATTRIBUTE_GCC_GENERATE_DEBUGGING_SYMBOLS "$<IF:$<CONFIG:Release>,NO,YES>"
                    XCODE_ATTRIBUTE_DEBUG_INFORMATION_FORMAT "$<$<NOT:$<CONFIG:Release>>:dwarf-with-dsym>"
                )
            endif()
        endif()
    endforeach()
endif()

set(_trex_benchmark_python "${PYTHON_EXECUTABLE}")
if(NOT _trex_benchmark_python)
    find_package(Python3 REQUIRED COMPONENTS Interpreter)
    set(_trex_benchmark_python "${Python3_EXECUTABLE}")
endif()
add_custom_target(run_bench_dyngui_parser
    COMMAND "${_trex_benchmark_python}" "${CMAKE_CURRENT_SOURCE_DIR}/../../tools/run_dyngui_parser_benchmark.py"
        --executable "$<TARGET_FILE:bench_dyngui_parser>"
        --configuration "$<CONFIG>"
        --output-dir "${CMAKE_BINARY_DIR}/benchmarks/dyngui_parser/$<CONFIG>"
    DEPENDS bench_dyngui_parser
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}/.."
    COMMENT "Running DynamicGUI parser and string-decoder benchmarks and saving plots"
    USES_TERMINAL
    VERBATIM
)
endif()

option(TREX_TEST_TORCH_CHECKPOINT "Build and install embedded PyTorch checkpoint probes" OFF)
if(TREX_TEST_TORCH_CHECKPOINT)
    if(NOT UNIX OR NOT TARGET pybind11::embed)
        message(FATAL_ERROR "The Torch checkpoint probe requires macOS or Linux with Python support.")
    endif()
    add_subdirectory(torch_checkpoint)
endif()

if(TREX_WITH_TESTS)

FetchContent_Declare(
  googletest
  DOWNLOAD_EXTRACT_TIMESTAMP true
  GIT_REPOSITORY https://github.com/google/googletest
  GIT_TAG v1.18.0
  GIT_SHALLOW TRUE
  GIT_PROGRESS TRUE
)
# For Windows: Prevent overriding the parent project's compiler/linker settings
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

##############
# Unit Tests
##############
include_directories(../src/tracker)
include_directories(../src/ProcessedVideo)

if(APPLE AND NOT COMMONS_FOR_JS)
    # Requires a sleeping display at startup, so this is a manual regression target.
    add_executable(test_glfw_monitor_recovery EXCLUDE_FROM_ALL test_glfw_monitor_recovery.c)
    target_link_libraries(test_glfw_monitor_recovery PRIVATE Commons::GLFW)
endif()

add_executable(test_matching test_matching.cpp test_individual.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_matching PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_commandline test_commandline.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_commandline PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_strings test_strings.cpp test_string_patterns.cpp test_string_escaping.cpp test_sprite_map.cpp test_pv_metadata.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_strings PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

if(WIN32)
  target_compile_options(test_commandline PRIVATE /bigobj)
  target_compile_options(test_strings PRIVATE /bigobj)
endif()

add_executable(test_pixels test_pixels.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_pixels PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_preview_images test_preview_images.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)

add_executable(test_patharray test_patharray.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_patharray PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_optionslist test_optionslist.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_optionslist PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_output_library test_output_library.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_output_library PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_dyngui test_dyngui.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_dyngui PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_gui_scroll test_gui_scroll.cpp test_keyboard.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_gui_scroll PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_animated_background test_animated_background.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_animated_background PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_frame_tags test_frame_tags.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_frame_tags PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_bdx_ignore_list test_bdx_ignore_list.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)

add_executable(test_outlines test_outlines.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_outlines PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_threadpool test_threadpool.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_threadpool PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_tiling test_tiling.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_tiling PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_segmenter test_segmenter.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_segmenter PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_detection_pipeline_failures test_detection_pipeline_failures.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_detection_pipeline_failures PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_tracking_export_e2e test_tracking_export_e2e.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_tracking_export_e2e PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_tracking_filename_resolution test_tracking_filename_resolution.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_tracking_filename_resolution PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_dispatcher test_dispatcher.cpp test_scene.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_dispatcher PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_sam3promptpayload test_sam3promptpayload.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_sam3promptpayload PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

add_executable(test_detect_annotation_io test_detect_annotation_io.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_detect_annotation_io PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")

if(NOT TREX_CONDA_PACKAGE_INSTALL)
    add_executable(test_detection_ml_failures test_detection_ml_failures.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
    target_compile_definitions(test_detection_ml_failures PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")
    if(TARGET trex_check_python)
        target_compile_definitions(test_detection_ml_failures PRIVATE TREX_TEST_PYTHON_PROBE_DIR="$<TARGET_FILE_DIR:trex_check_python>")
        add_dependencies(test_detection_ml_failures trex_check_python)
    endif()

    add_executable(test_headless_convert_exit test_headless_convert_exit.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
    if(APPLE)
        set(TREX_TEST_APP_TARGET TRex)
    else()
        set(TREX_TEST_APP_TARGET trex)
    endif()
    target_compile_definitions(test_headless_convert_exit PRIVATE
        -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}"
        -DTREX_TEST_EXECUTABLE="$<TARGET_FILE:${TREX_TEST_APP_TARGET}>"
        -DTREX_PVINFO_EXECUTABLE="$<TARGET_FILE:pvinfo>"
        -DTREX_PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE}"
    )
    add_dependencies(test_headless_convert_exit ${TREX_TEST_APP_TARGET} pvinfo)

    add_executable(test_trex_detection_model_python test_trex_detection_model_python.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
    target_compile_definitions(test_trex_detection_model_python PRIVATE
        -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}"
        -DTREX_PYTHON_EXECUTABLE="${PYTHON_EXECUTABLE}"
        -DTREX_DETECTION_MODEL_TEST_DIR="${CMAKE_SOURCE_DIR}/src/tracker/python"
    )

    add_executable(test_sam3interactivesession test_sam3interactivesession.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
    target_compile_definitions(test_sam3interactivesession PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")
endif()

if(COMMONS_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
add_custom_target(commons_module_surface_check
    COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_commons_module_surface.py" --check
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Checking checked-in commons module inventory and smoke surface."
)
add_executable(test_commons_modules test_commons_modules.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_commons_modules PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(test_commons_modules PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED YES
        CXX_SCAN_FOR_MODULES ON
)
add_dependencies(test_commons_modules commons_module_surface_check)
endif()

if(TREX_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
add_custom_target(tracker_module_surface_check
    COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_tracker_module_surface.py" --check
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Checking checked-in tracker module inventory and smoke surface."
)
add_executable(test_trex_modules test_trex_modules.cpp test_main.cpp "${CMAKE_BINARY_DIR}/src/GitSHA1.cpp" ../src/GitSHA1.h)
target_compile_definitions(test_trex_modules PRIVATE -DTREX_TEST_FOLDER="${CMAKE_CURRENT_SOURCE_DIR}")
set_target_properties(test_trex_modules PROPERTIES
        CXX_STANDARD 23
        CXX_STANDARD_REQUIRED YES
        CXX_SCAN_FOR_MODULES ON
)
add_dependencies(test_trex_modules tracker_module_surface_check)
endif()

# Compile Release tests at O1 without debug symbols. Keep other configurations unoptimized with symbols.
set(TARGETS 
    test_matching 
    test_commandline 
    test_strings 
    test_pixels 
    test_preview_images
    test_patharray 
    test_optionslist
    test_output_library
    test_dyngui 
    test_gui_scroll
    test_animated_background
    test_frame_tags
    test_bdx_ignore_list
    test_outlines 
    test_threadpool 
    test_tiling 
    test_segmenter
    test_detection_pipeline_failures
    test_tracking_export_e2e
    test_tracking_filename_resolution
    test_dispatcher
    test_sam3promptpayload
    test_detect_annotation_io
)
if(NOT TREX_CONDA_PACKAGE_INSTALL)
    list(APPEND TARGETS test_detection_ml_failures)
    list(APPEND TARGETS test_headless_convert_exit)
    list(APPEND TARGETS test_trex_detection_model_python)
    list(APPEND TARGETS test_sam3interactivesession)
endif()
if(COMMONS_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
    list(APPEND TARGETS test_commons_modules)
endif()
if(TREX_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
        list(APPEND TARGETS test_trex_modules)
endif()
if(WIN32)
        foreach(target ${TARGETS})
                target_compile_options(${target} PRIVATE /W4 /EHsc "$<IF:$<CONFIG:Release>,/O1,/Zi;/Od>")
        endforeach()
else()
        foreach(target ${TARGETS})
                target_compile_options(${target} PRIVATE -Wall -Wextra -pedantic "$<IF:$<CONFIG:Release>,-O1,-g;-O0>")
        endforeach()
endif()

if(WIN32)
target_compile_options(test_matching PRIVATE /bigobj)
target_compile_options(test_tracking_export_e2e PRIVATE /bigobj)
target_compile_options(test_tracking_filename_resolution PRIVATE /bigobj)
endif()

function(trex_enable_python_delayload target)
    if(WIN32)
        target_link_libraries(${target} PRIVATE delayimp)
        target_link_options(${target} PRIVATE
            "/DELAYLOAD:trex_python.dll"
            "/DELAYLOAD:trex_python-d.dll"
        )
    endif()
endfunction()

# Standard linking to gtest stuff.
target_link_libraries(test_matching PUBLIC gtest)
target_link_libraries(test_commandline PUBLIC gtest)
target_link_libraries(test_strings PUBLIC gtest)
target_link_libraries(test_pixels PUBLIC gtest)
target_link_libraries(test_preview_images PUBLIC gtest tracker_gui tracker_misc commons pv)
trex_link_static_python_impl(test_preview_images)
target_link_libraries(test_patharray PUBLIC gtest gmock)
target_link_libraries(test_optionslist PUBLIC gtest)
target_link_libraries(test_output_library PUBLIC gtest)
target_link_libraries(test_dyngui PUBLIC gtest gmock)
target_link_libraries(test_gui_scroll PUBLIC gtest)
target_link_libraries(test_animated_background PUBLIC gtest)
target_link_libraries(test_frame_tags PUBLIC gtest)
target_link_libraries(test_bdx_ignore_list PUBLIC gtest)
target_link_libraries(test_outlines PUBLIC gtest gmock)
target_link_libraries(test_threadpool PUBLIC gtest)
target_link_libraries(test_tiling PUBLIC gtest gmock)
target_link_libraries(test_segmenter PUBLIC gtest)
target_link_libraries(test_detection_pipeline_failures PUBLIC gtest)
target_link_libraries(test_tracking_export_e2e PUBLIC gtest)
target_link_libraries(test_tracking_filename_resolution PUBLIC gtest)
target_link_libraries(test_dispatcher PUBLIC gtest)
target_link_libraries(test_sam3promptpayload PUBLIC gtest)
target_link_libraries(test_detect_annotation_io PUBLIC gtest)
if(NOT TREX_CONDA_PACKAGE_INSTALL)
    target_link_libraries(test_detection_ml_failures PUBLIC gtest)
    target_link_libraries(test_headless_convert_exit PUBLIC gtest)
    target_link_libraries(test_trex_detection_model_python PUBLIC gtest)
    target_link_libraries(test_sam3interactivesession PUBLIC gtest gmock)
endif()

if(WIN32)
    target_compile_options(test_dyngui PRIVATE /bigobj)
endif()

# Extra linking for the project.
target_link_libraries(test_matching PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    framegrabber_misc
    pv
    commons
)
trex_link_static_python_impl(test_matching)

target_link_libraries(test_commandline PUBLIC commons)

target_link_libraries(test_outlines PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    framegrabber_misc
    pv
    commons
)

# Extra linking for the project.
target_link_libraries(test_strings PUBLIC
        trex_core
        commons
        pv)

target_link_libraries(test_pixels PUBLIC
        tracker_tracking
        tracker_misc
        commons
        pv)
trex_link_static_python_impl(test_pixels)

target_link_libraries(test_patharray PUBLIC
        commons
        pv)

target_link_libraries(test_optionslist PUBLIC
        commons)

target_link_libraries(test_output_library PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    framegrabber_misc
    pv
    commons
)
trex_link_static_python_impl(test_output_library)

target_link_libraries(test_dyngui PUBLIC
        commons
        pv)

target_link_libraries(test_gui_scroll PUBLIC
        commons
        pv)

target_link_libraries(test_animated_background PUBLIC
        tracker_gui
        tracker_misc
        pv
        commons)

target_link_libraries(test_frame_tags PUBLIC trex_core)
target_link_libraries(test_bdx_ignore_list PUBLIC trex_core)

target_link_libraries(test_threadpool PUBLIC
        commons
        pv)

target_link_libraries(test_tiling PUBLIC
        tracker_gui
        tracker_ml
        tracker_tracking
        tracker_misc
        commons
        pv)
trex_link_static_python_impl(test_tiling)

target_link_libraries(test_segmenter PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    framegrabber_misc
    pv
    commons
)
trex_link_static_python_impl(test_segmenter)

target_link_libraries(test_detection_pipeline_failures PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    framegrabber_misc
    pv
    commons
)
trex_link_static_python_impl(test_detection_pipeline_failures)

target_link_libraries(test_tracking_export_e2e PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    framegrabber_misc
    pv
    commons
)
trex_link_static_python_impl(test_tracking_export_e2e)

target_link_libraries(test_tracking_filename_resolution PUBLIC
    tracker_gui
    tracker_tracking
    tracker_misc
    pv
    commons
)
trex_link_static_python_impl(test_tracking_filename_resolution)

target_link_libraries(test_dispatcher PUBLIC
    tracker_gui
    tracker_misc
    pv
    commons
)

target_link_libraries(test_sam3promptpayload PUBLIC
    tracker_tracking
    tracker_ml
    tracker_gui
    tracker_misc
    trex_python_staging
    pv
    commons
)
trex_link_static_python_impl(test_sam3promptpayload)

target_link_libraries(test_detect_annotation_io PUBLIC
    trex_tracking
    commons
    pv
)

if(NOT TREX_CONDA_PACKAGE_INSTALL)
    target_link_libraries(test_detection_ml_failures PUBLIC
        tracker_tracking
        tracker_ml
        tracker_gui
        tracker_misc
        framegrabber_misc
        pv
        commons
    )
    trex_link_static_python_impl(test_detection_ml_failures)

    target_link_libraries(test_headless_convert_exit PUBLIC
        tracker_tracking
        tracker_ml
        tracker_gui
        tracker_misc
        framegrabber_misc
        pv
        commons
    )
    trex_link_static_python_impl(test_headless_convert_exit)

    target_link_libraries(test_trex_detection_model_python PUBLIC
        commons
    )

    target_link_libraries(test_sam3interactivesession PUBLIC
        tracker_tracking
        tracker_ml
        tracker_gui
        tracker_misc
        pv
        commons
    )
    trex_link_static_python_impl(test_sam3interactivesession)
endif()

if(COMMONS_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
target_link_libraries(test_commons_modules PUBLIC
    gtest
    commons
)
endif()

if(TREX_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
target_link_libraries(test_trex_modules PUBLIC
        gtest
        trex_ui
        trex_ml
        trex_tracking
        trex_data
        trex_core
        commons
)
endif()

set_target_properties(test_matching PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_commandline PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_strings PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_pixels PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_preview_images PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_patharray PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_dyngui PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_gui_scroll PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_animated_background PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_outlines PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_threadpool PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_tiling PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_segmenter PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_output_library PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_detection_pipeline_failures PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_tracking_export_e2e PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_tracking_filename_resolution PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_dispatcher PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_sam3promptpayload PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
set_target_properties(test_detect_annotation_io PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
if(NOT TREX_CONDA_PACKAGE_INSTALL)
    set_target_properties(test_detection_ml_failures PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
    set_target_properties(test_headless_convert_exit PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
    set_target_properties(test_trex_detection_model_python PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
    set_target_properties(test_sam3interactivesession PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
endif()
if(COMMONS_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
set_target_properties(test_commons_modules PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
endif()
if(TREX_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
set_target_properties(test_trex_modules PROPERTIES XCODE_ATTRIBUTE_ONLY_ACTIVE_ARCH "YES")
endif()

#if(WIN32)
  #target_compile_options(bench_dyngui_parser PRIVATE /O2)
#else()
  #target_compile_options(bench_dyngui_parser PRIVATE -O3)
#endif()
#target_compile_definitions(bench_dyngui_parser PRIVATE NDEBUG)

# This is so you can do 'make test' to see all your tests run, instead of
# manually running the executable runUnitTests to see those specific tests.
function(trex_prepend_test_path test_name target_name)
    if(WIN32 AND TARGET ${target_name})
        if(CMAKE_VERSION VERSION_GREATER_EQUAL "3.22")
            set_tests_properties(${test_name} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:$<TARGET_FILE_DIR:${target_name}>"
            )
        else()
            set_tests_properties(${test_name} PROPERTIES
                WORKING_DIRECTORY "$<TARGET_FILE_DIR:${target_name}>"
            )
        endif()
    endif()
endfunction()

add_test(NAME test-matching COMMAND test_matching)
add_test(NAME test-commandline COMMAND test_commandline)
add_test(NAME test-strings COMMAND test_strings)
add_test(NAME test-pixels COMMAND test_pixels)
trex_prepend_test_path(test-pixels trex_check_python)
add_test(NAME test-preview-images COMMAND test_preview_images)
trex_prepend_test_path(test-preview-images trex_check_python)
add_test(NAME test-patharray COMMAND test_patharray)
add_test(NAME test-output-library COMMAND test_output_library)
trex_prepend_test_path(test-output-library trex_check_python)
add_test(NAME test-dyngui COMMAND test_dyngui)
add_test(NAME test-gui-scroll COMMAND test_gui_scroll)
add_test(NAME test-animated-background COMMAND test_animated_background)
add_test(NAME test-frame-tags COMMAND test_frame_tags)
add_test(NAME test-bdx-ignore-list COMMAND test_bdx_ignore_list)
add_test(NAME test-outlines COMMAND test_outlines)
add_test(NAME test-threadpool COMMAND test_threadpool)
add_test(NAME test-tiling COMMAND test_tiling)
add_test(NAME test-segmenter COMMAND test_segmenter)
trex_prepend_test_path(test-segmenter trex_check_python)
set_tests_properties(test-segmenter PROPERTIES TIMEOUT 300)
add_test(NAME test-detection-pipeline-failures COMMAND test_detection_pipeline_failures
    "--gtest_filter=-WorkProgressShutdown.*")
trex_prepend_test_path(test-detection-pipeline-failures trex_check_python)
set_tests_properties(test-detection-pipeline-failures PROPERTIES TIMEOUT 300)
# Each case starts with a fresh worker and shutdown state.
foreach(shutdown_case IN ITEMS
    RejectsFirstSubmissionAfterShutdown
    StopsIdleWorkerAndRejectsWork
    DrainsRunningAndQueuedWork
    RejectsSubmissionThatReachesQueueAfterShutdown
    ConcurrentStartupAndShutdownComplete
    OrdinaryStopStillAllowsRestart
    ClearingShutdownAllowsRestart)
    set(test_name "test-work-progress-shutdown-${shutdown_case}")
    add_test(NAME ${test_name} COMMAND test_detection_pipeline_failures
        "--gtest_filter=WorkProgressShutdown.${shutdown_case}")
    trex_prepend_test_path(${test_name} trex_check_python)
    set_tests_properties(${test_name} PROPERTIES TIMEOUT 90)
endforeach()
add_test(NAME test-tracking-export-e2e COMMAND test_tracking_export_e2e)
trex_prepend_test_path(test-tracking-export-e2e trex_check_python)
set_tests_properties(test-tracking-export-e2e PROPERTIES TIMEOUT 600)
add_test(NAME test-tracking-filename-resolution COMMAND test_tracking_filename_resolution
    "--gtest_filter=-PathTable/*:OutputSettingsDelta/*:OutputSettingsRoundTripTest.*")
trex_prepend_test_path(test-tracking-filename-resolution trex_check_python)
add_test(NAME test-path-resolution-rules COMMAND test_tracking_filename_resolution
    "--gtest_filter=PathTable/*")
add_test(NAME test-output-settings-delta COMMAND test_tracking_filename_resolution
    "--gtest_filter=OutputSettingsDelta/*")
set_tests_properties(test-output-settings-delta PROPERTIES DEPENDS test-path-resolution-rules)
add_test(NAME test-output-settings-round-trip COMMAND test_tracking_filename_resolution
    "--gtest_filter=OutputSettingsRoundTripTest.*")
set_tests_properties(test-output-settings-round-trip PROPERTIES DEPENDS test-output-settings-delta)
add_test(NAME test-pvinfo-blob-detail-quiet
    COMMAND ${CMAKE_COMMAND}
        "-DPVINFO_EXECUTABLE=$<TARGET_FILE:pvinfo>"
        "-DPVINFO_INPUT=${CMAKE_SOURCE_DIR}/../videos/test.pv"
        "-DPVINFO_OPTION=-blob_detail"
        "-DEXPECTED_OUTPUT=bytes .* of blob data"
        "-DUNEXPECTED_OUTPUT=Finding blobs"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_pvinfo_report.cmake"
)
set_tests_properties(test-pvinfo-blob-detail-quiet PROPERTIES TIMEOUT 180)
add_test(NAME test-pvinfo-ffmpeg-support-quiet
    COMMAND ${CMAKE_COMMAND}
        "-DPVINFO_EXECUTABLE=$<TARGET_FILE:pvinfo>"
        "-DPVINFO_OPTION=-opencv_ffmpeg_support"
        "-DEXPECTED_OUTPUT=FFMPEG support"
        "-DUNEXPECTED_OUTPUT=General configuration for OpenCV"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_pvinfo_report.cmake"
)
add_test(NAME test-pvinfo-opencl-support-quiet
    COMMAND ${CMAKE_COMMAND}
        "-DPVINFO_EXECUTABLE=$<TARGET_FILE:pvinfo>"
        "-DPVINFO_OPTION=-opencv_opencl_support"
        "-DEXPECTED_OUTPUT=OpenCL support"
        "-DUNEXPECTED_OUTPUT=General configuration for OpenCV"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/check_pvinfo_report.cmake"
)
add_test(NAME test-dispatcher COMMAND test_dispatcher)
if(TREX_BUILD_TOOLS)
    add_test(NAME test-settings-docs-startup COMMAND settings_docs)
    add_test(NAME test-term-metrics-startup COMMAND term_metrics
        --input "${CMAKE_CURRENT_SOURCE_DIR}/../src/tools/corpus.txt" --top 1)
endif()
add_test(NAME test-sam3promptpayload COMMAND test_sam3promptpayload)
add_test(NAME test-detect-annotation-io COMMAND test_detect_annotation_io)
if(NOT TREX_CONDA_PACKAGE_INSTALL)
    if(APPLE)
        add_test(NAME test-trex-launcher
            COMMAND "${PYTHON_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/test_trex_launcher.py"
                $<TARGET_FILE:trex_starter>
        )
        set_tests_properties(test-trex-launcher PROPERTIES TIMEOUT 60)
    endif()
    add_test(NAME test-detection-ml-failures COMMAND test_detection_ml_failures)
    trex_prepend_test_path(test-detection-ml-failures trex_check_python)
    set_tests_properties(test-detection-ml-failures PROPERTIES TIMEOUT 300)
    add_test(NAME test-headless-convert-exit COMMAND test_headless_convert_exit)
    trex_prepend_test_path(test-headless-convert-exit trex_check_python)
    set_tests_properties(test-headless-convert-exit PROPERTIES TIMEOUT 600)
    add_test(NAME test-trex-detection-model-python COMMAND test_trex_detection_model_python)
    add_test(NAME test-sam3interactivesession COMMAND test_sam3interactivesession)
    trex_prepend_test_path(test-sam3interactivesession trex_check_python)
endif()
if(COMMONS_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
    add_test(NAME test-commons-modules COMMAND test_commons_modules)
endif()
if(TREX_ENABLE_MODULES AND NOT CMAKE_VERSION VERSION_LESS "3.28.0")
    add_test(NAME test-trex-modules COMMAND test_trex_modules)
endif()

# Executables invoked directly by add_test must exist before CTest starts.
set(TEST_RUNTIME_TARGETS
    pvinfo
)
if(TREX_BUILD_TOOLS)
    list(APPEND TEST_RUNTIME_TARGETS settings_docs term_metrics)
endif()
if(APPLE AND NOT TREX_CONDA_PACKAGE_INSTALL)
    list(APPEND TEST_RUNTIME_TARGETS trex_starter)
endif()

foreach(probe_target test_torch_checkpoint test_torch_checkpoint_shared)
    if(TARGET ${probe_target})
        list(APPEND TEST_RUNTIME_TARGETS ${probe_target})
    endif()
endforeach()

# Add a custom target to build and run all tests
add_custom_target(runAllTests
        COMMAND ${CMAKE_CTEST_COMMAND} -C $<CONFIG> "$<IF:$<CONFIG:Release>,--verbose,--output-on-failure>"
        DEPENDS ${TARGETS}
)
add_dependencies(runAllTests ${TEST_RUNTIME_TARGETS})

endif()
