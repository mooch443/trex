set(web_output "${CMAKE_BINARY_DIR}/web")
set_target_properties(${TREXA_EXEC_NAME} PROPERTIES RUNTIME_OUTPUT_DIRECTORY "${web_output}")
set(web_sources "${CMAKE_SOURCE_DIR}/web")
set(recordings "${CMAKE_SOURCE_DIR}/../videos")
file(MAKE_DIRECTORY "${web_output}")
set(web_source_revision "${GIT_SHA1}")
if(NOT web_source_revision)
    include(GetGitRevisionDescription)
    get_git_head_revision(web_source_ref web_source_revision)
endif()
set(web_source_url "")
set(web_source_hidden "hidden")
string(LENGTH "${web_source_revision}" web_source_revision_length)
if(web_source_revision_length EQUAL 40 AND web_source_revision MATCHES "^[0-9a-f]+$")
    set(web_source_url "https://github.com/mooch443/trex/tree/${web_source_revision}")
    set(web_source_hidden "")
endif()
if(TREX_WEB_PYTHON_ROOT)
    set(web_workspace "/app")
    set(web_initial_memory 1000MB)
else()
    set(web_workspace "/app-standard")
    set(web_initial_memory 256MB)
endif()
configure_file("${web_sources}/index.html" "${web_output}/index.html" @ONLY)
configure_file("${CMAKE_SOURCE_DIR}/src/commons/examples/test_gui.htaccess" "${web_output}/.htaccess" COPYONLY)
commons_enable_web_content(${TREXA_EXEC_NAME})
target_link_options(${TREXA_EXEC_NAME} PRIVATE -sUSE_GLFW=3 -sFULL_ES3=1
    -sINITIAL_MEMORY=${web_initial_memory} -sPTHREAD_POOL_SIZE=48 -sSTACK_SIZE=2097152 -sASYNCIFY_STACK_SIZE=131072
    "SHELL:--pre-js \"${web_sources}/workspace.js\""
    "SHELL:--pre-js \"${web_sources}/webgl-memory.js\"")
set_property(TARGET ${TREXA_EXEC_NAME} APPEND PROPERTY LINK_DEPENDS
    "${web_sources}/workspace.js" "${web_sources}/webgl-memory.js")

function(trex_preload source destination)
    target_link_options(${TREXA_EXEC_NAME} PRIVATE "SHELL:--preload-file \"${source}@${destination}\"")
    if(IS_DIRECTORY "${source}")
        file(GLOB_RECURSE inputs CONFIGURE_DEPENDS "${source}/*")
    else()
        set(inputs "${source}")
    endif()
    set_property(TARGET ${TREXA_EXEC_NAME} APPEND PROPERTY LINK_DEPENDS ${inputs})
endfunction()

function(trex_web_asset source directory)
    cmake_path(IS_PREFIX recordings "${source}" NORMALIZE from_videos)
    if(CMAKE_HOST_APPLE AND from_videos)
        cmake_parse_arguments(PARSE_ARGV 2 asset "" "RENAME" "")
        if(asset_RENAME)
            set(name "${asset_RENAME}")
        else()
            cmake_path(GET source FILENAME name)
        endif()
        # The regular install records the asset and copies it if a hard link is unavailable.
        install(CODE "
            set(video_dir \"\$ENV{DESTDIR}\${CMAKE_INSTALL_PREFIX}/${directory}\")
            file(MAKE_DIRECTORY \"\${video_dir}\")
            file(CREATE_LINK [==[${source}]==] \"\${video_dir}/${name}\" RESULT link_result)"
            COMPONENT trex-web EXCLUDE_FROM_ALL)
    endif()
    install(FILES "${source}" DESTINATION "${directory}" ${ARGN} COMPONENT trex-web EXCLUDE_FROM_ALL)
endfunction()

foreach(asset fonts html)
    trex_preload("${CMAKE_SOURCE_DIR}/src/${asset}" "/assets/${asset}")
endforeach()
file(GLOB graphics RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/gfx" CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/gfx/*")
foreach(asset IN LISTS graphics)
    if(asset MATCHES "^menu_.*\\.mov$")
        trex_web_asset("${CMAKE_CURRENT_SOURCE_DIR}/gfx/${asset}" assets/gfx)
    elseif(NOT asset MATCHES "^_menu_.*\\.mov$")
        trex_preload("${CMAKE_CURRENT_SOURCE_DIR}/gfx/${asset}" "/assets/gfx/${asset}")
    endif()
endforeach()
trex_preload("${CMAKE_SOURCE_DIR}/default.settings" "/assets/default.settings")
file(GLOB layouts CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_layout.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/interactive_segmentation_prototype/*_layout.json")
foreach(layout IN LISTS layouts)
    get_filename_component(name "${layout}" NAME)
    trex_preload("${layout}" "/assets/${name}")
endforeach()
include("${web_sources}/samples.cmake")
trex_web_asset("${web_sources}/assets.htaccess" assets RENAME .htaccess)

# Streams expose decoded bytes even when the host compresses a response.
install(CODE "
    file(SIZE [==[${web_output}/${TREXA_EXEC_NAME}.wasm]==] web_wasm_bytes)
    file(SIZE [==[${web_output}/${TREXA_EXEC_NAME}.data]==] web_data_bytes)
    set(web_workspace [==[${web_workspace}]==])
    set(web_source_url [==[${web_source_url}]==])
    set(web_source_hidden [==[${web_source_hidden}]==])
    configure_file([==[${web_sources}/index.html]==] [==[${web_output}/index.html]==] @ONLY)"
    COMPONENT trex-web EXCLUDE_FROM_ALL)
set(web_files
    "${web_output}/index.html"
    "${web_output}/.htaccess"
    "${web_output}/${TREXA_EXEC_NAME}.js"
    "${web_output}/${TREXA_EXEC_NAME}.wasm"
    "${web_output}/${TREXA_EXEC_NAME}.data")

if(TREX_WEB_PYTHON_ROOT)
    configure_file("${web_sources}/vi-diagnostics.js" "${web_output}/vi-diagnostics.js" COPYONLY)
    list(APPEND web_files "${web_output}/vi-diagnostics.js")
    set(python_lib "${TREX_WEB_PYTHON_ROOT}/lib/python3.11")
    file(GLOB_RECURSE packages CONFIGURE_DEPENDS "${python_lib}/site-packages/*")
    # Compiling SymPy's deeply nested quintic expressions can exhaust Safari's Wasm stack during import.
    set(quintic_dir "${python_lib}/site-packages/sympy/polys")
    set(quintic_bytecode "${quintic_dir}/__pycache__/polyquinticconst.cpython-311.pyc")
    add_custom_command(OUTPUT "${quintic_bytecode}"
        COMMAND "${Python_EXECUTABLE}" -I -m compileall -q -f --invalidation-mode checked-hash
            -d "/python/lib/python3.11/site-packages/sympy/polys" "${quintic_dir}/polyquinticconst.py"
        DEPENDS "${quintic_dir}/polyquinticconst.py" VERBATIM)
    list(APPEND packages "${quintic_bytecode}")
    list(REMOVE_DUPLICATES packages)
    if(EMSCRIPTEN_STATIC_SITE_PACKAGES)
        include("${web_sources}/StaticSitePackages.cmake")
    else()
        # Generate the loader from the finalized exports, including Asyncify's
        # dynCall wrappers used by pthread entry points and GUI callbacks.
        target_link_options(${TREXA_EXEC_NAME} PRIVATE -sMAIN_MODULE=1 -sEXPORT_ALL=1
            "SHELL:--js-library \"${web_sources}/python-runtime.js\"")
        set_property(TARGET ${TREXA_EXEC_NAME} APPEND PROPERTY LINK_DEPENDS "${web_sources}/python-runtime.js")
        # NumPy and Torch import libc functions that TRex itself never calls.
        target_link_libraries(${TREXA_EXEC_NAME} PRIVATE "-Wl,--whole-archive,-lc-mt,-lc++abi-mt,--no-whole-archive")
        add_custom_command(OUTPUT "${web_output}/python-packages.zip"
            COMMAND "${CMAKE_COMMAND}" -E tar cf "${web_output}/python-packages.tmp.zip" --format=zip site-packages
            COMMAND "${CMAKE_COMMAND}" -E rename "${web_output}/python-packages.tmp.zip" "${web_output}/python-packages.zip"
            WORKING_DIRECTORY "${python_lib}" DEPENDS ${packages} VERBATIM)
        add_custom_target(trex_web_packages DEPENDS "${web_output}/python-packages.zip")
        add_dependencies(${TREXA_EXEC_NAME} trex_web_packages)
        list(APPEND web_files "${web_output}/python-packages.zip")
    endif()
    target_link_options(${TREXA_EXEC_NAME} PRIVATE "SHELL:--exclude-file '*/site-packages'")
    trex_preload("${python_lib}" "/python/lib/python3.11")
    trex_preload("${web_sources}/browser_packages.py" "/assets/browser_packages.py")
    file(GLOB python_scripts CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/python/*.py")
    foreach(script IN LISTS python_scripts)
        get_filename_component(name "${script}" NAME)
        if(NOT name MATCHES "^test_")
            trex_preload("${script}" "/assets/${name}")
        endif()
    endforeach()
endif()

set(TREX_WEB_EM_FLAGS "" CACHE STRING "Additional linker flags for the TRex browser executable")
if(NOT TREX_WEB_EM_FLAGS STREQUAL "")
    # Keep overrides grouped so CMake's de-duplication preserves their position.
    target_link_options(${TREXA_EXEC_NAME} PRIVATE "SHELL:${TREX_WEB_EM_FLAGS}")
endif()
if(TREX_WEB_PYTHON_ROOT AND EMSCRIPTEN_STATIC_SITE_PACKAGES)
    target_link_options(${TREXA_EXEC_NAME} PRIVATE -sMAIN_MODULE=0 -sSIDE_MODULE=0)
endif()

install(FILES ${web_files} DESTINATION . COMPONENT trex-web EXCLUDE_FROM_ALL)
