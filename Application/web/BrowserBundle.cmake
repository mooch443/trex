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
configure_file("${web_sources}/index.html" "${web_output}/index.html" @ONLY)
configure_file("${CMAKE_SOURCE_DIR}/src/commons/examples/test_gui.htaccess" "${web_output}/.htaccess" COPYONLY)
target_link_options(${TREXA_EXEC_NAME} PRIVATE -lidbfs.js -sUSE_GLFW=3 -sFULL_ES3=1
    -sPTHREAD_POOL_SIZE=48 -sSTACK_SIZE=2097152 -sASYNCIFY_STACK_SIZE=131072
    "SHELL:--pre-js \"${web_sources}/workspace.js\"")
set_property(TARGET ${TREXA_EXEC_NAME} APPEND PROPERTY LINK_DEPENDS "${web_sources}/workspace.js")

function(trex_preload source destination)
    target_link_options(${TREXA_EXEC_NAME} PRIVATE "SHELL:--preload-file \"${source}@${destination}\"")
    if(IS_DIRECTORY "${source}")
        file(GLOB_RECURSE inputs CONFIGURE_DEPENDS "${source}/*")
    else()
        set(inputs "${source}")
    endif()
    set_property(TARGET ${TREXA_EXEC_NAME} APPEND PROPERTY LINK_DEPENDS ${inputs})
endfunction()

foreach(asset fonts html)
    trex_preload("${CMAKE_SOURCE_DIR}/src/${asset}" "/assets/${asset}")
endforeach()
trex_preload("${CMAKE_CURRENT_SOURCE_DIR}/gfx" "/assets/gfx")
trex_preload("${CMAKE_SOURCE_DIR}/default.settings" "/assets/default.settings")
file(GLOB layouts CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/*_layout.json"
    "${CMAKE_CURRENT_SOURCE_DIR}/interactive_segmentation_prototype/*_layout.json")
foreach(layout IN LISTS layouts)
    get_filename_component(name "${layout}" NAME)
    trex_preload("${layout}" "/assets/${name}")
endforeach()
include("${web_sources}/samples.cmake")

set(web_files
    "${web_output}/index.html"
    "${web_output}/.htaccess"
    "${web_output}/${TREXA_EXEC_NAME}.js"
    "${web_output}/${TREXA_EXEC_NAME}.wasm"
    "${web_output}/${TREXA_EXEC_NAME}.data")

if(TREX_WEB_PYTHON_ROOT)
    # Generate the loader from the finalized exports, including Asyncify's
    # dynCall wrappers used by pthread entry points and GUI callbacks.
    target_link_options(${TREXA_EXEC_NAME} PRIVATE -sFETCH=1 -sMAIN_MODULE=1 -sEXPORT_ALL=1
        "SHELL:--js-library \"${web_sources}/python-runtime.js\"")
    set_property(TARGET ${TREXA_EXEC_NAME} APPEND PROPERTY LINK_DEPENDS "${web_sources}/python-runtime.js")
    # NumPy and Torch import libc functions that TRex itself never calls.
    target_link_libraries(${TREXA_EXEC_NAME} PRIVATE "-Wl,--whole-archive,-lc-mt,-lc++abi-mt,--no-whole-archive")
    set(python_lib "${TREX_WEB_PYTHON_ROOT}/lib/python3.11")
    file(GLOB_RECURSE packages CONFIGURE_DEPENDS "${python_lib}/site-packages/*")
    add_custom_command(OUTPUT "${web_output}/python-packages.zip"
        COMMAND "${CMAKE_COMMAND}" -E tar cf "${web_output}/python-packages.tmp.zip" --format=zip site-packages
        COMMAND "${CMAKE_COMMAND}" -E rename "${web_output}/python-packages.tmp.zip" "${web_output}/python-packages.zip"
        WORKING_DIRECTORY "${python_lib}" DEPENDS ${packages} VERBATIM)
    add_custom_target(trex_web_packages DEPENDS "${web_output}/python-packages.zip")
    add_dependencies(${TREXA_EXEC_NAME} trex_web_packages)
    list(APPEND web_files "${web_output}/python-packages.zip")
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

install(FILES ${web_files} DESTINATION . COMPONENT trex-web EXCLUDE_FROM_ALL)
