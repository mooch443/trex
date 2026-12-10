# Reuse the wasm32 objects and archives from the pinned browser dependency builds.
get_filename_component(python_work "${TREX_WEB_PYTHON_ROOT}/../.." ABSOLUTE)
find_program(trex_wasm_ld wasm-ld HINTS "${EMSCRIPTEN_ROOT_PATH}/../bin" NO_DEFAULT_PATH REQUIRED)
find_program(trex_package_python python3 REQUIRED)
set(static_helper "${web_sources}/static-site-packages.py")
set(static_output "${CMAKE_CURRENT_BINARY_DIR}/static-site-packages")
file(MAKE_DIRECTORY "${static_output}")
set(extension_suffix ".cpython-311-wasm32-emscripten.so")

set(numpy_build "${python_work}/numpy-build")
set(numpy_core "${numpy_build}/numpy/core")
set(numpy_math "${numpy_core}/libnpymath.a")
set(numpy_random "${numpy_build}/numpy/random/libnpyrandom.a")
file(GLOB_RECURSE numpy_extensions RELATIVE "${python_lib}/site-packages" CONFIGURE_DEPENDS
    "${python_lib}/site-packages/numpy/*${extension_suffix}")
if(NOT "numpy/core/_multiarray_umath${extension_suffix}" IN_LIST numpy_extensions)
    message(FATAL_ERROR "Build the wasm32 NumPy dependencies with Application/web/build.sh first")
endif()

set(static_declarations "#include <Python.h>\n\n")
set(static_registrations "")
macro(trex_static_extension module init)
    string(APPEND static_declarations "extern \"C\" PyObject* ${init}();\n")
    string(APPEND static_registrations
        "    if (PyImport_AppendInittab(\"${module}\", ${init}) == -1) return false;\n")
endmacro()

set(static_objects "")
foreach(extension IN LISTS numpy_extensions)
    string(REPLACE "${extension_suffix}" "" module "${extension}")
    get_filename_component(name "${module}" NAME)
    string(REPLACE "/" "." module "${module}")
    set(init "PyInit_${name}")
    file(GLOB objects CONFIGURE_DEPENDS "${numpy_build}/${extension}.p/*.o")
    if(NOT objects)
        message(FATAL_ERROR "Missing wasm32 object files for ${module} in ${numpy_build}")
    endif()
    set(archives "${numpy_math}")
    if(module MATCHES "^numpy\\.random\\.")
        list(APPEND archives "${numpy_random}")
    endif()
    if(name MATCHES "^(_multiarray_umath|_simd|_umath_tests)$")
        list(APPEND archives "${numpy_core}/lib${name}_mtargets.a")
    endif()
    set(output "${static_output}/${module}.o")
    add_custom_command(OUTPUT "${output}"
        COMMAND "${trex_wasm_ld}" --relocatable -o "${output}.reloc" ${objects} ${archives}
        COMMAND "${trex_package_python}" "${static_helper}" localize "${output}.reloc" "${output}.tmp" "${init}"
        COMMAND "${CMAKE_COMMAND}" -E rm -f "${output}.reloc"
        COMMAND "${CMAKE_COMMAND}" -E rename "${output}.tmp" "${output}"
        DEPENDS "${static_helper}" ${objects} ${archives} VERBATIM)
    list(APPEND static_objects "${output}")
    trex_static_extension("${module}" "${init}")
endforeach()

set(pillow_build "${python_work}/pillow-build/src")
file(GLOB pillow_objects CONFIGURE_DEPENDS "${pillow_build}/*.o"
    "${pillow_build}/libImaging/*.o" "${pillow_build}/Tk/*.o")
foreach(name _imaging _imagingmath _imagingmorph _imagingtk)
    if(NOT EXISTS "${pillow_build}/${name}.o")
        message(FATAL_ERROR "Missing wasm32 Pillow object ${pillow_build}/${name}.o")
    endif()
    trex_static_extension("PIL.${name}" "PyInit_${name}")
endforeach()

set(torch_build "${python_work}/torch-build")
set(torch_lib "${torch_build}/lib")
set(torch_stub "${torch_build}/CMakeFiles/trex_torch_extension.dir/torch/csrc/stub.c.o")
file(GLOB_RECURSE vision_objects CONFIGURE_DEPENDS
    "${python_work}/torchvision-build/CMakeFiles/vision_cpu.dir/*.o")
if(NOT EXISTS "${torch_stub}" OR NOT vision_objects)
    message(FATAL_ERROR "Missing wasm32 Torch or torchvision objects under ${python_work}")
endif()
# torchvision's operator registrations are C++ constructors in these objects.
list(APPEND static_objects ${pillow_objects} "${torch_stub}" ${vision_objects})
# Torch embeds copies of the CPython opcode tables. Keep those copies local
# while retaining the other definitions needed by libtorch_python.a.
set(torch_cpython_object "${torch_build}/caffe2/torch/CMakeFiles/torch_python.dir/csrc/dynamo/cpython_defs.c.o")
set(torch_cpython_local "${static_output}/torch-cpython-defs.o")
set(torch_python_archive "${static_output}/libtorch_python.a")
add_custom_command(OUTPUT "${torch_python_archive}"
    COMMAND "${trex_package_python}" "${static_helper}" localize-symbols
        "${torch_cpython_object}" "${torch_cpython_local}" _PyOpcode_Caches _PyOpcode_Deopt
    COMMAND "${CMAKE_COMMAND}" -E copy "${torch_lib}/libtorch_python.a" "${torch_python_archive}.tmp"
    COMMAND "${CMAKE_AR}" d "${torch_python_archive}.tmp" cpython_defs.c.o
    COMMAND "${CMAKE_AR}" rcs "${torch_python_archive}.tmp" "${torch_cpython_local}"
    COMMAND "${CMAKE_COMMAND}" -E rename "${torch_python_archive}.tmp" "${torch_python_archive}"
    DEPENDS "${static_helper}" "${torch_cpython_object}" "${torch_lib}/libtorch_python.a" VERBATIM)
add_custom_target(trex_web_static_torch DEPENDS "${torch_python_archive}")
add_dependencies(${TREXA_EXEC_NAME} trex_web_static_torch)
trex_static_extension("torch._C" "PyInit__C")
trex_static_extension("_lzma" "PyInit__lzma")

set(lzma_source "${python_work}/Python-3.11.14/Modules/_lzmamodule.c")
file(CONFIGURE OUTPUT "${static_output}/register.cpp" CONTENT
    "${static_declarations}\nbool trex_register_static_site_packages() {\n${static_registrations}    return true;\n}\n" @ONLY)
# The executable reuses the Commons C++ precompiled header.
add_library(trex_static_python_support OBJECT "${static_output}/register.cpp"
    "${lzma_source}" "${web_sources}/static-python-symbols.c")
target_include_directories(trex_static_python_support PRIVATE "${TREX_WEB_PYTHON_ROOT}/include/python3.11"
    "${python_work}/Python-3.11.14/Include/internal" "${python_work}/xz-5.8.1/src/liblzma/api")
set_source_files_properties(${static_objects} PROPERTIES EXTERNAL_OBJECT TRUE)
target_sources(${TREXA_EXEC_NAME} PRIVATE ${static_objects} $<TARGET_OBJECTS:trex_static_python_support>)
target_link_options(${TREXA_EXEC_NAME} PRIVATE "-Wl,--wrap=dlopen,--wrap=dlsym,--wrap=dlclose,--wrap=backtrace")
# The bundled Torch and TRex use different pybind11 versions in one Wasm module.
target_compile_definitions(trex_python PRIVATE EMSCRIPTEN_STATIC_SITE_PACKAGES pybind11=trex_pybind11)
# The class slots have C linkage and are outside the C++ namespace mangling.
foreach(slot clear getbuffer meta_call meta_dealloc meta_getattro meta_setattro
             object_dealloc object_init object_new releasebuffer static_get static_set traverse)
    target_compile_definitions(trex_python PRIVATE "pybind11_${slot}=trex_pybind11_${slot}")
endforeach()
target_link_libraries(${TREXA_EXEC_NAME} PRIVATE
    "${torch_python_archive}" "${torch_lib}/libtorch.a"
    "$<LINK_LIBRARY:WHOLE_ARCHIVE,${torch_lib}/libtorch_cpu.a,${torch_lib}/libonnx.a>"
    "${torch_lib}/libshm.a" "${torch_lib}/libc10.a" "${torch_lib}/libcpuinfo.a"
    "${torch_lib}/libonnx_proto.a" "${torch_lib}/libprotobuf.a" "${python_work}/xz-build/liblzma.a")

set(static_package_archive "${static_output}/python-packages.zip")
add_custom_command(OUTPUT "${static_package_archive}"
    COMMAND "${trex_package_python}" "${static_helper}" package "${python_lib}/site-packages" "${static_package_archive}.tmp" "${quintic_bytecode}"
    COMMAND "${CMAKE_COMMAND}" -E rename "${static_package_archive}.tmp" "${static_package_archive}"
    DEPENDS "${static_helper}" ${packages} VERBATIM)
add_custom_target(trex_web_packages DEPENDS "${static_package_archive}")
add_dependencies(${TREXA_EXEC_NAME} trex_web_packages)
trex_preload("${static_package_archive}" "/python/python-packages.zip")
target_link_options(${TREXA_EXEC_NAME} PRIVATE "SHELL:--exclude-file '*.so'")
