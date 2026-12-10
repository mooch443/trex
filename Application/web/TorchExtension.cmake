# Link the CPython entry point and the CPU implementation into one Wasm extension.
function(trex_add_torch_extension)
    if(NOT TARGET torch_python)
        message(FATAL_ERROR "PyTorch did not configure its Python bindings")
    endif()
    target_sources(cpuinfo PRIVATE "${CMAKE_SOURCE_DIR}/third_party/cpuinfo/src/emscripten/init.c")
    add_executable(trex_torch_extension "${CMAKE_SOURCE_DIR}/torch/csrc/stub.c")
    target_include_directories(trex_torch_extension PRIVATE "${Python_INCLUDE_DIR}")
    target_link_libraries(trex_torch_extension PRIVATE torch_python)
    target_link_options(trex_torch_extension PRIVATE -pthread -sSIDE_MODULE=1)
    set_target_properties(trex_torch_extension PROPERTIES LINKER_LANGUAGE CXX
        OUTPUT_NAME "_C" SUFFIX ".cpython-311-wasm32-emscripten.so"
        RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/extension")
endfunction()
cmake_language(DEFER CALL trex_add_torch_extension)
