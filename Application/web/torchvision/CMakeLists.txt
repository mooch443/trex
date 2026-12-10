cmake_minimum_required(VERSION 3.31)
project(TRexTorchvision LANGUAGES CXX)

# Torchvision registers its CPU operators with the torch instance loaded by CPython.
set(ops "${VISION_SOURCE}/torchvision/csrc/ops")
file(GLOB sources CONFIGURE_DEPENDS "${ops}/*.cpp" "${ops}/cpu/*.cpp"
    "${ops}/autograd/*.cpp" "${ops}/autocast/*.cpp" "${ops}/quantized/cpu/*.cpp")
add_executable(vision_cpu "${VISION_SOURCE}/torchvision/csrc/vision.cpp" ${sources})
target_compile_features(vision_cpu PRIVATE cxx_std_17)
target_compile_options(vision_cpu PRIVATE -pthread -fPIC -fexceptions)
target_include_directories(vision_cpu PRIVATE "${TORCH_SOURCE}" "${TORCH_SOURCE}/aten/src"
    "${TORCH_SOURCE}/torch/csrc/api/include" "${TORCH_BUILD}" "${TORCH_BUILD}/aten/src")
target_link_options(vision_cpu PRIVATE -pthread -fexceptions -sSIDE_MODULE=1)
set_target_properties(vision_cpu PROPERTIES OUTPUT_NAME "_C" SUFFIX ".cpython-311-wasm32-emscripten.so")
