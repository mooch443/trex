# Use OpenCV's own generated bindings and the same static OpenCV as TRex.
ExternalProject_Get_Property(CustomOpenCV SOURCE_DIR BINARY_DIR)
set(cv2_sources "${SOURCE_DIR}/modules/python/src2")
set(cv2_generated "${BINARY_DIR}/modules/python_bindings_generator")
set(cv2_header "${cv2_generated}/pyopencv_generated_funcs.h")
add_custom_command(OUTPUT "${cv2_header}"
    COMMAND "${CMAKE_COMMAND}" --build "${BINARY_DIR}" --target gen_opencv_python_source
    DEPENDS CustomOpenCV
    VERBATIM)
foreach(name cv2 cv2_util cv2_numpy cv2_convert cv2_highgui)
    set(wrapper "${CMAKE_CURRENT_BINARY_DIR}/${name}.cpp")
    add_custom_command(OUTPUT "${wrapper}"
        COMMAND "${CMAKE_COMMAND}" -E copy_if_different "${cv2_sources}/${name}.cpp" "${wrapper}"
        DEPENDS "${cv2_header}" VERBATIM)
    target_sources(trex_python PRIVATE "${wrapper}")
endforeach()
target_include_directories(trex_python PRIVATE "${cv2_sources}" "${cv2_generated}"
    "${SOURCE_DIR}/modules/core/include" "${SOURCE_DIR}/3rdparty/dlpack/include"
    "${TREX_WEB_PYTHON_ROOT}/lib/python3.11/site-packages/numpy/core/include")
target_link_libraries(trex_python PRIVATE opencv_objdetect)
