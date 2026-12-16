# Match the TensorRT wheel pinned in pyproject.toml. Only use NVIDIA's
# headers, without configuring the TensorRT OSS build.
include(FetchContent)
if(POLICY CMP0135)
  cmake_policy(SET CMP0135 NEW)
endif()
FetchContent_Declare(sam3_tensorrt
  URL https://codeload.github.com/NVIDIA/TensorRT/tar.gz/refs/tags/v11.5
  URL_HASH SHA256=820dade15a2b8ca4a8085b5cb37f4960ec1655a60a98cd20ee711e77701d49de
  SOURCE_SUBDIR include)
FetchContent_MakeAvailable(sam3_tensorrt)
set(TENSORRT_INCLUDE_DIR "${sam3_tensorrt_SOURCE_DIR}/include")

if(SKBUILD)
  # pip installs the multi-GB runtime after building the wheel. Record the
  # runtime's SONAME without downloading a second copy during build isolation.
  find_program(PATCHELF_EXECUTABLE patchelf REQUIRED)
  add_custom_command(TARGET sam3_trt POST_BUILD
    COMMAND "${PATCHELF_EXECUTABLE}" --add-needed libnvinfer.so.11 "$<TARGET_FILE:sam3_trt>"
    VERBATIM)
  set_target_properties(sam3_trt PROPERTIES BUILD_WITH_INSTALL_RPATH ON
    INSTALL_RPATH "$ORIGIN/tensorrt_libs;$ORIGIN/nvidia/cu13/lib")
else()
  # A standalone C++ build can link directly to the active Python environment.
  execute_process(COMMAND "${Python_EXECUTABLE}" -c
    "from importlib.metadata import distribution; d = distribution('tensorrt-cu13-libs'); print(d.version, d.locate_file('tensorrt_libs/libnvinfer.so.11'))"
    OUTPUT_VARIABLE _trt OUTPUT_STRIP_TRAILING_WHITESPACE RESULT_VARIABLE _status ERROR_QUIET)
  if(NOT _status EQUAL 0 OR NOT _trt MATCHES "^11[.]5[.]0[.]63 (.+)$")
    message(FATAL_ERROR "Use tensorrt-cu13==11.5.0.63 to match the downloaded headers.")
  endif()
  set(_nvinfer "${CMAKE_MATCH_1}")
  if(NOT EXISTS "${_nvinfer}")
    message(FATAL_ERROR "Missing TensorRT library in the Python environment: ${_nvinfer}")
  endif()
  target_link_libraries(sam3_trt PUBLIC "${_nvinfer}")
  get_filename_component(_trt_libdir "${_nvinfer}" DIRECTORY)
  set_target_properties(sam3_trt PROPERTIES
    INSTALL_RPATH "${_trt_libdir};${CUDAToolkit_ROOT}/lib")
endif()
