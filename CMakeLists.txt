cmake_minimum_required(VERSION 3.19)

# Allow newer MSVC versions not yet officially supported by nvcc.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

project(segment_anything_3 LANGUAGES C CXX)

option(SAM3_BUILD_DEMO "Build the interactive C++ demo and its UI test" OFF)
option(SAM3_BUILD_PYTHON "Build Python bindings for the C++ runtime" OFF)
if(SAM3_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
endif()

# Desktop pip builds have an isolated compiler. Standalone CMake can also
# use the cpp group's wheels. Jetson always uses JetPack.
set(_wheel_sdk OFF)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR STREQUAL "x86_64"
   AND NOT CMAKE_CROSSCOMPILING)
  if(NOT SAM3_BUILD_PYTHON)
    find_package(Python COMPONENTS Interpreter QUIET)
  endif()
  if(Python_Interpreter_FOUND)
    # Only standalone CMake needs TensorRT installed at link time.
    execute_process(COMMAND "${Python_EXECUTABLE}" -c [=[
import sys
from importlib.metadata import distribution
if not sys.argv[1]:
    distribution('tensorrt-cu13-libs')
print(distribution('nvidia-cuda-nvcc').locate_file('nvidia/cu13'))
]=] "${SKBUILD}"
      OUTPUT_VARIABLE _wheel_cuda OUTPUT_STRIP_TRAILING_WHITESPACE
      RESULT_VARIABLE _nvcc_status ERROR_QUIET)
    if(_nvcc_status EQUAL 0 AND EXISTS "${_wheel_cuda}/bin/nvcc")
      set(_wheel_sdk ON)
      set(CUDAToolkit_ROOT "${_wheel_cuda}")
    elseif(SKBUILD)
      message(FATAL_ERROR "Missing CUDA compiler wheel in ${Python_EXECUTABLE}. Build with pip isolation enabled.")
    endif()
  endif()
endif()

if(_wheel_sdk)
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_ROOT}/bin/nvcc")
  # The wheel contains only the versioned .so. Link it explicitly via CUDA::cudart.
  set(CUDA_CUDART "${CUDAToolkit_ROOT}/lib/libcudart.so.13")
  set(CUDA_cudart_LIBRARY "${CUDA_CUDART}")
  set(CMAKE_CUDA_RUNTIME_LIBRARY None)
endif()

# A source install needs the compiler and development files, including for pip.
if(NOT DEFINED CUDAToolkit_ROOT AND DEFINED ENV{CUDAToolkit_ROOT})
  file(TO_CMAKE_PATH "$ENV{CUDAToolkit_ROOT}" CUDAToolkit_ROOT)
endif()
if(CUDAToolkit_ROOT AND NOT EXISTS "${CUDAToolkit_ROOT}/bin/nvcc${CMAKE_EXECUTABLE_SUFFIX}")
  message(FATAL_ERROR "No nvcc in ${CUDAToolkit_ROOT}/bin. Set CUDAToolkit_ROOT to the CUDA Toolkit installation.")
endif()
find_package(CUDAToolkit QUIET)
if(TARGET CUDA::cudart)
  get_target_property(_cudart CUDA::cudart IMPORTED_LOCATION)
  foreach(_dir IN LISTS CUDAToolkit_INCLUDE_DIRS)
    if(EXISTS "${_dir}/cuda_runtime.h" AND EXISTS "${_dir}/cuda_runtime_api.h")
      set(_cuda_headers_found TRUE)
      break()
    endif()
  endforeach()
endif()
if(NOT CUDAToolkit_FOUND OR NOT _cuda_headers_found
   OR NOT EXISTS "${CUDAToolkit_NVCC_EXECUTABLE}" OR IS_DIRECTORY "${CUDAToolkit_NVCC_EXECUTABLE}"
   OR NOT EXISTS "${_cudart}" OR IS_DIRECTORY "${_cudart}")
  message(FATAL_ERROR "Install the CUDA Toolkit with nvcc, cuda_runtime.h and cudart. "
                      "Set CUDAToolkit_ROOT to its installation directory.")
endif()
# A toolkit selected by root alone need not have its bin directory on PATH.
if(NOT CMAKE_CUDA_COMPILER AND NOT DEFINED ENV{CUDACXX})
  set(CMAKE_CUDA_COMPILER "${CUDAToolkit_NVCC_EXECUTABLE}")
elseif(IS_ABSOLUTE "${CMAKE_CUDA_COMPILER}" AND
       (NOT EXISTS "${CMAKE_CUDA_COMPILER}" OR IS_DIRECTORY "${CMAKE_CUDA_COMPILER}"))
  message(FATAL_ERROR "Invalid CMAKE_CUDA_COMPILER. Set it to the full path to nvcc.")
endif()

# Choose targets once, before enabling CUDA. Explicit flags and toolchain
# settings take precedence over CUDAARCHS (also supported here on CMake 3.19).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND NOT "$ENV{CUDAARCHS}" STREQUAL "")
  set(CMAKE_CUDA_ARCHITECTURES "$ENV{CUDAARCHS}" CACHE STRING "CUDA architectures")
endif()
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
  set(_archs "")
  set(_visible "")
  # The runtime sees all visible GPUs, including Jetson without nvidia-smi.
  if(NOT CMAKE_CROSSCOMPILING)
    set(_probe "${CMAKE_CURRENT_BINARY_DIR}/CMakeFiles/sam3_devices.cpp")
    file(WRITE "${_probe}" [=[
#include <cuda_runtime_api.h>
#include <cstdio>
int main() {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess) return 1;
  for (int i = 0; i < count; ++i) {
    cudaDeviceProp gpu;
    if (cudaGetDeviceProperties(&gpu, i) == cudaSuccess)
      std::printf("sm_%d%d\n", gpu.major, gpu.minor);
  }
}
]=])
    try_run(SAM3_PROBE_EXIT SAM3_PROBE_BUILT "${CMAKE_CURRENT_BINARY_DIR}" "${_probe}"
      LINK_LIBRARIES CUDA::cudart RUN_OUTPUT_VARIABLE _devices)
    if(SAM3_PROBE_BUILT AND SAM3_PROBE_EXIT STREQUAL "0")
      string(REGEX MATCHALL "sm_[0-9]+" _visible "${_devices}")
      list(REMOVE_DUPLICATES _visible)
    endif()
  endif()

  execute_process(COMMAND "${CUDAToolkit_NVCC_EXECUTABLE}" --list-gpu-code
    OUTPUT_VARIABLE _codes ERROR_QUIET)
  string(REGEX MATCHALL "sm_[0-9]+" _supported "${_codes}")
  foreach(_code IN LISTS _visible)
    if(NOT _supported OR _code IN_LIST _supported)
      string(REPLACE "sm_" "" _arch "${_code}")
      list(APPEND _archs "${_arch}")
    else()
      message(WARNING "Skipping ${_code}, which this CUDA toolkit cannot compile")
    endif()
  endforeach()
  if(NOT _archs)
    if(_visible)
      message(FATAL_ERROR "CUDA ${CUDAToolkit_VERSION} cannot compile for any visible GPU (${_visible}). "
                          "Update the CUDA toolkit or set CUDAARCHS to a supported target.")
    # Headless builds prefer RTX 5090, or Orin on older JetPack toolkits.
    elseif("sm_120" IN_LIST _supported)
      set(_archs 120)
    elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(aarch64|arm64)$" AND "sm_87" IN_LIST _supported)
      set(_archs 87)
    endif()
  endif()
  if(_archs)
    set(CMAKE_CUDA_ARCHITECTURES "${_archs}" CACHE STRING "CUDA architectures")
  endif()
endif()
enable_language(CUDA)
message(STATUS "SAM 3 CUDA architectures: ${CMAKE_CUDA_ARCHITECTURES}")

# Standards
cmake_policy(SET CMP0104 NEW)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Register each CUDA kernel once, even when a process uses both detector
# and tracker. Keep the former tracker CMake target for downstream builds.
add_library(sam3_trt SHARED
  src/prepost.cu
  src/sam3.cu
  src/sam3_pcs.cu
  src/sam3_tracker_base.cu
  src/sam3_tracker_box.cu
  src/sam3_tracker_points.cu
)
add_library(sam3_tracker_trt ALIAS sam3_trt)
set_target_properties(sam3_trt PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
if(WIN32)
  target_compile_definitions(sam3_trt PRIVATE SAM3_TRT_EXPORTS)
endif()
if(_wheel_sdk)
  include(cmake/SAM3PipTensorRT.cmake)
else()
  include(cmake/SAM3SystemTensorRT.cmake)
  target_link_libraries(sam3_trt PUBLIC ${TENSORRT_NVINFER_LIB})
  if(TENSORRT_NVINFER_PLUGIN_LIB)
    target_link_libraries(sam3_trt PUBLIC ${TENSORRT_NVINFER_PLUGIN_LIB})
  endif()
endif()
include(cmake/SAM3OpenCV.cmake)
target_include_directories(sam3_trt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(sam3_trt SYSTEM PUBLIC ${TENSORRT_INCLUDE_DIR})
target_link_libraries(sam3_trt PUBLIC CUDA::cudart PRIVATE sam3_opencv)
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND NOT OpenCV_FOUND)
  target_link_options(sam3_trt PRIVATE "$<HOST_LINK:LINKER:--gc-sections>")
endif()

if(SAM3_BUILD_PYTHON)
  pybind11_add_module(_sam3_trt bindings/python.cpp)
  target_link_libraries(_sam3_trt PRIVATE sam3_trt)
  set_target_properties(_sam3_trt PROPERTIES INSTALL_RPATH "$ORIGIN")
  if(_wheel_sdk)
    set_property(TARGET _sam3_trt APPEND PROPERTY INSTALL_RPATH "$ORIGIN/nvidia/cu13/lib")
  endif()
  install(TARGETS _sam3_trt sam3_trt
    LIBRARY DESTINATION . COMPONENT python EXCLUDE_FROM_ALL
    RUNTIME DESTINATION . COMPONENT python EXCLUDE_FROM_ALL)
endif()

# Install
install(FILES
  include/sam3.cuh
  include/sam3_image.h
  include/sam3_pcs.cuh
  include/sam3_prompt.h
  include/prepost.cuh
  include/sam3_tracker.cuh
  include/sam3_tracker_base.cuh
  include/sam3_tracker_box.cuh
  include/sam3_tracker_points.cuh
  DESTINATION include
)
install(TARGETS sam3_trt
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)

option(SAM3_BUILD_TESTS "Build the C++ GoogleTest runtime tests" OFF)
if(SAM3_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  if(NOT TARGET GTest::gtest_main)
    add_library(GTest::gtest_main ALIAS GTest::Main)
  endif()
  add_executable(test_runtime tests/test_runtime.cpp tests/test_prior.cpp)
  target_include_directories(test_runtime PRIVATE src)
  target_link_libraries(test_runtime PRIVATE sam3_trt sam3_opencv GTest::gtest_main)
  add_test(NAME runtime COMMAND test_runtime)
endif()

option(SAM3_WITH_TOKENIZER "Build the C++ text tokenizer" ${SAM3_BUILD_DEMO})
if(SAM3_WITH_TOKENIZER)
  include(FetchContent)
  FetchContent_Declare(tokenizers_cpp
    GIT_REPOSITORY https://github.com/mlc-ai/tokenizers-cpp.git
    GIT_TAG c586c52f93f7b060753bd2388eb96a105cb7374d
  )
  FetchContent_MakeAvailable(tokenizers_cpp)
  set_property(DIRECTORY "${tokenizers_cpp_SOURCE_DIR}" PROPERTY EXCLUDE_FROM_ALL TRUE)
  set_target_properties(tokenizers_cpp PROPERTIES POSITION_INDEPENDENT_CODE ON)

  add_library(sam3_tokenizer SHARED src/sam3_tokenizer.cpp)
  set_target_properties(sam3_tokenizer PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
  target_include_directories(sam3_tokenizer PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_link_libraries(sam3_tokenizer PRIVATE tokenizers_cpp)
  install(TARGETS sam3_tokenizer RUNTIME DESTINATION bin LIBRARY DESTINATION lib ARCHIVE DESTINATION lib)
  install(FILES include/sam3_tokenizer.h DESTINATION include)

  add_executable(test_tokenizer EXCLUDE_FROM_ALL tests/test_tokenizer.cpp)
  target_link_libraries(test_tokenizer PRIVATE sam3_tokenizer)
endif()

if(SAM3_BUILD_DEMO)
  # Default TensorRT plan path and default image path
  set(SAM3_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_pcs/trt/model.plan")
  set(SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_tracker_box/trt/model.plan")
  set(SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_tracker_points/trt/model.plan")
  set(SAM3_DEFAULT_TOKENIZER_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_pcs/onnx/tokenizer.json")
  set(DEFAULT_IMAGE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/assets/example.png")

  # One interactive demo. Build with trackers alone when Rust is unavailable.
  add_executable(sam3_demo examples/demo.cpp)
  target_compile_definitions(sam3_demo PRIVATE
    DEFAULT_IMAGE_PATH="${DEFAULT_IMAGE_PATH}"
    SAM3_DEFAULT_PLAN_PATH="${SAM3_DEFAULT_PLAN_PATH}"
    SAM3_DEFAULT_TOKENIZER_PATH="${SAM3_DEFAULT_TOKENIZER_PATH}"
    SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH="${SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH}"
    SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH="${SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH}"
  )
  target_link_libraries(sam3_demo PRIVATE sam3_trt sam3_opencv_ui)
  if(UNIX AND NOT APPLE)
    set_target_properties(sam3_demo PROPERTIES INSTALL_RPATH "$ORIGIN/../lib")
  endif()
  install(TARGETS sam3_demo RUNTIME DESTINATION bin)

  add_executable(test_demo EXCLUDE_FROM_ALL tests/test_demo.cpp)
  target_include_directories(test_demo PRIVATE examples include)
  target_link_libraries(test_demo PRIVATE sam3_opencv_ui)

  if(SAM3_WITH_TOKENIZER)
    target_compile_definitions(sam3_demo PRIVATE SAM3_WITH_TOKENIZER)
    target_link_libraries(sam3_demo PRIVATE sam3_tokenizer)
  endif()

  # All native targets share one output directory. Stage external DLLs next to them.
  if(WIN32)
    file(GLOB _dlls "${TENSORRT_ROOT}/lib/*.dll" "${TENSORRT_ROOT}/bin/*.dll")
    foreach(_vc vc16 vc17)
      file(GLOB _opencv_dlls "${OpenCV_DIR}/x64/${_vc}/bin/opencv_world*.dll")
      if(_opencv_dlls)
        list(APPEND _dlls ${_opencv_dlls})
        break()
      endif()
    endforeach()
    if(_dlls)
      add_custom_command(TARGET sam3_demo POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_dlls} "$<TARGET_FILE_DIR:sam3_demo>"
        VERBATIM)
    endif()
  endif()
endif()
