cmake_minimum_required(VERSION 3.19)

# Allow newer MSVC versions not yet officially supported by nvcc.
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

project(segment_anything_3 LANGUAGES C CXX)
find_package(CUDAToolkit REQUIRED)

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

# Default TensorRT plan path and default image path
set(SAM3_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_pcs/trt/model.plan")
set(SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_tracker_box/trt/model.plan")
set(SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_tracker_points/trt/model.plan")
set(SAM3_DEFAULT_TOKENIZER_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_pcs/onnx/tokenizer.json")
set(DEFAULT_IMAGE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/assets/example.png")

# Dependencies
# Windows SDKs can live outside a temporary pip checkout.
if(WIN32)
  set(OpenCV_DIR "$ENV{OpenCV_DIR}" CACHE PATH "Directory containing OpenCVConfig.cmake")
  if(NOT OpenCV_DIR)
    set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/opencv/build")
  endif()
  if(NOT EXISTS "${OpenCV_DIR}/OpenCVConfig.cmake")
    message(FATAL_ERROR "Set OpenCV_DIR to the directory containing OpenCVConfig.cmake or extract OpenCV to opencv/ at the project root.")
  endif()
  message(STATUS "Using prebuilt OpenCV from ${OpenCV_DIR}")
endif()
find_package(OpenCV REQUIRED)

# Find TensorRT
# Windows: discover versioned import libraries under the TensorRT SDK.
set(TENSORRT_HINT_INCLUDE "")
set(TENSORRT_HINT_LIB "")
if(WIN32)
  set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT SDK root")
  if(NOT TENSORRT_ROOT)
    file(GLOB TENSORRT_CANDIDATES "${CMAKE_CURRENT_SOURCE_DIR}/TensorRT*")
    if(NOT TENSORRT_CANDIDATES)
      message(FATAL_ERROR "Set TENSORRT_ROOT to the TensorRT SDK or extract it to TensorRT-<version>/ at the project root.")
    endif()
    list(GET TENSORRT_CANDIDATES 0 TENSORRT_ROOT)
  endif()
  get_filename_component(TENSORRT_ROOT "${TENSORRT_ROOT}" ABSOLUTE)
  set(TENSORRT_INCLUDE_DIR "${TENSORRT_ROOT}/include")
  if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
    message(FATAL_ERROR "TensorRT include not found at ${TENSORRT_INCLUDE_DIR}")
  endif()
  message(STATUS "Using TensorRT from ${TENSORRT_ROOT}")
  file(GLOB TENSORRT_LIB_FILES "${TENSORRT_ROOT}/lib/*.lib")
  set(TENSORRT_NVINFER_LIB "")
  set(TENSORRT_NVINFER_PLUGIN_LIB "")
  foreach(lib ${TENSORRT_LIB_FILES})
    get_filename_component(libname "${lib}" NAME_WE)
    if(libname MATCHES "^nvinfer_plugin")
      set(TENSORRT_NVINFER_PLUGIN_LIB "${lib}")
    elseif(libname MATCHES "^nvinfer" AND NOT libname MATCHES "plugin|lean|dispatch|vc_")
      set(TENSORRT_NVINFER_LIB "${lib}")
    endif()
  endforeach()
  if(NOT TENSORRT_NVINFER_LIB OR NOT TENSORRT_NVINFER_PLUGIN_LIB)
    message(FATAL_ERROR "Could not find TensorRT libraries (nvinfer*, nvinfer_plugin*) in ${TENSORRT_ROOT}/lib")
  endif()
else()
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include/x86_64-linux-gnu /usr/include /usr/local/include)
  find_library(TENSORRT_NVINFER_LIB nvinfer
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
  find_library(TENSORRT_NVINFER_PLUGIN_LIB nvinfer_plugin
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
endif()
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER_LIB)
  message(FATAL_ERROR "TensorRT headers/libraries not found.")
endif()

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
target_include_directories(sam3_trt PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(sam3_trt SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS} ${TENSORRT_INCLUDE_DIR})
target_link_libraries(sam3_trt PUBLIC CUDA::cudart ${TENSORRT_NVINFER_LIB} ${OpenCV_LIBRARIES})
if(TENSORRT_NVINFER_PLUGIN_LIB)
  target_link_libraries(sam3_trt PUBLIC ${TENSORRT_NVINFER_PLUGIN_LIB})
endif()

option(SAM3_BUILD_PYTHON "Build Python bindings for the C++ runtime" OFF)
if(SAM3_BUILD_PYTHON)
  find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(_sam3_trt bindings/python.cpp)
  target_link_libraries(_sam3_trt PRIVATE sam3_trt)
  set_target_properties(_sam3_trt PROPERTIES INSTALL_RPATH "$ORIGIN")
  install(TARGETS _sam3_trt sam3_trt
    LIBRARY DESTINATION . COMPONENT python EXCLUDE_FROM_ALL
    RUNTIME DESTINATION . COMPONENT python EXCLUDE_FROM_ALL)
  if(SKBUILD)
    # The wheel uses Python tokenizers and ships no demos or tests.
    return()
  endif()
endif()

# One interactive demo. Build with trackers alone when Rust is unavailable.
add_executable(sam3_demo examples/demo.cpp)
target_compile_definitions(sam3_demo PRIVATE
  DEFAULT_IMAGE_PATH="${DEFAULT_IMAGE_PATH}"
  SAM3_DEFAULT_PLAN_PATH="${SAM3_DEFAULT_PLAN_PATH}"
  SAM3_DEFAULT_TOKENIZER_PATH="${SAM3_DEFAULT_TOKENIZER_PATH}"
  SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH="${SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH}"
  SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH="${SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH}"
)
target_link_libraries(sam3_demo PRIVATE sam3_trt)

add_executable(test_demo EXCLUDE_FROM_ALL tests/test_demo.cpp)
target_include_directories(test_demo PRIVATE examples ${OpenCV_INCLUDE_DIRS})
target_link_libraries(test_demo PRIVATE ${OpenCV_LIBRARIES})

option(SAM3_WITH_TOKENIZER "Build the tokenizer and enable text modes" ON)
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

  target_compile_definitions(sam3_demo PRIVATE SAM3_WITH_TOKENIZER)
  target_link_libraries(sam3_demo PRIVATE sam3_tokenizer)
  add_executable(test_tokenizer EXCLUDE_FROM_ALL tests/test_tokenizer.cpp)
  target_link_libraries(test_tokenizer PRIVATE sam3_tokenizer)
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

# Install
install(FILES
  include/sam3.cuh
  include/sam3_pcs.cuh
  include/sam3_prompt.h
  include/prepost.cuh
  include/sam3_tracker.cuh
  include/sam3_tracker_base.cuh
  include/sam3_tracker_box.cuh
  include/sam3_tracker_points.cuh
  DESTINATION include
)
install(TARGETS sam3_trt sam3_demo
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)

option(SAM3_BUILD_TESTS "Build the C++ GoogleTest runtime tests" OFF)
if(SAM3_BUILD_TESTS)
  enable_testing()
  find_package(GTest REQUIRED)
  add_executable(test_runtime tests/test_runtime.cpp)
  target_compile_definitions(test_runtime PRIVATE DEFAULT_IMAGE_PATH="${DEFAULT_IMAGE_PATH}")
  target_link_libraries(test_runtime PRIVATE sam3_trt GTest::gtest_main)
  add_test(NAME runtime COMMAND test_runtime)
endif()
