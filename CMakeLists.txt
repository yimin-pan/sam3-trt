cmake_minimum_required(VERSION 3.16)

# Allow newer MSVC versions not yet officially supported by nvcc
# Must be set before project() so the CUDA compiler check sees it
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

# Jetson Orin: 87, most RTX 50 series: 120. Allow a target-specific build.
set(CMAKE_CUDA_ARCHITECTURES "87;120" CACHE STRING "CUDA architectures")
project(segment_anything_3 LANGUAGES C CXX CUDA)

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
# Windows: prebuilt opencv/ at project root
if(WIN32)
  set(OPENCV_PREFIX "${CMAKE_CURRENT_SOURCE_DIR}/opencv")
  set(OpenCV_DIR "${OPENCV_PREFIX}/build")
  if(NOT EXISTS "${OpenCV_DIR}/OpenCVConfig.cmake")
    message(FATAL_ERROR "Prebuilt OpenCV not found at ${OpenCV_DIR}. Extract OpenCV to opencv/ at project root.")
  endif()
  message(STATUS "Using prebuilt OpenCV from ${OpenCV_DIR}")
endif()
find_package(OpenCV REQUIRED)
find_package(CUDAToolkit REQUIRED)

# Find TensorRT
# Windows: use TensorRT-* folder at project root; discover libs from lib/*.lib (version-agnostic)
set(TENSORRT_HINT_INCLUDE "")
set(TENSORRT_HINT_LIB "")
if(WIN32)
  file(GLOB TENSORRT_CANDIDATES "${CMAKE_CURRENT_SOURCE_DIR}/TensorRT*")
  list(LENGTH TENSORRT_CANDIDATES _tensorrt_n)
  if(_tensorrt_n EQUAL 0)
    message(FATAL_ERROR "No TensorRT-* folder found in project root. Extract TensorRT to a folder named TensorRT-<version>.")
  endif()
  list(GET TENSORRT_CANDIDATES 0 TENSORRT_ROOT)
  get_filename_component(TENSORRT_ROOT "${TENSORRT_ROOT}" ABSOLUTE)
  set(TENSORRT_INCLUDE_DIR "${TENSORRT_ROOT}/include")
  if(NOT EXISTS "${TENSORRT_INCLUDE_DIR}/NvInfer.h")
    message(FATAL_ERROR "TensorRT include not found at ${TENSORRT_INCLUDE_DIR}")
  endif()
  message(STATUS "Using TensorRT from ${TENSORRT_ROOT}")
  file(GLOB TENSORRT_LIB_FILES "${TENSORRT_ROOT}/lib/*.lib")
  set(TENSORRT_NVINFER_LIB "")
  set(TENSORRT_NVINFER_PLUGIN_LIB "")
  set(TENSORRT_NVONNXPARSER_LIB "")
  foreach(lib ${TENSORRT_LIB_FILES})
    get_filename_component(libname "${lib}" NAME_WE)
    if(libname MATCHES "^nvinfer_plugin")
      set(TENSORRT_NVINFER_PLUGIN_LIB "${lib}")
    elseif(libname MATCHES "^nvonnxparser")
      set(TENSORRT_NVONNXPARSER_LIB "${lib}")
    elseif(libname MATCHES "^nvinfer" AND NOT libname MATCHES "plugin|lean|dispatch|vc_")
      set(TENSORRT_NVINFER_LIB "${lib}")
    endif()
  endforeach()
  if(NOT TENSORRT_NVINFER_LIB OR NOT TENSORRT_NVINFER_PLUGIN_LIB OR NOT TENSORRT_NVONNXPARSER_LIB)
    message(FATAL_ERROR "Could not find TensorRT libraries (nvinfer*, nvinfer_plugin*, nvonnxparser*) in ${TENSORRT_ROOT}/lib")
  endif()
else()
  find_path(TENSORRT_INCLUDE_DIR NvInfer.h
    HINTS /usr/include/x86_64-linux-gnu /usr/include /usr/local/include)
  find_library(TENSORRT_NVINFER_LIB nvinfer
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
  find_library(TENSORRT_NVINFER_PLUGIN_LIB nvinfer_plugin
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
  find_library(TENSORRT_NVONNXPARSER_LIB nvonnxparser
    HINTS /usr/lib/x86_64-linux-gnu /usr/lib /usr/local/lib)
endif()
if(NOT TENSORRT_INCLUDE_DIR OR NOT TENSORRT_NVINFER_LIB OR NOT TENSORRT_NVONNXPARSER_LIB)
  message(FATAL_ERROR "TensorRT headers/libraries not found.")
endif()

# CUDA preprocess/postprocess kernels (STATIC so __global__ stubs link into each .so that needs them)
add_library(sam3_prepost STATIC src/prepost.cu)
set_target_properties(sam3_prepost PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(sam3_prepost PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(sam3_prepost PRIVATE CUDA::cudart)

# Shared TensorRT/CUDA runtime base used by SAM3 and SAM3 tracker.
add_library(sam3_trt_base STATIC src/sam3.cu)
set_target_properties(sam3_trt_base PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  POSITION_INDEPENDENT_CODE ON
)
target_include_directories(sam3_trt_base PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(sam3_trt_base SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(sam3_trt_base PRIVATE CUDA::cudart ${TENSORRT_NVINFER_LIB} ${OpenCV_LIBRARIES})

add_library(sam3_trt SHARED src/sam3_pcs.cu)
add_library(sam3_tracker_trt SHARED
  src/sam3_tracker_base.cu
  src/sam3_tracker_box.cu
  src/sam3_tracker_points.cu
)
foreach(target IN ITEMS sam3_trt sam3_tracker_trt)
  set_target_properties(${target} PROPERTIES CUDA_SEPARABLE_COMPILATION ON)
  if(WIN32)
    target_compile_definitions(${target} PRIVATE SAM3_TRT_EXPORTS)
    target_link_options(${target} PRIVATE "/IMPLIB:$<TARGET_LINKER_FILE:${target}>")
  endif()
  target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_include_directories(${target} SYSTEM PUBLIC ${OpenCV_INCLUDE_DIRS} ${TENSORRT_INCLUDE_DIR})
  target_link_libraries(${target}
    PRIVATE sam3_prepost sam3_trt_base
    PUBLIC CUDA::cudart ${TENSORRT_NVINFER_LIB} ${TENSORRT_NVONNXPARSER_LIB} ${OpenCV_LIBRARIES}
  )
  if(TENSORRT_NVINFER_PLUGIN_LIB)
    target_link_libraries(${target} PUBLIC ${TENSORRT_NVINFER_PLUGIN_LIB})
  endif()
endforeach()

# One interactive demo. Build with trackers alone when Rust is unavailable.
add_executable(sam3_demo examples/demo.cpp)
target_compile_definitions(sam3_demo PRIVATE
  DEFAULT_IMAGE_PATH="${DEFAULT_IMAGE_PATH}"
  SAM3_DEFAULT_PLAN_PATH="${SAM3_DEFAULT_PLAN_PATH}"
  SAM3_DEFAULT_TOKENIZER_PATH="${SAM3_DEFAULT_TOKENIZER_PATH}"
  SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH="${SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH}"
  SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH="${SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH}"
)
target_link_libraries(sam3_demo PRIVATE sam3_tracker_trt)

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
  target_link_libraries(sam3_demo PRIVATE sam3_trt sam3_tokenizer)
  add_executable(test_tokenizer EXCLUDE_FROM_ALL tests/test_tokenizer.cpp)
  target_link_libraries(test_tokenizer PRIVATE sam3_tokenizer)
endif()

# All native targets share one output directory. Stage external DLLs next to them.
if(WIN32)
  file(GLOB _dlls "${TENSORRT_ROOT}/lib/*.dll" "${TENSORRT_ROOT}/bin/*.dll")
  foreach(_vc vc16 vc17)
    file(GLOB _opencv_dlls "${OPENCV_PREFIX}/build/x64/${_vc}/bin/opencv_world*.dll")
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
install(TARGETS sam3_trt sam3_tracker_trt sam3_demo
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
