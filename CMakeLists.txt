cmake_minimum_required(VERSION 3.16)

# Allow newer MSVC versions not yet officially supported by nvcc
# Must be set before project() so the CUDA compiler check sees it
set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -allow-unsupported-compiler")

project(segment_anything_3 LANGUAGES C CXX CUDA)

# Standards
cmake_policy(SET CMP0104 NEW)
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA SMs: Jetson Orin: 87, Most RTX 50 series: 120
set(CMAKE_CUDA_ARCHITECTURES "87;120")

# Default TensorRT plan path and default image path
set(SAM3_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_pcs/trt/model.plan")
set(SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_tracker_box/trt/model.plan")
set(SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_tracker_points/trt/model.plan")
set(SAM3_DEFAULT_PROMPT_PATH "${CMAKE_CURRENT_SOURCE_DIR}/exports/sam3_pcs/prompts/cat.txt")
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

# sam3_trt library (SHARED on all platforms; on Windows we export symbols so the import .lib is created)
add_library(sam3_trt SHARED src/sam3_pcs.cu)
set_target_properties(sam3_trt PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if(WIN32)
  target_compile_definitions(sam3_trt PRIVATE SAM3_TRT_EXPORTS)
  target_link_options(sam3_trt PRIVATE "/IMPLIB:$<TARGET_LINKER_FILE:sam3_trt>")
endif()
target_include_directories(sam3_trt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(sam3_trt SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(sam3_trt PRIVATE sam3_prepost sam3_trt_base)
target_link_libraries(sam3_trt PUBLIC
  CUDA::cudart
  ${TENSORRT_NVINFER_LIB}
  ${TENSORRT_NVONNXPARSER_LIB}
  ${OpenCV_LIBRARIES}
)
if(TENSORRT_NVINFER_PLUGIN_LIB)
  target_link_libraries(sam3_trt PUBLIC ${TENSORRT_NVINFER_PLUGIN_LIB})
endif()

# SAM 3 Tracker TensorRT library
add_library(sam3_tracker_trt SHARED
  src/sam3_tracker_base.cu
  src/sam3_tracker_box.cu
  src/sam3_tracker_points.cu
)
set_target_properties(sam3_tracker_trt PROPERTIES
  CUDA_SEPARABLE_COMPILATION ON
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
  LIBRARY_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
if(WIN32)
  target_compile_definitions(sam3_tracker_trt PRIVATE SAM3_TRT_EXPORTS)
  target_link_options(sam3_tracker_trt PRIVATE "/IMPLIB:$<TARGET_LINKER_FILE:sam3_tracker_trt>")
endif()
target_include_directories(sam3_tracker_trt PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(sam3_tracker_trt SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(sam3_tracker_trt PRIVATE sam3_prepost sam3_trt_base)
target_link_libraries(sam3_tracker_trt PUBLIC
  CUDA::cudart
  ${TENSORRT_NVINFER_LIB}
  ${TENSORRT_NVONNXPARSER_LIB}
  ${OpenCV_LIBRARIES}
)
if(TENSORRT_NVINFER_PLUGIN_LIB)
  target_link_libraries(sam3_tracker_trt PUBLIC ${TENSORRT_NVINFER_PLUGIN_LIB})
endif()

# Instance segmentation example executable
add_executable(example_instance_segmentation examples/example_instance_segmentation.cpp)
set_target_properties(example_instance_segmentation PROPERTIES
  WIN32_EXECUTABLE FALSE
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(example_instance_segmentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(example_instance_segmentation PRIVATE SAM3_DEFAULT_PLAN_PATH=\"${SAM3_DEFAULT_PLAN_PATH}\" SAM3_DEFAULT_PROMPT_PATH=\"${SAM3_DEFAULT_PROMPT_PATH}\" DEFAULT_IMAGE_PATH=\"${DEFAULT_IMAGE_PATH}\")
target_include_directories(example_instance_segmentation SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(example_instance_segmentation
  sam3_trt
  ${OpenCV_LIBRARIES}
)

# Semantic segmentation example executable
add_executable(example_semantic_segmentation examples/example_semantic_segmentation.cpp)
set_target_properties(example_semantic_segmentation PROPERTIES
  WIN32_EXECUTABLE FALSE
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(example_semantic_segmentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(example_semantic_segmentation PRIVATE SAM3_DEFAULT_PLAN_PATH=\"${SAM3_DEFAULT_PLAN_PATH}\" SAM3_DEFAULT_PROMPT_PATH=\"${SAM3_DEFAULT_PROMPT_PATH}\" DEFAULT_IMAGE_PATH=\"${DEFAULT_IMAGE_PATH}\")
target_include_directories(example_semantic_segmentation SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(example_semantic_segmentation
  sam3_trt
  ${OpenCV_LIBRARIES}
)

# Sam3 tracker interactive examples
add_executable(example_interactive_box_segmentation
  examples/example_interactive_box_segmentation.cpp)
set_target_properties(example_interactive_box_segmentation PROPERTIES
  WIN32_EXECUTABLE FALSE
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(example_interactive_box_segmentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(example_interactive_box_segmentation PRIVATE SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH=\"${SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH}\" DEFAULT_IMAGE_PATH=\"${DEFAULT_IMAGE_PATH}\")
target_include_directories(example_interactive_box_segmentation SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(example_interactive_box_segmentation PRIVATE sam3_tracker_trt ${OpenCV_LIBRARIES})

add_executable(example_interactive_points_segmentation
  examples/example_interactive_points_segmentation.cpp)
set_target_properties(example_interactive_points_segmentation PROPERTIES
  WIN32_EXECUTABLE FALSE
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(example_interactive_points_segmentation PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(example_interactive_points_segmentation PRIVATE SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH=\"${SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH}\" DEFAULT_IMAGE_PATH=\"${DEFAULT_IMAGE_PATH}\")
target_include_directories(example_interactive_points_segmentation SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(example_interactive_points_segmentation PRIVATE sam3_tracker_trt ${OpenCV_LIBRARIES})

# Benchmark executable
add_executable(benchmark examples/benchmark.cpp)
set_target_properties(benchmark PROPERTIES
  WIN32_EXECUTABLE FALSE
  RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}"
)
target_include_directories(benchmark PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(benchmark PRIVATE SAM3_DEFAULT_PLAN_PATH=\"${SAM3_DEFAULT_PLAN_PATH}\" SAM3_DEFAULT_PROMPT_PATH=\"${SAM3_DEFAULT_PROMPT_PATH}\" SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH=\"${SAM3_TRACKER_BOX_DEFAULT_PLAN_PATH}\" SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH=\"${SAM3_TRACKER_POINTS_DEFAULT_PLAN_PATH}\" DEFAULT_IMAGE_PATH=\"${DEFAULT_IMAGE_PATH}\")
target_include_directories(benchmark SYSTEM PRIVATE
  ${OpenCV_INCLUDE_DIRS}
  ${TENSORRT_INCLUDE_DIR}
)
target_link_libraries(benchmark
  sam3_trt
  sam3_tracker_trt
  ${OpenCV_LIBRARIES}
)

# On Windows copy DLLs to output directory
if(WIN32)
  # Copy OpenCV DLLs
  foreach(_vc "vc16" "vc17")
    set(OPENCV_BIN "${OPENCV_PREFIX}/build/x64/${_vc}/bin")
    if(EXISTS "${OPENCV_BIN}")
      file(GLOB OPENCV_WORLD_DLLS "${OPENCV_BIN}/opencv_world*.dll")
      foreach(_dll ${OPENCV_WORLD_DLLS})
        add_custom_command(TARGET example_instance_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_instance_segmentation>"
          COMMENT "Copying OpenCV DLL to output directory")
        add_custom_command(TARGET example_semantic_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_semantic_segmentation>"
          COMMENT "Copying OpenCV DLL to output directory")
        add_custom_command(TARGET example_interactive_box_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_interactive_box_segmentation>"
          COMMENT "Copying OpenCV DLL to output directory")
        add_custom_command(TARGET example_interactive_points_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_interactive_points_segmentation>"
          COMMENT "Copying OpenCV DLL to output directory")
        add_custom_command(TARGET benchmark POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:benchmark>"
          COMMENT "Copying OpenCV DLL to output directory")
      endforeach()
      break()
    endif()
  endforeach()
  # Copy TensorRT DLLs
  set(_trt_dll_dirs "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/bin")
  foreach(_trt_dll_dir ${_trt_dll_dirs})
    if(EXISTS "${_trt_dll_dir}")
      file(GLOB _trt_dlls "${_trt_dll_dir}/*.dll")
      foreach(_dll ${_trt_dlls})
        add_custom_command(TARGET example_instance_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_instance_segmentation>"
          COMMENT "Copying TensorRT DLL to output directory")
        add_custom_command(TARGET example_semantic_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_semantic_segmentation>"
          COMMENT "Copying TensorRT DLL to output directory")
        add_custom_command(TARGET example_interactive_box_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_interactive_box_segmentation>"
          COMMENT "Copying TensorRT DLL to output directory")
        add_custom_command(TARGET example_interactive_points_segmentation POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:example_interactive_points_segmentation>"
          COMMENT "Copying TensorRT DLL to output directory")
        add_custom_command(TARGET benchmark POST_BUILD
          COMMAND ${CMAKE_COMMAND} -E copy_if_different "${_dll}" "$<TARGET_FILE_DIR:benchmark>"
          COMMENT "Copying TensorRT DLL to output directory")
      endforeach()
    endif()
  endforeach()
  add_custom_command(TARGET example_interactive_box_segmentation POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:sam3_tracker_trt>" "$<TARGET_FILE_DIR:example_interactive_box_segmentation>"
    COMMENT "Copying sam3_tracker_trt next to example_interactive_box_segmentation")
  add_custom_command(TARGET example_interactive_box_segmentation POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:sam3_trt>" "$<TARGET_FILE_DIR:example_interactive_box_segmentation>"
    COMMENT "Copying sam3_trt next to example_interactive_box_segmentation")
  add_custom_command(TARGET example_interactive_points_segmentation POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:sam3_tracker_trt>" "$<TARGET_FILE_DIR:example_interactive_points_segmentation>"
    COMMENT "Copying sam3_tracker_trt next to example_interactive_points_segmentation")
  add_custom_command(TARGET example_interactive_points_segmentation POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_if_different "$<TARGET_FILE:sam3_trt>" "$<TARGET_FILE_DIR:example_interactive_points_segmentation>"
    COMMENT "Copying sam3_trt next to example_interactive_points_segmentation")
endif()

# Install
install(FILES
  include/utils.h
  include/sam3.cuh
  include/sam3_pcs.cuh
  include/prepost.cuh
  include/sam3_tracker.cuh
  include/sam3_tracker_base.cuh
  include/sam3_tracker_box.cuh
  include/sam3_tracker_points.cuh
  DESTINATION include
)
install(TARGETS sam3_trt sam3_tracker_trt example_instance_segmentation example_semantic_segmentation example_interactive_box_segmentation example_interactive_points_segmentation benchmark
  RUNTIME DESTINATION bin
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
)
