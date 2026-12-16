# Keep OpenCV private to the runtime. Only the demo needs codecs and a GUI.
set(_cv_modules core imgproc)
if(SAM3_BUILD_DEMO)
  list(APPEND _cv_modules imgcodecs highgui)
endif()

# A managed wheel must not depend on libopencv from the build machine.
if(NOT SKBUILD OR NOT _wheel_sdk OR OpenCV_DIR)
  find_package(OpenCV QUIET COMPONENTS ${_cv_modules}
               HINTS "${CMAKE_CURRENT_SOURCE_DIR}/opencv/build")
endif()

function(_sam3_fetch_opencv)
  include(FetchContent)
  if(POLICY CMP0135)
    cmake_policy(SET CMP0135 NEW)
  endif()
  message(STATUS "Building static OpenCV 4.12.0 (${_cv_modules})")
  set(BUILD_LIST "${_cv_modules}" CACHE INTERNAL "OpenCV modules for SAM 3")
  set(CPU_DISPATCH "" CACHE STRING "Additional OpenCV instruction sets")
  set(OPENCV_PYTHON_SKIP_DETECTION ON)
  foreach(opt BUILD_SHARED_LIBS BUILD_WITH_STATIC_CRT BUILD_TESTS BUILD_PERF_TESTS
              BUILD_EXAMPLES BUILD_opencv_apps BUILD_JAVA WITH_CUDA WITH_IPP
              WITH_ITT WITH_OPENCL WITH_EIGEN WITH_LAPACK WITH_ADE WITH_VTK
              WITH_FFMPEG WITH_GSTREAMER WITH_OPENEXR WITH_OPENJPEG WITH_WEBP
              WITH_JASPER WITH_TIFF WITH_AVIF)
    set(${opt} OFF)
  endforeach()
  if(UNIX AND NOT APPLE)
    set(WITH_GTK ${SAM3_BUILD_DEMO})
    if(NOT SAM3_BUILD_DEMO)
      set(WITH_QT OFF)
    elseif(NOT DEFINED WITH_QT)
      # Recent Qt6 Test definitions contain generator expressions that OpenCV
      # 4.12 passes through as literal compiler flags on Ninja.
      find_package(Qt5 QUIET COMPONENTS Widgets Test Concurrent)
      if(Qt5_FOUND)
        set(WITH_QT 5)
      endif()
    endif()
  endif()
  # OpenCV sets this cache entry globally, which otherwise moves sam3_demo.
  if(NOT DEFINED EXECUTABLE_OUTPUT_PATH)
    set(_restore_output_path TRUE)
  endif()
  # Populate only, then exclude OpenCV's install rules even on CMake 3.19.
  FetchContent_Declare(opencv
    SOURCE_SUBDIR include/opencv2
    URL https://codeload.github.com/opencv/opencv/tar.gz/refs/tags/4.12.0
    URL_HASH SHA256=44c106d5bb47efec04e531fd93008b3fcd1d27138985c5baf4eafac0e1ec9e9d)
  FetchContent_MakeAvailable(opencv)
  add_subdirectory("${opencv_SOURCE_DIR}" "${opencv_BINARY_DIR}" EXCLUDE_FROM_ALL)
  if(SKBUILD)
    install(FILES "${opencv_SOURCE_DIR}/LICENSE" "${opencv_SOURCE_DIR}/COPYRIGHT"
      DESTINATION sam3_trt/licenses/opencv COMPONENT python)
  endif()
  if(_restore_output_path)
    unset(EXECUTABLE_OUTPUT_PATH CACHE)
  endif()
  target_include_directories(sam3_opencv SYSTEM INTERFACE "${CMAKE_BINARY_DIR}")
  foreach(m IN LISTS _cv_modules)
    target_include_directories(sam3_opencv SYSTEM INTERFACE "${opencv_SOURCE_DIR}/modules/${m}/include")
  endforeach()
  if(SAM3_BUILD_DEMO)
    get_directory_property(_gui DIRECTORY "${opencv_SOURCE_DIR}" DEFINITION OPENCV_HIGHGUI_BUILTIN_BACKEND)
    if(_gui STREQUAL "NONE")
      message(WARNING "The interactive demo needs GTK or Qt5 development files. Only --benchmark can run headlessly.")
    endif()
  endif()
endfunction()

add_library(sam3_opencv INTERFACE)
if(NOT OpenCV_FOUND)
  _sam3_fetch_opencv()
endif()
target_link_libraries(sam3_opencv INTERFACE opencv_imgproc opencv_core)
if(SAM3_BUILD_DEMO)
  add_library(sam3_opencv_ui INTERFACE)
  target_link_libraries(sam3_opencv_ui INTERFACE sam3_opencv opencv_highgui opencv_imgcodecs)
endif()
