cmake_minimum_required(VERSION 3.18)
project(speechlift CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

set(ORT_ROOT "" CACHE PATH "ONNX Runtime SDK root (top-level directory of the release tarball)")
if(NOT EXISTS "${ORT_ROOT}/include/onnxruntime_cxx_api.h")
  message(FATAL_ERROR
    "ONNX Runtime SDK not found: '${ORT_ROOT}/include/onnxruntime_cxx_api.h' is missing. "
    "Fetch the SDK into vendor/ort (see docs/spec.md, T1) and pass -DORT_ROOT=\"$PWD/vendor/ort\".")
endif()

find_library(ORT_LIB onnxruntime PATHS "${ORT_ROOT}/lib" NO_DEFAULT_PATH REQUIRED)

find_package(PkgConfig REQUIRED)
pkg_check_modules(FFTW3F REQUIRED IMPORTED_TARGET fftw3f)
pkg_check_modules(SNDFILE REQUIRED IMPORTED_TARGET sndfile)

function(speechlift_executable name)
  add_executable(${name} ${ARGN})
  target_compile_options(${name} PRIVATE -Wall -Wextra)
  target_include_directories(${name} SYSTEM PRIVATE "${ORT_ROOT}/include")
  target_link_libraries(${name} PRIVATE "${ORT_LIB}" PkgConfig::FFTW3F PkgConfig::SNDFILE)
  set_target_properties(${name} PROPERTIES BUILD_RPATH "${ORT_ROOT}/lib")
endfunction()

speechlift_executable(ort_smoke ort_smoke.cpp)
speechlift_executable(speechlift_cpp main.cpp stream.cpp)
speechlift_executable(stream_check stream_check.cpp stream.cpp)
