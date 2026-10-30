# Build the pinned native library in CompQSim's build tree. The dependency
# checkout is read-only; neither its makefiles nor prebuilt archives are used.
include_guard(GLOBAL)

set(COMPQSIM_HIPPFPL_SOURCE_DIR "" CACHE PATH
    "Local hipPFPL source checkout at 7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8")
if(NOT COMPQSIM_HIPPFPL_SOURCE_DIR)
  message(FATAL_ERROR "compqsim: set COMPQSIM_HIPPFPL_SOURCE_DIR to the pinned hipPFPL checkout")
endif()
get_property(_hippfpl_languages GLOBAL PROPERTY ENABLED_LANGUAGES)
if(NOT "HIP" IN_LIST _hippfpl_languages OR NOT TARGET compqsim_hip_runtime)
  message(FATAL_ERROR "compqsim: include hippfpl.cmake after enabling HIP and creating compqsim_hip_runtime")
endif()
file(REAL_PATH "${COMPQSIM_HIPPFPL_SOURCE_DIR}" _hippfpl_root)
find_package(Git REQUIRED)
set(_hippfpl_git "${GIT_EXECUTABLE}" -c "safe.directory=${_hippfpl_root}" -C "${_hippfpl_root}")
execute_process(COMMAND ${_hippfpl_git} rev-parse HEAD
  RESULT_VARIABLE _hippfpl_result OUTPUT_VARIABLE _hippfpl_revision
  ERROR_VARIABLE _hippfpl_error OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _hippfpl_result EQUAL 0 OR
   NOT _hippfpl_revision STREQUAL "7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8")
  message(FATAL_ERROR "compqsim: hipPFPL must be at pinned revision 7c09bcdfafa65d1c8ae6da2dc06cf5d4aa7798a8: ${_hippfpl_error}")
endif()
# Documentation changes under docs/ are allowed. All native implementation and
# public headers must still match the pinned source used by workspace accounting.
execute_process(COMMAND ${_hippfpl_git} status --porcelain --untracked-files=all -- include src codecs makefile
  RESULT_VARIABLE _hippfpl_result OUTPUT_VARIABLE _hippfpl_changes
  ERROR_VARIABLE _hippfpl_error OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _hippfpl_result EQUAL 0 OR NOT _hippfpl_changes STREQUAL "")
  message(FATAL_ERROR "compqsim: hipPFPL native source differs from the pinned checkout: ${_hippfpl_changes}${_hippfpl_error}")
endif()
# Reconfigure on source/header edits so a subsequent build also rechecks the pin.
file(GLOB_RECURSE _hippfpl_inputs CONFIGURE_DEPENDS
  "${_hippfpl_root}/include/*.hpp" "${_hippfpl_root}/include/*.h"
  "${_hippfpl_root}/src/*.hip" "${_hippfpl_root}/src/*.h" "${_hippfpl_root}/src/*.hpp"
  "${_hippfpl_root}/codecs/*.hip" "${_hippfpl_root}/codecs/*.cuh"
  "${_hippfpl_root}/codecs/*.h" "${_hippfpl_root}/codecs/*.hpp")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_hippfpl_inputs} "${_hippfpl_root}/makefile" "${_hippfpl_root}/codecs/Pcodec/Makefile")

add_library(compqsim_pcodec STATIC
  "${_hippfpl_root}/codecs/Pcodec/src/codec.hip"
  "${_hippfpl_root}/codecs/Pcodec/src/native_f32.hip"
  "${_hippfpl_root}/codecs/Pcodec/src/native_f64.hip")
target_include_directories(compqsim_pcodec PRIVATE
  "${_hippfpl_root}/codecs/Pcodec/include"
  "${_hippfpl_root}/codecs/Pcodec/src/detail")
target_compile_definitions(compqsim_pcodec PRIVATE HIP_ENABLE_WARP_SYNC_BUILTINS)
target_compile_options(compqsim_pcodec PRIVATE -O3 -ffp-contract=off)
target_link_libraries(compqsim_pcodec PUBLIC compqsim_hip_runtime)

add_library(compqsim_hippfpl STATIC
  "${_hippfpl_root}/codecs/unified/codec.hip"
  "${_hippfpl_root}/codecs/pfpl_native/codec.hip"
  "${_hippfpl_root}/codecs/pfpl_native/encode_f32.hip"
  "${_hippfpl_root}/codecs/pfpl_native/decode_f32.hip"
  "${_hippfpl_root}/codecs/pfpl_native/encode_f64.hip"
  "${_hippfpl_root}/codecs/pfpl_native/decode_f64.hip"
  "${_hippfpl_root}/codecs/pfpl_native/raw_encode_f32.hip"
  "${_hippfpl_root}/codecs/pfpl_native/raw_decode_f32.hip"
  "${_hippfpl_root}/codecs/pfpl_native/raw_encode_f64.hip"
  "${_hippfpl_root}/codecs/pfpl_native/raw_decode_f64.hip"
  "${_hippfpl_root}/codecs/pfpl_native/xor_encode_f32.hip"
  "${_hippfpl_root}/codecs/pfpl_native/xor_decode_f32.hip"
  "${_hippfpl_root}/codecs/pfpl_native/xor_encode_f64.hip"
  "${_hippfpl_root}/codecs/pfpl_native/xor_decode_f64.hip")
add_library(compqsim::hippfpl ALIAS compqsim_hippfpl)
target_include_directories(compqsim_hippfpl
  PUBLIC "${_hippfpl_root}/include"
  PRIVATE "${_hippfpl_root}/src" "${_hippfpl_root}/codecs/Pcodec/include")
target_compile_definitions(compqsim_hippfpl PRIVATE
  HIP_ENABLE_WARP_SYNC_BUILTINS THRUST_DEVICE_SYSTEM=THRUST_DEVICE_SYSTEM_HIP)
target_compile_options(compqsim_hippfpl PRIVATE
  -O3 -ffp-contract=off -fopenmp
  "SHELL:-Xarch_host -march=native" "SHELL:-Xarch_host -mno-fma")
# -fopenmp is a native-TU compile option, not a HIP consumer link option.
# Propagating it to DTK's HIP linker makes ordinary Host archives (e.g. Catch2)
# enter OpenMP offload linking. Link only the toolchain's Host runtime instead.
get_filename_component(_hippfpl_compiler_bin "${CMAKE_HIP_COMPILER}" DIRECTORY)
get_filename_component(_hippfpl_toolchain "${_hippfpl_compiler_bin}/../.." ABSOLUTE)
find_library(_hippfpl_host_openmp NAMES omp
  HINTS "${_hippfpl_toolchain}/dcc/lib" "${_hippfpl_toolchain}/llvm/lib"
        "${_hippfpl_toolchain}/lib"
  NO_DEFAULT_PATH REQUIRED)
target_link_libraries(compqsim_hippfpl PUBLIC
  compqsim_pcodec compqsim_hip_runtime "${_hippfpl_host_openmp}")
set_target_properties(compqsim_pcodec compqsim_hippfpl PROPERTIES
  HIP_STANDARD 17 HIP_STANDARD_REQUIRED ON POSITION_INDEPENDENT_CODE ON
  ARCHIVE_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/hippfpl")
