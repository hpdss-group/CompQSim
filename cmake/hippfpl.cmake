# Build the pinned native library in CompQSim's build tree. The dependency
# checkout is read-only; neither its makefiles nor prebuilt archives are used.
include_guard(GLOBAL)

set(COMPQSIM_HIPPFPL_SOURCE_DIR "" CACHE PATH
    "Local hipPFPL source checkout at eb68f44076276cc313d86d1518c30041bc52a3aa")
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
   NOT _hippfpl_revision STREQUAL "eb68f44076276cc313d86d1518c30041bc52a3aa")
  message(FATAL_ERROR "compqsim: hipPFPL must be at pinned revision eb68f44076276cc313d86d1518c30041bc52a3aa: ${_hippfpl_error}")
endif()
# Documentation changes under docs/ are allowed. All native implementation and
# public headers must still match the pinned source used by workspace accounting.
execute_process(COMMAND ${_hippfpl_git} status --porcelain --untracked-files=all -- include src cmake CMakeLists.txt
  RESULT_VARIABLE _hippfpl_result OUTPUT_VARIABLE _hippfpl_changes
  ERROR_VARIABLE _hippfpl_error OUTPUT_STRIP_TRAILING_WHITESPACE)
if(NOT _hippfpl_result EQUAL 0 OR NOT _hippfpl_changes STREQUAL "")
  message(FATAL_ERROR "compqsim: hipPFPL native source differs from the pinned checkout: ${_hippfpl_changes}${_hippfpl_error}")
endif()
# Reconfigure on source/header edits so a subsequent build also rechecks the pin.
file(GLOB_RECURSE _hippfpl_inputs CONFIGURE_DEPENDS
  "${_hippfpl_root}/include/*.hpp" "${_hippfpl_root}/include/*.h"
  "${_hippfpl_root}/src/*.hip" "${_hippfpl_root}/src/*.h" "${_hippfpl_root}/src/*.hpp"
  "${_hippfpl_root}/cmake/*.cmake")
set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS
  ${_hippfpl_inputs} "${_hippfpl_root}/CMakeLists.txt")

# The dependency owns the Raw FP32 implementation and its compiler/link flags.
# Excluding its default targets keeps SDK tests and unused scalar modes out of
# CompQSim's ordinary all target.
add_subdirectory("${_hippfpl_root}" "${CMAKE_CURRENT_BINARY_DIR}/hippfpl" EXCLUDE_FROM_ALL)
if(NOT TARGET hippfpl::raw_fp32)
  message(FATAL_ERROR "compqsim: pinned hipPFPL must provide hippfpl::raw_fp32")
endif()
add_library(compqsim_hippfpl INTERFACE)
add_library(compqsim::hippfpl ALIAS compqsim_hippfpl)
target_link_libraries(compqsim_hippfpl INTERFACE hippfpl::raw_fp32)
