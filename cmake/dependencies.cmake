# External test dependencies. Fetch pinned versions; offline machines can
# point COMPQSIM_CATCH2_SOURCE at a local source tree instead.
include(FetchContent)

set(COMPQSIM_CATCH2_TAG "v3.5.2" CACHE STRING "Catch2 git tag to fetch")
set(COMPQSIM_CATCH2_SOURCE "" CACHE PATH "Local Catch2 source tree (offline alternative to fetching)")

if(COMPQSIM_CATCH2_SOURCE)
  FetchContent_Declare(Catch2 SOURCE_DIR "${COMPQSIM_CATCH2_SOURCE}")
else()
  FetchContent_Declare(Catch2
    GIT_REPOSITORY https://github.com/catchorg/Catch2.git
    GIT_TAG ${COMPQSIM_CATCH2_TAG}
    GIT_SHALLOW TRUE)
endif()
FetchContent_MakeAvailable(Catch2)

# Make catch_discover_tests available (documented FetchContent integration).
list(APPEND CMAKE_MODULE_PATH "${catch2_SOURCE_DIR}/extras")
include(Catch)
