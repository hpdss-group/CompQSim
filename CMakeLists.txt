cmake_minimum_required(VERSION 3.21)

project(compqsim
  VERSION 0.1.0
  DESCRIPTION "CompQSim - a compression-centric quantum circuit simulator"
  LANGUAGES CXX)

option(COMPQSIM_BUILD_HIP "Build the optional HIP backend (requires Hygon DTK)" OFF)
option(COMPQSIM_WITH_HIPSZ
       "Build the hipSZ compression adapter (requires a hipSZ install; enabled via the \
dtk-hip-*-hipsz presets, never by directory sniffing)" OFF)
option(COMPQSIM_WITH_HIPPFPL "Build pinned hipPFPL compression algorithms" OFF)
option(COMPQSIM_WITH_MPI
       "Build the distributed execution layer (requires OpenMPI). Enables \
compqsim_dist (the sole simulate() implementation) and the MPI test suite" OFF)
option(COMPQSIM_WITH_TESTS "Build tests" ON)
option(COMPQSIM_WITH_EXAMPLES "Build examples" ON)

# ---------------------------------------------------------------------------
# 契约检查/性能统计双开关。正式构建信任调用者,诊断通信与纯
# 统计不进入执行路径;契约检查默认跟随 Debug 构建类型,统计默认关闭
# (需要统计时用临时构建目录开启重建,见 scripts/run_tests.sh 的 extended 档)。
# 同一次 MPI 作业必须使用一致构建 —— 调用前提,不做运行期检查。
set(COMPQSIM_CONTRACT_CHECKS_DEFAULT OFF)
string(TOUPPER "${CMAKE_BUILD_TYPE}" _compqsim_build_type_upper)
if(_compqsim_build_type_upper STREQUAL "DEBUG")
  set(COMPQSIM_CONTRACT_CHECKS_DEFAULT ON)
endif()
unset(_compqsim_build_type_upper)
option(COMPQSIM_ENABLE_CONTRACT_CHECKS
       "Check internal SPMD contracts (query digest, plan fingerprint, wire \
validation, exchange readiness); trusted-off in release builds"
       ${COMPQSIM_CONTRACT_CHECKS_DEFAULT})
option(COMPQSIM_ENABLE_PROFILING
       "Collect run statistics and reduce them inside simulate()"
       OFF)
option(COMPQSIM_BUILD_BENCHMARKS
       "Build gate-kernel and blocked-sim benchmarks (standalone; not ctest entries)" OFF)
option(COMPQSIM_RESEARCH_CODEC_SCAN_SYNC
       "Research only: fuse known ABS input checks and defer quality readback" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM
       "Research only: accumulate H angles by root-sum-square; no fidelity guarantee" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH
       "Research only: derive calibrated ABS search range from modeled norm budget" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA
       "Research only: damp budget proposals using observed model mismatch" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION
       "Research only: interpolate dynamic ABS proposals in logarithmic coordinates" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK
       "Research only: update dynamic confidence from error ratios and remaining H budget" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK
       "Research only: apply budget feedback when proposing the final stage" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN
       "Research only: rescue a rejected final PFPLraw H/ABS AoS candidate by norm compensation" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY
       "Research only: recover invalid ABS candidates from a physical tolerance anchor" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_TERMINAL_H_CENTER
       "Research only: center the existing final gained packet's modeled raw-H interval" OFF)
option(COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN
       "Research only: enable per-stage PFPLraw compensation for planar packets" OFF)
set(COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN "0" CACHE STRING
    "Research per-stage PFPLraw H/ABS AoS compensation: 0 off, 1 rescue, 2 always")
if(NOT COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN MATCHES "^[012]$")
  message(FATAL_ERROR "Stage norm gain must be 0, 1 or 2")
endif()
set(COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT "100" CACHE STRING
    "Research H angle budget utilization: 100 legacy, 99 or 98 strict upper limit")
if(NOT COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT MATCHES "^(100|99|98)$")
  message(FATAL_ERROR "Research angle usage must be 100, 99 or 98")
endif()
set(COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE "0" CACHE STRING
    "Research compensated response: 0 legacy, 1 retry and feedback, 2 dual next-stage prediction")
if(NOT COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE MATCHES "^[012]$")
  message(FATAL_ERROR "Research compensated response must be 0, 1 or 2")
endif()
if(NOT COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE STREQUAL "0" AND
   (NOT COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN STREQUAL "1" OR
    NOT COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA))
  message(FATAL_ERROR "Compensated response requires stage rescue and dynamic lambda")
endif()
set(COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT "98" CACHE STRING
    "Research compensated retry response margin: 98, 92 or 90 percent; angular usage unchanged")
set_property(CACHE COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT PROPERTY STRINGS 98 92 90)
if(NOT COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT MATCHES "^(98|92|90)$")
  message(FATAL_ERROR "Compensated retry percent must be 98, 92 or 90")
endif()
if(NOT COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT STREQUAL "98" AND
   (COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE STREQUAL "0" OR
    (NOT COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT STREQUAL "98" AND
     (COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM OR
      NOT COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT STREQUAL "100"))))
  message(FATAL_ERROR "Tuned compensated retry requires response mode 1 or 2 and angular usage 98 (or triangle 100)")
endif()
if(COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY AND
   (NOT COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE STREQUAL "2" OR
    (NOT COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT STREQUAL "98" AND
     (COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM OR
      NOT COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT STREQUAL "100")) OR
    NOT COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT STREQUAL "90"))
  message(FATAL_ERROR "Invalid recovery requires dual response and retry90 with angle98 or triangle angle100")
endif()
set_property(SOURCE benchmark/circuit/circuit_bench.cpp tests/benchmark/circuit_bench_helpers_tests.cpp
  APPEND PROPERTY COMPILE_DEFINITIONS
  COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=${COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT}
  COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT=${COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT})
if(COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK AND NOT COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK)
  message(FATAL_ERROR "Terminal feedback requires budget feedback")
endif()
if(COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK AND NOT COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION)
  message(FATAL_ERROR "Budget feedback requires logarithmic dynamic interpolation")
endif()
if(COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION AND NOT COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA)
  message(FATAL_ERROR "Log interpolation requires dynamic lambda")
endif()
if(COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA AND NOT COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH)
  message(FATAL_ERROR "Dynamic lambda requires modeled budget search")
endif()
set(COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP "0" CACHE STRING
    "Research dynamic-lambda first upward proposal cap: 0 (unlimited) or 3")
if(NOT COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP MATCHES "^(0|3)$")
  message(FATAL_ERROR "Research first growth cap must be 0 or 3")
endif()
if(NOT COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP STREQUAL "0" AND
   NOT COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA)
  message(FATAL_ERROR "First growth cap requires dynamic lambda")
endif()
set_property(SOURCE src/runtime/window_driver.cpp benchmark/circuit/circuit_bench.cpp
  tests/benchmark/circuit_bench_helpers_tests.cpp
  tests/hip/stage_norm_runtime_tests.cpp
  APPEND PROPERTY COMPILE_DEFINITIONS
  COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_INVALID_RECOVERY}>
  COMPQSIM_RESEARCH_FIDELITY_LOW_RESPONSE_POLICY=0
  COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE=${COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RESPONSE}
  COMPQSIM_RESEARCH_FIDELITY_NORM_BOTTLENECK_ONLY=1
  COMPQSIM_RESEARCH_FIDELITY_TERMINAL_H_CENTER=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_TERMINAL_H_CENTER}>
  COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_PLANAR_STAGE_GAIN}>
  COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN=${COMPQSIM_RESEARCH_FIDELITY_STAGE_NORM_GAIN}
  COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP=${COMPQSIM_RESEARCH_FIDELITY_FIRST_GROWTH_CAP}
  COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_LOG_INTERPOLATION}>
  COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_BUDGET_FEEDBACK}>
  COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_TERMINAL_FEEDBACK}>
  COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_TERMINAL_NORM_GAIN}>)
set(COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP "2" CACHE STRING
    "Research ordinary-stage H predictor growth cap (2, 3, or 4); terminal cap stays 4")
if(NOT COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP MATCHES "^[234]$")
  message(FATAL_ERROR "Research fidelity growth cap must be 2, 3, or 4")
endif()
set_property(SOURCE src/compression/error_control.cpp benchmark/circuit/circuit_bench.cpp
  tests/unit/square_sum_research_tests.cpp tests/benchmark/circuit_bench_helpers_tests.cpp
  APPEND PROPERTY COMPILE_DEFINITIONS
  COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP=${COMPQSIM_RESEARCH_FIDELITY_GROWTH_CAP})
if(COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM)
  message(WARNING "Research H root-sum-square model enabled: this is not a fidelity certificate")
endif()

# 配置单源:库与测试统一链接本目标、统一读取 src/build_config.hpp,
# 不存在第二套开关宏。
add_library(compqsim_build_config INTERFACE)
target_compile_definitions(compqsim_build_config INTERFACE
  COMPQSIM_CONTRACT_CHECKS=$<BOOL:${COMPQSIM_ENABLE_CONTRACT_CHECKS}>
  COMPQSIM_RESEARCH_CODEC_SCAN_SYNC=$<BOOL:${COMPQSIM_RESEARCH_CODEC_SCAN_SYNC}>
  COMPQSIM_PROFILING=$<BOOL:${COMPQSIM_ENABLE_PROFILING}>)

enable_testing()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(COMPQSIM_BUILD_HIP)
  set(CMAKE_HIP_STANDARD 17)
  set(CMAKE_HIP_STANDARD_REQUIRED ON)
  enable_language(HIP)
endif()

# ---------------------------------------------------------------------------
# Generated version header (<compqsim/version.hpp> lands in the build tree).
configure_file(
  include/compqsim/version.hpp.in
  ${CMAKE_CURRENT_BINARY_DIR}/include/compqsim/version.hpp
  @ONLY)

# ---------------------------------------------------------------------------
# Core library: pure C++17, no HIP / MPI / compression-library dependency.
# COMPQSIM_BUILD_HIP=OFF 时工厂 stub 编入本库;=ON 时强符号唯一存在于
# compqsim_hip(漏链即构建期 undefined reference,无运行期注册)。
# 执行会话 stub 同理:COMPQSIM_WITH_MPI=OFF 时编入本库(调用即抛错),
# =ON 时真实现唯一存在于 compqsim_dist —— 编译期互斥。
set(COMPQSIM_CORE_SOURCES
  src/backend/backend_info.cpp
  src/backend/prepare_gates.cpp
  src/compression/block_format.cpp
  src/compression/error_control.cpp
  src/core/layout.cpp
  src/core/options.cpp
  src/frontend/circuit_builder.cpp
  src/frontend/circuit_dump.cpp
  src/frontend/circuit_validation.cpp
  src/frontend/qasm_parser.cpp
  src/memory/memory_manager.cpp
  src/planner/gate_semantics.cpp
  src/planner/plan_validation.cpp
  src/planner/planner.cpp
  src/runtime/device_binding.cpp
  src/runtime/group_operation.cpp
  src/runtime/plan_digest.cpp
  src/runtime/runtime.cpp
  src/runtime/window_admission.cpp
  src/state/compressed_state.cpp)
if(NOT COMPQSIM_BUILD_HIP)
  list(APPEND COMPQSIM_CORE_SOURCES src/backend/execution_context_stub.cpp)
endif()
if(NOT COMPQSIM_WITH_MPI)
  list(APPEND COMPQSIM_CORE_SOURCES
    src/runtime/execution_session_stub.cpp
    src/runtime/result_stub.cpp
    src/runtime/simulate_stub.cpp)
endif()
add_library(compqsim ${COMPQSIM_CORE_SOURCES})
add_library(compqsim::compqsim ALIAS compqsim)
target_link_libraries(compqsim PRIVATE compqsim_build_config)
target_compile_features(compqsim PUBLIC cxx_std_17)
target_include_directories(compqsim
  PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_BINARY_DIR}/include>)
target_compile_definitions(compqsim PRIVATE COMPQSIM_HAS_HIP=$<BOOL:${COMPQSIM_BUILD_HIP}>)
target_compile_definitions(compqsim PRIVATE
  COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT=${COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT}
  COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=${COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT}
  COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM}>)
target_compile_definitions(compqsim PRIVATE
  COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH}>
    COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA}>)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(compqsim PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Optional HIP backend. HIP headers never leave src/backend/hip and tests/hip;
# everything the rest of the project sees stays HIP-type-free.
if(COMPQSIM_BUILD_HIP)
  # Runtime link interface. Prefer the DTK CMake package; fall back to an
  # explicit library lookup so consumers of compqsim_hip link the HIP runtime.
  find_package(hip CONFIG QUIET
    PATHS ${HIP_PATH} $ENV{HIP_PATH} ${ROCM_PATH} $ENV{ROCM_PATH}
    PATH_SUFFIXES lib/cmake/hip)
  if(TARGET hip::host)
    add_library(compqsim_hip_runtime INTERFACE)
    target_link_libraries(compqsim_hip_runtime INTERFACE hip::host)
  else()
    find_library(COMPQSIM_HIP_RUNTIME_LIB
      NAMES amdhip64 galaxyhip
      PATHS ${HIP_PATH} $ENV{HIP_PATH} ${ROCM_PATH} $ENV{ROCM_PATH}
      PATH_SUFFIXES hip/lib lib
      NO_DEFAULT_PATH)
    if(NOT COMPQSIM_HIP_RUNTIME_LIB)
      message(FATAL_ERROR
        "compqsim: HIP runtime library not found; set HIP_PATH/ROCM_PATH "
        "(e.g. /opt/dtk-26.04 and /opt/dtk-26.04/hip) via CMakeUserPresets.json")
    endif()
    add_library(compqsim_hip_runtime INTERFACE)
    target_link_libraries(compqsim_hip_runtime INTERFACE ${COMPQSIM_HIP_RUNTIME_LIB})
  endif()

  if(COMPQSIM_WITH_HIPPFPL)
    include(cmake/hippfpl.cmake)
  endif()
  if(COMPQSIM_WITH_HIPSZ)
    # 显式 preset 开启;默认查找 vendored 安装,可用 -DHIPSZ_ROOT 覆盖。
    set(COMPQSIM_HIPSZ_ROOT "${HIPSZ_ROOT}")
    if(NOT COMPQSIM_HIPSZ_ROOT)
      set(COMPQSIM_HIPSZ_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/third-party/hipSZ/install")
    endif()
    find_package(hipSZ CONFIG REQUIRED PATHS "${COMPQSIM_HIPSZ_ROOT}/cmake")
  endif()

  set(COMPQSIM_HIP_SOURCES
    src/backend/hip/context_devices.hip
    src/backend/hip/device_allocator.hip
    src/backend/hip/execution_context.hip
    src/backend/hip/executor.hip
    src/backend/hip/hip_backend.hip
    src/backend/hip/hip_smoke.hip
    src/backend/hip/planar_codec.hip)
  if(COMPQSIM_WITH_HIPPFPL)
    list(APPEND COMPQSIM_HIP_SOURCES src/backend/hip/native_workspace.hip)
  endif()
  if(COMPQSIM_WITH_HIPSZ)
    list(APPEND COMPQSIM_HIP_SOURCES src/backend/hip/hipsz_codec.hip)
  endif()
  add_library(compqsim_hip ${COMPQSIM_HIP_SOURCES})
  target_link_libraries(compqsim_hip
    PUBLIC compqsim::compqsim compqsim_hip_runtime
    PRIVATE compqsim_build_config)
  target_compile_definitions(compqsim_hip PRIVATE
    COMPQSIM_HIPSZ=$<BOOL:${COMPQSIM_WITH_HIPSZ}>
    COMPQSIM_HIPPFPL=$<BOOL:${COMPQSIM_WITH_HIPPFPL}>
    HIP_ENABLE_WARP_SYNC_BUILTINS)
  if(COMPQSIM_WITH_HIPPFPL)
    target_link_libraries(compqsim_hip PUBLIC compqsim::hippfpl)
  endif()
  if(COMPQSIM_WITH_HIPSZ)
    target_link_libraries(compqsim_hip PUBLIC hipSZ::hipSZ_static)
  endif()
  if(CMAKE_HIP_COMPILER_ID MATCHES "Clang")
    target_compile_options(compqsim_hip PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

# ---------------------------------------------------------------------------
# Communication base (always built; MPI-free): wire format + loopback transport.
# Runtime 只描述块传输;聚合/打包/线格式在此层(MPI 请求与描述协商留在
# compqsim_dist 的 MPI 实现内 —— check_deps 守卫 <mpi.h> 边界)。
add_library(compqsim_comm
  src/communication/exchange.cpp
  src/communication/wire_format.cpp
  src/communication/loopback_exchange.cpp)
target_link_libraries(compqsim_comm
  PUBLIC compqsim::compqsim
  PRIVATE compqsim_build_config)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(compqsim_comm PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Distributed execution layer (COMPQSIM_WITH_MPI=ON)。
# simulate()/SimulationResult 的唯一实现在此(旧单进程实现已删除);
# CPU 无 MPI 构建由 core 内 stub 提供编译期互斥的报错实现。
if(COMPQSIM_WITH_MPI)
  find_package(MPI REQUIRED)
  add_library(compqsim_dist
    src/communication/mpi_session.cpp
    src/communication/mpi_exchange.cpp
    src/runtime/distributed_result.cpp
    src/runtime/distributed_simulator.cpp
    src/runtime/window_driver.cpp)
  target_link_libraries(compqsim_dist
    PUBLIC compqsim::compqsim compqsim_comm MPI::MPI_CXX
    PRIVATE compqsim_build_config)
  target_compile_definitions(compqsim_dist PRIVATE
    COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM}>
    COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA}>)
  if(COMPQSIM_BUILD_HIP)
    target_link_libraries(compqsim_dist PUBLIC compqsim_hip)
  endif()
  if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
    target_compile_options(compqsim_dist PRIVATE -Wall -Wextra -Wpedantic)
  endif()
endif()

# ---------------------------------------------------------------------------
# CLI (thin entry; no simulation logic of its own).
add_executable(compqsim_cli apps/compqsim_cli.cpp)
target_link_libraries(compqsim_cli PRIVATE compqsim::compqsim compqsim_build_config)
if(COMPQSIM_BUILD_HIP)
  target_link_libraries(compqsim_cli PRIVATE compqsim_hip)
endif()
if(COMPQSIM_WITH_MPI)
  target_link_libraries(compqsim_cli PRIVATE compqsim_dist)
  target_compile_definitions(compqsim_cli PRIVATE COMPQSIM_CLI_HAS_DIST=1)
endif()

# ---------------------------------------------------------------------------
# Circuit-level end-to-end benchmark (统一电路基准入口:冻结 MQT 电路 +
# 结构化 JSONL + 预热/重复计时协议;外层 sweep 见 benchmark/circuit/scripts/)。
# 调用 simulate() 集体入口 → 要求 HIP+MPI;standalone,不注册 ctest。
# 顶层注册(不依赖 COMPQSIM_WITH_TESTS)。
if(COMPQSIM_BUILD_BENCHMARKS)
  # Independent FP64 oracle for frozen-circuit benchmarks; CPU only.
  find_package(OpenMP REQUIRED COMPONENTS CXX)
  add_executable(compqsim_reference_export benchmark/circuit/reference_export.cpp)
  target_link_libraries(compqsim_reference_export PRIVATE compqsim::compqsim OpenMP::OpenMP_CXX)
  target_include_directories(compqsim_reference_export PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
endif()
if(COMPQSIM_BUILD_BENCHMARKS AND COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_MPI)
  add_executable(compqsim_circuit_bench benchmark/circuit/circuit_bench.cpp)
  target_link_libraries(compqsim_circuit_bench
    PRIVATE compqsim_hip compqsim_dist compqsim_build_config)
  target_compile_definitions(compqsim_circuit_bench PRIVATE
    COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM}>)
  target_compile_definitions(compqsim_circuit_bench PRIVATE
    COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH}>
    COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA=$<BOOL:${COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA}>)
endif()
if(COMPQSIM_BUILD_BENCHMARKS AND COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_HIPPFPL)
  # Research-only pipe bridge; reuses the guarded production codec unchanged.
  add_executable(compqsim_research_roundtrip benchmark/research/pfpl_roundtrip.hip)
  target_link_libraries(compqsim_research_roundtrip PRIVATE compqsim_hip)
endif()

# ---------------------------------------------------------------------------
# Examples: programmatic use of the public API (session + simulate; requires
# the HIP+MPI engine build — 四配置矩阵中的唯一执行配置). Run in ctest
# (exit code 0, singleton).
if(COMPQSIM_WITH_EXAMPLES AND COMPQSIM_WITH_MPI AND COMPQSIM_BUILD_HIP)
  foreach(example IN ITEMS bell ghz)
    add_executable(example_${example} examples/cpp/${example}.cpp)
    target_link_libraries(example_${example}
      PRIVATE compqsim::compqsim compqsim_dist compqsim_build_config)
    add_test(NAME example_${example} COMMAND example_${example})
    set_tests_properties(example_${example} PROPERTIES LABELS "premerge;e2e;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu")
  endforeach()

  # 冻结基线复现工具(随仓库交付;utils/correctness/verify_baseline.sh 的比对
  # 后端,完整验收第 4 腿必需)。
  add_executable(compqsim_baseline_dump utils/correctness/baseline_dump.cpp)
  target_link_libraries(compqsim_baseline_dump
    PRIVATE compqsim::compqsim compqsim_dist compqsim_hip compqsim_build_config)
endif()

# ---------------------------------------------------------------------------
# Build-time check: every public header compiles standalone (one TU each).
add_library(compqsim_public_headers STATIC
  tests/headers/circuit.tu.cpp
  tests/headers/circuit_builder.tu.cpp
  tests/headers/circuit_validation.tu.cpp
  tests/headers/execution_session.tu.cpp
  tests/headers/options.tu.cpp
  tests/headers/qasm.tu.cpp
  tests/headers/result.tu.cpp
  tests/headers/simulator.tu.cpp
  tests/headers/version.tu.cpp)
target_link_libraries(compqsim_public_headers PUBLIC compqsim::compqsim)

# ---------------------------------------------------------------------------
# Tests.
if(COMPQSIM_WITH_TESTS)
  include(cmake/dependencies.cmake)

  add_executable(compqsim_invalid_recovery_tests tests/unit/invalid_recovery_tests.cpp
    src/compression/error_control.cpp)
  target_include_directories(compqsim_invalid_recovery_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(compqsim_invalid_recovery_tests PRIVATE
    COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT=90
    COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=98
    COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1 COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=1)
  target_link_libraries(compqsim_invalid_recovery_tests PRIVATE Catch2::Catch2WithMain)
  add_test(NAME invalid_recovery_control COMMAND compqsim_invalid_recovery_tests)
  set_tests_properties(invalid_recovery_control PROPERTIES LABELS "research;cpu")

  # Dedicated current-policy triangle regression. Do not reuse the RSS-only
  # compensated-response targets as evidence for this accumulation model.
  add_executable(compqsim_linear_angle_control_tests
    tests/unit/linear_angle_control_tests.cpp src/compression/error_control.cpp)
  target_include_directories(compqsim_linear_angle_control_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(compqsim_linear_angle_control_tests PRIVATE
    COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT=90
    COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=98
    COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1
    COMPQSIM_RESEARCH_FIDELITY_DYNAMIC_LAMBDA=1
    COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=0)
  target_link_libraries(compqsim_linear_angle_control_tests PRIVATE Catch2::Catch2WithMain)
  add_test(NAME linear_angle_control COMMAND compqsim_linear_angle_control_tests)
  set_tests_properties(linear_angle_control PROPERTIES LABELS "research;cpu")

  add_executable(compqsim_compensated_response_tests tests/unit/compensated_response_tests.cpp
    tests/unit/compensated_response_path_tests.cpp tests/unit/response_selection_tests.cpp
    src/compression/error_control.cpp)
  target_include_directories(compqsim_compensated_response_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(compqsim_compensated_response_tests PRIVATE
    COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT=98
    COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=98
    COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1
    COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=1)
  target_link_libraries(compqsim_compensated_response_tests PRIVATE Catch2::Catch2WithMain)
  add_test(NAME compensated_response_control COMMAND compqsim_compensated_response_tests)
  set_tests_properties(compensated_response_control PROPERTIES LABELS "research;cpu")

  # Preserve the complete default-98 regression and add only focused margin
  # geometry checks for the two new local retry settings. All use angular q=98.
  foreach(retry_percent IN ITEMS 92 90)
    set(retry_margin_test compqsim_compensated_retry_margin_tests_${retry_percent})
    add_executable(${retry_margin_test} tests/unit/compensated_response_tests.cpp
      src/compression/error_control.cpp)
    target_include_directories(${retry_margin_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${retry_margin_test} PRIVATE
      COMPQSIM_RESEARCH_FIDELITY_COMPENSATED_RETRY_PERCENT=${retry_percent}
      COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=98
      COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1
      COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=1)
    target_link_libraries(${retry_margin_test} PRIVATE Catch2::Catch2WithMain)
    add_test(NAME compensated_retry_margin_${retry_percent}
      COMMAND ${retry_margin_test} "[compensated_retry_margin]")
    set_tests_properties(compensated_retry_margin_${retry_percent}
      PROPERTIES LABELS "research;cpu")
  endforeach()

  foreach(usage IN ITEMS 100 99 98)
    set(angle_usage_test compqsim_fidelity_angle_usage_tests_${usage})
    add_executable(${angle_usage_test} tests/unit/fidelity_angle_usage_tests.cpp
      src/compression/error_control.cpp)
    target_include_directories(${angle_usage_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${angle_usage_test} PRIVATE
      COMPQSIM_RESEARCH_FIDELITY_ANGLE_USAGE_PERCENT=${usage}
      COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1
      COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=1)
    target_link_libraries(${angle_usage_test} PRIVATE Catch2::Catch2WithMain)
    add_test(NAME fidelity_angle_usage_${usage} COMMAND ${angle_usage_test})
    set_tests_properties(fidelity_angle_usage_${usage} PROPERTIES LABELS "research;cpu")
  endforeach()

  foreach(accumulation IN ITEMS 0 1)
    set(stage_norm_test compqsim_stage_norm_control_tests_${accumulation})
    add_executable(${stage_norm_test} tests/unit/stage_norm_control_tests.cpp
      src/compression/error_control.cpp)
    target_include_directories(${stage_norm_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${stage_norm_test} PRIVATE
      COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1
      COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=${accumulation})
    target_link_libraries(${stage_norm_test} PRIVATE Catch2::Catch2WithMain)
    add_test(NAME stage_norm_control_${accumulation} COMMAND ${stage_norm_test})
    set_tests_properties(stage_norm_control_${accumulation} PROPERTIES LABELS "research;cpu")
  endforeach()

  add_executable(compqsim_norm_gain_research_tests tests/unit/norm_gain_research_tests.cpp
    tests/unit/terminal_gain_target_tests.cpp
    src/compression/error_control.cpp)
  target_include_directories(compqsim_norm_gain_research_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(compqsim_norm_gain_research_tests PRIVATE Catch2::Catch2WithMain)
  add_test(NAME norm_gain_research_control COMMAND compqsim_norm_gain_research_tests)
  set_tests_properties(norm_gain_research_control PROPERTIES LABELS "research;cpu")

  # Isolated empirical-model tests do not alter the production unit-test oracle.
  add_executable(compqsim_square_sum_research_tests
    tests/unit/square_sum_research_tests.cpp
    src/compression/error_control.cpp)
  target_include_directories(compqsim_square_sum_research_tests
    PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_compile_definitions(compqsim_square_sum_research_tests
    PRIVATE COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=1)
  target_link_libraries(compqsim_square_sum_research_tests PRIVATE Catch2::Catch2WithMain)
  add_test(NAME square_sum_research_control COMMAND compqsim_square_sum_research_tests)
  set_tests_properties(square_sum_research_control PROPERTIES LABELS "research;cpu")
  add_executable(compqsim_dynamic_lambda_tests tests/unit/dynamic_lambda_research_tests.cpp)
  target_include_directories(compqsim_dynamic_lambda_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
  target_link_libraries(compqsim_dynamic_lambda_tests PRIVATE Catch2::Catch2WithMain)
  add_test(NAME dynamic_lambda_research COMMAND compqsim_dynamic_lambda_tests)
  set_tests_properties(dynamic_lambda_research PROPERTIES LABELS "research;cpu")
  foreach(accumulation IN ITEMS 0 1)
    set(budget_test compqsim_budget_search_tests_${accumulation})
    add_executable(${budget_test} tests/unit/budget_search_research_tests.cpp
      src/compression/error_control.cpp)
    target_include_directories(${budget_test} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_compile_definitions(${budget_test} PRIVATE
      COMPQSIM_RESEARCH_FIDELITY_BUDGET_SEARCH=1
      COMPQSIM_RESEARCH_FIDELITY_SQUARE_SUM=${accumulation})
    target_link_libraries(${budget_test} PRIVATE Catch2::Catch2WithMain)
    add_test(NAME budget_search_research_${accumulation} COMMAND ${budget_test})
    set_tests_properties(budget_search_research_${accumulation} PROPERTIES LABELS "research;cpu")
  endforeach()

  if(COMPQSIM_BUILD_BENCHMARKS)
    add_executable(compqsim_reference_large_tests tests/benchmark/reference_large_tests.cpp)
    target_link_libraries(compqsim_reference_large_tests
      PRIVATE compqsim::compqsim Catch2::Catch2WithMain OpenMP::OpenMP_CXX)
    add_test(NAME reference_large COMMAND compqsim_reference_large_tests)
    set_tests_properties(reference_large PROPERTIES LABELS "fast;cpu;benchmark")
    find_package(Python3 COMPONENTS Interpreter REQUIRED)
    add_test(NAME corpus_bench_helpers
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/circuit/scripts/test_corpus_bench.py)
    set_tests_properties(corpus_bench_helpers PROPERTIES LABELS "fast;cpu;benchmark")
    if(COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_MPI)
      add_executable(compqsim_circuit_bench_helpers_tests
        tests/benchmark/circuit_bench_helpers_tests.cpp)
      target_link_libraries(compqsim_circuit_bench_helpers_tests
        PRIVATE compqsim_hip compqsim_dist compqsim_build_config Catch2::Catch2WithMain)
      add_test(NAME circuit_bench_helpers COMMAND compqsim_circuit_bench_helpers_tests)
      set_tests_properties(circuit_bench_helpers PROPERTIES LABELS "fast;cpu;benchmark")
    endif()
  endif()

  # 依赖方向守卫(HIP/hipSZ/MPI 头文件边界)挂进 ctest:原先仅由
  # run_checks.sh 手动调用,漏跑不设防(scripts/check_deps.sh 自身只读)。
  add_test(NAME deps_guard
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_deps.sh)
    set_tests_properties(deps_guard PROPERTIES LABELS "fast;cpu;guard")

  add_executable(compqsim_tests
    tests/unit/backend_info_tests.cpp
    tests/unit/builder_tests.cpp
    tests/unit/circuit_validation_tests.cpp
    tests/unit/device_binding_tests.cpp
    tests/unit/distribution_tests.cpp
    tests/unit/executor_prepare_tests.cpp
    tests/unit/error_control_tests.cpp
    tests/unit/fidelity_prediction_tests.cpp
    tests/unit/layout_tests.cpp
    tests/unit/memory_admission_contract_tests.cpp
    tests/unit/memory_pool_tests.cpp
    tests/unit/options_tests.cpp
    tests/unit/plan_digest_tests.cpp
    tests/unit/planner_tests.cpp
    tests/unit/qasm_tests.cpp
    tests/unit/simulate_tests.cpp
    tests/unit/state_tests.cpp
    tests/unit/state_gain_tests.cpp
    tests/unit/window_admission_tests.cpp
    tests/unit/window_scheduler_tests.cpp
    tests/unit/wire_format_tests.cpp
    tests/unit/loopback_e2e_tests.cpp)
  target_link_libraries(compqsim_tests
    PRIVATE compqsim::compqsim compqsim_comm Catch2::Catch2WithMain
            compqsim_build_config)
  if(COMPQSIM_BUILD_HIP)
    # 执行工厂强符号:HIP 构建下单元测试同样链接 compqsim_hip。
    target_link_libraries(compqsim_tests PRIVATE compqsim_hip)
    target_compile_definitions(compqsim_tests PRIVATE COMPQSIM_TESTS_HAS_HIP=1)
  endif()
  if(COMPQSIM_WITH_MPI)
    target_compile_definitions(compqsim_tests PRIVATE COMPQSIM_TESTS_HAS_MPI=1)
    target_link_libraries(compqsim_tests PRIVATE compqsim_dist)
  endif()
  target_include_directories(compqsim_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(compqsim_tests PRIVATE
    COMPQSIM_TESTS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  # 单词标签:Catch2 发现宏的 PROPERTIES 传递会拆散分号列表,
# 逐用例只挂档位标签(类型/运行域维度由具名注册承载)。
  catch_discover_tests(compqsim_tests PROPERTIES LABELS fast)

  set(_compqsim_cli_test_mode "")
  if(NOT COMPQSIM_BUILD_HIP OR NOT COMPQSIM_WITH_MPI)
    set(_compqsim_cli_test_mode cpu-only)
  endif()
  add_test(NAME cli_frontend_tests
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/cli_tests.sh
            $<TARGET_FILE:compqsim_cli> ${CMAKE_CURRENT_SOURCE_DIR}/tests/data ${_compqsim_cli_test_mode})
    set_tests_properties(cli_frontend_tests PROPERTIES LABELS "fast;cpu;cli")

  # MPI 进程测试(COMPQSIM_WITH_MPI=ON;一可执行一集体场景,经 wrapper 以
  # np∈{1,2,3} 注册 —— 1=self fast path,2=偶数,3=奇数/非 2 幂已覆盖,
  # 更大规模属 dist 矩阵(np 4/8);超时/root 授权/退出码聚合见
  # tests/mpi/run_mpi.sh)。
  if(COMPQSIM_WITH_MPI)
    add_executable(compqsim_mpi_tests
      tests/mpi/main.cpp
      tests/mpi/session_contract_tests.cpp
      tests/mpi/exchange_tests.cpp)
    target_link_libraries(compqsim_mpi_tests
      PRIVATE compqsim_dist Catch2::Catch2 compqsim_build_config)
    target_include_directories(compqsim_mpi_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    foreach(np 1 2 3)
      add_test(NAME mpi_tests_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_mpi_tests>)
      set_tests_properties(mpi_tests_np${np} PROPERTIES LABELS "premerge;mpi;session"
        RESOURCE_LOCK "compqsim_gpu")
    endforeach()

    # 会话生命周期契约(独立可执行:owned 重入拒绝 / borrowed 不碰 MPI)。
    add_executable(compqsim_mpi_finalize_tests tests/mpi/finalize_lifecycle_tests.cpp)
    target_link_libraries(compqsim_mpi_finalize_tests
      PRIVATE compqsim_dist compqsim_build_config)
    add_test(NAME mpi_finalize_lifecycle_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_mpi_finalize_tests>)
    set_tests_properties(mpi_finalize_lifecycle_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
    add_executable(compqsim_mpi_borrowed_tests tests/mpi/borrowed_session_tests.cpp)
    target_link_libraries(compqsim_mpi_borrowed_tests
      PRIVATE compqsim_dist compqsim_build_config)
    add_test(NAME mpi_borrowed_session_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_mpi_borrowed_tests>)
    set_tests_properties(mpi_borrowed_session_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
    # finalize 前置守卫:未完成交换轮 → 抛错且会话可恢复。np=1 走
    # self fast path;np=2 使 Release 构建也经真实线传输完成该轮(拒绝
    # finalize 后通信域确未释放的 MPI 层证据不再仅限契约构建)。
    add_executable(compqsim_mpi_open_round_tests tests/mpi/finalize_open_round_tests.cpp)
    target_link_libraries(compqsim_mpi_open_round_tests
      PRIVATE compqsim_dist compqsim_build_config)
    add_test(NAME mpi_finalize_open_round_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_mpi_open_round_tests>)
    set_tests_properties(mpi_finalize_open_round_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
    add_test(NAME mpi_finalize_open_round_tests_np2
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_mpi_open_round_tests>)
    set_tests_properties(mpi_finalize_open_round_tests_np2 PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")

    # 多节点验收驱动:拓扑/挂起/中止路径由
    # scripts/run_dist_multinode.sh 按腿调用,不注册 ctest(挂起驱动靠
    # wrapper 超时收尾);通信域隔离注册 np=2(单节点亦可运行)。
    add_executable(compqsim_topology_driver tests/mpi/topology_driver.cpp)
    target_link_libraries(compqsim_topology_driver
      PRIVATE compqsim_dist compqsim_build_config)
    add_executable(compqsim_hang_driver tests/mpi/hang_driver.cpp)
    target_link_libraries(compqsim_hang_driver
      PRIVATE compqsim_dist compqsim_build_config)
    add_executable(compqsim_exchange_abort_driver tests/mpi/exchange_abort_driver.cpp)
    target_link_libraries(compqsim_exchange_abort_driver
      PRIVATE compqsim_dist compqsim_build_config)
    add_executable(compqsim_comm_isolation_tests tests/mpi/comm_isolation_tests.cpp)
    target_link_libraries(compqsim_comm_isolation_tests
      PRIVATE compqsim_dist compqsim_build_config)
    add_test(NAME mpi_comm_isolation_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_comm_isolation_tests>)
    set_tests_properties(mpi_comm_isolation_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")

    # 可检测故障注入(np=2;位翻转静默损坏不在 v1 声称范围)。契约类
    # 场景随解码检查门控 —— 仅契约构建注册为 ctest(run_tests.sh
    # premerge/extended 的 Debug 腿即含该注册)。
    add_executable(compqsim_wire_fault_tests tests/mpi/wire_fault_tests.cpp)
    target_link_libraries(compqsim_wire_fault_tests
      PRIVATE compqsim_dist compqsim_build_config)
    if(COMPQSIM_ENABLE_CONTRACT_CHECKS)
      add_test(NAME wire_fault_tests
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
                $<TARGET_FILE:compqsim_wire_fault_tests> all)
    set_tests_properties(wire_fault_tests PROPERTIES LABELS "premerge;mpi;wire" RESOURCE_LOCK "compqsim_gpu")
    endif()

    # 集体通信探针(固定场景逐区间精确计数,验证正式构建
    # 未引入诊断通信)。驱动经链接序(拦截库先于 libmpi)把 MPI 集体符号
    # 解析到拦截库,拦截库直转 PMPI_*;仅双关皆关的正式构建注册为
    # ctest(run_tests.sh 的 extended 档执行)。
    add_library(compqsim_collective_probe SHARED
      tests/mpi/collective_probe/probe_interposer.cpp)
    target_link_libraries(compqsim_collective_probe PRIVATE MPI::MPI_CXX)
    add_executable(compqsim_collective_probe_tests
      tests/mpi/collective_probe/probe_driver.cpp)
    target_link_libraries(compqsim_collective_probe_tests
      PRIVATE compqsim_collective_probe compqsim_dist compqsim_build_config)
    if(COMPQSIM_BUILD_HIP)
      # HIP 构建下补链具体执行工厂(stub 已编入核心库,HIP-less MPI
      # 配置只链 compqsim_dist —— 与 topology/hang 等驱动同口径)。
      target_link_libraries(compqsim_collective_probe_tests PRIVATE compqsim_hip)
    endif()
    target_include_directories(compqsim_collective_probe_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    # 断言口径 = 正式路径(契约检查关、统计关;统计构建会合法增加三次
    # 统计归约):仅双关皆关的构建注册为日常 ctest;Debug/统计构建由
    # run_tests.sh 的 premerge/extended 档覆盖。
    if(NOT COMPQSIM_ENABLE_CONTRACT_CHECKS AND NOT COMPQSIM_ENABLE_PROFILING)
      add_test(NAME collective_probe_tests
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
                $<TARGET_FILE:compqsim_collective_probe_tests> assert)
    set_tests_properties(collective_probe_tests PROPERTIES LABELS "extended;mpi;probe" RESOURCE_LOCK "compqsim_gpu")
    endif()
  endif()

  # 分布式执行正确性矩阵(需要 HIP+MPI:一卡一 rank,np∈{1,2,4,8})。
  if(COMPQSIM_WITH_MPI AND COMPQSIM_BUILD_HIP)
    add_executable(compqsim_dist_tests
      tests/dist/main.cpp
      tests/dist/dist_exec_tests.cpp)
    target_link_libraries(compqsim_dist_tests
      PRIVATE compqsim_dist compqsim_hip Catch2::Catch2 compqsim_build_config)
    target_include_directories(compqsim_dist_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    target_compile_definitions(compqsim_dist_tests
      PRIVATE
        COMPQSIM_TESTS_WITH_HIPSZ=$<BOOL:${COMPQSIM_WITH_HIPSZ}>
        COMPQSIM_TESTS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
    # 收集粒度:np1/2 的非语料用例进 premerge(~[mqt24],24q 档归
    # extended);np4/8 全量进 extended(规模/rank 专有风险)。
    foreach(np 1 2)
      add_test(NAME dist_exec_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_dist_tests> "~[mqt24]")
      set_tests_properties(dist_exec_np${np} PROPERTIES LABELS "premerge;dist;hip;mpi"
        RESOURCE_LOCK "compqsim_gpu")
    endforeach()
    foreach(np 4 8)
      add_test(NAME dist_exec_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_dist_tests>)
      set_tests_properties(dist_exec_np${np} PROPERTIES LABELS "extended;dist;hip;mpi"
        RESOURCE_LOCK "compqsim_gpu")
    endforeach()

    # 冻结基线复核(extended;分片调度与完整性检查在
    # utils/correctness/verify_baseline.sh。首参传 dump 二进制路径即进入
    # ctest 模式:反推构建目录并自动发现可见卡,不另建调度/比对实现)。
    if(COMPQSIM_WITH_EXAMPLES AND COMPQSIM_WITH_HIPSZ)
      add_test(NAME verify_baseline
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/utils/correctness/verify_baseline.sh
                $<TARGET_FILE:compqsim_baseline_dump>)
      set_tests_properties(verify_baseline PROPERTIES LABELS "extended;baseline;hip;mpi"
        TIMEOUT 3600 RESOURCE_LOCK "compqsim_gpu")
    endif()
  endif()

  # 语料测试：与普通单元测试同样无条件注册；必需语料缺失时明确失败。
  # (24q digest 档的入库副本在 tests/data/qasm/corpus/mqt24/，由生成器
  # 发布；dist 端到端与冻结基线消费该副本，前端结构校验随 MQT 清单走。)
  add_executable(compqsim_corpus_tests
    tests/corpus/frontend_corpus_mqt.cpp)
  target_link_libraries(compqsim_corpus_tests
    PRIVATE compqsim::compqsim Catch2::Catch2WithMain compqsim_build_config)
  target_include_directories(compqsim_corpus_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
  target_compile_definitions(compqsim_corpus_tests PRIVATE
    COMPQSIM_TESTS_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tests/data")
  # frontend_corpus_mqt 在 COMPQSIM_MQT_CORPUS_DIR 未设置时 SKIP；Catch2 对
  # "全部跳过"默认返回退出码 4，此处放行为成功（仅限本目标；主测试目标
  # 仍保持零收集/未匹配即失败）。测试收集数量由 ctest -N 核对。
  catch_discover_tests(compqsim_corpus_tests EXTRA_ARGS --allow-running-no-tests PROPERTIES LABELS extended)

  if(COMPQSIM_BUILD_HIP)
    # Device smoke test: minimal kernel launch + readback verification.
    add_executable(compqsim_hip_smoke_test tests/hip/hip_smoke_test.cpp)
    target_link_libraries(compqsim_hip_smoke_test
      PRIVATE compqsim_hip compqsim_build_config)
    add_test(NAME hip_smoke COMMAND compqsim_hip_smoke_test)
    set_tests_properties(hip_smoke PROPERTIES LABELS "premerge;component;hip" RESOURCE_LOCK "compqsim_gpu")

    # Dense executor numerical tests (Catch2; plain add_test, no build-time
    # discovery — running the binary needs the device and DTK runtime libs).
    # dense executor 的完整语料重跑已删除:kernel 数学由 executor_hip_tests
    # 的基矢/全门矩阵覆盖,生产路径金值由 hip_runtime_corpus(simulate)
    # 承担(删除-替代关系见 tests/COVERAGE.md)。
    add_executable(compqsim_hip_executor_tests
      tests/hip/executor_hip_tests.cpp)
    target_link_libraries(compqsim_hip_executor_tests
      PRIVATE compqsim_hip Catch2::Catch2WithMain compqsim_build_config)
    target_include_directories(compqsim_hip_executor_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME hip_executor_kernel COMMAND compqsim_hip_executor_tests)
    set_tests_properties(hip_executor_kernel PROPERTIES LABELS "premerge;component;hip"
      RESOURCE_LOCK "compqsim_gpu")

    # Blocked-runtime tests: manual plans + public simulate() + MQT gold values
    # through the production blocked path。simulate() 为 SPMD 集体
    # —— 这些测试只在 HIP+MPI 构建注册,经 session main 以 singleton 运行。
    if(COMPQSIM_WITH_MPI)
      set(COMPQSIM_RUNTIME_TEST_SOURCES
        tests/hip/mpi/runtime_tests_main.cpp
        tests/hip/d4_executor_tests.cpp
        tests/hip/memory_device_tests.cpp
        tests/hip/runtime_raw_tests.cpp
        tests/hip/simulate_corpus_hip.cpp
        tests/hip/simulate_public_tests.cpp)
      if(COMPQSIM_WITH_HIPSZ)
        list(APPEND COMPQSIM_RUNTIME_TEST_SOURCES tests/hip/hipsz_runtime_tests.cpp)
      endif()
      add_executable(compqsim_hip_runtime_tests ${COMPQSIM_RUNTIME_TEST_SOURCES})
      target_link_libraries(compqsim_hip_runtime_tests
        PRIVATE compqsim_hip compqsim_dist Catch2::Catch2 compqsim_build_config)
      target_include_directories(compqsim_hip_runtime_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      target_compile_definitions(compqsim_hip_runtime_tests
        PRIVATE COMPQSIM_TESTS_WITH_HIPSZ=$<BOOL:${COMPQSIM_WITH_HIPSZ}>)
      add_test(NAME hip_runtime_core
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
                $<TARGET_FILE:compqsim_hip_runtime_tests> "~[corpus]")
      set_tests_properties(hip_runtime_core PROPERTIES LABELS "premerge;e2e;hip;mpi"
        RESOURCE_LOCK "compqsim_gpu")
      add_test(NAME hip_runtime_corpus
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
                $<TARGET_FILE:compqsim_hip_runtime_tests> "[corpus]")
      set_tests_properties(hip_runtime_corpus PROPERTIES LABELS "extended;corpus;hip;mpi"
        RESOURCE_LOCK "compqsim_gpu")
    endif()

    if(COMPQSIM_WITH_HIPSZ)
      # hipSZ 数值与缓冲契约测试(仅 ON 构建)。
      add_executable(compqsim_hipsz_tests tests/hip/hipsz_contract_tests.cpp)
      target_link_libraries(compqsim_hipsz_tests
        PRIVATE compqsim_hip Catch2::Catch2WithMain compqsim_build_config)
      target_include_directories(compqsim_hipsz_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      add_test(NAME hipsz_contract_tests COMMAND compqsim_hipsz_tests)
    set_tests_properties(hipsz_contract_tests PROPERTIES LABELS "premerge;component;hip;hipsz" RESOURCE_LOCK "compqsim_gpu")
    endif()

    if(COMPQSIM_WITH_HIPSZ OR COMPQSIM_WITH_HIPPFPL)
      add_executable(compqsim_planar_codec_tests tests/hip/planar_codec_tests.cpp)
      target_link_libraries(compqsim_planar_codec_tests PRIVATE compqsim_hip Catch2::Catch2WithMain compqsim_build_config)
      target_include_directories(compqsim_planar_codec_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      target_compile_definitions(compqsim_planar_codec_tests PRIVATE
        COMPQSIM_TESTS_WITH_HIPPFPL=$<BOOL:${COMPQSIM_WITH_HIPPFPL}>
        COMPQSIM_TESTS_WITH_HIPSZ=$<BOOL:${COMPQSIM_WITH_HIPSZ}>)
      add_test(NAME planar_codec_contract COMMAND compqsim_planar_codec_tests)
      set_tests_properties(planar_codec_contract PROPERTIES LABELS "premerge;hip;component" RESOURCE_LOCK "compqsim_gpu")
    endif()
    if(COMPQSIM_WITH_HIPPFPL AND COMPQSIM_WITH_HIPSZ AND COMPQSIM_WITH_MPI)
      add_executable(compqsim_compression_tests tests/dist/main.cpp tests/hip/compression_integration_tests.cpp
                     tests/hip/compression_transaction_tests.cpp tests/hip/fidelity_aos_tests.cpp
                     tests/hip/result_gain_tests.cpp tests/hip/stage_norm_runtime_tests.cpp
                     tests/hip/fidelity_prediction_tests.cpp)
      target_link_libraries(compqsim_compression_tests PRIVATE compqsim_hip compqsim_dist Catch2::Catch2 compqsim_build_config)
      target_include_directories(compqsim_compression_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      foreach(np 1 2 4)
        add_test(NAME compression_matrix_np${np}
          COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                  $<TARGET_FILE:compqsim_compression_tests>)
        set_tests_properties(compression_matrix_np${np} PROPERTIES LABELS "extended;hip;mpi;compression" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 600)
      endforeach()
      add_test(NAME compression_boundaries_np4
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 4
                $<TARGET_FILE:compqsim_compression_tests> "[boundary],[lifetime]")
      set_tests_properties(compression_boundaries_np4 PROPERTIES LABELS "extended;hip;mpi;compression" RESOURCE_LOCK "compqsim_gpu")
    endif()

    # Gate-kernel benchmark (standalone; intentionally NOT a ctest entry;
    # 默认 OFF,correctness 检查不被迫编译 benchmark —— 按需显式开启)。
    if(COMPQSIM_BUILD_BENCHMARKS)
    add_executable(compqsim_gate_bench benchmark/gate_kernel/gate_bench.hip)
    target_link_libraries(compqsim_gate_bench
      PRIVATE compqsim_hip compqsim_build_config)
    endif()

    # 旧 compqsim_blocked_bench 已删除(2026-10-15):四组对照/查询档由顶层
    # compqsim_circuit_bench 统一承担;等价性复核与迁移留档见
    # benchmark/circuit/MIGRATION.md。
  endif()
endif()
