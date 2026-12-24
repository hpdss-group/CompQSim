cmake_minimum_required(VERSION 3.21)

project(compqsim
  VERSION 0.1.0
  DESCRIPTION "CompQSim - a compression-centric quantum circuit simulator"
  LANGUAGES CXX)

option(COMPQSIM_BUILD_HIP "Build the optional HIP backend (requires Hygon DTK)" OFF)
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
# Removed experiment knobs must not silently select another algorithm.
foreach(_compqsim_retired IN ITEMS
    COMPQSIM_WITH_HIPSZ COMPQSIM_HIPSZ_ROOT HIPSZ_ROOT
    COMPQSIM_WITH_HIPSZP HIPSZP_ROOT
    COMPQSIM_WITH_HIPPFPL COMPQSIM_HIPPFPL_SOURCE_DIR COMPQSIM_HIPPFPL_EXPERIMENT_OVERLAY)
  if(DEFINED ${_compqsim_retired})
    message(FATAL_ERROR "${_compqsim_retired} was removed; use --fidelity-profile")
  endif()
endforeach()
unset(_compqsim_retired)
get_cmake_property(_compqsim_cache_variables CACHE_VARIABLES)
foreach(_compqsim_option IN LISTS _compqsim_cache_variables)
  if(_compqsim_option MATCHES "^COMPQSIM_RESEARCH_")
    message(FATAL_ERROR
      "${_compqsim_option} was removed; use the four fixed --fidelity-profile configurations")
  endif()
endforeach()
unset(_compqsim_option)
unset(_compqsim_cache_variables)

# 配置单源:库与测试统一链接本目标、统一读取 src/build_config.hpp,
# 不存在第二套开关宏。
add_library(compqsim_build_config INTERFACE)
target_compile_definitions(compqsim_build_config INTERFACE
  COMPQSIM_CONTRACT_CHECKS=$<BOOL:${COMPQSIM_ENABLE_CONTRACT_CHECKS}>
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
  src/compression/quality/alias_selection.cpp
  src/compression/block_format.cpp
  src/core/startup_env.cpp
  src/compression/envelope_format.cpp
  src/core/layout.cpp
  src/core/options.cpp
  src/frontend/circuit_builder.cpp
  src/frontend/circuit_dump.cpp
  src/frontend/circuit_validation.cpp
  src/frontend/qasm_lexer.cpp
  src/frontend/qasm_parser.cpp
  src/memory/memory_manager.cpp
  src/planner/circuit_simplifier.cpp
  src/planner/gate_semantics.cpp
  src/planner/plan_validation.cpp
  src/planner/product_prior.cpp
  src/planner/planner.cpp
  src/planner/layer_schedule.cpp
  src/planner/stage_beam.cpp
  src/runtime/device_binding.cpp
  src/runtime/plan_digest.cpp
  src/runtime/runtime.cpp
  src/runtime/window_admission.cpp
  src/runtime/source_retirement.cpp
  src/runtime/window_costs.cpp
  src/runtime/schedule_cost.cpp
  src/runtime/placement_search.cpp
  src/runtime/window_forecast.cpp
  src/runtime/stage_route.cpp
  src/state/compressed_state.cpp)
# ---------------------------------------------------------------------------
# Centralized Capability & Factory Selection Matrix (Task 11):
# Keep all 6 *_stub.cpp files in their owning modules, and govern every
# compile-time mutually exclusive factory selection from this single table:
#   1. HIP backend factories (ExecutionContext/QueryContext/DeviceAllocator/devices):
#        HIP=ON  -> compqsim_hip (execution_context.hip + device_allocator.hip + context_devices.hip)
#        HIP=OFF -> compqsim     (execution_context_stub.cpp + device_allocator_stub.cpp)
#   2. MPI runtime factories (ExecutionSession/SimulationResult/simulate):
#        MPI=ON  -> compqsim_dist (mpi_session.cpp + distributed_result.cpp + distributed_simulator.cpp)
#        MPI=OFF -> compqsim      (execution_session_stub.cpp + result_stub.cpp + simulate_stub.cpp)
#   3. Device bulk transport factory (DeviceBulkTransport/generate_rccl_unique_id):
#        HIP=ON  & MPI=ON  -> compqsim_hip  (rccl_transport.hip)
#        HIP=OFF & MPI=ON  -> compqsim_dist (device_bulk_transport_stub.cpp)
#        MPI=OFF           -> neither compiled (no distributed caller)
set(COMPQSIM_CORE_STUB_SOURCES "")
set(COMPQSIM_DIST_BULK_STUB_SOURCES "")
set(COMPQSIM_HIP_BULK_IMPL_SOURCES "")
if(NOT COMPQSIM_BUILD_HIP)
  list(APPEND COMPQSIM_CORE_STUB_SOURCES
    src/backend/execution_context_stub.cpp
    src/memory/device_allocator_stub.cpp)
endif()
if(NOT COMPQSIM_WITH_MPI)
  list(APPEND COMPQSIM_CORE_STUB_SOURCES
    src/runtime/execution_session_stub.cpp
    src/runtime/result_stub.cpp
    src/runtime/simulate_stub.cpp)
endif()
if(COMPQSIM_WITH_MPI)
  if(COMPQSIM_BUILD_HIP)
    set(COMPQSIM_HIP_BULK_IMPL_SOURCES src/backend/hip/comm/rccl_transport.hip)
  else()
    set(COMPQSIM_DIST_BULK_STUB_SOURCES src/communication/device_bulk_transport_stub.cpp)
  endif()
endif()
if(COMPQSIM_HIP_BULK_IMPL_SOURCES AND COMPQSIM_DIST_BULK_STUB_SOURCES)
  message(FATAL_ERROR "CompQSim internal CMake error: bulk transport impl and stub both enabled")
endif()
message(STATUS "CompQSim capability matrix: HIP=${COMPQSIM_BUILD_HIP}, MPI=${COMPQSIM_WITH_MPI}, core_stubs=${COMPQSIM_CORE_STUB_SOURCES}")
list(APPEND COMPQSIM_CORE_SOURCES ${COMPQSIM_CORE_STUB_SOURCES})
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
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(compqsim PRIVATE -Wall -Wextra -Wpedantic)
endif()

# Host operators share the core data model and have no HIP or MPI dependency.
add_library(compqsim_gate_ops STATIC
  src/backend/gate_group.cpp
  src/backend/prepare_gates.cpp)
add_library(compqsim::gate_ops ALIAS compqsim_gate_ops)
target_link_libraries(compqsim_gate_ops PUBLIC compqsim::compqsim)

add_library(compqsim_fidelity_ops STATIC
  src/compression/error_control.cpp
  src/compression/stage_fidelity.cpp)
add_library(compqsim::fidelity_ops ALIAS compqsim_fidelity_ops)
target_include_directories(compqsim_fidelity_ops PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_compile_features(compqsim_fidelity_ops PUBLIC cxx_std_17)

add_library(compqsim_group_ops STATIC
  src/runtime/group_operation.cpp
  src/runtime/reload_group.cpp)
add_library(compqsim::group_ops ALIAS compqsim_group_ops)
target_link_libraries(compqsim_group_ops
  PUBLIC compqsim::gate_ops
  PRIVATE compqsim_build_config)

set_target_properties(compqsim_gate_ops compqsim_fidelity_ops compqsim_group_ops
  PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  foreach(operator_target IN ITEMS compqsim_gate_ops compqsim_fidelity_ops compqsim_group_ops)
    target_compile_options(${operator_target} PRIVATE -Wall -Wextra -Wpedantic)
  endforeach()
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

  add_library(compqsim_native_codec STATIC
    src/backend/hip/codec/engine/batch_codec.hip
    src/backend/hip/codec/engine/encode.hip
    src/backend/hip/codec/engine/decode.hip)
  add_library(compqsim::native_codec ALIAS compqsim_native_codec)
  target_include_directories(compqsim_native_codec
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/src>)
  target_link_libraries(compqsim_native_codec PUBLIC compqsim_hip_runtime)
  target_compile_features(compqsim_native_codec PUBLIC cxx_std_17)
  target_compile_definitions(compqsim_native_codec PRIVATE HIP_ENABLE_WARP_SYNC_BUILTINS)
  target_compile_options(compqsim_native_codec PRIVATE
    -O3 -ffp-contract=off
    "SHELL:-Xarch_host -march=native" "SHELL:-Xarch_host -mno-fma")
  set_target_properties(compqsim_native_codec PROPERTIES POSITION_INDEPENDENT_CODE ON)

  add_library(compqsim_hip_gate_ops STATIC
    src/backend/hip/gate/executor.hip
    src/backend/hip/gate/executor_aos_cached.hip
    src/backend/hip/gate/executor_aos_streaming.hip
    src/backend/hip/gate/executor_soa.hip)
  add_library(compqsim::hip_gate_ops ALIAS compqsim_hip_gate_ops)
  target_link_libraries(compqsim_hip_gate_ops PUBLIC compqsim::gate_ops compqsim_hip_runtime)

  add_library(compqsim_hip_codec_ops STATIC
    src/backend/hip/codec/planar_codec.hip
    src/backend/hip/codec/planar_codec_nominate.cpp
    src/backend/hip/codec/planar_codec_public.hip
    src/backend/hip/codec/native_structure_codec.hip
    src/backend/hip/codec/native_prekey_rate.hip
    src/backend/hip/codec/native_template_engine.hip
    src/backend/hip/codec/native_real_wire.hip
    src/backend/hip/codec/native_orbit_alias.hip)
  add_library(compqsim::hip_codec_ops ALIAS compqsim_hip_codec_ops)
  target_link_libraries(compqsim_hip_codec_ops
    PUBLIC compqsim::compqsim compqsim::fidelity_ops compqsim_hip_runtime
    PRIVATE compqsim::native_codec compqsim_build_config)

  add_library(compqsim_hip
    src/backend/hip/session/context_devices.hip
    src/backend/hip/session/device_allocator.hip
    src/backend/hip/session/execution_context.hip
    src/backend/hip/session/execution_context_codec.hip
    src/backend/hip/session/execution_context_quality.cpp
    src/backend/hip/session/hip_backend.hip
    src/runtime/schedule_cost_native.cpp)
  target_link_libraries(compqsim_hip
    PUBLIC compqsim::compqsim compqsim_hip_runtime
    PRIVATE compqsim::hip_gate_ops compqsim::hip_codec_ops
            compqsim::fidelity_ops compqsim_build_config)

  if(COMPQSIM_WITH_MPI)
    # HIP+MPI 硬依赖 librccl(计划 C10):找不到即 FATAL_ERROR,不静默降级。
    # HIP-only(无 MPI)零 RCCL:rccl_transport 不进构建,工厂无引用方。
    find_path(COMPQSIM_RCCL_INCLUDE_DIR rccl/rccl.h
      HINTS "$ENV{ROCM_PATH}/include" /opt/dtk/include /opt/dtk-26.04/include)
    find_library(COMPQSIM_RCCL_LIBRARY NAMES rccl
      HINTS "$ENV{ROCM_PATH}/lib" /opt/dtk/lib /opt/dtk-26.04/lib)
    if(NOT COMPQSIM_RCCL_INCLUDE_DIR OR NOT COMPQSIM_RCCL_LIBRARY)
      message(FATAL_ERROR
        "COMPQSIM_WITH_MPI=ON + HIP requires librccl (rccl/rccl.h + librccl); "
        "set ROCM_PATH or install DTK RCCL.")
    endif()
    target_sources(compqsim_hip PRIVATE ${COMPQSIM_HIP_BULK_IMPL_SOURCES})
    target_include_directories(compqsim_hip PRIVATE ${COMPQSIM_RCCL_INCLUDE_DIR})
    target_link_libraries(compqsim_hip PRIVATE ${COMPQSIM_RCCL_LIBRARY})
  endif()

  set_target_properties(compqsim_hip_gate_ops compqsim_hip_codec_ops
    PROPERTIES POSITION_INDEPENDENT_CODE ON)
  foreach(hip_target IN ITEMS compqsim_hip compqsim_hip_gate_ops compqsim_hip_codec_ops)
    target_compile_definitions(${hip_target} PRIVATE HIP_ENABLE_WARP_SYNC_BUILTINS)
    if(CMAKE_HIP_COMPILER_ID MATCHES "Clang")
      target_compile_options(${hip_target} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
  endforeach()
endif()

# ---------------------------------------------------------------------------
# Communication base (always built; MPI-free): wire format.
# Runtime 只描述块传输;聚合/打包/线格式在此层(MPI 请求与描述协商留在
# compqsim_dist 的 MPI 实现内 —— check_deps 守卫 <mpi.h> 边界)。
# (Loopback transport is test-only; see compqsim_loopback_support below.)
add_library(compqsim_comm
  src/communication/exchange.cpp
  src/communication/bulk_wave_plan.cpp
  src/communication/rccl_directory.cpp)
target_link_libraries(compqsim_comm
  PUBLIC compqsim::compqsim
  PRIVATE compqsim_build_config)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(compqsim_comm PRIVATE -Wall -Wextra -Wpedantic)
endif()

# PayloadTransferPort 的 MemoryManager 适配器(步骤 4d 所有权注入):
# runtime 侧唯一实现,供 distributed_simulator 注入 MpiBlockExchange
# 及测试注入回环/线格式。无条件构建(CPU-only 测试同样需要)。
add_library(compqsim_payload_port STATIC
  src/runtime/memory_payload_port.cpp)
add_library(compqsim::payload_port ALIAS compqsim_payload_port)
target_link_libraries(compqsim_payload_port
  PUBLIC compqsim_comm
  PRIVATE compqsim::compqsim compqsim_build_config)
set_target_properties(compqsim_payload_port PROPERTIES POSITION_INDEPENDENT_CODE ON)
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(compqsim_payload_port PRIVATE -Wall -Wextra -Wpedantic)
endif()

# ---------------------------------------------------------------------------
# Distributed execution layer (COMPQSIM_WITH_MPI=ON)。
# simulate()/SimulationResult 的唯一实现在此(旧单进程实现已删除);
# CPU 无 MPI 构建由 core 内 stub 提供编译期互斥的报错实现。
if(COMPQSIM_WITH_MPI)
  find_package(MPI REQUIRED)
  add_library(compqsim_dist
    src/communication/mpi_session.cpp
    src/communication/rccl_exchange.cpp
    src/communication/rccl_op.cpp
    src/runtime/transport_setup.cpp
    src/runtime/distributed_result.cpp
    src/runtime/distributed_simulator.cpp
    src/runtime/orbit_alias_exchange.cpp
    src/runtime/window_alias.cpp
    src/runtime/window_driver.cpp
    src/runtime/window_pipeline.cpp)
  if(COMPQSIM_DIST_BULK_STUB_SOURCES)
    target_sources(compqsim_dist PRIVATE ${COMPQSIM_DIST_BULK_STUB_SOURCES})
  endif()
  target_link_libraries(compqsim_dist
    PUBLIC compqsim::compqsim compqsim_comm compqsim_payload_port MPI::MPI_CXX
    PRIVATE compqsim::group_ops compqsim::fidelity_ops compqsim_build_config)
  target_compile_definitions(compqsim_dist PRIVATE COMPQSIM_HAS_HIP=$<BOOL:${COMPQSIM_BUILD_HIP}>)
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
if(COMPQSIM_BUILD_BENCHMARKS AND NOT (COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_MPI))
  message(WARNING "COMPQSIM_BUILD_BENCHMARKS=ON but circuit bench requires HIP+MPI; compqsim_circuit_bench will not be built")
endif()
if(COMPQSIM_BUILD_BENCHMARKS AND COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_MPI)
  add_executable(compqsim_circuit_bench benchmark/circuit/circuit_bench.cpp)
  target_link_libraries(compqsim_circuit_bench
    PRIVATE compqsim_hip compqsim_dist compqsim_build_config)
  target_include_directories(compqsim_circuit_bench PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
endif()

if(COMPQSIM_BUILD_BENCHMARKS AND NOT COMPQSIM_BUILD_HIP)
  message(WARNING "COMPQSIM_BUILD_BENCHMARKS=ON but gate bench requires HIP; compqsim_gate_bench will not be built")
endif()
if(COMPQSIM_BUILD_BENCHMARKS AND COMPQSIM_BUILD_HIP)
  add_executable(compqsim_gate_bench benchmark/gate_kernel/gate_bench.hip)
  target_link_libraries(compqsim_gate_bench PRIVATE compqsim::hip_gate_ops compqsim_build_config)
endif()

# ---------------------------------------------------------------------------
# Examples: programmatic use of the public API (session + simulate; requires
# the HIP+MPI engine build — 四配置矩阵中的唯一执行配置). Run in ctest
# (exit code 0, singleton).
if(COMPQSIM_WITH_EXAMPLES AND NOT (COMPQSIM_WITH_MPI AND COMPQSIM_BUILD_HIP))
  message(WARNING "COMPQSIM_WITH_EXAMPLES=ON but examples require HIP+MPI; examples will not be built")
endif()
if(COMPQSIM_WITH_EXAMPLES AND COMPQSIM_WITH_MPI AND COMPQSIM_BUILD_HIP)
  foreach(example IN ITEMS bell ghz)
    add_executable(example_${example} examples/cpp/${example}.cpp)
    target_link_libraries(example_${example}
      PRIVATE compqsim::compqsim compqsim_dist compqsim_build_config)
    add_test(NAME example_${example} COMMAND example_${example})
    set_tests_properties(example_${example} PROPERTIES LABELS "premerge;e2e;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu")
    # Double-rank leg via the shared MPI wrapper (timeout + root allowance):
    # collective queries must run on every rank, not only rank 0.
    add_test(NAME example_${example}_np2
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:example_${example}>)
    set_tests_properties(example_${example}_np2 PROPERTIES LABELS "premerge;e2e;hip;mpi"
      RESOURCE_LOCK "compqsim_gpu" TIMEOUT 180)
  endforeach()

endif()

# ---------------------------------------------------------------------------
# Build-time check: every public header compiles standalone (one TU each).
if(COMPQSIM_WITH_TESTS)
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
endif()

# ---------------------------------------------------------------------------
# Tests.
if(COMPQSIM_WITH_TESTS)
  include(cmake/dependencies.cmake)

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
    add_test(NAME multicard_acceptance_helpers
      COMMAND ${Python3_EXECUTABLE}
              ${CMAKE_CURRENT_SOURCE_DIR}/benchmark/circuit/scripts/test_multicard_acceptance.py)
    set_tests_properties(multicard_acceptance_helpers PROPERTIES LABELS "fast;cpu;benchmark")
    if(COMPQSIM_BUILD_HIP AND COMPQSIM_WITH_MPI)
      add_executable(compqsim_circuit_bench_helpers_tests
        tests/benchmark/circuit_bench_helpers_tests.cpp)
      target_link_libraries(compqsim_circuit_bench_helpers_tests
        PRIVATE compqsim_hip compqsim_dist compqsim_build_config Catch2::Catch2WithMain)
      target_include_directories(compqsim_circuit_bench_helpers_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      add_test(NAME circuit_bench_helpers COMMAND compqsim_circuit_bench_helpers_tests)
      set_tests_properties(circuit_bench_helpers PROPERTIES LABELS "fast;cpu;benchmark")
    endif()
  endif()

  # 依赖方向守卫(HIP/native-codec/MPI 头文件边界)挂进 ctest:原先仅靠手动
  # 调用 check_deps.sh,漏跑不设防(脚本自身只读)。
  add_test(NAME deps_guard
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_deps.sh)
    set_tests_properties(deps_guard PROPERTIES LABELS "fast;cpu;guard")
  add_test(NAME env_gdr_test
    COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/env_gdr_test.sh)
    set_tests_properties(env_gdr_test PROPERTIES LABELS "fast;cpu;guard")

  # Test-only loopback transport (no production consumer): kept out of
  # compqsim_comm so shipped libraries carry no test scaffolding.
  add_library(compqsim_loopback_support STATIC
    src/communication/loopback_exchange.cpp)
  target_link_libraries(compqsim_loopback_support
    PUBLIC compqsim_comm
    PRIVATE compqsim_build_config)

  add_executable(compqsim_tests
    tests/unit/alias_selection_tests.cpp
    tests/unit/backend_info_tests.cpp
    tests/unit/builder_tests.cpp
    tests/unit/circuit_validation_tests.cpp
    tests/unit/circuit_simplifier_tests.cpp
    tests/unit/compression_env_tests.cpp
    tests/unit/device_binding_tests.cpp
    tests/unit/distribution_tests.cpp
    tests/unit/executor_prepare_tests.cpp
    tests/unit/error_control_tests.cpp
    tests/unit/group_operation_tests.cpp
    tests/unit/layout_tests.cpp
    tests/unit/memory_admission_contract_tests.cpp
    tests/unit/memory_pool_tests.cpp
    tests/unit/norm_gain_tests.cpp
    tests/unit/numeric_bound_tests.cpp
    tests/unit/options_tests.cpp
    tests/unit/plan_digest_tests.cpp
    tests/unit/planner_tests.cpp
    tests/unit/product_prior_tests.cpp
    tests/unit/layer_schedule_tests.cpp
    tests/unit/beam_tests.cpp
    tests/unit/stage_route_tests.cpp
    tests/unit/window_forecast_tests.cpp
    tests/unit/qasm_tests.cpp
    tests/unit/simulate_tests.cpp
    tests/unit/source_retirement_tests.cpp
    tests/unit/stage_fidelity_tests.cpp
    tests/unit/stage_quality_state_tests.cpp
    tests/unit/state_tests.cpp
    tests/unit/window_admission_tests.cpp
    tests/unit/window_costs_tests.cpp
    tests/unit/window_encoder_tests.cpp
    tests/unit/window_scheduler_tests.cpp
    tests/unit/scratch_peak_math_tests.cpp
    tests/unit/batch_width_selection_tests.cpp
    tests/unit/gate_program_tests.cpp
    tests/unit/pitch_nomination_tests.cpp
    tests/unit/bulk_wave_plan_tests.cpp
    tests/unit/rccl_directory_tests.cpp
    tests/unit/rccl_async_wait_tests.cpp
    tests/unit/read_lease_tests.cpp
    tests/unit/loopback_e2e_tests.cpp)
  target_link_libraries(compqsim_tests
    PRIVATE compqsim::compqsim compqsim_comm compqsim_loopback_support compqsim_payload_port
            Catch2::Catch2WithMain
            compqsim::gate_ops compqsim::fidelity_ops compqsim::group_ops compqsim_build_config)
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
  if(_compqsim_cli_test_mode)
    set_tests_properties(cli_frontend_tests PROPERTIES LABELS "fast;cpu;cli")
  else()
    set_tests_properties(cli_frontend_tests PROPERTIES
      LABELS "premerge;hip;cli" RESOURCE_LOCK "compqsim_gpu")
  endif()

  # MPI 进程测试(COMPQSIM_WITH_MPI=ON;一可执行一集体场景,经 wrapper 以
  # np∈{1,2,3} 注册 —— 1=self fast path,2=偶数,3=奇数/非 2 幂已覆盖,
  # 更大规模属 dist 矩阵(np 4/8);超时/root 授权/退出码聚合见
  # tests/mpi/run_mpi.sh)。
  if(COMPQSIM_WITH_MPI)
    # MPI 进程测试的统一环境(单节点、无 hostfile 注入);12s 版供 CLI 输入测试。
    set(_compqsim_mpi_test_env20
      "COMPQSIM_MPI_TIMEOUT=20;OMP_NUM_THREADS=1;COMPQSIM_MPI_HOSTFILE=;COMPQSIM_MPI_HOSTS=")
    set(_compqsim_mpi_test_env12
      "COMPQSIM_MPI_TIMEOUT=12;OMP_NUM_THREADS=1;COMPQSIM_MPI_HOSTFILE=;COMPQSIM_MPI_HOSTS=")
    # 单文件 MPI 驱动/探针的统一注册：compqsim_dist + build_config 为公共链接，
    # 附加库经 ARGN 传入（顺序即链接序）；多源目标不走此helper。
    function(compqsim_add_dist_driver target source)
      add_executable(${target} ${source})
      target_link_libraries(${target} PRIVATE compqsim_dist compqsim_build_config ${ARGN})
      target_include_directories(${target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    endfunction()
    add_test(NAME cli_mpi_input_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/cli/mpi_input_tests.sh
              $<TARGET_FILE:compqsim_cli> ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh)
    set_tests_properties(cli_mpi_input_tests PROPERTIES
      LABELS "premerge;cpu;mpi;cli" PROCESSORS 2 TIMEOUT 60
      ENVIRONMENT "${_compqsim_mpi_test_env12}")
    # 无预设覆盖 NOT-HIP+MPI+contract 组合(cpu 预设关 MPI、hip 预设开 HIP):
    # 手动: cmake --preset cpu-debug -DCOMPQSIM_WITH_MPI=ON 后构建
    # compqsim_device_binding_contract_tests 并定向运行本测试。
    if(NOT COMPQSIM_BUILD_HIP AND COMPQSIM_ENABLE_CONTRACT_CHECKS)
      add_executable(compqsim_device_binding_contract_tests
        tests/mpi/main.cpp tests/mpi/device_binding_contract_tests.cpp)
      target_link_libraries(compqsim_device_binding_contract_tests
        PRIVATE compqsim_dist Catch2::Catch2 compqsim_build_config)
      target_include_directories(compqsim_device_binding_contract_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      add_test(NAME mpi_device_binding_contract_np3
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 3
                $<TARGET_FILE:compqsim_device_binding_contract_tests>)
      set_tests_properties(mpi_device_binding_contract_np3 PROPERTIES
        LABELS "premerge;cpu;mpi" PROCESSORS 3 TIMEOUT 30
        ENVIRONMENT "${_compqsim_mpi_test_env20}")
    endif()
    add_executable(compqsim_mpi_tests
      tests/mpi/main.cpp
      tests/mpi/session_contract_tests.cpp)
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
    compqsim_add_dist_driver(compqsim_mpi_finalize_tests
      tests/mpi/finalize_lifecycle_tests.cpp)
    add_test(NAME mpi_finalize_lifecycle_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_mpi_finalize_tests>)
    set_tests_properties(mpi_finalize_lifecycle_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
    compqsim_add_dist_driver(compqsim_mpi_borrowed_tests
      tests/mpi/borrowed_session_tests.cpp)
    add_test(NAME mpi_borrowed_session_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_mpi_borrowed_tests>)
    set_tests_properties(mpi_borrowed_session_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")
    # finalize 前置守卫:未完成交换轮 → 抛错且会话可恢复。np=1 走
    # self fast path;np=2 使 Release 构建也经真实线传输完成该轮(拒绝
    # finalize 后通信域确未释放的 MPI 层证据不再仅限契约构建)。
    compqsim_add_dist_driver(compqsim_mpi_open_round_tests
      tests/mpi/finalize_open_round_tests.cpp)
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
    compqsim_add_dist_driver(compqsim_topology_driver tests/mpi/topology_driver.cpp)
    compqsim_add_dist_driver(compqsim_hang_driver tests/mpi/hang_driver.cpp)
    # 查询 Host 预算拒绝:独立的失败路径驱动 + 反相验收脚本(必须 Abort,
    # 不能成功返回)。缓存分配前拒绝,不引入新的跨 rank 协调通信。
    # RCCL 故障矩阵(计划 Step 4):坏目录/预留一致清理、异步错误与放弃走作业级中止。
    # RCCL 大块(2GiB,b=28)extended 腿:窄溢出边界全长校验。
    compqsim_add_dist_driver(compqsim_rccl_large_driver
      tests/mpi/rccl_large_driver.cpp)
    add_test(NAME mpi_rccl_large_2gib
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_rccl_large_driver>)
    set_tests_properties(mpi_rccl_large_2gib PROPERTIES
      LABELS "extended;mpi;rccl;large" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 900
      SKIP_RETURN_CODE 77
      ENVIRONMENT "COMPQSIM_MPI_TIMEOUT=300;OMP_NUM_THREADS=1;COMPQSIM_MPI_HOSTFILE=;COMPQSIM_MPI_HOSTS=")
    compqsim_add_dist_driver(compqsim_rccl_fault_driver
      tests/mpi/rccl_fault_driver.cpp)
    foreach(_fault_ok bad-directory staging-budget uid-failure staging-alloc-fail overlap partial-rebuild-query self-only staging-recovery rebuild-asym h2d-partial hetero-budget hetero-zero budget-rebuild-reclaim)
      add_test(NAME mpi_rccl_${_fault_ok}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
                $<TARGET_FILE:compqsim_rccl_fault_driver> ${_fault_ok})
      set_tests_properties(mpi_rccl_${_fault_ok} PROPERTIES
        LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 120
        SKIP_RETURN_CODE 77 ENVIRONMENT "${_compqsim_mpi_test_env20}")
    endforeach()
    foreach(_fault_abort async-error async-error-late abandon abandon-gather-pause)
      add_test(NAME mpi_rccl_${_fault_abort}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 2
                $<TARGET_FILE:compqsim_rccl_fault_driver> ${_fault_abort} --
                "did not abort" "rccl exchange")
      set_tests_properties(mpi_rccl_${_fault_abort} PROPERTIES
        LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
        ENVIRONMENT "${_compqsim_mpi_test_env20}")
    endforeach()
    add_test(NAME mpi_rccl_rebuild
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_rccl_fault_driver> rebuild)
    set_tests_properties(mpi_rccl_rebuild PROPERTIES
      LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 120
      SKIP_RETURN_CODE 77 ENVIRONMENT "${_compqsim_mpi_test_env20}")
    add_test(NAME mpi_rccl_single-drain
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_rccl_fault_driver> single-drain)
    set_tests_properties(mpi_rccl_single-drain PROPERTIES
      LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
      SKIP_RETURN_CODE 77 ENVIRONMENT "${_compqsim_mpi_test_env20}")
    add_test(NAME mpi_rccl_single-drain-fail
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
              $<TARGET_FILE:compqsim_rccl_fault_driver> single-drain-fail --
              "did not abort" "single-rank copy drain failed")
    set_tests_properties(mpi_rccl_single-drain-fail PROPERTIES
      LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
    foreach(_fault_release release-fail-reclaim release-fail-reset ledger-fail)
      add_test(NAME mpi_rccl_${_fault_release}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 2
                $<TARGET_FILE:compqsim_rccl_fault_driver> ${_fault_release} --
                "did not abort" "failed")
      set_tests_properties(mpi_rccl_${_fault_release} PROPERTIES
        LABELS "premerge;mpi;rccl;fault" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 60
        ENVIRONMENT "${_compqsim_mpi_test_env20}")
    endforeach()
    compqsim_add_dist_driver(compqsim_mpi_rc_driver
      tests/mpi/mpi_rc_abort_driver.cpp)
    add_test(NAME mpi_rc_abort
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 2
              $<TARGET_FILE:compqsim_mpi_rc_driver> --
              "rc swallowed" "MPI call failed")
    set_tests_properties(mpi_rc_abort PROPERTIES
      LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
    compqsim_add_dist_driver(compqsim_query_budget_driver
      tests/mpi/query_budget_driver.cpp)
    add_test(NAME mpi_query_budget_abort
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
              $<TARGET_FILE:compqsim_query_budget_driver> --
              "query unexpectedly returned"
              "unrecoverable query failure in amplitude: .*host memory budget exceeded")
    set_tests_properties(mpi_query_budget_abort PROPERTIES
      LABELS "premerge;mpi;budget" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
    # Query-budget boundary cases: the true peak fits, so the query must return,
    # except for batch-over-budget where the old unaccounted grouping exceeded
    # it. batch = sorted positions, cache-reuse = non-holder retained capacity,
    # empty-rank = no local decode in norm()/z_expectation().
    compqsim_add_dist_driver(compqsim_query_budget_success_driver
      tests/mpi/query_budget_success_driver.cpp)
    add_test(NAME mpi_query_batch_budget
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_query_budget_success_driver> batch)
    add_test(NAME mpi_query_batch_over_budget
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
              $<TARGET_FILE:compqsim_query_budget_success_driver> batch-over-budget --
              "query unexpectedly returned"
              "unrecoverable query failure in amplitudes: .*host memory budget exceeded")
    add_test(NAME mpi_query_budget_reuse
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_query_budget_success_driver> cache-reuse)
    add_test(NAME mpi_query_empty_shard_norm
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_query_budget_success_driver> empty-rank)
    add_test(NAME mpi_query_alias_index
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_query_budget_success_driver> alias-index)
    add_test(NAME mpi_query_alias_index_np1
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_query_budget_success_driver> alias-index)
    add_test(NAME mpi_query_alias_index_over_budget
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_query_budget_success_driver> alias-index-over-budget)
    add_test(NAME mpi_query_staging_pollution
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_query_budget_success_driver> staging-pollution)
    add_test(NAME mpi_query_cache_pollution
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_query_budget_success_driver> cache-pollution)
    set_tests_properties(mpi_query_batch_budget mpi_query_batch_over_budget
                         mpi_query_budget_reuse mpi_query_empty_shard_norm
                         mpi_query_alias_index mpi_query_alias_index_np1
                         mpi_query_alias_index_over_budget mpi_query_staging_pollution
                         mpi_query_cache_pollution PROPERTIES
      LABELS "premerge;mpi;budget" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
    # Window persistent-admission boundary: the retired publish-order vector
    # must not consume budget. Links compqsim_dist for admit_window().
    compqsim_add_dist_driver(compqsim_window_admission_probe
      tests/mpi/window_admission_probe.cpp)
    target_include_directories(compqsim_window_admission_probe
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    add_test(NAME mpi_window_admission_boundary
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 1
              $<TARGET_FILE:compqsim_window_admission_probe>)
    set_tests_properties(mpi_window_admission_boundary PROPERTIES
      LABELS "premerge;mpi;admission" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
      ENVIRONMENT "${_compqsim_mpi_test_env20}")
    if(COMPQSIM_BUILD_HIP)
      # Device Raw and native block query-budget rejection (same abort boundary
      # as the host Raw driver, but with non-Host block payloads).
      compqsim_add_dist_driver(compqsim_query_budget_gpu_driver
        tests/mpi/query_budget_gpu_driver.cpp compqsim_hip compqsim::hip_codec_ops)
      add_test(NAME mpi_query_budget_device_raw
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
                $<TARGET_FILE:compqsim_query_budget_gpu_driver> device-raw --
                "query unexpectedly returned"
                "QUERY-BUDGET-GPU-DRIVER mode=device-raw"
                "unrecoverable query failure in amplitude: .*host memory budget exceeded")
      set_tests_properties(mpi_query_budget_device_raw PROPERTIES
        LABELS "premerge;mpi;budget;hip" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
        ENVIRONMENT "${_compqsim_mpi_test_env20}")
      add_test(NAME mpi_query_budget_native
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/expect_abort.sh 1
                $<TARGET_FILE:compqsim_query_budget_gpu_driver> native --
                "query unexpectedly returned"
                "QUERY-BUDGET-GPU-DRIVER mode=native"
                "unrecoverable query failure in amplitude: .*host memory budget exceeded")
      set_tests_properties(mpi_query_budget_native PROPERTIES
        LABELS "premerge;mpi;budget;hip" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 30
        ENVIRONMENT "${_compqsim_mpi_test_env20}")
    endif()
    compqsim_add_dist_driver(compqsim_comm_isolation_tests
      tests/mpi/comm_isolation_tests.cpp)
    add_test(NAME mpi_comm_isolation_tests
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh 2
              $<TARGET_FILE:compqsim_comm_isolation_tests>)
    set_tests_properties(mpi_comm_isolation_tests PROPERTIES LABELS "premerge;mpi;session" RESOURCE_LOCK "compqsim_gpu")

    # 集体通信探针(固定场景逐区间精确计数,验证正式构建
    # 未引入诊断通信)。驱动经链接序(拦截库先于 libmpi)把 MPI 集体符号
    # 解析到拦截库,拦截库直转 PMPI_*;仅双关皆关的正式构建构建并注册为
    # ctest(run_tests.sh 的 extended 档 Release 腿执行)。
    if(NOT COMPQSIM_ENABLE_CONTRACT_CHECKS AND NOT COMPQSIM_ENABLE_PROFILING)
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
    # The native exact-fallback scenario requires HIP. The Raw count contract is unconditional.
    target_compile_definitions(compqsim_collective_probe_tests
      PRIVATE COMPQSIM_TESTS_WITH_NATIVE_CODEC=$<BOOL:${COMPQSIM_BUILD_HIP}>)
    # 断言口径 = 正式路径(契约检查关、统计关;统计构建会合法增加三次
    # 统计归约,契约构建另有诊断集体):仅双关皆关的正式构建构建并注册
    # 探针(extended 档的 Release 腿执行);Debug/统计构建不构建探针——
    # 其期望计数为正式路径专用,跨配置强行复用期望表只会误报。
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
        COMPQSIM_TESTS_WITH_NATIVE_CODEC=$<BOOL:${COMPQSIM_BUILD_HIP}>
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

    # RCCL 设备组件(np2 进 premerge,np3/4/8 进 extended;真机 1N×2/3/4/8)。
    add_executable(compqsim_rccl_exchange_tests
      tests/dist/main.cpp
      tests/dist/rccl_exchange_tests.cpp
      tests/support/hip_sync_wrap.cpp)
    target_link_libraries(compqsim_rccl_exchange_tests
      PRIVATE compqsim_dist compqsim_hip Catch2::Catch2 compqsim_build_config)
    # HIP 同步计数包装(poll 内零同步断言):仅本测试可执行文件生效。
    target_link_options(compqsim_rccl_exchange_tests PRIVATE
      -Wl,--wrap=hipEventSynchronize -Wl,--wrap=hipStreamSynchronize)
    target_include_directories(compqsim_rccl_exchange_tests
      PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    foreach(np 1 2)
      add_test(NAME rccl_exchange_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_rccl_exchange_tests>)
      set_tests_properties(rccl_exchange_np${np} PROPERTIES LABELS "premerge;dist;hip;mpi;rccl"
        RESOURCE_LOCK "compqsim_gpu")
    endforeach()
    foreach(np 3 4 8)
      add_test(NAME rccl_exchange_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_rccl_exchange_tests>)
      set_tests_properties(rccl_exchange_np${np} PROPERTIES LABELS "extended;dist;hip;mpi;rccl"
        RESOURCE_LOCK "compqsim_gpu")
    endforeach()
    foreach(np 4 8)
      add_test(NAME dist_exec_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                $<TARGET_FILE:compqsim_dist_tests>)
      set_tests_properties(dist_exec_np${np} PROPERTIES LABELS "extended;dist;hip;mpi"
        RESOURCE_LOCK "compqsim_gpu")
    endforeach()

    # 黄金包基线:逐 stage 逐块包字节/参数的字节级回归(embed 见脚本头注释);
    # --update 复采流程见 tests/data/golden/README.md。
    foreach(np 1 2)
      add_test(NAME dist_golden_np${np}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/scripts/golden_check.sh ${np}
                $<TARGET_FILE:compqsim_dist_tests>
                ${CMAKE_CURRENT_SOURCE_DIR}/tests/data/golden/multicard_np${np}.txt)
      set_tests_properties(dist_golden_np${np} PROPERTIES LABELS "extended;dist;hip;mpi"
        RESOURCE_LOCK "compqsim_gpu" TIMEOUT 1200)
    endforeach()

    # 多节点腿:端点经 COMPQSIM_MULTINODE_HOSTS 注入(空格分隔裸 IP,>=2),
    # 槽数/映射按腿在 ENVIRONMENT 钉死;未配置时包装以 77 跳过(见
    # tests/mpi/run_multinode.sh),已配置时经 IB/UCX 跨节点真跑。
    # 拓扑腿每节点 2 槽(np=4,块/交错映射可判定),拆分腿每节点 1 槽
    # (np=2,两 rank 强制分跨节点),数值腿每节点 8 槽(np=16)。
    foreach(_mn_spec
        "multinode_topology_block_np4|4|compqsim_topology_driver|2|"
        "multinode_topology_cyclic_np4|4|compqsim_topology_driver|2|node"
        "multinode_comm_isolation_np2|2|compqsim_comm_isolation_tests|1|"
        "multinode_borrowed_np2|2|compqsim_mpi_borrowed_tests|1|")
      string(REPLACE "|" ";" _mn_fields "${_mn_spec}")
      list(GET _mn_fields 0 _mn_name)
      list(GET _mn_fields 1 _mn_np)
      list(GET _mn_fields 2 _mn_target)
      list(GET _mn_fields 3 _mn_slots)
      list(GET _mn_fields 4 _mn_mapby)
      add_test(NAME ${_mn_name}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_multinode.sh ${_mn_np}
                $<TARGET_FILE:${_mn_target}>)
      set_tests_properties(${_mn_name} PROPERTIES
        LABELS "extended;multinode;mpi" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 600
        SKIP_RETURN_CODE 77
        ENVIRONMENT "COMPQSIM_MULTINODE_SLOTS=${_mn_slots};COMPQSIM_MPI_MAPBY=${_mn_mapby}")
    endforeach()
    add_test(NAME multinode_dist_np16
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_multinode.sh 16
              $<TARGET_FILE:compqsim_dist_tests>)
    set_tests_properties(multinode_dist_np16 PROPERTIES
      LABELS "extended;multinode;mpi" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 1200
      SKIP_RETURN_CODE 77 ENVIRONMENT "COMPQSIM_MULTINODE_SLOTS=8")
    # 完整多节点验收矩阵(拓扑/数值/隔离/借用/中止/线协议故障/超时清理/
    # 多节点冒烟逐腿裁定):COMPQSIM_RUN_MULTINODE=1 时委托
    # scripts/run_dist_multinode.sh(自带 hostfile 与端点解析)。
    add_test(NAME multinode_acceptance
      COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_multinode.sh --acceptance)
    set_tests_properties(multinode_acceptance PROPERTIES
      LABELS "extended;multinode;mpi" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 1800
      SKIP_RETURN_CODE 77)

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
    add_executable(compqsim_hip_smoke_test tests/hip/hip_smoke_test.cpp
                   src/backend/hip/session/hip_smoke.hip)
    target_link_libraries(compqsim_hip_smoke_test
      PRIVATE compqsim_hip compqsim_build_config)
    add_test(NAME hip_smoke COMMAND compqsim_hip_smoke_test)
    set_tests_properties(hip_smoke PROPERTIES LABELS "premerge;component;hip" RESOURCE_LOCK "compqsim_gpu")

    # Link the numerical tests directly to each device operator archive.
    add_executable(compqsim_hip_executor_tests
      tests/hip/executor_hip_tests.cpp
      tests/hip/soa_gate_view_tests.cpp)
    target_link_libraries(compqsim_hip_executor_tests PRIVATE compqsim::hip_gate_ops)
    add_executable(compqsim_hip_codec_tests tests/hip/planar_codec_tests.cpp
      tests/hip/structure_candidate_tests.cpp)
    target_link_libraries(compqsim_hip_codec_tests PRIVATE compqsim::hip_codec_ops)
    add_executable(compqsim_hip_workspace_tests tests/hip/soa_workspace_tests.cpp)
    target_link_libraries(compqsim_hip_workspace_tests PRIVATE compqsim_hip)
    foreach(test_target IN ITEMS compqsim_hip_executor_tests compqsim_hip_codec_tests compqsim_hip_workspace_tests)
      target_link_libraries(${test_target} PRIVATE Catch2::Catch2WithMain compqsim_build_config)
      target_include_directories(${test_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
    endforeach()
    add_test(NAME hip_executor_kernel COMMAND compqsim_hip_executor_tests)
    add_test(NAME hip_codec_operators COMMAND compqsim_hip_codec_tests)
    add_test(NAME hip_workspace COMMAND compqsim_hip_workspace_tests)
    set_tests_properties(hip_executor_kernel hip_codec_operators hip_workspace
      PROPERTIES LABELS "premerge;component;hip" RESOURCE_LOCK "compqsim_gpu")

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

      add_executable(compqsim_hip_runtime_tests ${COMPQSIM_RUNTIME_TEST_SOURCES})
      target_link_libraries(compqsim_hip_runtime_tests
        PRIVATE compqsim_hip compqsim_dist compqsim::group_ops compqsim::hip_gate_ops
                Catch2::Catch2 compqsim_build_config)
      target_include_directories(compqsim_hip_runtime_tests
        PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      target_compile_definitions(compqsim_hip_runtime_tests
        PRIVATE COMPQSIM_TESTS_WITH_NATIVE_CODEC=$<BOOL:${COMPQSIM_BUILD_HIP}>)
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

    if(COMPQSIM_WITH_MPI)
      add_executable(compqsim_compression_tests
        tests/dist/main.cpp
        tests/hip/group_quality_tests.cpp
        tests/hip/orbit_alias_trial_tests.cpp
        tests/hip/result_gain_tests.cpp)
      target_link_libraries(compqsim_compression_tests
        PRIVATE compqsim_hip compqsim_dist compqsim::group_ops compqsim::hip_codec_ops
                Catch2::Catch2 compqsim_build_config)
      target_include_directories(compqsim_compression_tests PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/tests)
      foreach(np 1 2)
        # The direct stage-gain fixture requires a singleton session.
        set(_compression_matrix_filter)
        if(np GREATER 1)
          set(_compression_matrix_filter "~[stage-norm]")
        endif()
        add_test(NAME compression_matrix_np${np}
          COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/tests/mpi/run_mpi.sh ${np}
                  $<TARGET_FILE:compqsim_compression_tests> ${_compression_matrix_filter})
        set_tests_properties(compression_matrix_np${np} PROPERTIES LABELS "premerge;hip;mpi;compression" RESOURCE_LOCK "compqsim_gpu" TIMEOUT 600)
      endforeach()
    endif()

    # 旧 compqsim_blocked_bench 已删除(2026-10-15):四组对照/查询档由顶层
    # compqsim_circuit_bench 统一承担。
  endif()
endif()
