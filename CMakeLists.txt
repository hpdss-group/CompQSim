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
# Export evaluated capability matrix target sources for automated build-matrix guards.
set(_compqsim_hip_bool "false")
if(COMPQSIM_BUILD_HIP)
  set(_compqsim_hip_bool "true")
endif()
set(_compqsim_mpi_bool "false")
if(COMPQSIM_WITH_MPI)
  set(_compqsim_mpi_bool "true")
endif()
set(_compqsim_core_srcs "")
set(_compqsim_hip_srcs "")
set(_compqsim_dist_srcs "")
get_target_property(_compqsim_core_srcs compqsim SOURCES)
if(TARGET compqsim_hip)
  get_target_property(_compqsim_hip_srcs compqsim_hip SOURCES)
endif()
if(TARGET compqsim_dist)
  get_target_property(_compqsim_dist_srcs compqsim_dist SOURCES)
endif()
string(JOIN "\", \"" _core_json ${_compqsim_core_srcs})
string(JOIN "\", \"" _hip_json ${_compqsim_hip_srcs})
string(JOIN "\", \"" _dist_json ${_compqsim_dist_srcs})
if(_core_json)
  set(_core_json "\"${_core_json}\"")
endif()
if(_hip_json)
  set(_hip_json "\"${_hip_json}\"")
endif()
if(_dist_json)
  set(_dist_json "\"${_dist_json}\"")
endif()
set(_has_hip_tgt "false")
if(TARGET compqsim_hip)
  set(_has_hip_tgt "true")
endif()
set(_has_dist_tgt "false")
if(TARGET compqsim_dist)
  set(_has_dist_tgt "true")
endif()
file(WRITE "${CMAKE_BINARY_DIR}/compqsim_capability_manifest.json"
  "{\n"
  "  \"hip\": ${_compqsim_hip_bool},\n"
  "  \"mpi\": ${_compqsim_mpi_bool},\n"
  "  \"has_target\": {\"compqsim\": true, \"compqsim_hip\": ${_has_hip_tgt}, \"compqsim_dist\": ${_has_dist_tgt}},\n"
  "  \"targets\": {\n"
  "    \"compqsim\": [${_core_json}],\n"
  "    \"compqsim_hip\": [${_hip_json}],\n"
  "    \"compqsim_dist\": [${_dist_json}]\n"
  "  }\n"
  "}\n")

# ---------------------------------------------------------------------------
# Tests (split by domain under cmake/tests/).
if(COMPQSIM_WITH_TESTS)
  include(cmake/dependencies.cmake)
  include(cmake/tests/cpu.cmake)
  include(cmake/tests/mpi.cmake)
  include(cmake/tests/distributed.cmake)
  include(cmake/tests/hip.cmake)
endif()
