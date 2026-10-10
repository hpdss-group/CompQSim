// 构建配置单源(ADR 0009)。CMake 的 compqsim_build_config 目标向每个消费
// 目标传入 COMPQSIM_CONTRACT_CHECKS / COMPQSIM_PROFILING 两个编译定义,
// 本头把它们转为编译期常量;库与测试读同一头,不存在第二套开关宏。
//
// 门控一律 if constexpr(kContractChecks / kProfiling):两分支始终同编译、
// 类型同检;关闭的含义是不执行对应的计算、分配与通信(不承诺辅助符号
// 从产物中消失)。
#pragma once

#if !defined(COMPQSIM_CONTRACT_CHECKS) || !defined(COMPQSIM_PROFILING)
#error "build_config.hpp requires the compqsim_build_config target (link it)"
#endif

namespace compqsim {

inline constexpr bool kContractChecks = COMPQSIM_CONTRACT_CHECKS != 0;
inline constexpr bool kProfiling = COMPQSIM_PROFILING != 0;

}  // namespace compqsim
