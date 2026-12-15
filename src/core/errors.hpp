// 统一异常边界,正式与诊断构建一致:
//   - 守卫/配置类失败(参数、生命周期、已协调且全体一致的配置不可行)
//     → 普通抛出(CLI rc=2 经 invalid_argument 基类保持);
//   - 正确调用下无法保证各 rank 同时发生的执行类失败(分配/HIP/MPI,
//     可能只发生在一个 rank)→ simulate() 执行区捕获后本 rank 诊断 +
//     MPI_Abort(42);查询路径同规则(守卫抛出,执行段失败 Abort)。
// UniformConfigError 仅用于"可证全体一致"的封闭站点:设备解析的纯参数
//守卫(resolve_device_id)、规划配置(resolve_plan_config)、窗口准入
// w==0(MIN 之后)、诊断构建启动期协调失败。依赖本地设备状态的失败
//(device_count 相关)可能只发生在一个 rank,属执行类,不得使用本类型。
// 新增站点须在评审中给出一致性证明。
#pragma once

#include <stdexcept>
#include <string>

namespace compqsim {

class UniformConfigError : public std::invalid_argument {
 public:
  explicit UniformConfigError(const std::string& what)
      : std::invalid_argument("compqsim: " + what) {}
};

// 守卫失败的统一抛出点(前缀 "compqsim: " 单一定义;memory 模块的
// "compqsim: memory: " 前缀与 alias 提案的 logic_error 是刻意不同的
// 契约,各自保留本地 helper)。
[[noreturn]] inline void throw_invalid(const std::string& what) {
  throw std::invalid_argument("compqsim: " + what);
}

// 协议违例(正确调用下不应发生的内部状态不一致)的统一抛出点:
// 前缀单一定义,各模块不再自带同款 helper。
[[noreturn]] inline void throw_protocol(const std::string& what) {
  throw std::runtime_error("compqsim: protocol: " + what);
}

}  // namespace compqsim
