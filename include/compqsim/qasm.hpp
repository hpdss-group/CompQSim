// OpenQASM 2 静态子集读取器：把 QASM 文本转换为保留门语义的 Circuit。
//
// 支持范围（门名映射、寄存器广播、表达式、末尾测量约定）与相位契约见
// docs/decisions/0001-frontend-circuit-contract.md。解析成功不代表当前
// simulate 已能执行——parser 的接受范围与 executor 的能力分别描述。
#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

#include "compqsim/circuit.hpp"

namespace compqsim {

enum class QasmErrorKind : std::uint8_t {
  Syntax,       // 词法或语法错误
  Semantic,     // 声明、索引、参数、测量规则等语义错误
  Unsupported,  // 明确不在首版子集内的功能
  Io,           // 文件无法读取（行列为 0）
};

// 轻量 QASM 错误：携带源名与 1 起的行列；what() 格式
// "source:line:column: message"。不建立通用诊断框架。
class QasmError : public std::runtime_error {
 public:
  QasmError(QasmErrorKind kind, std::string_view source_name, std::uint32_t line,
            std::uint32_t column, std::string_view message);

  QasmErrorKind kind() const noexcept { return kind_; }
  const std::string& source_name() const noexcept { return source_name_; }
  std::uint32_t line() const noexcept { return line_; }
  std::uint32_t column() const noexcept { return column_; }

 private:
  QasmErrorKind kind_;
  std::string source_name_;
  std::uint32_t line_;
  std::uint32_t column_;
};

// 解析 QASM 文本。source_name 仅用于诊断输出，不保存进返回的 Circuit；
// 入参 string_view 的临时性由调用方保证，返回值不引用输入。
Circuit parse_qasm2(std::string_view text, std::string_view source_name = "<memory>");

// 读取并解析 QASM 文件；无法打开或读取时抛 QasmError(kind = Io)。
Circuit load_qasm2(const std::string& path);

}  // namespace compqsim
