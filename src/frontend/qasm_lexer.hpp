// OpenQASM 2 静态子集词法层(内部):Tok/Token 与 lex() 的唯一接口,
// 供 qasm_parser.cpp 的语法层(Parser)消费。错误位置(line/column)
// 仍由词法层逐 token 记录,与拆分前完全一致。
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "compqsim/qasm.hpp"

namespace compqsim::qasm_detail {

// LBrace/RBrace/Assign/Equals 无 parser 消费点,但须可词法:全文件先词法
// 后语法,缺此四者会使 if/gate 等不支持构造在词法层以 Syntax+字符列报错,
// 掩盖 parser 的 Unsupported 语句级诊断(种类与位置由 qasm_tests 锁定)。
enum class Tok : std::uint8_t {
  Ident,
  Number,
  String,
  LParen,
  RParen,
  LBracket,
  RBracket,
  LBrace,
  RBrace,
  Comma,
  Semicolon,
  Arrow,
  Plus,
  Minus,
  Star,
  Slash,
  Caret,
  Assign,
  Equals,
  Eof,
};

struct Token {
  Tok type = Tok::Eof;
  std::string text;
  double value = 0.0;  // Number 专用
  std::uint32_t line = 0;
  std::uint32_t column = 0;
};

[[noreturn]] void fail(QasmErrorKind kind, const std::string& source, std::uint32_t line,
                       std::uint32_t column, const std::string& message);

// 纯十进制整数字面量(寄存器长度与索引要求自然数)。
bool is_natural_literal(const std::string& text);

std::vector<Token> lex(std::string_view text, const std::string& source);

}  // namespace compqsim::qasm_detail
