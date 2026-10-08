// OpenQASM 2 静态子集读取器实现：手写 tokenizer（跟踪行列）+ 递归下降
// parser。门入列、末尾测量限制、barrier 规范化与 readout 追加统一经
// circuit_append.hpp 的共享追加函数完成；逐门签名检查复用 gate_catalog，
// QASM 适配表只负责“源名 + 源参数个数 + 转换规则”。
#include "compqsim/qasm.hpp"

#include <cmath>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "compqsim/circuit_validation.hpp"
#include "frontend/circuit_append.hpp"

namespace compqsim {

QasmError::QasmError(QasmErrorKind kind, std::string_view source_name, std::uint32_t line,
                     std::uint32_t column, std::string_view message)
    : std::runtime_error(std::string(source_name) + ":" + std::to_string(line) + ":" +
                         std::to_string(column) + ": " + std::string(message)),
      kind_(kind),
      source_name_(source_name),
      line_(line),
      column_(column) {}

namespace {

// -std=c++17 严格模式下 <cmath> 不保证提供 M_PI。
constexpr double kQasmPi = 3.14159265358979323846;
// 位编号 uint32_t：数量、长度与累计偏移用 size_t 累加，上限 2^32。
constexpr std::size_t kMaxBitCount = std::size_t{1} << 32;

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
                       std::uint32_t column, const std::string& message) {
  throw QasmError(kind, source, line, column, message);
}

bool is_ident_start(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

bool is_ident_char(char c) { return is_ident_start(c) || (c >= '0' && c <= '9'); }

bool is_digit(char c) { return c >= '0' && c <= '9'; }

// 纯十进制整数字面量（寄存器长度与索引要求自然数）。
bool is_natural_literal(const std::string& text) {
  if (text.empty()) {
    return false;
  }
  for (const char c : text) {
    if (!is_digit(c)) {
      return false;
    }
  }
  return true;
}

std::vector<Token> lex(std::string_view text, const std::string& source) {
  std::vector<Token> tokens;
  std::uint32_t line = 1;
  std::uint32_t column = 1;
  std::size_t i = 0;
  const auto advance = [&text, &i, &line, &column](std::size_t count) {
    for (std::size_t k = 0; k < count && i < text.size(); ++k) {
      if (text[i] == '\n') {
        ++line;
        column = 1;
      } else {
        ++column;
      }
      ++i;
    }
  };
  const auto push = [&tokens](Tok type, std::string token_text, double value,
                              std::uint32_t token_line, std::uint32_t token_column) {
    tokens.push_back(Token{type, std::move(token_text), value, token_line, token_column});
  };

  while (i < text.size()) {
    const char c = text[i];
    if (c == ' ' || c == '\t' || c == '\r' || c == '\n') {
      advance(1);
      continue;
    }
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '/') {
      while (i < text.size() && text[i] != '\n') {
        advance(1);
      }
      continue;
    }
    if (c == '/' && i + 1 < text.size() && text[i + 1] == '*') {
      fail(QasmErrorKind::Unsupported, source, line, column,
           "block comments are not supported (use '//')");
    }
    const std::uint32_t token_line = line;
    const std::uint32_t token_column = column;

    if (is_ident_start(c)) {
      const std::size_t start = i;
      while (i < text.size() && is_ident_char(text[i])) {
        advance(1);
      }
      push(Tok::Ident, std::string(text.substr(start, i - start)), 0.0, token_line,
           token_column);
      continue;
    }
    if (is_digit(c) || (c == '.' && i + 1 < text.size() && is_digit(text[i + 1]))) {
      const std::size_t start = i;
      while (i < text.size() && is_digit(text[i])) {
        advance(1);
      }
      if (i < text.size() && text[i] == '.') {
        advance(1);
        while (i < text.size() && is_digit(text[i])) {
          advance(1);
        }
      }
      if (i < text.size() && (text[i] == 'e' || text[i] == 'E')) {
        const std::size_t saved_i = i;
        const std::uint32_t saved_column = column;
        advance(1);
        if (i < text.size() && (text[i] == '+' || text[i] == '-')) {
          advance(1);
        }
        if (i < text.size() && is_digit(text[i])) {
          while (i < text.size() && is_digit(text[i])) {
            advance(1);
          }
        } else {
          i = saved_i;  // 指数无数字：回退（同行，列可安全回退）
          column = saved_column;
        }
      }
      const std::string literal(text.substr(start, i - start));
      char* end = nullptr;
      const double value = std::strtod(literal.c_str(), &end);
      if (end == nullptr || *end != '\0' || !std::isfinite(value)) {
        fail(QasmErrorKind::Syntax, source, token_line, token_column,
             "invalid number literal '" + literal + "'");
      }
      push(Tok::Number, literal, value, token_line, token_column);
      continue;
    }

    switch (c) {
      case '(':
      case ')':
      case '[':
      case ']':
      case '{':
      case '}':
      case ',':
      case ';':
      case '+':
      case '*':
      case '^': {
        const Tok type = (c == '(')   ? Tok::LParen
                         : (c == ')') ? Tok::RParen
                         : (c == '[') ? Tok::LBracket
                         : (c == ']') ? Tok::RBracket
                         : (c == '{') ? Tok::LBrace
                         : (c == '}') ? Tok::RBrace
                         : (c == ',') ? Tok::Comma
                         : (c == ';') ? Tok::Semicolon
                         : (c == '+') ? Tok::Plus
                         : (c == '*') ? Tok::Star
                                      : Tok::Caret;
        push(type, std::string(1, c), 0.0, token_line, token_column);
        advance(1);
        break;
      }
      case '-':
        if (i + 1 < text.size() && text[i + 1] == '>') {
          push(Tok::Arrow, "->", 0.0, token_line, token_column);
          advance(2);
        } else {
          push(Tok::Minus, "-", 0.0, token_line, token_column);
          advance(1);
        }
        break;
      case '=':
        if (i + 1 < text.size() && text[i + 1] == '=') {
          push(Tok::Equals, "==", 0.0, token_line, token_column);
          advance(2);
        } else {
          push(Tok::Assign, "=", 0.0, token_line, token_column);
          advance(1);
        }
        break;
      case '/':
        push(Tok::Slash, "/", 0.0, token_line, token_column);
        advance(1);
        break;
      case '"': {
        advance(1);
        const std::size_t start = i;
        while (i < text.size() && text[i] != '"' && text[i] != '\n') {
          advance(1);
        }
        if (i >= text.size() || text[i] != '"') {
          fail(QasmErrorKind::Syntax, source, token_line, token_column,
               "unterminated string literal");
        }
        std::string literal(text.substr(start, i - start));
        advance(1);
        push(Tok::String, std::move(literal), 0.0, token_line, token_column);
        break;
      }
      default:
        fail(QasmErrorKind::Syntax, source, token_line, token_column,
             std::string("unexpected character '") + c + "'");
    }
  }
  push(Tok::Eof, "", 0.0, line, column);
  return tokens;
}

// QASM 适配表：源名 + 源参数个数 + 转换到的规范门。签名规则（arity、
// 规范参数个数）属于 gate_catalog，此处不复制。
struct QasmGateEntry {
  const char* name;
  std::size_t num_params;  // 源参数个数（u2 为 2，转换时补 pi/2）
  GateType canonical;
  bool needs_qelib;        // 小写标准库门需先 include "qelib1.inc"
};

constexpr QasmGateEntry kQasmGates[] = {
    {"id", 0, GateType::I, true},    {"x", 0, GateType::X, true},
    {"y", 0, GateType::Y, true},     {"z", 0, GateType::Z, true},
    {"h", 0, GateType::H, true},     {"s", 0, GateType::S, true},
    {"sdg", 0, GateType::SDG, true}, {"t", 0, GateType::T, true},
    {"tdg", 0, GateType::TDG, true}, {"rx", 1, GateType::RX, true},
    {"ry", 1, GateType::RY, true},   {"rz", 1, GateType::RZ, true},
    {"u1", 1, GateType::P, true},    {"u2", 2, GateType::U3, true},
    {"u3", 3, GateType::U3, true},   {"cx", 0, GateType::CX, true},
    {"cz", 0, GateType::CZ, true},   {"swap", 0, GateType::SWAP, true},
    {"U", 3, GateType::U3, false},   {"CX", 0, GateType::CX, false},
};

const QasmGateEntry* find_qasm_gate(const std::string& name) {
  for (const QasmGateEntry& entry : kQasmGates) {
    if (name == entry.name) {
      return &entry;
    }
  }
  return nullptr;
}

bool is_known_math_function(const std::string& name) {
  return name == "sin" || name == "cos" || name == "tan" || name == "exp" ||
         name == "ln" || name == "log" || name == "sqrt" || name == "pow";
}

struct RegInfo {
  std::size_t offset = 0;
  std::size_t size = 0;
  bool quantum = false;
};

// 操作数：寄存器整体（展开长度 size）或已解析的单个位（size = 1）。
struct ResolvedArg {
  bool is_register = false;
  std::size_t offset = 0;
  std::size_t size = 1;
};

class Parser {
 public:
  Parser(std::vector<Token> tokens, std::string source)
      : tokens_(std::move(tokens)), source_(std::move(source)) {}

  Circuit run() {
    parse_version_statement();
    while (!check(Tok::Eof)) {
      parse_statement();
    }
    try {
      validate_circuit(circuit_);
    } catch (const std::invalid_argument& error) {
      const Token& end = tokens_.back();
      fail(QasmErrorKind::Semantic, source_, end.line, end.column,
           std::string("post-parse validation failed: ") + error.what());
    }
    return circuit_;
  }

 private:
  // ---------- token 游标 ----------
  const Token& peek() const { return tokens_[pos_]; }
  bool check(Tok type) const { return peek().type == type; }
  const Token& advance() { return tokens_[pos_++]; }
  bool match(Tok type) {
    if (check(type)) {
      ++pos_;
      return true;
    }
    return false;
  }
  const Token& expect(Tok type, const char* what) {
    if (!check(type)) {
      fail(QasmErrorKind::Syntax, source_, peek().line, peek().column,
           std::string("expected ") + what + " but found '" + peek().text + "'");
    }
    return tokens_[pos_++];
  }

  // ---------- 表达式（+ - * /、一元正负、括号、pi、数值字面量） ----------
  double parse_expr() {
    const Token& start = peek();
    const double value = parse_expr_inner();
    if (!std::isfinite(value)) {
      fail(QasmErrorKind::Semantic, source_, start.line, start.column,
           "expression evaluates to a non-finite value");
    }
    return value;
  }

  double parse_expr_inner() {
    double value = parse_term();
    while (check(Tok::Plus) || check(Tok::Minus)) {
      const Token& op = advance();
      const double rhs = parse_term();
      if (!std::isfinite(rhs)) {
        fail(QasmErrorKind::Semantic, source_, op.line, op.column,
             "expression evaluates to a non-finite value");
      }
      value = (op.type == Tok::Plus) ? value + rhs : value - rhs;
    }
    return value;
  }

  double parse_term() {
    double value = parse_unary();
    while (check(Tok::Star) || check(Tok::Slash) || check(Tok::Caret)) {
      const Token& op = advance();
      if (op.type == Tok::Caret) {
        fail(QasmErrorKind::Unsupported, source_, op.line, op.column,
             "exponentiation '^' is not supported in expressions");
      }
      const double rhs = parse_unary();
      if (!std::isfinite(rhs)) {
        fail(QasmErrorKind::Semantic, source_, op.line, op.column,
             "expression evaluates to a non-finite value");
      }
      if (op.type == Tok::Star) {
        value *= rhs;
      } else {
        if (rhs == 0.0) {
          fail(QasmErrorKind::Semantic, source_, op.line, op.column,
               "division by zero in expression");
        }
        value /= rhs;
      }
    }
    return value;
  }

  double parse_unary() {
    if (check(Tok::Caret)) {
      const Token& op = peek();
      fail(QasmErrorKind::Unsupported, source_, op.line, op.column,
           "exponentiation '^' is not supported in expressions");
    }
    if (match(Tok::Plus)) {
      return parse_unary();
    }
    if (match(Tok::Minus)) {
      return -parse_unary();
    }
    return parse_primary();
  }

  double parse_primary() {
    if (check(Tok::Number)) {
      return advance().value;
    }
    if (check(Tok::LParen)) {
      advance();
      const double value = parse_expr();
      expect(Tok::RParen, "')'");
      return value;
    }
    if (check(Tok::Ident)) {
      const Token& name = advance();
      if (name.text == "pi") {
        return kQasmPi;
      }
      if (is_known_math_function(name.text)) {
        fail(QasmErrorKind::Unsupported, source_, name.line, name.column,
             "function '" + name.text + "' is not supported in expressions");
      }
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           "unknown symbol '" + name.text + "' in expression");
    }
    fail(QasmErrorKind::Syntax, source_, peek().line, peek().column,
         "expected a number, 'pi' or '(' in expression but found '" + peek().text + "'");
  }

  // ---------- 声明与语句 ----------
  void parse_version_statement() {
    if (!check(Tok::Ident) || peek().text != "OPENQASM") {
      fail(QasmErrorKind::Syntax, source_, peek().line, peek().column,
           "expected 'OPENQASM 2.0' as the first statement");
    }
    advance();
    const Token& version = expect(Tok::Number, "a version number");
    if (version.value == 2.0) {
      expect(Tok::Semicolon, "';'");
      return;
    }
    if (version.value >= 3.0) {
      fail(QasmErrorKind::Unsupported, source_, version.line, version.column,
           "OpenQASM 3 or newer is not supported");
    }
    fail(QasmErrorKind::Syntax, source_, version.line, version.column,
         "expected OPENQASM 2.0");
  }

  void parse_statement() {
    if (!check(Tok::Ident)) {
      fail(QasmErrorKind::Syntax, source_, peek().line, peek().column,
           "expected a statement but found '" + peek().text + "'");
    }
    const Token& keyword = peek();
    const std::string& name = keyword.text;
    if (name == "include") {
      parse_include();
    } else if (name == "qreg" || name == "creg") {
      parse_register(name == "qreg");
    } else if (name == "measure") {
      parse_measure(keyword);
    } else if (name == "barrier") {
      parse_barrier(keyword);
    } else if (name == "if") {
      fail(QasmErrorKind::Unsupported, source_, keyword.line, keyword.column,
           "conditional 'if' operations are not supported");
    } else if (name == "reset") {
      fail(QasmErrorKind::Unsupported, source_, keyword.line, keyword.column,
           "'reset' is not supported");
    } else if (name == "opaque") {
      fail(QasmErrorKind::Unsupported, source_, keyword.line, keyword.column,
           "'opaque' gate declarations are not supported");
    } else if (name == "gate") {
      fail(QasmErrorKind::Unsupported, source_, keyword.line, keyword.column,
           "custom 'gate' definitions are not supported");
    } else {
      parse_gate_statement(advance());
    }
  }

  void parse_include() {
    advance();  // 'include'
    const Token& file = expect(Tok::String, "an include file name");
    expect(Tok::Semicolon, "';'");
    if (file.text != "qelib1.inc") {
      fail(QasmErrorKind::Unsupported, source_, file.line, file.column,
           "include '" + file.text +
               "' is not supported (only the built-in \"qelib1.inc\" subset)");
    }
    qelib_included_ = true;
  }

  void parse_register(bool quantum) {
    advance();  // 'qreg' / 'creg'
    const Token& name = expect(Tok::Ident, "a register name");
    expect(Tok::LBracket, "'['");
    const Token& length = expect(Tok::Number, "a register length");
    expect(Tok::RBracket, "']'");
    expect(Tok::Semicolon, "';'");
    if (!is_natural_literal(length.text)) {
      fail(QasmErrorKind::Syntax, source_, length.line, length.column,
           "register length must be a natural number");
    }
    if (regs_.count(name.text) != 0) {
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           "register '" + name.text + "' is already defined");
    }
    if (length.value < 1.0) {
      fail(QasmErrorKind::Semantic, source_, length.line, length.column,
           "register length must be positive");
    }
    if (length.value > static_cast<double>(kMaxBitCount)) {
      fail(QasmErrorKind::Semantic, source_, length.line, length.column,
           quantum ? "total qubit count exceeds 2^32" : "total classical bit count exceeds 2^32");
    }
    const std::size_t size = static_cast<std::size_t>(length.value);
    std::size_t& total = quantum ? total_qubits_ : total_clbits_;
    if (total + size > kMaxBitCount) {
      fail(QasmErrorKind::Semantic, source_, length.line, length.column,
           quantum ? "total qubit count exceeds 2^32" : "total classical bit count exceeds 2^32");
    }
    RegInfo& reg = regs_[name.text];
    reg.offset = total;
    reg.size = size;
    reg.quantum = quantum;
    total += size;
    if (quantum) {
      circuit_.num_qubits = total;
    } else {
      circuit_.num_clbits = total;
    }
  }

  ResolvedArg parse_arg(bool want_quantum, const char* what) {
    const Token& name = expect(Tok::Ident, what);
    const auto it = regs_.find(name.text);
    if (it == regs_.end()) {
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           "unknown register '" + name.text + "'");
    }
    const RegInfo& reg = it->second;
    if (reg.quantum != want_quantum) {
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           want_quantum ? "expected a quantum register but got classical register '"
                          + name.text + "'"
                        : "expected a classical register but got quantum register '" +
                              name.text + "'");
    }
    if (match(Tok::LBracket)) {
      const Token& index = expect(Tok::Number, "a register index");
      expect(Tok::RBracket, "']'");
      if (!is_natural_literal(index.text)) {
        fail(QasmErrorKind::Syntax, source_, index.line, index.column,
             "register index must be a natural number");
      }
      if (!(index.value < static_cast<double>(reg.size))) {
        fail(QasmErrorKind::Semantic, source_, index.line, index.column,
             "index " + index.text + " out of range for register '" + name.text + "[" +
                 std::to_string(reg.size) + "]'");
      }
      ResolvedArg arg;
      arg.is_register = false;
      arg.offset = reg.offset + static_cast<std::size_t>(index.value);
      arg.size = 1;
      return arg;
    }
    ResolvedArg arg;
    arg.is_register = true;
    arg.offset = reg.offset;
    arg.size = reg.size;
    return arg;
  }

  void parse_measure(const Token& keyword) {
    advance();  // 'measure'
    const ResolvedArg src = parse_arg(true, "a quantum register");
    expect(Tok::Arrow, "'->'");
    const ResolvedArg dst = parse_arg(false, "a classical register");
    expect(Tok::Semicolon, "';'");
    if (src.is_register != dst.is_register) {
      fail(QasmErrorKind::Semantic, source_, keyword.line, keyword.column,
           "measure requires the register-to-register or single-bit form");
    }
    if (src.is_register) {
      if (src.size != dst.size) {
        fail(QasmErrorKind::Semantic, source_, keyword.line, keyword.column,
             "measure register lengths differ (" + std::to_string(src.size) + " vs " +
                 std::to_string(dst.size) + ")");
      }
      for (std::size_t k = 0; k < src.size; ++k) {
        append_readout_at(src.offset + k, dst.offset + k, keyword);
      }
      return;
    }
    append_readout_at(src.offset, dst.offset, keyword);
  }

  void append_readout_at(std::size_t qubit, std::size_t clbit, const Token& keyword) {
    try {
      frontend::append_readout(circuit_, static_cast<std::uint32_t>(qubit),
                               static_cast<std::uint32_t>(clbit));
    } catch (const std::invalid_argument& error) {
      fail(QasmErrorKind::Semantic, source_, keyword.line, keyword.column, error.what());
    }
  }

  void parse_barrier(const Token& keyword) {
    advance();  // 'barrier'
    std::vector<std::uint32_t> qubits;
    do {
      const ResolvedArg arg = parse_arg(true, "a quantum register");
      for (std::size_t k = 0; k < arg.size; ++k) {
        qubits.push_back(static_cast<std::uint32_t>(arg.offset + k));
      }
    } while (match(Tok::Comma));
    expect(Tok::Semicolon, "';'");
    try {
      frontend::append_barrier(circuit_, std::move(qubits));
    } catch (const std::invalid_argument& error) {
      fail(QasmErrorKind::Semantic, source_, keyword.line, keyword.column, error.what());
    }
  }

  void parse_gate_statement(const Token& name) {
    const QasmGateEntry* entry = find_qasm_gate(name.text);
    if (entry == nullptr) {
      fail(QasmErrorKind::Unsupported, source_, name.line, name.column,
           "gate '" + name.text + "' is not in the supported gate set");
    }
    if (entry->needs_qelib && !qelib_included_) {
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           "gate '" + name.text + "' requires 'include \"qelib1.inc\"' before use");
    }

    // 源参数：先按源文法收集，再对照源参数个数；随后展开别名/补固定参数。
    double values[3] = {0.0, 0.0, 0.0};
    std::size_t value_count = 0;
    if (match(Tok::LParen)) {
      if (!check(Tok::RParen)) {
        values[value_count++] = parse_expr();
        while (match(Tok::Comma)) {
          if (value_count >= 3) {
            fail(QasmErrorKind::Syntax, source_, peek().line, peek().column,
                 "too many gate parameters");
          }
          values[value_count++] = parse_expr();
        }
      }
      expect(Tok::RParen, "')'");
    }
    if (value_count != entry->num_params) {
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           "gate '" + name.text + "' expects " + std::to_string(entry->num_params) +
               " parameter(s), got " + std::to_string(value_count));
    }
    double params[3] = {0.0, 0.0, 0.0};
    if (name.text == "u2") {
      params[0] = kQasmPi / 2.0;  // u2(phi,lambda) -> U3(pi/2,phi,lambda)
      params[1] = values[0];
      params[2] = values[1];
    } else {
      for (std::size_t k = 0; k < value_count; ++k) {
        params[k] = values[k];
      }
    }

    // 操作数：等长寄存器配对 + 标量广播，展开后逐门经共享追加函数入列。
    std::vector<ResolvedArg> args;
    args.push_back(parse_arg(true, "a quantum register"));
    while (match(Tok::Comma)) {
      args.push_back(parse_arg(true, "a quantum register"));
    }
    expect(Tok::Semicolon, "';'");
    const unsigned arity = frontend::gate_spec(entry->canonical).arity;
    if (args.size() != arity) {
      fail(QasmErrorKind::Semantic, source_, name.line, name.column,
           "gate '" + name.text + "' expects " + std::to_string(arity) + " operand(s), got " +
               std::to_string(args.size()));
    }
    std::size_t count = 1;
    for (const ResolvedArg& arg : args) {
      if (arg.is_register) {
        if (count == 1 && arg.size > 1) {
          count = arg.size;
        } else if (arg.size != count && arg.size != 1) {
          fail(QasmErrorKind::Semantic, source_, name.line, name.column,
               "register operands must have equal length");
        }
      }
    }
    for (std::size_t k = 0; k < count; ++k) {
      std::vector<std::uint32_t> qubits;
      qubits.reserve(args.size());
      for (const ResolvedArg& arg : args) {
        qubits.push_back(static_cast<std::uint32_t>(arg.offset + (arg.is_register ? k : 0)));
      }
      try {
        frontend::append_gate(circuit_, entry->canonical, std::move(qubits), params);
      } catch (const std::invalid_argument& error) {
        fail(QasmErrorKind::Semantic, source_, name.line, name.column, error.what());
      }
    }
  }

  std::vector<Token> tokens_;
  std::string source_;
  std::size_t pos_ = 0;
  std::map<std::string, RegInfo> regs_;
  std::size_t total_qubits_ = 0;
  std::size_t total_clbits_ = 0;
  bool qelib_included_ = false;
  Circuit circuit_;
};

}  // namespace

Circuit parse_qasm2(std::string_view text, std::string_view source_name) {
  const std::string source(source_name);
  Parser parser(lex(text, source), source);
  return parser.run();
}

Circuit load_qasm2(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  if (!file) {
    throw QasmError(QasmErrorKind::Io, path, 0, 0, "cannot open file");
  }
  std::string text((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
  if (file.bad()) {
    throw QasmError(QasmErrorKind::Io, path, 0, 0, "cannot read file");
  }
  return parse_qasm2(text, path);
}

}  // namespace compqsim
