#include "frontend/qasm_lexer.hpp"

#include <cmath>
#include <cstdlib>
#include <utility>

namespace compqsim::qasm_detail {

[[noreturn]] void fail(QasmErrorKind kind, const std::string& source, std::uint32_t line,
                       std::uint32_t column, const std::string& message) {
  throw QasmError(kind, source, line, column, message);
}

static bool is_ident_start(char c) {
  return (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || c == '_';
}

static bool is_ident_char(char c) { return is_ident_start(c) || (c >= '0' && c <= '9'); }

static bool is_digit(char c) { return c >= '0' && c <= '9'; }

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

}  // namespace compqsim::qasm_detail
