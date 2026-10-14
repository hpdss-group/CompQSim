// MQT 语料加载器(唯一样板来源):三处逐字复制的 ~30 行解析代码合一。
// 契约:读 COMPQSIM_MQT_CORPUS_DIR(未设置 → SKIP,由档位口径决定缺语料
// 是否算失败);必需文件缺失/不可读 → FAIL;解析成功返回内容。
// 校准点:本加载器只负责"读得到、读得对"(维度/来源/相位约定由调用方
// 与元数据各自校验),不复制任何生产逻辑。
#pragma once

#include <catch2/catch_test_macros.hpp>

#include <complex>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace compqsim::test::mqt {

constexpr const char* kCorpusEnvVar = "COMPQSIM_MQT_CORPUS_DIR";

inline std::string corpus_path(const std::string& name) {
  const char* dir = std::getenv(kCorpusEnvVar);
  if (dir == nullptr || *dir == '\0') {
    SKIP("MQT corpus not configured: set COMPQSIM_MQT_CORPUS_DIR to the "
         "directory produced by scripts/generate_mqt_corpus.sh");
  }
  return std::string(dir) + "/" + name;
}

inline std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream file(path);
  if (!file) {
    FAIL("required corpus file is missing or unreadable: " << path);
  }
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(file, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

// MANIFEST 行 → (qasm, meta, state;state == "-" 表示无金值态)。
struct ManifestEntry {
  std::string qasm_name;
  std::string meta_name;
  std::string state_name;
};

inline std::vector<ManifestEntry> read_manifest() {
  std::vector<ManifestEntry> entries;
  for (const std::string& entry : read_lines(corpus_path("MANIFEST.txt"))) {
    std::istringstream fields(entry);
    ManifestEntry e;
    fields >> e.qasm_name >> e.meta_name >> e.state_name;
    entries.push_back(e);
  }
  return entries;
}

// 元数据文件 → 键值表(行格式 "key: value")。
inline std::map<std::string, std::string> read_metadata(const std::string& meta_name) {
  std::map<std::string, std::string> meta;
  for (const std::string& line : read_lines(corpus_path(meta_name))) {
    const auto colon = line.find(": ");
    if (colon == std::string::npos) {
      FAIL("malformed metadata line: " << line);
    }
    meta[line.substr(0, colon)] = line.substr(colon + 2);
  }
  return meta;
}

// 金值态文件 → 交错 re/im(每行两个 double)。
inline std::vector<std::complex<double>> read_state(const std::string& state_name) {
  std::vector<std::complex<double>> want;
  for (const std::string& line : read_lines(corpus_path(state_name))) {
    std::istringstream parts(line);
    double re = 0.0;
    double im = 0.0;
    parts >> re >> im;
    want.emplace_back(re, im);
  }
  return want;
}

}  // namespace compqsim::test::mqt
