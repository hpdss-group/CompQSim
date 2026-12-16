// 分节片段:计时/格式化与 JSON 原语及压缩配置 JSON(SHA-256 见 support/sha256.hpp)。
// 由 circuit_bench_impl.hpp 在 compqsim_bench 匿名命名空间内按序包含,不可独立包含。
using compqsim::test::Sha256;

// ---------------------------------------------------------------------------
// 小工具。
double steady_ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0)
      .count();
}

std::string utc_timestamp() {
  const std::time_t now = std::time(nullptr);
  std::tm tm_buf{};
  gmtime_r(&now, &tm_buf);
  char buf[32];
  std::strftime(buf, sizeof(buf), "%Y-%m-%dT%H:%M:%SZ", &tm_buf);
  return buf;
}

std::string fmt_g(double v) {
  char buf[40];
  std::snprintf(buf, sizeof(buf), "%.17g", v);
  return buf;
}

std::string fmt_u64(std::uint64_t v) {
  char buf[32];
  std::snprintf(buf, sizeof(buf), "%llu", static_cast<unsigned long long>(v));
  return buf;
}

std::string json_escape(std::string_view s) {
  std::string out;
  out.reserve(s.size() + 8);
  for (const char c : s) {
    switch (c) {
      case '"': out += "\\\""; break;
      case '\\': out += "\\\\"; break;
      case '\n': out += "\\n"; break;
      case '\r': out += "\\r"; break;
      case '\t': out += "\\t"; break;
      default:
        if (static_cast<unsigned char>(c) < 0x20) {
          char buf[8];
          std::snprintf(buf, sizeof(buf), "\\u%04x", c);
          out += buf;
        } else {
          out += c;
        }
    }
  }
  return out;
}

std::string json_quoted(std::string_view s) { return "\"" + json_escape(s) + "\""; }

// JSON 字段拼接器:只负责逗号分隔与转义,大括号由调用方显式添加
//(避免 RAII 析构补括号在拷贝/嵌套时产生的作用域陷阱)。
class JsonFields {
 public:
  explicit JsonFields(std::string& sink) : sink_(&sink) {}
  JsonFields(const JsonFields&) = delete;
  JsonFields& operator=(const JsonFields&) = delete;

  void str(const std::string& key, std::string_view value) {
    sep();
    *sink_ += json_quoted(key) + ":" + json_quoted(value);
  }
  void num(const std::string& key, double value) {
    sep();
    *sink_ += json_quoted(key) + ":" + (std::isfinite(value) ? fmt_g(value) : "null");
  }
  void u64(const std::string& key, std::uint64_t value) {
    sep();
    *sink_ += json_quoted(key) + ":" + fmt_u64(value);
  }
  void i64(const std::string& key, std::int64_t value) {
    sep();
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%lld", static_cast<long long>(value));
    *sink_ += json_quoted(key) + ":" + buf;
  }
  void boolean(const std::string& key, bool value) {
    sep();
    *sink_ += json_quoted(key) + ":" + (value ? "true" : "false");
  }
  void null(const std::string& key) {
    sep();
    *sink_ += json_quoted(key) + ":null";
  }
  void raw(const std::string& key, std::string_view raw_json) {
    sep();
    *sink_ += json_quoted(key);
    *sink_ += ":";
    *sink_ += raw_json;
  }

 private:
  void sep() {
    if (!first_) {
      *sink_ += ",";
    }
    first_ = false;
  }
  std::string* sink_;
  bool first_ = true;
};

// 分节构造:"{" + fields + "}"(fields 在对象存活期内写入)。
template <typename Fill>
std::string json_section(Fill&& fill) {
  std::string s = "{";
  JsonFields f(s);
  fill(f);
  s += "}";
  return s;
}

// Effective compression configuration from the single C++ table. The MPI
// startup digest and the experiment identity are both derived from it; the
// benchmark driver only transports this JSON (probe before any session, and
// the same object embedded in every record's config section).
std::string compression_config_json(
    const compqsim::compression::CompressionEnvironmentDescription& description) {
  std::string entries = "[";
  for (std::size_t i = 0; i < description.entries.size(); ++i) {
    const auto& entry = description.entries[i];
    if (i) entries += ",";
    entries += json_section([&](JsonFields& f) {
      f.str("name", entry.name);
      f.str("value", entry.value);
      f.boolean("retired", entry.retired);
      f.boolean("in_digest", entry.in_digest);
      f.boolean("in_identity", entry.in_identity);
    });
  }
  entries += "]";
  return json_section([&](JsonFields& f) {
    f.boolean("ok", description.ok);
    f.str("error", description.error);
    f.str("retired_present", description.retired_present);
    f.u64("digest", description.digest);
    f.u64("identity_digest", description.identity_digest);
    f.raw("entries", entries);
  });
}

// meta 文件:"key: value" 文本行(与 utils/generate_*_corpus.py 约定一致)。
std::vector<std::pair<std::string, std::string>> parse_meta_text(std::string_view text) {
  std::vector<std::pair<std::string, std::string>> entries;
  auto trim = [](std::string_view s) {
    while (!s.empty() && (s.front() == ' ' || s.front() == '\t' || s.front() == '\r')) {
      s.remove_prefix(1);
    }
    while (!s.empty() && (s.back() == ' ' || s.back() == '\t' || s.back() == '\r')) {
      s.remove_suffix(1);
    }
    return std::string(s);
  };
  std::size_t pos = 0;
  while (pos < text.size()) {
    const std::size_t eol = text.find('\n', pos);
    const std::string_view line =
        text.substr(pos, eol == std::string_view::npos ? text.size() - pos : eol - pos);
    pos = eol == std::string_view::npos ? text.size() : eol + 1;
    const std::size_t colon = line.find(':');
    if (colon == std::string_view::npos) {
      continue;
    }
    const std::string key = trim(line.substr(0, colon));
    const std::string value = trim(line.substr(colon + 1));
    if (!key.empty()) {
      entries.emplace_back(key, value);
    }
  }
  return entries;
}

const std::string* meta_get(const std::vector<std::pair<std::string, std::string>>& meta,
                            const std::string& key) {
  for (const auto& kv : meta) {
    if (kv.first == key) {
      return &kv.second;
    }
  }
  return nullptr;
}

