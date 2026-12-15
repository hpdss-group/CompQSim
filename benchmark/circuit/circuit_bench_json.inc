// 分节片段:SHA-256、计时/格式化与 JSON 原语及压缩配置 JSON。
// 由 circuit_bench_impl.hpp 在 compqsim_bench 匿名命名空间内按序包含,不可独立包含。
// ---------------------------------------------------------------------------
// SHA-256(FIPS 180-4;自包含实现,冻结输入身份用,不引入依赖)。
class Sha256 {
 public:
  Sha256() { reset(); }
  void reset() {
    h_[0] = 0x6a09e667; h_[1] = 0xbb67ae85; h_[2] = 0x3c6ef372; h_[3] = 0xa54ff53a;
    h_[4] = 0x510e527f; h_[5] = 0x9b05688c; h_[6] = 0x1f83d9ab; h_[7] = 0x5be0cd19;
    total_bits_ = 0;
    buf_len_ = 0;
  }
  void update(const std::uint8_t* data, std::size_t len) {
    total_bits_ += static_cast<std::uint64_t>(len) * 8;
    while (len > 0) {
      const std::size_t take = std::min(len, sizeof(buf_) - buf_len_);
      std::memcpy(buf_ + buf_len_, data, take);
      buf_len_ += take;
      data += take;
      len -= take;
      if (buf_len_ == sizeof(buf_)) {
        process_block(buf_);
        buf_len_ = 0;
      }
    }
  }
  void final(std::uint8_t out[32]) {
    const std::uint8_t pad = 0x80;
    const std::uint64_t bits_before_pad = total_bits_;
    update(&pad, 1);
    const std::uint8_t zero = 0x00;
    while (buf_len_ != 56) {
      update(&zero, 1);
    }
    // 长度字段 = 填充前的比特数(update 已推进计数,此处手写避免二次累计)。
    std::uint8_t len_bytes[8];
    for (int i = 0; i < 8; ++i) {
      len_bytes[i] = static_cast<std::uint8_t>(bits_before_pad >> (56 - 8 * i));
    }
    std::memcpy(buf_ + 56, len_bytes, 8);
    buf_len_ = 0;
    process_block(buf_);
    for (int i = 0; i < 8; ++i) {
      out[4 * i + 0] = static_cast<std::uint8_t>(h_[i] >> 24);
      out[4 * i + 1] = static_cast<std::uint8_t>(h_[i] >> 16);
      out[4 * i + 2] = static_cast<std::uint8_t>(h_[i] >> 8);
      out[4 * i + 3] = static_cast<std::uint8_t>(h_[i]);
    }
  }
  static std::string hex_of(const std::vector<std::byte>& bytes) {
    Sha256 sha;
    sha.update(reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size());
    return sha.final_hex();
  }
  std::string final_hex() {
    static const char* digits = "0123456789abcdef";
    std::uint8_t digest[32];
    final(digest);
    std::string out;
    out.reserve(64);
    for (const std::uint8_t b : digest) {
      out += digits[b >> 4];
      out += digits[b & 0xF];
    }
    return out;
  }

 private:
  static std::uint32_t rotr(std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
  void process_block(const std::uint8_t* p) {
    static const std::uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2};
    std::uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
      w[i] = (static_cast<std::uint32_t>(p[4 * i]) << 24) |
             (static_cast<std::uint32_t>(p[4 * i + 1]) << 16) |
             (static_cast<std::uint32_t>(p[4 * i + 2]) << 8) |
             static_cast<std::uint32_t>(p[4 * i + 3]);
    }
    for (int i = 16; i < 64; ++i) {
      const std::uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
      const std::uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
      w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    std::uint32_t a = h_[0], b = h_[1], c = h_[2], d = h_[3];
    std::uint32_t e = h_[4], f = h_[5], g = h_[6], hh = h_[7];
    for (int i = 0; i < 64; ++i) {
      const std::uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
      const std::uint32_t ch = (e & f) ^ (~e & g);
      const std::uint32_t t1 = hh + S1 + ch + k[i] + w[i];
      const std::uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
      const std::uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
      const std::uint32_t t2 = S0 + maj;
      hh = g; g = f; f = e; e = d + t1;
      d = c; c = b; b = a; a = t1 + t2;
    }
    h_[0] += a; h_[1] += b; h_[2] += c; h_[3] += d;
    h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += hh;
  }
  std::uint32_t h_[8];
  std::uint64_t total_bits_ = 0;
  std::uint8_t buf_[64];
  std::size_t buf_len_ = 0;
};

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

