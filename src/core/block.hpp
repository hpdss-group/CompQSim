// CompressedBlock：逻辑块身份与编码数据的关系。
//
// 一个压缩块 = 块身份（BlockId）+ 编码标记（codec）+ 编码载荷（payload）。
// 块大小、振幅索引与块 id 的位映射、合法编码标记集合（首个为 "raw"）
// 由第二阶段按真实执行需求确定；本文件只固定上述结构关系。
#pragma once

#include <cstddef>
#include <string>
#include <vector>

#include "core/types.hpp"

namespace compqsim {

// 编码表示标记。第二阶段定义合法值（如 "raw"）与选择策略。
using CodecTag = std::string;

struct CompressedBlock {
  BlockId id = 0;
  CodecTag codec;                  // 空表示尚未编码
  std::vector<std::byte> payload;  // 编码后的数据
};

}  // namespace compqsim
