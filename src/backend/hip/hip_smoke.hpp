// HIP 烟雾验证入口（供 tests/hip 使用；签名不暴露 HIP 类型）。
#pragma once

namespace compqsim::backend::hip {

// 设备端写入 → 回读校验。返回 0 成功；非 0 为失败码（含义见实现注释）。
int smoke_roundtrip();

}  // namespace compqsim::backend::hip
