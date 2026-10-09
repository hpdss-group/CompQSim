// 设备绑定纯函数(ADR 0008 §3)。requested 语义 = Options::device_id:
//   -1 = auto:可见设备数 == 1 → 设备 0(“每进程一张可见卡”的调度器隔离
//       部署);否则 device = local rank,local_rank ≥ device_count 抛错;
//    ≥ 0 = 显式覆盖,校验 < device_count。
// 纯函数、可单测;节点内物理唯一性检查(PCI 标识交换)在驱动层,需真实
// 多 rank 测试,不由本函数覆盖。
#pragma once

namespace compqsim {

// 返回解析后的设备号;非法配置抛 std::invalid_argument("compqsim: ...")。
int resolve_device_id(int requested, int device_count, int local_rank);

}  // namespace compqsim
