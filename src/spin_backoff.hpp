// 忙等轮询的有界退避:仅用于"除了等待别无进展"的自旋循环。
// 前若干次纯自旋保持最低延迟,此后 sched_yield 让出核 —— 多 rank 同
// 节点密度下,裸自旋会与其它 rank 的主机侧提交/打包工作争抢 CPU
//(实测 hipszp/hipSZ 每 rank 常驻 ~1.15 核、单 run hipEventQuery 可达千万次)。
// 可推进其它工作的非阻塞 poll(如 GroupOperation 驱动循环内的轮询)
// 不得使用:让出会拖延其交替推进职责。
#pragma once

#include <sched.h>

namespace compqsim {

class SpinBackoff {
 public:
  void pause() {
    if (++spins_ < kSpinLimit) {
      return;
    }
    ::sched_yield();
    spins_ = 0;
  }

 private:
  static constexpr unsigned kSpinLimit = 1024;
  unsigned spins_ = 0;
};

}  // namespace compqsim
