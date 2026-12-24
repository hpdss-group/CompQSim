// HIP 同步调用计数(仅 compqsim_rccl_exchange_tests 链接 --wrap 时生效):
// 统计本进程内 hipEventSynchronize / hipStreamSynchronize 的调用次数,
// 供"poll() 内零同步"断言在 begin 返回后快照、complete 后比对。
#pragma once

extern "C" {
extern unsigned long long compqsim_test_hip_event_sync_calls;
extern unsigned long long compqsim_test_hip_stream_sync_calls;
}
