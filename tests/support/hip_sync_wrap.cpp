// --wrap 实现:计数后转发真实 HIP 同步。仅测试可执行文件链接本翻译单元
// 并传入 -Wl,--wrap=hipEventSynchronize,--wrap=hipStreamSynchronize。
#include "support/hip_sync_wrap.hpp"

extern "C" {
unsigned long long compqsim_test_hip_event_sync_calls = 0;
unsigned long long compqsim_test_hip_stream_sync_calls = 0;

int __real_hipEventSynchronize(void* event);
int __wrap_hipEventSynchronize(void* event) {
  ++compqsim_test_hip_event_sync_calls;
  return __real_hipEventSynchronize(event);
}

int __real_hipStreamSynchronize(void* stream);
int __wrap_hipStreamSynchronize(void* stream) {
  ++compqsim_test_hip_stream_sync_calls;
  return __real_hipStreamSynchronize(stream);
}
}  // extern "C"
