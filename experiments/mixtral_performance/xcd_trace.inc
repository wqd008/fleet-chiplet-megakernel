// Diagnostic JIT only: one buffer per worker on the 304-CU MI300X VF.
struct MixInterval { uint64_t begin, end; uint32_t task, kind; };
constexpr int mix_capacity = MIX_INTERVAL_CAPACITY;
extern "C" int mix_interval_capacity() { return mix_capacity; }
__device__ MixInterval mix_intervals[304][mix_capacity];
__device__ unsigned mix_counts[304], mix_xcd[304], mix_trace_enabled;
__device__ uint64_t mix_stamp;
__global__ void mix_take_stamp() { mix_stamp = __builtin_amdgcn_s_memrealtime(); }
extern "C" int mix_clock(uint64_t *value) {
  mix_take_stamp<<<1,1>>>();
  return hipMemcpyFromSymbol(value, HIP_SYMBOL(mix_stamp), sizeof(*value)) != hipSuccess;
}
extern "C" int mix_enable(unsigned enable) {
  return hipMemcpyToSymbol(HIP_SYMBOL(mix_trace_enabled), &enable, sizeof(enable)) != hipSuccess;
}
extern "C" int mix_read(void *data, void *counts, void *xcd) {
  if (hipMemcpyFromSymbol(data, HIP_SYMBOL(mix_intervals), sizeof(mix_intervals)) != hipSuccess) return 1;
  if (hipMemcpyFromSymbol(counts, HIP_SYMBOL(mix_counts), sizeof(mix_counts)) != hipSuccess) return 2;
  return hipMemcpyFromSymbol(xcd, HIP_SYMBOL(mix_xcd), sizeof(mix_xcd)) != hipSuccess;
}
