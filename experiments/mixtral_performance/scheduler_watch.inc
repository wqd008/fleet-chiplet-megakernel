// Sample completion counters on the second wave of scheduler block 0.
// The worker's sources, task dispatch and shared-memory allocation are untouched.
__device__ int watch_ids[MIX_WATCH_CAPACITY], watch_count;
__device__ uint64_t watch_ticks[MIX_WATCH_CAPACITY], watch_stamp;
__global__ void watch_take_stamp() { watch_stamp=__builtin_amdgcn_s_memrealtime(); }
extern "C" int watch_clock(uint64_t *out) {
  watch_take_stamp<<<1,1>>>();
  return hipMemcpyFromSymbol(out,HIP_SYMBOL(watch_stamp),sizeof(*out))!=hipSuccess;
}
extern "C" int watch_configure(const int *ids,int n) {
  if (n<0 || n>MIX_WATCH_CAPACITY) return 1;
  if (n && hipMemcpyToSymbol(HIP_SYMBOL(watch_ids),ids,n*sizeof(int))!=hipSuccess) return 2;
  return hipMemcpyToSymbol(HIP_SYMBOL(watch_count),&n,sizeof(n))!=hipSuccess;
}
extern "C" int watch_read(uint64_t *out,int n) {
  return hipMemcpyFromSymbol(out,HIP_SYMBOL(watch_ticks),n*sizeof(*out))!=hipSuccess;
}
__device__ void observe_expert_events(RuntimeConfig config) {
  if (blockIdx.x!=0 || threadIdx.x!=64) return;
  const auto start=__builtin_amdgcn_s_memrealtime();
  for (int j=0;j<watch_count;j++) {
    int id=watch_ids[j];
    auto *counter=reinterpret_cast<unsigned long long*>(&config.all_event_counters[id]);
    auto threshold=static_cast<unsigned long long>(config.all_event_num_triggers[id]);
    while (__atomic_load_n(counter,__ATOMIC_RELAXED)<threshold) {
      if (__builtin_amdgcn_s_memrealtime()-start>300000000ULL) {
        watch_ticks[j]=0;
        return;
      }
      __builtin_amdgcn_s_sleep(4);
    }
    watch_ticks[j]=__builtin_amdgcn_s_memrealtime();
  }
}
