#pragma once

#include <hip/hip_bf16.h>

namespace kernel {
// A materialized BF16 intermediate in eager model code. The default fused
// schedule keeps its FP32 accumulator until the output store.
__device__ __forceinline__ float bf16_intermediate(float value) {
#ifdef MPK_ROUND_BF16_INTERMEDIATES
  return __bfloat162float(__float2bfloat16(value));
#else
  return value;
#endif
}
} // namespace kernel
