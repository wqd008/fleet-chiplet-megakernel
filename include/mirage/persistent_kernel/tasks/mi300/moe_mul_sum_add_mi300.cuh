/* Copyright 2025 CMU
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// MoE weighted sum + residual addition kernel for MI300/MI350.
// output[b, h] = residual[b, h] + sum_k(input[b, k, h] * weight[b, k])

#pragma once

#include "bf16_intermediates.cuh"
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace kernel {

#ifdef MPK_DEBUG_MOE_MASK
__device__ int g_moe_dbg_mulsum_count = 0;
#endif

template <typename T,
          int BATCH_SIZE,
          int OUTPUT_SIZE,
          int NUM_TOPK,
          int OUTPUT_STRIDE>
__device__ __forceinline__ void
    mul_sum_add_mi300_task_impl(void const *input_ptr,
                                void const *weight_ptr,
                                void const *residual_ptr,
                                void *output_ptr) {
  T const *__restrict__ d_input = static_cast<T const *>(input_ptr);
  T const *__restrict__ d_residual = static_cast<T const *>(residual_ptr);
  float const *__restrict__ d_weight = static_cast<float const *>(weight_ptr);
  T *__restrict__ d_output = static_cast<T *>(output_ptr);

#ifdef MPK_DEBUG_MOE_MASK
  if (threadIdx.x == 0) {
    int c = atomicAdd(&g_moe_dbg_mulsum_count, 1);
    if (c < 2) {
      printf("[MOE_DBG] mul_sum_add B=%d OUT=%d TOPK=%d OSTRIDE=%d\n",
             (int)BATCH_SIZE, (int)OUTPUT_SIZE, (int)NUM_TOPK,
             (int)OUTPUT_STRIDE);
    }
  }
#endif

  for (int row_idx = 0; row_idx < BATCH_SIZE; ++row_idx) {
    for (int i = threadIdx.x; i < OUTPUT_SIZE; i += blockDim.x) {
      T res_val = d_residual[row_idx * OUTPUT_STRIDE + i];
#ifdef MPK_ROUND_BF16_INTERMEDIATES
      // Eager Mixtral multiplies and accumulates expert contributions in BF16,
      // then adds the residual. For top-2 the sum is independent of slot order.
      float sum_val = 0.0f;
#pragma unroll
      for (int slot = 0; slot < NUM_TOPK; ++slot) {
        float val = static_cast<float>(d_input[(row_idx * NUM_TOPK + slot) * OUTPUT_STRIDE + i]);
        float weight = bf16_intermediate(d_weight[row_idx * NUM_TOPK + slot]);
        sum_val = bf16_intermediate(sum_val + bf16_intermediate(val * weight));
      }
      sum_val += static_cast<float>(res_val);
#else
      float sum_val = static_cast<float>(res_val);
#pragma unroll
      for (int topk_idx = 0; topk_idx < NUM_TOPK; ++topk_idx) {
        T val = d_input[row_idx * OUTPUT_STRIDE * NUM_TOPK +
                        topk_idx * OUTPUT_STRIDE + i];
        float weight = d_weight[row_idx * NUM_TOPK + topk_idx];
        sum_val += static_cast<float>(val) * weight;
      }
#endif
      d_output[row_idx * OUTPUT_STRIDE + i] = static_cast<T>(sum_val);
    }
  }
}

// Add the decoder skip connection after the merged FFN has been rounded to BF16.
template <int WIDTH>
__device__ __forceinline__ void residual_add_mi300_task_impl(
    void const *input, void const *residual, void *output) {
  auto const *x = static_cast<hip_bfloat16 const *>(input);
  auto const *skip = static_cast<hip_bfloat16 const *>(residual);
  auto *out = static_cast<hip_bfloat16 *>(output);
  for (int i = threadIdx.x; i < WIDTH; i += blockDim.x) {
    out[i] = static_cast<hip_bfloat16>(static_cast<float>(x[i]) + static_cast<float>(skip[i]));
  }
}

} // namespace kernel
