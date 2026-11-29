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

// MoE TopK Softmax routing kernel for MI300/MI350.
// Fused softmax + top-k selection + routing index generation.
// Adapted from topk_softmax_sm100.cuh for HIP/AMD.

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>

namespace kernel {

#ifdef MPK_DEBUG_MOE_MASK
__device__ int g_topk_dbg_count = 0;
#endif

static constexpr int MI300_WARP_SIZE = 64; // AMD wavefront size

// Fused TopK softmax kernel for AMD MI300/MI350.
// Uses wave-level reductions with __shfl_xor for max/sum across experts.
//
// Block size: 256 threads (4 wavefronts of 64).
// Each wavefront processes multiple rows in parallel.
//
// Template parameters:
//   T           - data type (bf16)
//   VPT         - values per thread (power of 2)
//   NUM_EXPERTS - total number of experts (power of 2)
//   BYTES_PER_LDG - bytes per vectorized load (8 or 16)
template <typename T,
          int VPT,
          int NUM_EXPERTS,
          int BYTES_PER_LDG,
          bool BF16_SCORES = false,
          int EXPERT_ORDER_K = 0>
__device__ __forceinline__ void topk_softmax_mi300_task_impl(
    void *__restrict__ input_ptr,              // [num_rows, NUM_EXPERTS]
    void *__restrict__ output_ptr,             // [num_rows, k] (float weights)
    int const num_rows,
    int const k,
    void *__restrict__ routing_indices_ptr,    // [NUM_EXPERTS, num_rows] int32
    void *__restrict__ active_expert_ids_ptr,  // [NUM_EXPERTS + 1] int32
    int const start_expert,
    int const end_expert,
    bool const renormalize) {
  T *input = static_cast<T *>(input_ptr);
  float *output = static_cast<float *>(output_ptr);
  int *routing_indices = static_cast<int *>(routing_indices_ptr);
  int *active_expert_ids = static_cast<int *>(active_expert_ids_ptr);

#ifdef MPK_DEBUG_MOE_MASK
  // If every top-k slot resolves to expert 0 the argmax tie-break is firing,
  // which means the gate logits are all equal -- i.e. the gate GEMM produced
  // nothing.  Print them before this kernel zeroes the buffer.
  if (threadIdx.x == 0) {
    int c = atomicAdd(&g_topk_dbg_count, 1);
    if (c < 3) {
      printf("[TOPK_DBG] rows=%d gate_in[0][0..7]: %f %f %f %f %f %f %f %f\n",
             num_rows,
             (float)input[0], (float)input[1], (float)input[2], (float)input[3],
             (float)input[4], (float)input[5], (float)input[6], (float)input[7]);
    }
  }
#endif

  // Keep marks separate from the compact output while different waves select experts.
  __shared__ unsigned int active[(NUM_EXPERTS + 31) / 32];
  for (int i = threadIdx.x; i < (NUM_EXPERTS + 31) / 32; i += blockDim.x) {
    active[i] = 0;
  }
  if (routing_indices != nullptr) {
    for (int i = threadIdx.x; i < (end_expert - start_expert) * num_rows; i += blockDim.x) {
      routing_indices[i] = 0;
    }
  }
  __syncthreads();

  // Compile-time constants
  static constexpr int ELTS_PER_LDG = BYTES_PER_LDG / sizeof(T);
  static constexpr int ELTS_PER_ROW = NUM_EXPERTS;
  static constexpr int THREADS_PER_ROW = ELTS_PER_ROW / VPT;
  static constexpr int LDG_PER_THREAD = VPT / ELTS_PER_LDG;

  static_assert(VPT == (VPT & -VPT), "VPT must be power of 2");
  static_assert(NUM_EXPERTS == (NUM_EXPERTS & -NUM_EXPERTS),
                "NUM_EXPERTS must be power of 2");
  static_assert(MI300_WARP_SIZE % THREADS_PER_ROW == 0,
                "THREADS_PER_ROW must divide warp size");

  static constexpr int ELTS_PER_WARP = MI300_WARP_SIZE * VPT;
  static constexpr int ROWS_PER_WARP = ELTS_PER_WARP / ELTS_PER_ROW;

  int const warp_idx = threadIdx.x / MI300_WARP_SIZE;
  int const lane_idx = threadIdx.x % MI300_WARP_SIZE;
  int const warp_base_row = warp_idx * ROWS_PER_WARP;
  int const thread_row_in_warp = lane_idx / THREADS_PER_ROW;
  int const first_row = warp_base_row + thread_row_in_warp;
  int const thread_group_idx = lane_idx % THREADS_PER_ROW;

  for (int thread_row = first_row; thread_row < num_rows;
       thread_row += blockDim.x / THREADS_PER_ROW) {
    // Load row data
    T *thread_row_ptr = input + thread_row * ELTS_PER_ROW;
    int const first_elt = thread_group_idx * ELTS_PER_LDG;
    T *thread_read_ptr = thread_row_ptr + first_elt;

    float row_chunk[VPT];
    // Vectorized load
    for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
      int base = ldg * ELTS_PER_LDG;
      int src_offset = ldg * THREADS_PER_ROW * ELTS_PER_LDG;
      for (int e = 0; e < ELTS_PER_LDG; ++e) {
        row_chunk[base + e] = static_cast<float>(thread_read_ptr[src_offset + e]);
      }
    }

    // Reset input buffer to 0 (for split-k gate linear compatibility)
    //
    // MI300X adaptation: DISABLED.  This is a WRITE to the task's own input
    // tensor (moe_gate_out), which is also written by the gate GEMM immediately
    // upstream.  Measured consequence: the router observed the gate buffer
    // before the gate had written it (all NaNs), the top-k tie-break then
    // degenerated to "always expert 0", and the whole MoE collapsed to a single
    // expert.  It is only needed by the --splitk-gate path, which additionally
    // has no reduction stage in this demo, so nothing is lost by dropping it.
#ifdef MPK_MOE_TOPK_ZERO_INPUT
    for (int ldg = 0; ldg < LDG_PER_THREAD; ++ldg) {
      int src_offset = ldg * THREADS_PER_ROW * ELTS_PER_LDG;
      for (int e = 0; e < ELTS_PER_LDG; ++e) {
        thread_read_ptr[src_offset + e] = static_cast<T>(0);
      }
    }
#endif

    // Max reduction within subgroup
    float thread_max = row_chunk[0];
    for (int ii = 1; ii < VPT; ++ii) {
      thread_max = fmaxf(thread_max, row_chunk[ii]);
    }
    for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      float other = __shfl_xor(thread_max, mask, THREADS_PER_ROW);
      thread_max = fmaxf(thread_max, other);
    }

    // Softmax
    float row_sum = 0.f;
    for (int ii = 0; ii < VPT; ++ii) {
      row_chunk[ii] = expf(row_chunk[ii] - thread_max);
      row_sum += row_chunk[ii];
    }
    for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
      row_sum += __shfl_xor(row_sum, mask, THREADS_PER_ROW);
    }
    float const inv_sum = 1.f / row_sum;
    for (int ii = 0; ii < VPT; ++ii) {
      row_chunk[ii] *= inv_sum;
      if constexpr (BF16_SCORES) {
        row_chunk[ii] = static_cast<float>(static_cast<T>(row_chunk[ii]));
      }
    }

    // Fused Top-K selection
    int const start_col = first_elt;
    static constexpr int COLS_PER_GROUP_LDG = ELTS_PER_LDG * THREADS_PER_ROW;
    float row_sum_for_renorm = 0.f;

    for (int k_idx = 0; k_idx < k; ++k_idx) {
      // Find local max
      float max_val = row_chunk[0];
      int expert = start_col;
      for (int ldg = 0, col = start_col; ldg < LDG_PER_THREAD;
           ++ldg, col += COLS_PER_GROUP_LDG) {
        for (int ii = 0; ii < ELTS_PER_LDG; ++ii) {
          float val = row_chunk[ldg * ELTS_PER_LDG + ii];
          if (val > max_val) {
            max_val = val;
            expert = col + ii;
          }
        }
      }

      // Argmax reduce across subgroup
      for (int mask = THREADS_PER_ROW / 2; mask > 0; mask /= 2) {
        float other_max = __shfl_xor(max_val, mask, THREADS_PER_ROW);
        int other_expert = __shfl_xor(expert, mask, THREADS_PER_ROW);
        if (other_max > max_val ||
            (other_max == max_val && other_expert < expert)) {
          max_val = other_max;
          expert = other_expert;
        }
      }

      // Write top-k result
      if (thread_group_idx == 0) {
        bool const node_uses = (expert >= start_expert && expert < end_expert);
        int const out_idx = k * thread_row + k_idx;
        output[out_idx] = max_val;
        row_sum_for_renorm += max_val;

        if (node_uses) {
          if (routing_indices != nullptr) {
            routing_indices[(expert - start_expert) * num_rows + thread_row] = k_idx + 1;
          }
          if (active_expert_ids != nullptr) {
            atomicOr(&active[expert / 32], 1u << (expert % 32));
          }
        }
      }

      // Blank out winner for next iteration
      if (k_idx + 1 < k) {
        int const ldg_group = expert / COLS_PER_GROUP_LDG;
        int const thread_to_clear = (expert / ELTS_PER_LDG) % THREADS_PER_ROW;
        if (thread_group_idx == thread_to_clear) {
          int const offset = expert % ELTS_PER_LDG;
          row_chunk[ldg_group * ELTS_PER_LDG + offset] = -10000.f;
        }
      }
    }

    // Optional renormalization
    if (renormalize && thread_group_idx == 0) {
      float inv = 1.f / row_sum_for_renorm;
      for (int k_idx = 0; k_idx < k; ++k_idx) {
        int const out_idx = k * thread_row + k_idx;
        output[out_idx] *= inv;
      }
    }
    // Eager DeepSeek accumulates its BF16 products in increasing expert ID.
    // One lane owns all slot and probability writes for each row.
    if constexpr (EXPERT_ORDER_K > 0) {
      if (thread_group_idx == 0) {
        float ordered[EXPERT_ORDER_K];
        int rank = 0;
        for (int e = start_expert; e < end_expert; ++e) {
          int &slot = routing_indices[(e - start_expert) * num_rows + thread_row];
          if (slot) {
            ordered[rank++] = output[k * thread_row + slot - 1];
            slot = rank;
          }
        }
        for (int j = 0; j < rank; ++j) output[k * thread_row + j] = ordered[j];
      }
    }
  }
  __syncthreads();
  if (active_expert_ids != nullptr && threadIdx.x == 0) {
    int count = 0;
    for (int word = 0; word < (NUM_EXPERTS + 31) / 32; ++word) {
      unsigned int bits = active[word];
      while (bits) {
        active_expert_ids[count++] = 32 * word + __ffs(bits) - 1;
        bits &= bits - 1;
      }
    }
    active_expert_ids[NUM_EXPERTS] = count;
  }
}

} // namespace kernel
