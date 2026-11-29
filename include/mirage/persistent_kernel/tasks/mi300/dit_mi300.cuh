#pragma once

// Fixed DiT-XL/2-256 tiles. Each task runs on one 256-thread worker (four
// wave64s).
namespace kernel {
namespace dit_detail {
__device__ __forceinline__ float
    reduce(float value, float *shared, bool maximum = false) {
  int i = threadIdx.x;
  shared[i] = value;
  __syncthreads();
  for (int stride = 128; stride; stride /= 2) {
    if (i < stride) {
      shared[i] = maximum ? fmaxf(shared[i], shared[i + stride])
                          : shared[i] + shared[i + stride];
    }
    __syncthreads();
  }
  float result = shared[0];
  __syncthreads();
  return result;
}
} // namespace dit_detail

// One wave computes a 16x16 output with a 16x16x4 FP32 MFMA. The last
// projection has 32 columns and uses two waves. Condition vectors use GEMV.
template <int M, int K, int N>
__device__ __forceinline__ void
    dit_linear(void const *ap, void const *bp, void const *biasp, void *op) {
  auto a = (float const *)ap, w = (float const *)bp,
       bias = (float const *)biasp;
  auto out = (float *)op;
  constexpr int tile = N < 64 ? N : 64;
  int i = threadIdx.x;
  if constexpr (M == 1) {
    int lane = i % 64;
    for (int n = i / 64; n < tile; n += 4) {
      float sum = 0;
      for (int k = lane; k < K; k += 64) {
        sum = fmaf(a[k], w[n * K + k], sum);
      }
      for (int d = 32; d; d /= 2) {
        sum += __shfl_down(sum, d, 64);
      }
      if (!lane) {
        out[n] = sum + bias[n];
      }
    }
  } else {
    static_assert((M == 16 || M == 32) && K % 4 == 0 && tile % 16 == 0);
    int lane = i % 64, wave = i / 64;
    if (wave * 16 >= tile) {
      return;
    }
    using Acc = float __attribute__((ext_vector_type(4)));
    for (int row = 0; row < M; row += 16) {
      Acc acc = {0, 0, 0, 0};
      int col = wave * 16 + lane % 16;
      for (int k = 0; k < K; k += 4) {
        float x = a[(row + lane % 16) * K + k + lane / 16],
              y = w[col * K + k + lane / 16];
        acc = __builtin_amdgcn_mfma_f32_16x16x4f32(x, y, acc, 0, 0, 0);
      }
      for (int j = 0; j < 4; ++j) {
        out[(row + 4 * (lane / 16) + j) * N + col] = acc[j] + bias[col];
      }
    }
  }
}

__device__ __forceinline__ void dit_patch(void const *ip, void *op, int p) {
  int i = threadIdx.x;
  if (i < 16) {
    ((float *)op)[i] =
        ((float const *)ip)[(i / 4) * 1024 + (p / 16 * 2 + (i % 4) / 2) * 32 +
                            p % 16 * 2 + i % 2];
  }
}
__device__ __forceinline__ void dit_unpatch(void const *ip, void *op, int p) {
  int i = threadIdx.x;
  if (i < 32) {
    ((float *)op)[(i % 8) * 1024 + (p / 16 * 2 + i / 16) * 32 + p % 16 * 2 +
                  (i / 8) % 2] = ((float const *)ip)[i];
  }
}
__device__ __forceinline__ void dit_time(void const *tp, void *op) {
  int i = threadIdx.x;
  float arg = *(float const *)tp * expf(-logf(10000.f) * (i % 128) / 128.f);
  ((float *)op)[i] = i < 128 ? cosf(arg) : sinf(arg);
}
__device__ __forceinline__ void dit_silu(void const *ip, void *op) {
  for (int i = threadIdx.x; i < 1152; i += 256) {
    float x = ((float const *)ip)[i];
    ((float *)op)[i] = x / (1 + expf(-x));
  }
}
__device__ __forceinline__ void
    dit_condition(void const *tp, void const *yp, void const *ep, void *op) {
  int label = *(int const *)yp;
  for (int i = threadIdx.x; i < 1152; i += 256) {
    float c = ((float const *)tp)[i] + ((float const *)ep)[label * 1152 + i];
    ((float *)op)[i] = c / (1 + expf(-c));
  }
}
__device__ __forceinline__ void
    dit_add_pos(void const *ip, void const *pp, void *op) {
  for (int i = threadIdx.x; i < 1152; i += 256) {
    ((float *)op)[i] = ((float const *)ip)[i] + ((float const *)pp)[i];
  }
}
template <int Offset>
__device__ __forceinline__ void
    dit_norm(void const *ip, void const *mp, void *op) {
  __shared__ float tmp[256];
  auto x = (float const *)ip, mod = (float const *)mp + Offset * 1152;
  float s = 0;
  for (int i = threadIdx.x; i < 1152; i += 256) {
    s += x[i];
  }
  float mean = dit_detail::reduce(s, tmp) / 1152;
  s = 0;
  for (int i = threadIdx.x; i < 1152; i += 256) {
    s = fmaf(x[i] - mean, x[i] - mean, s);
  }
  float inv = rsqrtf(dit_detail::reduce(s, tmp) / 1152 + 1.e-6f);
  for (int i = threadIdx.x; i < 1152; i += 256) {
    ((float *)op)[i] = (x[i] - mean) * inv * (1 + mod[1152 + i]) + mod[i];
  }
}
template <int Offset>
__device__ __forceinline__ void
    dit_gate(void const *xp, void const *branch, void const *mp, void *op) {
  for (int i = threadIdx.x; i < 1152; i += 256) {
    ((float *)op)[i] =
        ((float const *)xp)[i] +
        ((float const *)branch)[i] * ((float const *)mp)[Offset * 1152 + i];
  }
}
__device__ __forceinline__ void dit_gelu(void const *ip, void *op) {
  for (int i = threadIdx.x; i < 4608; i += 256) {
    float x = ((float const *)ip)[i];
    ((float *)op)[i] =
        0.5f * x * (1 + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
  }
}
__device__ __forceinline__ void
    dit_attn(void const *ip, void *op, int group, int head) {
  // The input view contains one image, with full Q,K,V concatenated on each
  // row.
  auto in = (float const *)ip + head * 72;
  __shared__ float tmp[256], prob[256];
  int k = threadIdx.x;
  for (int row = 0; row < 4; ++row) {
    int q = 4 * group + row;
    float s = 0;
    for (int d = 0; d < 72; ++d) {
      s = fmaf(in[q * 3456 + d], in[k * 3456 + 1152 + d], s);
    }
    s *= 0.117851130197758f;
    float e = expf(s - dit_detail::reduce(s, tmp, true));
    float total = dit_detail::reduce(e, tmp);
    prob[k] = e / total;
    __syncthreads();
    if (k < 72) {
      float v = 0;
      for (int j = 0; j < 256; ++j) {
        v = fmaf(prob[j], in[j * 3456 + 2304 + k], v);
      }
      ((float *)op)[row * 1152 + k] = v;
    }
    __syncthreads();
  }
}
} // namespace kernel
