#pragma once

// DiT-XL/2 tiles. Each task runs on one 256-thread worker (four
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
// Preserve the BF16 tensor boundaries of eager PyTorch inside a fused task.
// Use a bitcast through the stored 16-bit representation so clang cannot carry
// excess precision from a BF16 expression into the next FP32 operation.
template <typename T>
__device__ __forceinline__ float stored(float value) {
  if constexpr (sizeof(T) == 2) {
    unsigned short bits = __builtin_bit_cast(unsigned short, (__bf16)value);
    asm("" : "+v"(bits));
    return __uint_as_float((unsigned)bits << 16);
  }
  return value;
}
} // namespace dit_detail

// One wave computes a 16x16 output with FP32 accumulation. The last
// projection has 32 columns and uses two waves. Condition vectors use GEMV.
template <typename T, int M, int K, int N, int PatchRounding = 0>
__device__ __forceinline__ void
    dit_linear(void const *ap, void const *bp, void const *biasp, void *op) {
  auto a = (T const *)ap, w = (T const *)bp, bias = (T const *)biasp;
  auto out = (T *)op;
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
    static_assert((M >= 16 && M % 16 == 0) && K % 4 == 0 && tile % 16 == 0);
    int lane = i % 64, wave = i / 64;
    if (wave * 16 >= tile) {
      return;
    }
    using Acc = float __attribute__((ext_vector_type(4)));
    for (int row = 0; row < M; row += 16) {
      Acc acc = {0, 0, 0, 0};
      int col = wave * 16 + lane % 16;
      if constexpr (sizeof(T) == 2) {
        static_assert(K % 16 == 0);
        using Fragment = short __attribute__((ext_vector_type(4)));
        for (int k = 0; k < K; k += 16) {
          int offset = k + 4 * (lane / 16);
          Fragment x, y;
          __builtin_memcpy(&x, a + (row + lane % 16) * K + offset, sizeof(x));
          __builtin_memcpy(&y, w + col * K + offset, sizeof(y));
          acc = __builtin_amdgcn_mfma_f32_16x16x16bf16_1k(x, y, acc, 0, 0, 0);
        }
      } else {
        for (int k = 0; k < K; k += 4) {
          float x = a[(row + lane % 16) * K + k + lane / 16],
                y = w[col * K + k + lane / 16];
          acc = __builtin_amdgcn_mfma_f32_16x16x4f32(x, y, acc, 0, 0, 0);
        }
      }
      for (int j = 0; j < 4; ++j) {
        float dot = acc[j];
        // The 2x2, four-channel patch projection replaces Conv2d. MIOpen's
        // BF16 convolution stores its output before PyTorch applies the bias.
        if constexpr (PatchRounding != 0) {
          static_assert(K == 16 && sizeof(T) == 2 &&
                        (PatchRounding == 1 || PatchRounding == 2));
          if constexpr (PatchRounding == 2) {
            // The measured B4 MIOpen IGEMM stores the high 16 bits of the dot.
            dot = __uint_as_float(__float_as_uint(dot) & 0xffff0000U);
          } else {
            dot = dit_detail::stored<T>(dot);
          }
        }
        out[(row + 4 * (lane / 16) + j) * N + col] = dot + float(bias[col]);
      }
    }
  }
}

// Shard pointers start at token (Tokens/8)*x of image zero. Preserve the original
// image stride and invoke precisely the ordinary M x 64 tile (including bias).
template <typename T, int M, int K, int N, int Tokens = 256>
__device__ __forceinline__ void dit_gang_linear(
    void const *ap, void const *wp, void const *bp, void *op, int tile) {
  int col = (tile % (N / 64)) * 64;
  int row_tile = tile / (N / 64);
  constexpr int tiles_per_stripe = Tokens / 8 / M;
  static_assert(Tokens % (8 * M) == 0);
  int row = (row_tile / tiles_per_stripe) * Tokens + (row_tile % tiles_per_stripe) * M;
  dit_linear<T, M, K, N>((T const *)ap + row * K,
                         (T const *)wp + col * K,
                         (T const *)bp + col,
                         (T *)op + row * N + col);
}

template <typename T, int Side = 32>
__device__ __forceinline__ void dit_patch(void const *ip, void *op, int p) {
  int i = threadIdx.x;
  if (i < 16) {
    ((T *)op)[i] =
        ((T const *)ip)[(i / 4) * Side * Side + (p / (Side / 2) * 2 + (i % 4) / 2) * Side +
                        p % (Side / 2) * 2 + i % 2];
  }
}
template <typename T, int Side = 32>
__device__ __forceinline__ void dit_unpatch(void const *ip, void *op, int p) {
  int i = threadIdx.x;
  if (i < 32) {
    ((T *)op)[(i % 8) * Side * Side + (p / (Side / 2) * 2 + i / 16) * Side + p % (Side / 2) * 2 +
              (i / 8) % 2] = ((T const *)ip)[i];
  }
}
template <typename T>
__device__ __forceinline__ void dit_time(void const *tp, void *op) {
  int i = threadIdx.x;
  float arg = *(float const *)tp * expf(-logf(10000.f) * (i % 128) / 128.f);
  ((T *)op)[i] = i < 128 ? cosf(arg) : sinf(arg);
}
template <typename T>
__device__ __forceinline__ void dit_silu(void const *ip, void *op) {
  for (int i = threadIdx.x; i < 1152; i += 256) {
    float x = ((T const *)ip)[i];
    ((T *)op)[i] = x / (1 + expf(-x));
  }
}
template <typename T>
__device__ __forceinline__ void
    dit_condition(void const *tp, void const *yp, void const *ep, void *op) {
  int label = *(int const *)yp;
  for (int i = threadIdx.x; i < 1152; i += 256) {
    float c = dit_detail::stored<T>(float(((T const *)tp)[i]) +
                                    float(((T const *)ep)[label * 1152 + i]));
    ((T *)op)[i] = c / (1 + expf(-c));
  }
}
template <typename T>
__device__ __forceinline__ void
    dit_add_pos(void const *ip, void const *pp, void *op) {
  for (int i = threadIdx.x; i < 1152; i += 256) {
    ((T *)op)[i] = ((T const *)ip)[i] + ((T const *)pp)[i];
  }
}
template <typename T, int Offset>
__device__ __forceinline__ void
    dit_norm(void const *ip, void const *mp, void *op) {
  __shared__ float tmp[256];
  auto x = (T const *)ip, mod = (T const *)mp + Offset * 1152;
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
    float normalized = dit_detail::stored<T>((float(x[i]) - mean) * inv);
    float scale = dit_detail::stored<T>(1.0f + float(mod[1152 + i]));
    ((T *)op)[i] = dit_detail::stored<T>(normalized * scale) + float(mod[i]);
  }
}
template <typename T, int Offset>
__device__ __forceinline__ void
    dit_gate(void const *xp, void const *branch, void const *mp, void *op) {
  for (int i = threadIdx.x; i < 1152; i += 256) {
    ((T *)op)[i] =
        float(((T const *)xp)[i]) +
        dit_detail::stored<T>(float(((T const *)branch)[i]) *
                              float(((T const *)mp)[Offset * 1152 + i]));
  }
}
template <typename T>
__device__ __forceinline__ void dit_gelu(void const *ip, void *op) {
  for (int i = threadIdx.x; i < 4608; i += 256) {
    float x = ((T const *)ip)[i];
    ((T *)op)[i] =
        0.5f * x * (1 + tanhf(0.7978845608f * (x + 0.044715f * x * x * x)));
  }
}
template <typename T, int Tokens = 256, int Queries = 4>
__device__ __forceinline__ void
    dit_attn(void const *ip, void *op, int group, int head) {
  // The input view contains one image, with full Q,K,V concatenated on each
  // row.
  auto in = (T const *)ip + head * 72;
  __shared__ float tmp[256], prob[256];
  int k = threadIdx.x;
  for (int row = 0; row < Queries; ++row) {
    int q = Queries * group + row;
    float accumulated = 0, denominator = 0;
    float previous_max = -INFINITY;
    for (int base = 0; base < Tokens; base += 256) {
      float s = 0;
      for (int d = 0; d < 72; ++d) {
        s = fmaf(in[q * 3456 + d], in[(base + k) * 3456 + 1152 + d], s);
      }
      s *= 0.117851130197758f;
      if constexpr (sizeof(T) == 2) {
        // One wave covers a 64-key FlashAttention tile. Keep its denominator
        // in FP32, and round the unnormalized probabilities entering P @ V.
        __shared__ float prefix_max[4], rescale[4];
        int wave = k / 64, lane = k % 64;
        float m = s;
        for (int d = 32; d; d /= 2) {
          m = fmaxf(m, __shfl_xor(m, d, 64));
        }
        if (lane == 0) {
          tmp[wave] = m;
        }
        __syncthreads();
        if (k == 0) {
          float running = base == 0 ? tmp[0] : previous_max;
          for (int tile = 0; tile < 4; ++tile) {
            float next = fmaxf(running, tmp[tile]);
            rescale[tile] = expf(running - next);
            prefix_max[tile] = next;
            running = next;
          }
          previous_max = running;
        }
        __syncthreads();
        float e = expf(s - prefix_max[wave]);
        prob[k] = dit_detail::stored<T>(e);
        for (int d = 32; d; d /= 2) {
          e += __shfl_down(e, d, 64);
        }
        if (lane == 0) {
          tmp[wave] = e;
        }
        __syncthreads();
        if (k < 72) {
          float v = accumulated;
          // Unrolling all 256 value loads exhausts VGPRs in the persistent worker.
#pragma clang loop unroll(disable)
          for (int tile = 0; tile < 4; ++tile) {
            v *= rescale[tile];
            denominator = fmaf(denominator, rescale[tile], tmp[tile]);
#pragma clang loop unroll(disable)
            for (int j = tile * 64; j < (tile + 1) * 64; ++j) {
              v = fmaf(prob[j], in[(base + j) * 3456 + 2304 + k], v);
            }
          }
          accumulated = v;
        }
      } else {
        float maximum = fmaxf(previous_max, dit_detail::reduce(s, tmp, true));
        float scale = expf(previous_max - maximum);
        previous_max = maximum;
        float e = expf(s - maximum);
        float total = dit_detail::reduce(e, tmp);
        denominator = fmaf(denominator, scale, total);
        prob[k] = Tokens == 256 ? e / total : e;
        __syncthreads();
        if (k < 72) {
          float v = accumulated * scale;
          for (int j = 0; j < 256; ++j) {
            v = fmaf(prob[j], in[(base + j) * 3456 + 2304 + k], v);
          }
          accumulated = v;
        }
      }
      __syncthreads();
    }
    if (k < 72) {
      ((T *)op)[row * 1152 + k] = sizeof(T) == 4 && Tokens == 256
          ? accumulated : accumulated / denominator;
    }
    __syncthreads();
  }
}
} // namespace kernel
