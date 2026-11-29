"""Check normalized BF16 attention on both sides of KV tile and page boundaries."""
import os

import torch
import mirage as mi


@torch.inference_mode()
def main():
    os.environ["USE_GANG"] = "1"
    torch.manual_seed(47)
    torch.set_default_device("cuda")
    lengths = [1, 31, 32, 33, 64, 65]
    batch, capacity = len(lengths), max(lengths)
    heads, dim, page, dtype = 4, 128, 8, torch.bfloat16
    counts = [(n + page - 1) // page for n in lengths]
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    pages = offsets[-1]
    physical = torch.randperm(pages).int()

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)
    def longs(*shape):
        return torch.zeros(shape, dtype=torch.long)
    meta = dict(step=ints(batch), tokens=longs(batch, capacity), input_tokens=longs(batch, 1),
                output_tokens=longs(batch, 1), num_new_tokens=ints(batch), prompt_lengths=ints(batch),
                qo_indptr_buffer=torch.arange(batch + 1, dtype=torch.int32),
                paged_kv_indptr_buffer=torch.tensor(offsets, dtype=torch.int32), paged_kv_indices_buffer=physical,
                paged_kv_last_page_len_buffer=torch.tensor([(n-1) % page + 1 for n in lengths], dtype=torch.int32))
    workers, schedulers = mi.get_configurations_from_gpu(0)
    mpk = mi.PersistentKernel(mode="online_notoken", world_size=1, mpi_rank=0, num_workers=workers,
                              num_local_schedulers=schedulers, num_remote_schedulers=0, max_seq_length=capacity,
                              max_num_batched_requests=batch, max_num_batched_tokens=batch, max_num_pages=pages,
                              page_size=page, meta_tensors=meta, profiler_tensor=None, trace_name="",
                              spec_decode_config=None, use_cutlass_kernel=False, round_bf16_intermediates=True)
    phase = torch.arange(capacity)[:, None] * 1000000 ** (-torch.arange(0, dim, 2).float() / dim)
    cos, sin = (v.repeat(1, 2).to(dtype) for v in (phase.cos(), phase.sin()))
    current = torch.empty(batch, (heads + 2) * dim, dtype=dtype)
    cache_k, cache_v = [torch.full((pages, page, 1, dim), float("nan"), dtype=dtype) for _ in range(2)]
    out = torch.full((batch, heads * dim), float("nan"), dtype=dtype)
    expected = []
    for row, n in enumerate(lengths):
        qkv = torch.randn(n, heads + 2, dim, dtype=dtype)
        left, right = qkv.chunk(2, -1)
        rotated = qkv * cos[:n, None] + torch.cat((-right, left), -1) * sin[:n, None]
        keys, values = rotated[:, heads], qkv[:, -1]
        current[row].copy_(qkv[-1].flatten())
        pos = torch.arange(n - 1)
        p = physical[offsets[row] + pos // page].long()
        cache_k[p, pos % page, 0] = keys[:-1]
        cache_v[p, pos % page, 0] = values[:-1]
        scores = (rotated[-1, :heads] @ keys.T) * dim ** -0.5
        expected.append((scores.float().softmax(-1).to(dtype) @ values, keys[-1], values[-1]))

    def attach(x, name):
        return mpk.attach_input(x, name)
    mpk.paged_attention_layer(attach(current, "qkv"), attach(cache_k, "cache_k"), attach(cache_v, "cache_v"),
                              None, None, attach(cos, "cos"), attach(sin, "sin"), attach(out, "out"),
                              (batch, 1, 1), (256, 1, 1))
    mpk.compile()
    mpk()
    for row, n in enumerate(lengths):
        ref, key, value = expected[row]
        last = (physical[offsets[row + 1] - 1], (n - 1) % page, 0)
        torch.testing.assert_close(cache_k[last], key, rtol=0, atol=0)
        torch.testing.assert_close(cache_v[last], value, rtol=0, atol=0)
        actual = out[row].reshape_as(ref)
        torch.testing.assert_close(actual, ref, rtol=0.01, atol=0.005)
        print(f"PASS length={n} max_abs={(actual.float() - ref.float()).abs().max().item():.8g}")


if __name__ == "__main__":
    main()
