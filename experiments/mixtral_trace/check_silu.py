"""Check the Fleet eager SiLU task against PyTorch for all finite BF16 bit patterns."""

import argparse
import json
import os
from pathlib import Path

import mirage as mi
import torch
import torch.nn.functional as F


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--json", type=Path, required=True)
    args = p.parse_args()
    os.environ["USE_GANG"] = "1"
    torch.set_default_device("cuda")

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    def longs(*shape):
        return torch.zeros(shape, dtype=torch.long)

    meta = {
        "step": ints(1),
        "tokens": longs(1, 1),
        "input_tokens": longs(1, 1),
        "output_tokens": longs(1, 1),
        "num_new_tokens": ints(1),
        "prompt_lengths": ints(1),
        "qo_indptr_buffer": torch.arange(2, dtype=torch.int32),
        "paged_kv_indptr_buffer": ints(2),
        "paged_kv_indices_buffer": ints(1),
        "paged_kv_last_page_len_buffer": ints(1),
    }
    workers, sched = mi.get_configurations_from_gpu(0)
    mpk = mi.PersistentKernel(
        mode="online_notoken",
        world_size=1,
        mpi_rank=0,
        num_workers=workers,
        num_local_schedulers=sched,
        num_remote_schedulers=0,
        max_seq_length=1,
        max_num_batched_requests=1,
        max_num_batched_tokens=1,
        max_num_pages=1,
        page_size=1,
        meta_tensors=meta,
        profiler_tensor=None,
        trace_name="",
        spec_decode_config=None,
        use_cutlass_kernel=False,
        round_bf16_intermediates=True,
    )
    g = (
        torch.arange(65536, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
        .view(1, 2, -1)
    )
    up = torch.ones_like(g)
    inputs = torch.cat([g, up], dim=-1)
    out = torch.full_like(g, float("nan"))
    mpk.moe_silu_mul_layer(
        mpk.attach_input(inputs, "gate_up"),
        mpk.attach_input(out, "silu_out"),
        (1, 2, 1),
        (256, 1, 1),
    )
    mpk.compile()
    mpk()
    expected = F.silu(g) * up
    finite = torch.isfinite(g)
    mismatches = finite & (out.view(torch.int16) != expected.view(torch.int16))
    samples = [
        {
            "input": g.flatten()[i].item(),
            "fleet": out.flatten()[i].item(),
            "pytorch": expected.flatten()[i].item(),
        }
        for i in mismatches.flatten().nonzero().flatten()[:8].tolist()
    ]
    data = {
        "finite_inputs": int(finite.sum()),
        "mismatched_bits": int(mismatches.sum()),
        "examples": samples,
    }
    print(data)
    args.json.write_text(json.dumps(data, indent=2) + "\n")
    if data["mismatched_bits"]:
        raise AssertionError("finite BF16 SiLU mismatches")


if __name__ == "__main__":
    main()
