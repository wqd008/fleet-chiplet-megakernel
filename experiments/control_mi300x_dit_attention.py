"""Change only PyTorch's SDPA backend and replay the same eight DiT sampling steps."""

import argparse
import json
import sys
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch.nn.attention import SDPBackend, sdpa_kernel

from check_mi300x_dit import check_sample


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--official", type=Path, required=True)
    parser.add_argument("--inputs", type=Path, required=True)
    args = parser.parse_args()
    sys.path.insert(0, str(args.official))
    from models import DiT_XL_2

    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    torch.backends.cuda.allow_fp16_bf16_reduction_math_sdp(False)
    with torch.device("meta"):
        ref = DiT_XL_2(input_size=32)
    ref.load_state_dict(
        torch.load(args.checkpoint, map_location="cpu", weights_only=True),
        strict=True,
        assign=True,
    )
    ref = ref.to(device="cuda", dtype=torch.bfloat16).eval()
    ref.t_embedder.mlp[0].register_forward_pre_hook(lambda m, xs: (xs[0].bfloat16(),))
    inputs = load_file(args.inputs, device="cuda:0")
    batch_size = inputs["latent"].shape[0]

    class MathAttention:
        batch = batch_size
        dtype = torch.bfloat16

        def __call__(self, x, t, y):
            with sdpa_kernel(SDPBackend.MATH):
                return ref(x.bfloat16(), t, y)

    trajectory, _, same_input = check_sample(
        ref,
        MathAttention(),
        inputs["latent"],
        inputs["class_id"],
        8,
        archive="control.safetensors",
        candidate_key="math",
        reference_key="default",
    )
    Path("control.json").write_text(
        json.dumps(
            {"batch": batch_size, "trajectory": trajectory, "same_input": same_input},
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()
