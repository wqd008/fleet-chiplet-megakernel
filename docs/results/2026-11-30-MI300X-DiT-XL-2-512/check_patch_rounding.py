"""Replay MIOpen's patch projection for the two 512 benchmark batches."""

import argparse
import json

import torch
import torch.nn.functional as F


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    weight = state["x_embedder.proj.weight"].cuda().bfloat16()
    bias = state["x_embedder.proj.bias"].cuda().bfloat16()
    del state
    results = {}
    for batch in (1, 4):
        torch.manual_seed(314)
        x = torch.randn(batch, 4, 64, 64, device="cuda").bfloat16()
        expected = F.conv2d(x, weight, bias, stride=2).flatten(2).transpose(1, 2)
        patches = F.unfold(x.float(), 2, stride=2).transpose(1, 2)
        dot = patches @ weight.float().reshape(1152, 16).T
        candidates = {
            "round": dot.bfloat16() + bias,
            "truncate": (dot.view(torch.int32) & -65536).view(torch.float32).bfloat16() + bias,
        }
        results[batch] = {
            mode: {
                "relative_l2": ((value.float() - expected.float()).norm() / expected.float().norm()).item(),
                "mismatches": (value != expected).sum().item(),
            }
            for mode, value in candidates.items()
        }
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
