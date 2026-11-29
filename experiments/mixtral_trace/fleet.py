"""Capture a Fleet graph with separately attached tensors at each decoder stage."""

import argparse
import os
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "demo" / "mixtral"))
from decoder import FleetMixtral
from reference import PROMPT


class Trace:
    stages = (
        "norm1",
        "qkv",
        "attn",
        "residual",
        "norm2",
        "gate",
        "prob",
        "route",
        "up",
        "act",
        "down",
        "out",
    )

    def __init__(self, output, last_layer):
        self.output, self.last_layer = output, last_layer
        self.output.mkdir(parents=True, exist_ok=True)
        self.tensors = {}
        self.step = 0

    def attach(self, mpk, key, source, dtype):
        shape = tuple(source.dim(i) for i in range(source.num_dims))
        t = torch.zeros(shape, dtype=dtype, device="cuda")
        self.tensors[key] = t
        return mpk.attach_input(t, "probe_" + key.replace(".", "_"))

    def embedding(self, mpk, source):
        return self.attach(mpk, "embedding", source, torch.bfloat16)

    def final_norm_buffer(self, mpk, source):
        return self.attach(mpk, "final_norm", source, torch.bfloat16)

    def layer_buffers(self, mpk, i, shared):
        if i > self.last_layer:
            return shared
        types = {"prob": torch.float, "route": torch.int32}
        return tuple(
            self.attach(mpk, f"L{i:02d}.{stage}", src, types.get(stage, torch.bfloat16))
            for stage, src in zip(self.stages, shared)
        )

    def capture(self, count, scores):
        self.step += 1
        snapshot = {}
        for key, t in self.tensors.items():
            if key.endswith(".route"):
                # Fleet publishes one-based top-k slots per expert and input row.
                slots = t[:, :count].T
                if not all((slots == j).sum(-1).eq(1).all() for j in (1, 2)):
                    raise ValueError("invalid Fleet routing slots")
                snapshot[key.replace(".route", ".ids")] = torch.stack(
                    [(slots == j).int().argmax(-1) for j in (1, 2)], dim=-1
                ).cpu()
            else:
                snapshot[key] = t[:count].contiguous().cpu()
        snapshot["last_logits"] = scores[count - 1].float().cpu()
        save_file(snapshot, str(self.output / f"step{self.step:02d}.safetensors"))


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--last-layer", type=int, default=21)
    p.add_argument("--gang-w2", action="store_true", help="capture the gang W2 graph")
    args = p.parse_args()
    ids = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True).encode(
        PROMPT
    )
    os.environ["USE_GANG"] = "1"
    trace = Trace(args.output, args.last_layer)
    model = FleetMixtral(
        args.checkpoint, len(ids) + 8, 8, len(ids), gang_w2=args.gang_w2, trace=trace
    )
    generated, _ = model.generate(ids, 8, 2)
    print("captured", trace.step, "steps", generated)


if __name__ == "__main__":
    main()
