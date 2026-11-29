"""Replay DiT operators on Fleet's own BF16 inputs to locate local rounding differences."""

import argparse
import json
import sys
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from check_mi300x_dit import FleetDiT, difference
from mirage.mpk.persistent_kernel import PersistentKernel


def cases(args):
    if args.trajectory:
        from diffusion import create_diffusion

        data = load_file(args.trajectory, device="cuda:0")
        labels = data["labels"]
        batch = args.batch
        if len(labels) != max(2, batch):
            raise ValueError("archive does not match the selected network batch")
        timesteps = list(reversed(create_diffusion("8").timestep_map))
        for idx in (0, 1):
            z = data["initial"] if idx == 0 else data["official"][idx - 1]
            paired = torch.cat([z[: len(z) // 2]] * 2)
            for x, y in zip(paired.split(batch), labels.split(batch), strict=True):
                yield idx + 1, x, [timesteps[idx]] * batch, y.tolist()
        return
    data = load_file(args.inputs, device="cuda:0")
    conditions = (
        [([724], [207]), ([999], [207]), ([999], [1000])]
        if args.batch == 1
        else [
            ([724, 415, 103, 999], [207, 360, 1000, 1000]),
            ([999] * 4, [207, 360, 1000, 1000]),
        ]
    )
    for t, y in conditions:
        yield None, data["latent"][: args.batch], t, y


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--official", type=Path, required=True)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--inputs", type=Path)
    src.add_argument(
        "--trajectory",
        type=Path,
        help="replay official CFG inputs at steps one and two",
    )
    p.add_argument("--batch", type=int, choices=(1, 4), default=1)
    p.add_argument("--layers", type=int, choices=(1, 28), default=1)
    args = p.parse_args()
    sys.path.insert(0, str(args.official))
    from models import TimestepEmbedder

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    tensors = {}
    attach = PersistentKernel.attach_input

    def named(self, v, name):
        tensors[name] = v
        return attach(self, v, name)

    with patch.object(PersistentKernel, "attach_input", named):
        model = FleetDiT(
            torch.load(args.checkpoint, map_location="cpu", weights_only=True),
            args.batch,
            args.layers,
            dtype=torch.bfloat16,
        )
    graph = json.loads(Path("permanent_output_dir/task_graph.json").read_bytes())
    tasks = {}
    for task in graph["all_tasks"]:
        if task["task_type"] == 186:
            tasks[task["outputs"][0]["base_ptr"]] = [
                i["base_ptr"] for i in task["inputs"]
            ]
    del graph
    results = []
    for step, latent, t, label in cases(args):
        model(
            latent,
            torch.tensor(t, device="cuda"),
            torch.tensor(label, device="cuda"),
        )
        norm_offset, gate_offset = 0, 2
        rows = []
        for key, names in tasks.items():
            op = key.rsplit("_", 1)[0]
            vs = [tensors[n] for n in names]
            x = vs[0]
            got = tensors[key]
            alternatives = {}
            if op == "linear":
                w, b = vs[1:]
                expected = F.linear(x, w, b)
                alternatives["bias_after_round"] = F.linear(x, w) + b
                alternatives["one_round"] = F.linear(
                    x.float(), w.float(), b.float()
                ).bfloat16()
                if names[1] == "x_embedder_proj_weight":
                    with torch.profiler.profile(
                        activities=[
                            torch.profiler.ProfilerActivity.CPU,
                            torch.profiler.ProfilerActivity.CUDA,
                        ]
                    ) as conv_prof:
                        conv = F.conv2d(
                            tensors["latent"], w.view(1152, 4, 2, 2), b, stride=2
                        )
                        torch.cuda.synchronize()
                    conv_kernels = [
                        ev.name
                        for ev in conv_prof.events()
                        if ev.device_type == torch.autograd.DeviceType.CUDA
                    ]
                    alternatives["official_conv"] = conv.flatten(2).transpose(1, 2)
                    dot = F.linear(x.float(), w.float())
                    truncated = (dot.view(torch.int32) & -65536).view(torch.float32)
                    alternatives["truncate_before_bias"] = truncated.bfloat16() + b
            elif op == "time":
                expected = (
                    TimestepEmbedder.timestep_embedding(x, 256).unsqueeze(1).bfloat16()
                )
            elif op == "silu":
                expected = F.silu(x)
            elif op == "condition":
                expected = F.silu(x + F.embedding(vs[1].long(), vs[2]).unsqueeze(1))
            elif op == "patch":
                expected = F.unfold(x, 2, stride=2).transpose(1, 2)
            elif op == "unpatch":
                expected = (
                    x.reshape(args.batch, 16, 16, 2, 2, 8)
                    .permute(0, 5, 1, 3, 2, 4)
                    .reshape_as(got)
                )
            elif op == "add_pos":
                expected = x + vs[1]
            elif op == "norm":
                mod = vs[1].split(1152, -1)
                if len(mod) == 2:
                    norm_offset = 0
                expected = (
                    F.layer_norm(x, (1152,), eps=1e-6) * (1 + mod[norm_offset + 1])
                    + mod[norm_offset]
                )
                norm_offset = 3 - norm_offset
            elif op == "gate":
                expected = x + vs[1] * vs[2].split(1152, -1)[gate_offset]
                gate_offset = 7 - gate_offset
            elif op == "gelu":
                expected = F.gelu(x, approximate="tanh")
            elif op == "attn":
                q, k, v = (
                    x.view(args.batch, 256, 3, 16, 72).permute(2, 0, 3, 1, 4).unbind(0)
                )
                with torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]
                ) as prof:
                    sdpa = F.scaled_dot_product_attention(q, k, v)
                expected = sdpa.transpose(1, 2).reshape_as(got)
                scale = 72**-0.5
                score = (q.float() @ k.float().transpose(-2, -1)) * scale
                exp = (score - score.amax(-1, keepdim=True)).exp()
                den = exp.sum(-1, keepdim=True)
                weights = {
                    "fp32_softmax": exp / den,
                    "bf16_prob": (exp / den).bfloat16().float(),
                    "bf16_exp": exp.bfloat16().float() / den,
                }
                for name, prob in weights.items():
                    out = (prob @ v.float()).transpose(1, 2).reshape_as(got).bfloat16()
                    alternatives[name] = out
                # Flash kernels process keys in tiles, rescaling the partial
                # output when the running maximum changes.
                for width in (16, 32, 64, 128):
                    maximum = torch.full_like(score[..., :1], -torch.inf)
                    denom = torch.zeros_like(maximum)
                    acc = torch.zeros_like(q.float())
                    for start in range(0, 256, width):
                        part = score[..., start : start + width]
                        nxt = torch.maximum(maximum, part.amax(-1, keepdim=True))
                        scale_old = (maximum - nxt).exp()
                        numer = (part - nxt).exp()
                        denom = denom * scale_old + numer.sum(-1, keepdim=True)
                        acc = (
                            acc * scale_old
                            + numer.bfloat16().float()
                            @ v[..., start : start + width, :].float()
                        )
                        maximum = nxt
                    alternatives[f"online_bf16_exp_{width}"] = (
                        (acc / denom).transpose(1, 2).reshape_as(got).bfloat16()
                    )
                attention_info = {
                    "torch_ops": [
                        e.key for e in prof.key_averages() if "attention" in e.key
                    ],
                    "alternatives_vs_torch": {
                        k: difference(v, expected)["relative_l2"]
                        for k, v in alternatives.items()
                    },
                }
            else:
                continue

            def metric(v):
                return {
                    "relative_l2": difference(got, v)["relative_l2"],
                    "unequal_fraction": (got != v).float().mean().item(),
                }

            rows.append(
                {
                    "operator": op,
                    "output": key,
                    "input": names[1] if op == "linear" else names[0],
                    "reference": metric(expected),
                    "alternatives": {k: metric(v) for k, v in alternatives.items()},
                }
            )
        results.append(
            {
                "sampling_step": step,
                "attention": attention_info,
                "patch_kernels": conv_kernels,
                "t": t,
                "y": label,
                "operators": rows,
            }
        )
    Path("replay.json").write_text(
        json.dumps(results, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
