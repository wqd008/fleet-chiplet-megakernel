"""Replay the native decoder suffix with measured Fleet layer-21 outputs."""

import argparse
import json
from pathlib import Path

import torch
from intervene import FixedPrefix
from replay import metrics
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import MixtralForCausalLM


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--reference-runs", required=True, type=Path)
    args = parser.parse_args()
    baseline = args.reference_runs
    prime = json.loads((baseline / "transformers/generation.json").read_text())[
        "prompts"
    ][1]
    tokens = torch.tensor([prime["prompt_ids"]], device="cuda")
    model = MixtralForCausalLM.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    steps = len(prime["generated_ids"])
    refs = {
        name: load_file(baseline / name / "logits.safetensors")["prompt1"].float()
        for name in ("ordinary", "transformers")
    }
    captures = []
    for step in range(steps):
        with safe_open(
            args.root / "fleet" / f"step{step + 1:02d}.safetensors", framework="pt"
        ) as h:
            captures.append(
                {
                    key: h.get_tensor(key).cuda()
                    for key in ("L21.out", "L31.out", "final_norm")
                }
            )

    tail = range(22, model.config.num_hidden_layers)
    with safe_open(
        args.root / "fleet" / f"step{steps:02d}.safetensors", framework="pt"
    ) as h:
        target = {
            i: (
                h.get_tensor(f"L{i:02d}.ids")[0].tolist(),
                h.get_tensor(f"L{i:02d}.out").cuda(),
            )
            for i in tail
        }

    def run(condition):
        step = -1
        activations = []
        handles = []
        last_step = {i: {} for i in tail}

        def begin(m, a):
            nonlocal step
            step += 1

        def replace_boundary(m, a, out):
            if condition == "all_positions" or (
                condition == "last_position" and step == steps - 1
            ):
                return captures[step]["L21.out"].reshape_as(out)

        def observe_norm(m, a, out):
            observed = captures[step]
            activations.append(
                {
                    "hidden_vs_fleet": metrics(a[0][0], observed["L31.out"]),
                    "final_norm_vs_fleet": metrics(out[0], observed["final_norm"]),
                }
            )

        handles.append(model.register_forward_pre_hook(begin))
        handles.append(model.model.layers[21].register_forward_hook(replace_boundary))
        handles.append(model.model.norm.register_forward_hook(observe_norm))
        for i in tail:

            def gate(m, a, out, i=i):
                if step == steps - 1:
                    last_step[i]["native_ids"] = (
                        out[0].float().softmax(-1).topk(2).indices.tolist()
                    )
                    last_step[i]["fleet_ids"] = target[i][0]

            def hidden(m, a, out, i=i):
                if step == steps - 1:
                    last_step[i]["hidden_vs_fleet"] = metrics(out[0], target[i][1])[0]

            layer = model.model.layers[i]
            handles.append(layer.block_sparse_moe.gate.register_forward_hook(gate))
            handles.append(layer.register_forward_hook(hidden))
        try:
            out = model.generate(
                input_ids=tokens,
                attention_mask=torch.ones_like(tokens),
                max_new_tokens=steps,
                use_cache=True,
                do_sample=False,
                pad_token_id=2,
                return_dict_in_generate=True,
                output_logits=True,
                logits_processor=[FixedPrefix(tokens.size(1), prime["generated_ids"])],
            )
        finally:
            for handle in handles:
                handle.remove()
        scores = torch.stack([s[0].float().cpu() for s in out.logits])
        if condition == "control" and not torch.equal(scores, refs["transformers"]):
            raise ValueError("fixed-prefix control changed native logits")
        return {
            "logits_vs_fleet": metrics(scores, refs["ordinary"]),
            "logits_vs_transformers": metrics(scores, refs["transformers"]),
            "unforced_argmax": scores.argmax(-1).tolist(),
            "activations": activations,
            "last_step_layers": last_step,
        }

    data = {case: run(case) for case in ("control", "last_position", "all_positions")}
    (args.root / "suffix.json").write_text(
        json.dumps(data, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    main()
