"""Change one captured boundary in Transformers while replaying the same prefix."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import LogitsProcessor, MixtralForCausalLM


class FixedPrefix(LogitsProcessor):
    def __init__(self, prompt_length, ids):
        self.length, self.ids = prompt_length, ids

    def __call__(self, input_ids, scores):
        forced = torch.full_like(scores, float("-inf"))
        forced[:, self.ids[input_ids.size(1) - self.length]] = 0
        return forced


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("root", type=Path)
    p.add_argument("--reference-runs", required=True, type=Path)
    args = p.parse_args()
    model = MixtralForCausalLM.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    ref = json.loads(
        (args.reference_runs / "transformers/generation.json").read_text()
    )["prompts"][1]
    ids = torch.tensor([ref["prompt_ids"]], device="cuda")
    baselines = {
        name: load_file(args.reference_runs / name / "logits.safetensors")[
            "prompt1"
        ].float()
        for name in ("transformers", "ordinary")
    }
    fleet = []
    for file in sorted((args.root / "fleet").glob("step*.safetensors")):
        with safe_open(file, framework="pt") as h:
            fleet.append(
                {
                    k: h.get_tensor(k).cuda()
                    for k in ("L00.qkv", "L02.attn", "L07.ids", "L21.ids", "L21.norm2")
                }
            )

    def run_intervention(experiment):
        step = 0
        handles = []
        choices = {}

        def begin(m, a):
            nonlocal step
            step += 1

        handles.append(model.register_forward_pre_hook(begin))
        for idx in (7, 21):

            def route(m, a, r, idx=idx):
                if (idx, step) not in ((7, 6), (21, 8)):
                    return
                target = fleet[step - 1][f"L{idx:02d}.ids"][0].tolist()
                before = r[0].float().softmax(-1).topk(2).indices.tolist()
                scores = r.clone()
                change = (
                    experiment == "both_routes"
                    or (experiment == "step6_route" and idx == 7)
                    or (experiment == "step8_route" and idx == 21)
                )
                if change:
                    # Permute logits so the ordered winners change identity while their values stay fixed.
                    src = list(range(r.size(-1)))
                    for source, dest in zip(before, target):
                        loc = src.index(source)
                        src[loc], src[dest] = src[dest], src[loc]
                    scores = r[:, src]
                    if scores[0].float().softmax(-1).topk(2).indices.tolist() != target:
                        raise ValueError(
                            "route permutation did not produce the requested IDs"
                        )
                choices[str((idx, step))] = [
                    before,
                    scores[0].float().softmax(-1).topk(2).indices.tolist(),
                ]
                return scores

            handles.append(
                model.model.layers[idx].block_sparse_moe.gate.register_forward_hook(
                    route
                )
            )
        if experiment.startswith("layer0_qkv"):
            for j, name in enumerate(("q", "k", "v")):

                def proj(m, a, r, j=j):
                    if step == 8 or experiment.endswith("_all"):
                        qkv = fleet[step - 1]["L00.qkv"].view(r.shape[1], 8, 6, 128)
                        return qkv.split((4, 1, 1), 2)[j].reshape_as(r)

                handles.append(
                    getattr(
                        model.model.layers[0].self_attn, name + "_proj"
                    ).register_forward_hook(proj)
                )
        if experiment in ("layer2_attention_step8", "step8_gate_input"):
            target, key = (
                (model.model.layers[2].self_attn.o_proj, "L02.attn")
                if experiment.startswith("layer2")
                else (model.model.layers[21].block_sparse_moe, "L21.norm2")
            )

            def replace(m, a):
                if step == 8:
                    return (fleet[step - 1][key].reshape_as(a[0]),)

            handles.append(target.register_forward_pre_hook(replace))
        try:
            out = model.generate(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=True,
                do_sample=False,
                max_new_tokens=8,
                pad_token_id=2,
                return_dict_in_generate=True,
                output_logits=True,
                logits_processor=[
                    FixedPrefix(len(ref["prompt_ids"]), ref["generated_ids"])
                ],
            )
        finally:
            for h in handles:
                h.remove()
        logits = torch.stack([s[0].cpu().float() for s in out.logits])
        if experiment == "control" and not torch.equal(
            logits, baselines["transformers"]
        ):
            raise ValueError("teacher-forced control differs from original generate()")
        return {
            "unforced_argmax": logits.argmax(-1).tolist(),
            "routes": choices,
            "step8_relative_l2": {
                k: ((logits[-1] - v[-1]).norm() / v[-1].norm()).item()
                for k, v in baselines.items()
            },
        }

    reports = {}
    for experiment in (
        "control",
        "layer0_qkv_step8",
        "layer0_qkv_all",
        "layer2_attention_step8",
        "step6_route",
        "step8_route",
        "both_routes",
        "step8_gate_input",
    ):
        reports[experiment] = run_intervention(experiment)
        print(experiment, reports[experiment]["step8_relative_l2"], flush=True)
    (args.root / "interventions.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
