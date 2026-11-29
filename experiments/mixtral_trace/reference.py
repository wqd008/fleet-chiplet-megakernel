"""Capture native Transformers.generate intermediates for the fixed prime-number prompt."""

import argparse
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, MixtralForCausalLM

PROMPT = "The first five prime numbers are"


@torch.inference_mode()
def capture(checkpoint, output, last_layer):
    model = MixtralForCausalLM.from_pretrained(
        checkpoint,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        attn_implementation="eager",
        local_files_only=True,
    ).eval()
    ids = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True).encode(
        PROMPT
    )
    output.mkdir(parents=True, exist_ok=True)
    snapshot = {}
    step = 0

    def monitor(layer_id, layer):
        prefix = f"L{layer_id:02d}."
        data = {}

        def after(module, args, result, key):
            data[key] = result.reshape(-1, result.shape[-1])

        def pair(module, args, result):
            data["pre"] = args[0][0]
            after(module, args, result, "norm1")

        layer.input_layernorm.register_forward_hook(pair)
        for key in ("q", "k", "v"):
            getattr(layer.self_attn, key + "_proj").register_forward_hook(
                lambda m, a, r, key=key: after(m, a, r, key)
            )
        layer.self_attn.o_proj.register_forward_pre_hook(
            lambda m, a: data.update(attn=a[0][0])
        )
        layer.self_attn.o_proj.register_forward_hook(
            lambda m, a, r: after(m, a, r, "o")
        )

        def post_norm(m, a, r):
            data["residual"] = a[0][0]
            after(m, a, r, "norm2")

        layer.post_attention_layernorm.register_forward_hook(post_norm)

        def gate_hook(m, a, r):
            data["gate"] = r
            probs, ids = r.float().softmax(-1).topk(2, dim=-1)
            data["ids"] = ids
            data["prob"] = probs / probs.sum(-1, keepdim=True)
            for key, width in [
                ("up", 2 * model.config.intermediate_size),
                ("act", model.config.intermediate_size),
                ("down", model.config.hidden_size),
            ]:
                data[key] = r.new_empty((len(r), 2, width))

        layer.block_sparse_moe.gate.register_forward_hook(gate_hook)
        for e, expert in enumerate(layer.block_sparse_moe.experts):

            def save_expert(key, t, e):
                slots, rows = torch.where(data["ids"].T == e)
                if key in ("w1", "w3"):
                    half = t.shape[-1]
                    offset = 0 if key == "w1" else half
                    data["up"][rows, slots, offset : offset + half] = t
                else:
                    data[key][rows, slots] = t

            expert.w1.register_forward_hook(
                lambda m, a, r, e=e: save_expert("w1", r, e)
            )
            expert.w3.register_forward_hook(
                lambda m, a, r, e=e: save_expert("w3", r, e)
            )
            expert.w2.register_forward_pre_hook(
                lambda m, a, e=e: save_expert("act", a[0], e)
            )
            expert.w2.register_forward_hook(
                lambda m, a, r, e=e: save_expert("down", r, e)
            )

        def finish(m, a, r):
            data["out"] = r[0]
            rows = len(data["q"])
            data["qkv"] = torch.cat(
                [
                    data.pop(key).reshape(rows, model.config.num_key_value_heads, -1)
                    for key in ("q", "k", "v")
                ],
                dim=-1,
            ).reshape(rows, -1)
            snapshot.update(
                {prefix + k: t.detach().contiguous().cpu() for k, t in data.items()}
            )
            data.clear()

        layer.register_forward_hook(finish)

    for idx in range(last_layer + 1):
        monitor(idx, model.model.layers[idx])

    def final_norm(m, a, result):
        snapshot["final_norm"] = result[0].detach().contiguous().cpu()

    def head_input(m, a):
        # generate() can project only the last prefill row.
        snapshot["head_input"] = a[0][0].detach().contiguous().cpu()

    model.model.norm.register_forward_hook(final_norm)
    model.lm_head.register_forward_pre_hook(head_input)

    def finish_step(m, a, result):
        nonlocal step
        snapshot["last_logits"] = (
            result.logits[0, -1].detach().float().contiguous().cpu()
        )
        save_file(snapshot, str(output / f"step{step + 1:02d}.safetensors"))
        snapshot.clear()
        step += 1

    model.register_forward_hook(finish_step)
    tokens = torch.tensor([ids], device="cuda")
    out = model.generate(
        input_ids=tokens,
        attention_mask=torch.ones_like(tokens),
        max_new_tokens=8,
        use_cache=True,
        do_sample=False,
        pad_token_id=2,
    )
    print("captured", step, "steps", out[0, len(ids) :].tolist())


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--last-layer", type=int, default=21)
    args = p.parse_args()
    capture(args.checkpoint, args.output, args.last_layer)
