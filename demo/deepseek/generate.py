"""Single-request BF16 generation with Fleet or the official DeepSeekMoE model."""

import argparse
import importlib
import json
import os
import sys
import types
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from transformers import (
    AutoTokenizer,
    DynamicCache,
)
from transformers import (
    __version__ as transformers_version,
)

DEFAULT_PROMPTS = ["The capital of France is", "The first five prime numbers are"]


def checkpoint_module(path):
    package = types.ModuleType("_fleet_deepseek_reference")
    package.__path__ = [str(path)]
    sys.modules[package.__name__] = package
    return importlib.import_module(f"{package.__name__}.modeling_deepseek")


def reference_model(path):
    from accelerate import init_empty_weights

    source = checkpoint_module(path)
    cfg = source.DeepseekConfig.from_pretrained(path, local_files_only=True)
    cfg._attn_implementation = "eager"
    with init_empty_weights(include_buffers=False):
        model = source.DeepseekForCausalLM(cfg)
    index = json.loads((path / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    state = {}
    for shard in sorted(set(index.values())):
        state.update(load_file(path / shard, device="cuda:0"))
    model.load_state_dict(state, strict=True, assign=True)
    return model.to("cuda").eval()


class FullAttentionCache(DynamicCache):
    """The checkpoint calls the Transformers 4.36 unbounded-cache length accessor."""

    def get_usable_length(self, new_seq_length, layer_idx=0):
        return self.get_seq_length(layer_idx)


def eager_generate(model, ids, steps, eos, *, forced=None):
    cache = FullAttentionCache()
    step_ids = ids
    generated, scores = [], []
    for i in range(steps):
        output = model(
            input_ids=torch.tensor([step_ids], device="cuda"),
            past_key_values=cache,
            use_cache=True,
        )
        cache = output.past_key_values
        score = output.logits[0, -1].cpu()
        token = int(score.argmax())
        generated.append(token)
        scores.append(score)
        if forced is None and token == eos:
            break
        step_ids = [forced[i] if forced is not None else token]
    return generated, torch.stack(scores)


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument(
        "--backend", choices=("ordinary", "gang", "transformers"), required=True
    )
    p.add_argument("--gang-w13", action="store_true", help="use gang routed W13")
    p.add_argument(
        "--no-gang-support", action="store_true", help="compile ordinary workers"
    )
    p.add_argument("--prompt", action="append")
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--prefill-chunk", type=int, default=8)
    p.add_argument("--page-size", type=int, default=8)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--reference",
        type=Path,
        help="reference generation.json for an extra fixed-prefix comparison",
    )
    args = p.parse_args()
    if min(args.max_new_tokens, args.prefill_chunk, args.page_size) < 1:
        p.error("lengths must be positive")
    if args.no_gang_support and (args.backend == "gang" or args.gang_w13):
        p.error("gang projections require gang support")
    if args.backend == "transformers" and (args.gang_w13 or args.no_gang_support):
        p.error("gang switches apply only to Fleet")
    ck = args.checkpoint.resolve()
    tokenizer = AutoTokenizer.from_pretrained(ck, local_files_only=True)
    texts = args.prompt or DEFAULT_PROMPTS
    prompts = [tokenizer.encode(text, add_special_tokens=True) for text in texts]
    if args.backend == "transformers":
        model = reference_model(ck)
        generate = lambda ids, steps, eos, forced=None: eager_generate(
            model, ids, steps, eos, forced=forced
        )
    else:
        os.environ["USE_GANG"] = str(int(not args.no_gang_support))
        from decoder import FleetDeepSeek

        model = FleetDeepSeek(
            ck,
            max(map(len, prompts)) + args.max_new_tokens,
            args.page_size,
            min(args.prefill_chunk, max(map(len, prompts))),
            gang_w13=args.gang_w13,
            gang_w2=args.backend == "gang",
        )
        generate = model.generate
    reference = None
    if args.reference:
        reference = json.loads(args.reference.read_text())
        if [r["prompt_ids"] for r in reference["prompts"]] != prompts or reference[
            "max_new_tokens"
        ] != args.max_new_tokens:
            raise ValueError("reference prompts or requested length differ")
    rows, logits = [], {}
    for i, (text, ids) in enumerate(zip(texts, prompts)):
        tokens, scores = generate(ids, args.max_new_tokens, tokenizer.eos_token_id)
        if (
            scores.shape != (len(tokens), 102400)
            or not scores.isfinite().all()
            or scores.argmax(-1).tolist() != tokens
        ):
            raise ValueError("invalid full-vocabulary logits or greedy IDs")
        logits[f"free{i}"] = scores
        if reference:
            fixed = reference["prompts"][i]["generated_ids"]
            choices, teacher = generate(ids, len(fixed), None, forced=fixed)
            if (
                teacher.shape != (len(fixed), 102400)
                or not teacher.isfinite().all()
                or teacher.argmax(-1).tolist() != choices
            ):
                raise ValueError("invalid teacher-forced prediction")
            logits[f"fixed{i}"] = teacher
        rows.append(
            {
                "text": text,
                "prompt_ids": ids,
                "generated_ids": tokens,
                "completion": tokenizer.decode(tokens, skip_special_tokens=True),
            }
        )
        print(args.backend, text, tokens, repr(rows[-1]["completion"]), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(logits, str(args.output / "logits.safetensors"))
    props = torch.cuda.get_device_properties(0)
    record = {
        "backend": args.backend,
        "gang_w13": args.gang_w13,
        "gang_w2": args.backend == "gang",
        "gang_support": args.backend != "transformers" and not args.no_gang_support,
        "checkpoint": ck.name,
        "num_layers": model.config.num_hidden_layers,
        "vocabulary": model.config.vocab_size,
        "max_new_tokens": args.max_new_tokens,
        "prefill_chunk": getattr(model, "chunk_size", None),
        "page_size": getattr(model, "page_size", None),
        "prompts": rows,
        "device": props.name,
        "arch": props.gcnArchName,
        "torch": str(torch.__version__),
        "hip": torch.version.hip,
        "transformers": transformers_version,
    }
    (args.output / "generation.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
