"""Single-GPU greedy generation for the base Mixtral-8x7B decoder."""
import argparse
import json
import os
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoTokenizer, MixtralForCausalLM, __version__ as transformers_version


DEFAULT_PROMPTS = ["The capital of France is", "The first five prime numbers are"]


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--backend", choices=["ordinary", "gang", "transformers"], default="ordinary")
    parser.add_argument("--gang-w13", action="store_true", help="use gang W13 independently of W2")
    parser.add_argument("--no-gang-support", action="store_true", help="compile an ordinary-only worker")
    parser.add_argument("--prompt", action="append", help="Plain text, repeatable")
    parser.add_argument("--max-new-tokens", type=int, default=8)
    parser.add_argument("--prefill-chunk", type=int, default=8, help="maximum prompt tokens per Fleet launch")
    parser.add_argument("--page-size", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.max_new_tokens < 1 or args.page_size < 1 or args.prefill_chunk < 1:
        parser.error("generation length and page size must be positive")
    if (args.no_gang_support and (args.gang_w13 or args.backend == "gang")) or (
            args.backend == "transformers" and (args.no_gang_support or args.gang_w13)):
        parser.error("incompatible Fleet gang options for the selected backend")
    prompt_texts = args.prompt or DEFAULT_PROMPTS
    tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, local_files_only=True)
    prompts = [tokenizer.encode(text, add_special_tokens=True) for text in prompt_texts]
    if args.backend == "transformers":
        model = MixtralForCausalLM.from_pretrained(
            args.checkpoint, dtype=torch.bfloat16, device_map={"": "cuda"},
            attn_implementation="eager", local_files_only=True).eval()
    else:
        os.environ["USE_GANG"] = "0" if args.no_gang_support else "1"
        from decoder import FleetMixtral
        model = FleetMixtral(args.checkpoint, max(map(len, prompts)) + args.max_new_tokens,
                             args.page_size, min(args.prefill_chunk, max(map(len, prompts))),
                             gang_w2=args.backend == "gang", gang_w13=args.gang_w13)

    rows, traces = [], {}
    for idx, (text, ids) in enumerate(zip(prompt_texts, prompts)):
        if args.backend == "transformers":
            tokens = torch.tensor([ids], device="cuda")
            output = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                                    max_new_tokens=args.max_new_tokens, do_sample=False,
                                    use_cache=True, return_dict_in_generate=True, output_logits=True,
                                    pad_token_id=tokenizer.eos_token_id)
            generated = output.sequences[0, len(ids):].tolist()
            scores = torch.stack([step[0].cpu() for step in output.logits])
        else:
            generated, scores = model.generate(ids, args.max_new_tokens, tokenizer.eos_token_id)
        assert scores.size(0) == len(generated) and scores.argmax(-1).tolist() == generated
        assert torch.isfinite(scores).all()
        rows.append(dict(prompt=text, prompt_ids=ids, generated_ids=generated,
                         completion=tokenizer.decode(generated, skip_special_tokens=True)))
        traces[f"prompt{idx}"] = scores.contiguous()
        print(args.backend, repr(text), generated, repr(rows[-1]["completion"]), flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    save_file(traces, str(args.output / "logits.safetensors"))
    props = torch.cuda.get_device_properties(0)
    record = dict(backend=args.backend, checkpoint=args.checkpoint.name, num_layers=model.config.num_hidden_layers,
                  vocabulary=model.config.vocab_size, max_new_tokens=args.max_new_tokens, prompts=rows,
                  torch=str(torch.__version__), hip=torch.version.hip, transformers=transformers_version,
                  device=props.name, arch=props.gcnArchName)
    if args.backend != "transformers":
        record.update(page_size=args.page_size, prefill_chunk=model.chunk_size, w13="gang" if args.gang_w13 else "ordinary", gang_support=not args.no_gang_support, allocated_bytes=torch.cuda.max_memory_allocated())
    (args.output / "generation.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    main()
