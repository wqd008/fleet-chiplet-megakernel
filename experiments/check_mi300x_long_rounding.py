"""Replay the two B4 decisions on the recorded reference prefix (Transformers 4.57.1)."""

import json
from pathlib import Path
from types import MethodType

import torch
from transformers import AutoTokenizer, Qwen3MoeForCausalLM


BASELINE = Path(__file__).parent / "results" / "mi300x_moe_baseline.json"
# The first ID in each pair was selected by the corresponding Fleet configuration.
CANDIDATES = {73: (6174, 11221), 144: (1752, 1096)}


def decoder_with_fleet_combine(layer, hidden_states, position_embeddings, **kwargs):
    attention, _ = layer.self_attn(
        hidden_states=layer.input_layernorm(hidden_states),
        position_embeddings=position_embeddings,
        **kwargs,
    )
    residual = hidden_states + attention
    normalized = layer.post_attention_layernorm(residual)
    tokens = normalized.reshape(-1, normalized.size(-1))
    moe = layer.mlp
    weights = moe.gate(tokens).float().softmax(-1)
    weights, experts = weights.topk(moe.top_k, dim=-1)
    if moe.norm_topk_prob:
        weights = weights / weights.sum(-1, keepdim=True)

    # Run the original BF16 expert MLPs. Retain their unweighted outputs by slot.
    slots = tokens.new_empty((len(tokens), moe.top_k, tokens.size(-1)))
    for expert in experts.unique().tolist():
        rows, ranks = (experts == expert).nonzero(as_tuple=True)
        slots[rows, ranks] = moe.experts[expert](tokens[rows])

    # Fleet starts with the residual and accumulates contributions in top-k order.
    result = residual.reshape_as(tokens).float()
    for rank in range(moe.top_k):
        result = torch.addcmul(result, weights[:, rank, None], slots[:, rank].float())
    return result.to(residual.dtype).reshape_as(residual)


def replay(model, prompt_ids, reference_ids):
    cache = None
    observations = {}
    matching = 0
    for step in range(1, max(CANDIDATES) + 1):
        # Never feed back the counterfactual model's choice.
        input_ids = prompt_ids if step == 1 else reference_ids[:, step - 2 : step - 1]
        mask = prompt_ids.new_ones((1, prompt_ids.size(1) + step - 1))
        output = model(
            input_ids=input_ids,
            attention_mask=mask,
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        cache = output.past_key_values
        logits = output.logits[0, -1]
        winner = logits.argmax().item()
        matching += winner == reference_ids[0, step - 1].item()
        if step in CANDIDATES:
            candidates = list(CANDIDATES[step])
            observations[step] = {
                "candidate_ids": candidates,
                "scores": logits[candidates].tolist(),
                "argmax": winner,
                "matching_positions_through_step": matching,
            }
    return observations


@torch.inference_mode()
def main():
    data = json.loads(BASELINE.read_text())
    checkpoint = data["model"]
    torch.set_default_dtype(torch.bfloat16)
    with torch.device("cuda"):
        model = Qwen3MoeForCausalLM.from_pretrained(
            checkpoint["id"], revision=checkpoint["hf_revision"]
        ).to("cuda").eval()
    tokenizer = AutoTokenizer.from_pretrained(checkpoint["id"], revision=checkpoint["hf_revision"])
    prompt = data["b4"][0]["prompt"]
    messages = [
        {"role": "system", "content": "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."},
        {"role": "user", "content": prompt},
    ]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    ids = tokenizer([text], return_tensors="pt").input_ids.to(model.device)
    ref = torch.tensor([data["long_greedy"]["reference_ids"]], device=model.device)
    original = replay(model, ids, ref)
    if original[144]["matching_positions_through_step"] != 144:
        raise RuntimeError(f"Reference replay changed: {original}")
    for layer in model.model.layers:
        layer.forward = MethodType(decoder_with_fleet_combine, layer)
    changed = replay(model, ids, ref)
    print(json.dumps({"transformers": original, "fleet_combine_only": changed}, indent=2))


if __name__ == "__main__":
    main()
