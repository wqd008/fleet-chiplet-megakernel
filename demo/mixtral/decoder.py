"""Fleet graph for a paged BF16 Mixtral decoder on MI300X."""
import json
from contextlib import ExitStack

import torch
from safetensors import safe_open
from transformers import MixtralConfig
from transformers.models.mixtral.modeling_mixtral import MixtralRotaryEmbedding

import mirage as mi
from mirage.mpk.single_request import PagedDecoder


class FleetMixtral(PagedDecoder):
    def __init__(self, checkpoint, capacity, page_size, chunk_size, gang_w2, trace=None, *, gang_w13=False, batch_size=1):
        self.config = cfg = MixtralConfig.from_pretrained(checkpoint, local_files_only=True)
        if cfg.model_type != "mixtral" or cfg.hidden_act != "silu":
            raise ValueError("expected a Mixtral checkpoint with SiLU experts")
        if capacity > cfg.max_position_embeddings or (cfg.sliding_window and capacity > cfg.sliding_window):
            raise ValueError("requested sequence exceeds the supported full-attention window")
        super().__init__(capacity, page_size, chunk_size, trace, batch_size=batch_size)
        pages, meta, mpk = self.num_pages, self.meta, self.mpk
        device = torch.device("cuda")
        # The compiled runtime holds raw pointers. Keep every attached tensor alive.
        self.storage = []
        def attach(tensor, name):
            self.storage.append(tensor)
            return mpk.attach_input(tensor, name)
        def empty(*shape):
            return torch.empty(shape, dtype=torch.bfloat16, device=device)
        def buf(name, shape, dtype=mi.bfloat16):
            return mpk.new_tensor(shape, dtype=dtype, name=name)
        hidden, intermediate = cfg.hidden_size, cfg.intermediate_size
        heads, kv = cfg.num_attention_heads, cfg.num_key_value_heads
        dim = hidden // heads
        experts, k = cfg.num_local_experts, cfg.num_experts_per_tok
        vocab = cfg.vocab_size
        block, one = (256, 1, 1), (1, 1, 1)
        if heads % kv or hidden % heads or vocab % 128:
            raise ValueError("expected grouped query heads and 128-column vocabulary partitions")
        qkv_width = (heads + 2 * kv) * dim
        positions = torch.arange(capacity, device=device)[None]
        cos, sin = MixtralRotaryEmbedding(cfg, device=device)(empty(1), positions)
        cos, sin = attach(cos[0].contiguous(), "rope_cos"), attach(sin[0].contiguous(), "rope_sin")
        ids = attach(meta["input_tokens"], "input_ids")
        x = buf("embedding", (chunk_size, hidden))
        norm = buf("norm", (chunk_size, hidden))
        qkv = buf("qkv", (chunk_size, qkv_width))
        # Paged attention writes valid query rows. Give padding rows finite values.
        attn = attach(torch.zeros(chunk_size, hidden, dtype=torch.bfloat16, device=device), "attention")
        residual = buf("post_attention", (chunk_size, hidden))
        gate = buf("gate_logits", (chunk_size, experts))
        weights = buf("route_weights", (chunk_size, k), mi.float32)
        route = buf("slots", (experts, chunk_size), mi.int32)
        active = buf("active", (experts + 1,), mi.int32)
        up = buf("gate_up", (chunk_size, k, 2 * intermediate))
        act = buf("activated", (chunk_size, k, intermediate))
        down = buf("down", (chunk_size, k, hidden))
        combined = buf("combined", (chunk_size, hidden))
        shared = (norm, qkv, attn, residual, norm, gate, weights, route, up, act, down, combined)
        if trace is not None:
            x = trace.embedding(mpk, x)
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
        with ExitStack() as stack:
            shards = {name: stack.enter_context(safe_open(checkpoint / name, framework="pt", device="cpu"))
                      for name in set(index.values())}
            def read(key):
                return shards[index[key]].get_tensor(key)
            def weight(key):
                return attach(read(key).to(device=device, dtype=torch.bfloat16), key.replace(".", "_"))
            mpk.embed_layer(ids, weight("model.embed_tokens.weight"), x, one, (128, 1, 1), input_source=1)
            for i in range(cfg.num_hidden_layers):
                buffers = shared if trace is None else trace.layer_buffers(mpk, i, shared)
                norm, qkv, attn, residual, ffn_norm, gate, weights, route, up, act, down, combined = buffers
                prefix = f"model.layers.{i}."
                mpk.rmsnorm_layer(x, weight(prefix + "input_layernorm.weight"), norm, (chunk_size, 1, 1), block,
                                  eps=cfg.rms_norm_eps)
                # The attention task on each KV head consumes [its Q heads, K, V].
                parts = [read(prefix + f"self_attn.{kind}_proj.weight").reshape(kv, -1, hidden)
                         for kind in ("q", "k", "v")]
                proj = attach(torch.cat(parts, dim=1).reshape(qkv_width, hidden).to(device), f"qkv_w_{i}")
                mpk.linear_layer(norm, proj, qkv, (qkv_width // 64, 1, 1), block)
                cache_shape = (pages, page_size, kv, dim)
                mpk.paged_attention_layer(qkv, attach(empty(*cache_shape), f"k_cache_{i}"),
                                          attach(empty(*cache_shape), f"v_cache_{i}"), None, None,
                                          cos, sin, attn, (batch_size, kv, 1), block)
                mpk.linear_with_residual_layer(attn, weight(prefix + "self_attn.o_proj.weight"), x,
                                               residual, (hidden // 64, 1, 1), block)
                mpk.rmsnorm_layer(residual, weight(prefix + "post_attention_layernorm.weight"), ffn_norm,
                                  (chunk_size, 1, 1), block, eps=cfg.rms_norm_eps)
                moe = prefix + "block_sparse_moe."
                mpk.moe_gate_linear_layer(ffn_norm, weight(moe + "gate.weight"), gate)
                mpk.moe_topk_softmax_routing_layer(gate, (weights, route, active), one, block)
                w13, w2 = empty(experts, 2 * intermediate, hidden), empty(experts, hidden, intermediate)
                for e in range(experts):
                    path = moe + f"experts.{e}."
                    w13[e, :intermediate].copy_(read(path + "w1.weight"))
                    w13[e, intermediate:].copy_(read(path + "w3.weight"))
                    w2[e].copy_(read(path + "w2.weight"))
                w13_args = (ffn_norm, attach(w13, f"w13_{i}"), route, active, up)
                if gang_w13:
                    mpk.gang_moe_w13_linear_layer(*w13_args)
                else:
                    mpk.moe_w13_linear_layer(*w13_args, (min(10, experts), 2 * intermediate // 64, 1), block)
                mpk.moe_silu_mul_layer(up, act, (chunk_size, k, 1), block)
                args = (act, attach(w2, f"w2_{i}"), route, active, down)
                if gang_w2:
                    mpk.gang_moe_w2_linear_layer(*args)
                else:
                    mpk.moe_w2_linear_layer(*args, (8, hidden // 64, 1), block)
                mpk.moe_mul_sum_add_layer(down, weights, residual, combined, (chunk_size, hidden // 256, 1), block)
                x = combined
            norm = shared[0] if trace is None else trace.final_norm_buffer(mpk, shared[0])
            mpk.rmsnorm_layer(x, weight("model.norm.weight"), norm, (chunk_size, 1, 1), block, eps=cfg.rms_norm_eps)
            self.logits = empty(chunk_size, vocab)
            scores = attach(self.logits, "vocab_logits")
            parts = vocab // 128
            grid = (parts, 1, 1)
            mpk.linear_layer(norm, weight("lm_head.weight"), scores, grid, block)
            best = buf("argmax_values", (chunk_size, parts))
            indices = buf("argmax_indices", (chunk_size, parts), mi.int64)
            mpk.argmax_partial_layer(scores, (best, indices), grid, block)
            mpk.argmax_reduce_layer((best, indices), attach(meta["output_tokens"], "next_id"), one, block)
        print(f"Compiling {cfg.num_hidden_layers} decoder layers", flush=True)
        mpk.compile()
