"""Full DeepSeekMoE-16B-base BF16 decoder for a single MI300X."""

import json
from contextlib import ExitStack
from types import SimpleNamespace

import mirage as mi
import torch
from ffn import BLOCK, dense_ffn, moe_ffn, pack_dense_weights
from mirage.mpk.single_request import PagedDecoder
from safetensors import safe_open


class FleetDeepSeek(PagedDecoder):
    def __init__(
        self,
        checkpoint,
        capacity,
        page_size,
        chunk_size,
        *,
        gang_w2=False,
        gang_w13=False,
        inspect_layers=False,
        batch_size=1,
    ):
        cfg = SimpleNamespace(**json.loads((checkpoint / "config.json").read_text()))
        if (
            cfg.model_type,
            cfg.hidden_act,
            cfg.first_k_dense_replace,
            cfg.moe_layer_freq,
            cfg.scoring_func,
            cfg.rope_scaling,
            cfg.attention_bias,
            cfg.pretraining_tp,
        ) != ("deepseek", "silu", 1, 1, "softmax", None, False, 1):
            raise ValueError("expected the DeepSeekMoE base decoder configuration")
        if capacity > cfg.max_position_embeddings:
            raise ValueError("request exceeds the supported context")
        self.config = cfg
        super().__init__(capacity, page_size, chunk_size, batch_size=batch_size)
        self.storage = []
        mpk = self.mpk

        def attach(value, name):
            self.storage.append(value)
            return mpk.attach_input(value, name)

        def buf(name, *shape, dtype=mi.bfloat16):
            return mpk.new_tensor(shape, dtype=dtype, name=name)

        def empty(*shape):
            return torch.empty(shape, device="cuda", dtype=torch.bfloat16)

        self.inspected = {}

        def observe(name, shape, dtype=torch.bfloat16):
            data = torch.empty(shape, dtype=dtype, device="cuda")
            self.inspected[name] = data
            return attach(data, "observed_" + name.replace(".", "_"))

        h, heads, kv = cfg.hidden_size, cfg.num_attention_heads, cfg.num_key_value_heads
        d = h // heads
        ne, k, m = (
            cfg.n_routed_experts,
            cfg.num_experts_per_tok,
            cfg.moe_intermediate_size,
        )
        b = chunk_size
        qwidth = (heads + 2 * kv) * d
        v = cfg.vocab_size
        if h % heads or heads % kv or v % 128:
            raise ValueError("unsupported head grouping or vocabulary partition")
        inv = 1 / (cfg.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float32) / d))
        angles = torch.outer(torch.arange(capacity, dtype=torch.float32), inv)
        angles = torch.cat((angles, angles), -1)
        cos = attach(angles.cos().to(device="cuda", dtype=torch.bfloat16), "rope_cos")
        sin = attach(angles.sin().to(device="cuda", dtype=torch.bfloat16), "rope_sin")

        x = buf("embedding", b, h)
        norm = buf("norm", b, h)
        qkv = buf("qkv", b, qwidth)
        attn = attach(
            torch.zeros(b, h, device="cuda", dtype=torch.bfloat16), "attention"
        )
        res = buf("post_attention", b, h)
        merged = buf("ffn_output", b, h)
        out = buf("layer_output", b, h)
        m0 = (cfg.intermediate_size + 255) // 256 * 256
        dense_gu = buf("dense_gate_up", b, 2 * m0)
        dense_act = buf("dense_act", b, m0)
        ms = m * cfg.n_shared_experts
        t = {
            "x": norm,
            "merged": merged,
            "shared_gate_up": buf("shared_gate_up", b, 2 * ms),
            "shared_activation": buf("shared_act", b, ms),
            "shared": buf("shared", b, h),
            "logits": buf("gate_logits", b, ne),
            "weights": buf("route_weights", b, k, dtype=mi.float32),
            "slots": buf("expert_slots", ne, b, dtype=mi.int32),
            "active": buf("active", ne + 1, dtype=mi.int32),
            "gate_up": buf("expert_gate_up", b, k, 2 * m),
            "activation": buf("expert_act", b, k, m),
            "down": buf("expert_down", b, k, h),
        }
        index = json.loads((checkpoint / "model.safetensors.index.json").read_text())[
            "weight_map"
        ]
        with ExitStack() as stack:
            shards = {
                f: stack.enter_context(
                    safe_open(checkpoint / f, framework="pt", device="cpu")
                )
                for f in set(index.values())
            }

            def read(key):
                return shards[index[key]].get_tensor(key)

            def weight(key):
                return attach(read(key).to("cuda"), key.replace(".", "_"))

            def packed(prefix, i):
                gu, w2 = pack_dense_weights(
                    *(read(prefix + s + "_proj.weight") for s in ("gate", "up", "down"))
                )
                return attach(gu.to("cuda"), f"dense_w13_{i}"), attach(
                    w2.to("cuda"), f"dense_w2_{i}"
                )

            ids = attach(self.meta["input_tokens"], "input_ids")
            mpk.embed_layer(
                ids,
                weight("model.embed_tokens.weight"),
                x,
                (1, 1, 1),
                (128, 1, 1),
                input_source=1,
            )
            cache = (self.num_pages, page_size, kv, d)
            for i in range(cfg.num_hidden_layers):
                pre = f"model.layers.{i}."
                ffn_norm = norm
                if inspect_layers:
                    res = observe(f"post_attention.{i}", (b, h))
                    ffn_norm = observe(f"ffn_input.{i}", (b, h))
                    out = observe(f"hidden.{i}", (b, h))
                    if i:
                        t["logits"] = observe(f"gate.{i}", (b, ne))
                        t["slots"] = observe(f"slots.{i}", (ne, b), torch.int32)
                        t["weights"] = observe(f"weights.{i}", (b, k), torch.float32)
                t["x"] = ffn_norm
                mpk.rmsnorm_layer(
                    x,
                    weight(pre + "input_layernorm.weight"),
                    norm,
                    (b, 1, 1),
                    BLOCK,
                    eps=cfg.rms_norm_eps,
                )
                parts = [
                    read(pre + "self_attn." + kind + "_proj.weight").reshape(kv, -1, h)
                    for kind in ("q", "k", "v")
                ]
                qw = attach(
                    torch.cat(parts, dim=1).reshape(qwidth, h).to("cuda"), f"qkv_w_{i}"
                )
                mpk.linear_layer(norm, qw, qkv, (qwidth // 64, 1, 1), BLOCK)
                mpk.paged_attention_layer(
                    qkv,
                    attach(empty(*cache), f"k_cache_{i}"),
                    attach(empty(*cache), f"v_cache_{i}"),
                    None,
                    None,
                    cos,
                    sin,
                    attn,
                    (batch_size, kv, 1),
                    BLOCK,
                )
                mpk.linear_with_residual_layer(
                    attn,
                    weight(pre + "self_attn.o_proj.weight"),
                    x,
                    res,
                    (h // 64, 1, 1),
                    BLOCK,
                )
                mpk.rmsnorm_layer(
                    res,
                    weight(pre + "post_attention_layernorm.weight"),
                    ffn_norm,
                    (b, 1, 1),
                    BLOCK,
                    eps=cfg.rms_norm_eps,
                )
                pre += "mlp."
                if i == 0:
                    gu, w2 = packed(pre, i)
                    dense_ffn(mpk, ffn_norm, gu, w2, dense_gu, dense_act, merged)
                else:
                    t["shared_w13"], t["shared_w2"] = packed(pre + "shared_experts.", i)
                    t["gate"] = weight(pre + "gate.weight")
                    gu, w2 = empty(ne, 2 * m, h), empty(ne, h, m)
                    for e in range(ne):
                        expert = pre + f"experts.{e}."
                        gu[e, :m].copy_(read(expert + "gate_proj.weight"))
                        gu[e, m:].copy_(read(expert + "up_proj.weight"))
                        w2[e].copy_(read(expert + "down_proj.weight"))
                    t["w13"], t["w2"] = (
                        attach(gu, f"experts_w13_{i}"),
                        attach(w2, f"experts_w2_{i}"),
                    )
                    moe_ffn(
                        mpk,
                        t,
                        gang_w2=gang_w2,
                        gang_w13=gang_w13,
                        norm_topk_prob=cfg.norm_topk_prob,
                    )
                mpk.residual_add_layer(merged, res, out)
                x = out
            if inspect_layers:
                norm = observe("final_norm", (b, h))
            mpk.rmsnorm_layer(
                x,
                weight("model.norm.weight"),
                norm,
                (b, 1, 1),
                BLOCK,
                eps=cfg.rms_norm_eps,
            )
            self.logits = empty(b, v)
            scores = attach(self.logits, "vocab_logits")
            parts = v // 128
            grid = (parts, 1, 1)
            mpk.linear_layer(norm, weight("lm_head.weight"), scores, grid, BLOCK)
            vals = buf("best_values", b, parts)
            indices = buf("best_indices", b, parts, dtype=mi.int64)
            mpk.argmax_partial_layer(scores, (vals, indices), grid, BLOCK)
            mpk.argmax_reduce_layer(
                (vals, indices),
                attach(self.meta["output_tokens"], "next_token"),
                (1, 1, 1),
                BLOCK,
            )
        print(
            f"Compiling {cfg.num_hidden_layers} DeepSeekMoE decoder layers", flush=True
        )
        mpk.compile()
