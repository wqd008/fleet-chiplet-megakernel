"""DeepSeekMoE dense/shared SwiGLU and routed feed-forward graphs for MI300X."""

import torch
import torch.nn.functional as F

BLOCK = (256, 1, 1)


def pack_dense(mlp):
    return pack_dense_weights(
        mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight
    )


def pack_dense_weights(gate, up, down):
    # Dense layer 0 has K=10944. Complete the last CK reduction tile with zeros.
    # Pad each gate/up half separately so their corresponding channels still pair.
    width = down.shape[1]
    pad = -width % 256
    gu = torch.cat([F.pad(w, (0, 0, 0, pad)) for w in (gate, up)])
    return gu, F.pad(down, (0, pad))


def pack_experts(experts):
    gu = torch.stack(
        [torch.cat([e.gate_proj.weight, e.up_proj.weight]) for e in experts]
    )
    return gu, torch.stack([e.down_proj.weight for e in experts])


def dense_ffn(mpk, x, w13, w2, gate_up, activation, output):
    """Build gate/up, SwiGLU and down-projection. All tensors are graph tensors."""
    mpk.linear_layer(x, w13, gate_up, (w13.dim(0) // 64, 1, 1), BLOCK)
    mpk.silu_mul_layer(gate_up, activation, (1, 1, 1), BLOCK)
    mpk.linear_layer(activation, w2, output, (w2.dim(0) // 64, 1, 1), BLOCK)


def moe_ffn(mpk, t, *, gang_w2, norm_topk_prob, gang_w13=False):
    """Build both branches from x. Supply zero and routed separately to observe the routed sum."""
    dense_ffn(
        mpk,
        t["x"],
        t["shared_w13"],
        t["shared_w2"],
        t["shared_gate_up"],
        t["shared_activation"],
        t["shared"],
    )
    mpk.moe_gate_linear_layer(t["x"], t["gate"], t["logits"])
    mpk.moe_topk_softmax_routing_layer(
        t["logits"],
        (t["weights"], t["slots"], t["active"]),
        (1, 1, 1),
        BLOCK,
        renormalize=norm_topk_prob,
        bf16_scores=True,
        expert_order=True,
    )
    batch, k = t["weights"].dim(0), t["weights"].dim(1)
    hidden = t["x"].dim(1)
    w13_args = (t["x"], t["w13"], t["slots"], t["active"], t["gate_up"])
    if gang_w13:
        mpk.gang_moe_w13_linear_layer(*w13_args)
    else:
        grid = (min(10, t["w13"].dim(0)), t["w13"].dim(1) // 64, 1)
        mpk.moe_w13_linear_layer(*w13_args, grid, BLOCK)
    mpk.moe_silu_mul_layer(t["gate_up"], t["activation"], (batch, k, 1), BLOCK)
    args = (t["activation"], t["w2"], t["slots"], t["active"], t["down"])
    if gang_w2:
        mpk.gang_moe_w2_linear_layer(*args)
    else:
        mpk.moe_w2_linear_layer(*args, (8, hidden // 64, 1), BLOCK)
    grid = (batch, hidden // 256, 1)
    if "routed" in t:
        mpk.moe_mul_sum_add_layer(
            t["down"], t["weights"], t["zero"], t["routed"], grid, BLOCK
        )
    mpk.moe_mul_sum_add_layer(
        t["down"], t["weights"], t["shared"], t["merged"], grid, BLOCK
    )
