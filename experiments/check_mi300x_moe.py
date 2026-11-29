"""Check a Fleet routed FFN against PyTorch with Qwen3-30B-A3B layer dimensions."""
import argparse
import os

import torch
import torch.nn.functional as F

import mirage as mi


def single_step_kernel(batch, *, round_bf16_intermediates=False):
    workers, schedulers = mi.get_configurations_from_gpu(0)

    def ints(*shape):
        return torch.zeros(shape, dtype=torch.int32)

    meta = dict(step=ints(batch), tokens=torch.zeros((batch, 1), dtype=torch.long),
                input_tokens=torch.zeros((batch, 1), dtype=torch.long),
                output_tokens=torch.zeros((batch, 1), dtype=torch.long),
                num_new_tokens=ints(batch), prompt_lengths=ints(batch),
                qo_indptr_buffer=torch.arange(batch + 1, dtype=torch.int32),
                paged_kv_indptr_buffer=ints(batch + 1), paged_kv_indices_buffer=ints(batch),
                paged_kv_last_page_len_buffer=ints(batch))
    return mi.PersistentKernel(mode="online_notoken", world_size=1, mpi_rank=0,
                              num_workers=workers, num_local_schedulers=schedulers,
                              num_remote_schedulers=0, max_seq_length=1,
                              max_num_batched_requests=batch, max_num_batched_tokens=batch,
                              max_num_pages=batch, page_size=1, meta_tensors=meta,
                              profiler_tensor=None, trace_name="", spec_decode_config=None,
                              use_cutlass_kernel=False, round_bf16_intermediates=round_bf16_intermediates)


@torch.inference_mode()
def run_fleet(x, w13, w2, residual, logits, k, *, gang_w13, gang_w2, gate_weight=None):
    batch, hidden = x.shape
    experts, _, intermediate = w2.shape
    bf16 = x.dtype
    mpk = single_step_kernel(batch)

    weights = torch.full((batch, k), float("nan"))
    routing = torch.full((experts, batch), -1, dtype=torch.int32)
    active = torch.full((experts + 1,), -1, dtype=torch.int32)

    def output(*shape):
        return torch.full(shape, float("nan"), dtype=bf16)

    gate_up = output(batch, k, 2 * intermediate)
    activated = output(batch, k, intermediate)
    down = output(batch, k, hidden)
    result = output(batch, hidden)
    tensors = dict(logits=logits, x=x, w13=w13, w2=w2, residual=residual,
                   weights=weights, routing=routing, active=active, gate_up=gate_up,
                   activated=activated, down=down, result=result)
    if gate_weight is not None:
        tensors["gate_weight"] = gate_weight
    t = {name: mpk.attach_input(torch_tensor=value, name=name) for name, value in tensors.items()}
    block = (256, 1, 1)
    if gate_weight is not None:
        mpk.moe_gate_linear_layer(t["x"], t["gate_weight"], t["logits"])
    mpk.moe_topk_softmax_routing_layer(t["logits"], (t["weights"], t["routing"], t["active"]),
                                       (1, 1, 1), block)
    args = (t["x"], t["w13"], t["routing"], t["active"], t["gate_up"])
    if gang_w13:
        mpk.gang_moe_w13_linear_layer(*args)
    else:
        mpk.moe_w13_linear_layer(*args, (min(10, experts), 2 * intermediate // 64, 1), block)
    mpk.moe_silu_mul_layer(t["gate_up"], t["activated"], (batch, k, 1), block)
    args = (t["activated"], t["w2"], t["routing"], t["active"], t["down"])
    if gang_w2:
        mpk.gang_moe_w2_linear_layer(*args)
    else:
        mpk.moe_w2_linear_layer(*args, (8, hidden // 64, 1), block)
    mpk.moe_mul_sum_add_layer(t["down"], t["weights"], t["residual"], t["result"],
                              (batch, hidden // 256, 1), block)
    mpk.compile()
    mpk()
    torch.cuda.synchronize()

    return tensors


@torch.inference_mode()
def check(batch, gang):
    torch.manual_seed(17)
    torch.set_default_device("cuda")
    hidden, intermediate, experts, k = 2048, 768, 128, 8
    bf16 = torch.bfloat16
    # Distinct logits in each row give an unambiguous top-k and different routes across tokens.
    logits = torch.stack([torch.randperm(experts) for _ in range(batch)]).to(bf16) / 16
    x = torch.randint(-3, 4, (batch, hidden), dtype=bf16) / 4
    w13 = torch.randint(-2, 3, (experts, 2 * intermediate, hidden), dtype=bf16) / 64
    w2 = torch.randint(-2, 3, (experts, hidden, intermediate), dtype=bf16) / 64
    residual = torch.randn_like(x)
    tensors = run_fleet(x, w13, w2, residual, logits, k, gang_w13=gang, gang_w2=gang)
    weights, routing, active = (tensors[key] for key in ("weights", "routing", "active"))
    gate_up, activated, down, result = (tensors[key] for key in ("gate_up", "activated", "down", "result"))

    scores, ids = logits.float().topk(k)
    probs = scores.softmax(dim=1)
    expected_route = torch.zeros_like(routing.T.contiguous())
    expected_route.scatter_(1, ids, torch.arange(1, k + 1, dtype=torch.int32).expand(batch, k))
    torch.testing.assert_close(routing, expected_route.T)
    torch.testing.assert_close(active[:active[-1].item()].sort().values, ids.unique().int())
    torch.testing.assert_close(weights, probs, rtol=2e-6, atol=1e-7)

    expected_gate_up, expected_down = torch.empty_like(gate_up), torch.empty_like(down)
    for expert in ids.unique().tolist():
        rows, slots = torch.where(ids == expert)
        expected_gate_up[rows, slots] = F.linear(x[rows].float(), w13[expert].float()).to(bf16)
    gate, up = expected_gate_up.float().chunk(2, dim=-1)
    expected_act = (F.silu(gate) * up).to(bf16)
    for expert in ids.unique().tolist():
        rows, slots = torch.where(ids == expert)
        expected_down[rows, slots] = F.linear(expected_act[rows, slots].float(), w2[expert].float()).to(bf16)
    expected_result = (residual.float() + (expected_down.float() * probs.unsqueeze(-1)).sum(1)).to(bf16)
    for name, actual, expected in [("W13", gate_up, expected_gate_up), ("SiLU", activated, expected_act),
                                   ("W2", down, expected_down), ("combine", result, expected_result)]:
        error = (actual.float() - expected.float()).abs().max().item()
        print(f"{name}: max_abs_error={error:.8g}")
        torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.01)
    print(f"PASS batch={batch} gang={gang} active_experts={active[-1].item()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--gang", action="store_true")
    args = parser.parse_args()
    os.environ["USE_GANG"] = str(int(args.gang))
    check(args.batch, args.gang)
