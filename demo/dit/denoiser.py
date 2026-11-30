"""Fleet FP32/BF16 DiT-XL/2 denoiser for gfx942, using the original DiT state dict."""

import os

import torch
from mirage.core import CyTBGraph
from mirage.kernel import TBGraph
from mirage.mpk.single_request import SingleRequestDecoder

# Grid axes identify the image, token (or row tile) and feature (or head tile).
ALL = (-1, -1, -1)
IMAGE = (0, -1, -1)
ROW = (0, 1, -1)
TILE = (0, 1, 2)
COL = (-1, -1, 0)


class FleetDiT:
    """Compile a fixed image batch. The returned tensor is reused on each invocation.

    With fewer than 28 blocks the output is the final selected block's hidden state.
    With all blocks it is the [batch, 8, side, side] denoiser output in NCHW order.
    """

    def __init__(
        self,
        state,
        batch=1,
        layers=28,
        inspect=False,
        dtype=torch.float32,
        *,
        gang_qkv=False,
        gang_mlp=False,
    ):
        if not 1 <= batch <= 4 or not 1 <= layers <= 28:
            raise ValueError("expected batch 1–4 and 1–28 blocks")
        if dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("DiT supports float32 and bfloat16")
        if (gang_qkv or gang_mlp) and os.environ.get("USE_GANG", "0") != "1":
            raise ValueError(
                "DiT gang projections require USE_GANG=1 before compilation"
            )
        positions = tuple(state["pos_embed"].shape)
        if positions not in ((1, 256, 1152), (1, 1024, 1152)):
            raise ValueError(f"expected DiT-XL/2-256 or -512 position weights, got {positions}")
        rows = positions[1]
        side = 32 if rows == 256 else 64
        self.dtype = dtype
        self.batch = batch
        self.runtime = SingleRequestDecoder(1, 1, 1)
        self.mpk = self.runtime.mpk
        if self.mpk.target_cc != 94:
            raise ValueError("DiT tasks require gfx942")
        self.storage = []
        self.observed = {}

        def attach(name, value):
            value = value.contiguous()
            self.storage.append(value)
            return self.mpk.attach_input(value, name.replace(".", "_"))

        def weight(key, reshape=None):
            v = state[key].detach().to(device="cuda", dtype=dtype)
            return attach(key, v.reshape(reshape) if reshape else v)

        def empty(shape, storage_dtype=dtype):
            return torch.empty(shape, dtype=storage_dtype, device="cuda")

        def task(op, grid, inputs, shape, outmap, params=(), observe=None):
            name = f"{op}_{len(self.storage)}"
            value = empty(shape)
            output = attach(name, value)
            if observe:
                self.observed[observe] = value
            tb = TBGraph(CyTBGraph(grid, (256, 1, 1), 1, 64))
            tensors = []
            for tensor, mapping in [*inputs, (output, outmap)]:
                tb.new_input(tensor, mapping, -1, True)
                tensors.append(tensor)
            self.mpk.kn_graph.customized(tensors, tb)
            self.mpk.kn_graph.register_task(tb, "dit_" + op, list(params))
            return output

        def linear(x, prefix, rows, k, n, gang=False):
            m = 1 if rows == 1 else 16
            while batch * (rows // m) * (n // min(n, 64)) > 4096:
                m *= 2
            params = (m, k, n)
            if prefix == "x_embedder.proj" and dtype == torch.bfloat16:
                # gfx942 MIOpen patch Conv2d stores before bias: round to
                # nearest for B1, truncate for the measured B4 IGEMM kernel.
                params += (2 if batch == 4 else 1,)
            if gang:
                stripe = (1, -1, -1)
                return task(
                    "gang_linear",
                    (8, 1, 1),
                    [
                        (x, stripe),
                        (weight(prefix + ".weight", (n, k)), ALL),
                        (weight(prefix + ".bias"), ALL),
                    ],
                    (batch, rows, n),
                    stripe,
                    params,
                )
            return task(
                "linear",
                (batch, rows // m, n // min(n, 64)),
                [
                    (x, ROW),
                    (weight(prefix + ".weight", (n, k)), COL),
                    (weight(prefix + ".bias"), COL),
                ],
                (batch, rows, n),
                TILE,
                params,
            )

        self.latent = empty((batch, 4, side, side))
        self.times = empty((batch,), torch.float32)
        self.labels = empty((batch,), torch.int32)
        latent = attach("latent", self.latent)
        time = attach("timestep", self.times)
        labels = attach("class_id", self.labels)
        one = (batch, 1, 1)
        tokens = (batch, rows, 1)
        hidden = (batch, rows, 1152)
        t = task("time", one, [(time, IMAGE)], (batch, 1, 256), ROW)
        t = linear(t, "t_embedder.mlp.0", 1, 256, 1152)
        t = task("silu", one, [(t, ROW)], (batch, 1, 1152), ROW)
        t = linear(t, "t_embedder.mlp.2", 1, 1152, 1152)
        c = task(
            "condition",
            one,
            [
                (t, ROW),
                (labels, IMAGE),
                (weight("y_embedder.embedding_table.weight"), ALL),
            ],
            (batch, 1, 1152),
            ROW,
        )
        x = task("patch", tokens, [(latent, IMAGE)], (batch, rows, 16), ROW)
        x = linear(x, "x_embedder.proj", rows, 16, 1152)
        x = task(
            "add_pos",
            tokens,
            [(x, ROW), (weight("pos_embed", (rows, 1152)), (-1, 0, -1))],
            hidden,
            ROW,
        )
        # Larger batches group more queries per task to fit the 4096-block limit.
        queries = 4
        while batch * (rows // queries) * 16 > 4096:
            queries *= 2
        for i in range(layers):
            prefix = f"blocks.{i}."
            mod = linear(c, prefix + "adaLN_modulation.1", 1, 1152, 6912)
            n = task("norm", tokens, [(x, ROW), (mod, IMAGE)], hidden, ROW, (0,))
            qkv = linear(n, prefix + "attn.qkv", rows, 1152, 3456, gang_qkv)
            attn = task(
                "attn",
                (batch, rows // queries, 16),
                [(qkv, IMAGE)],
                hidden,
                TILE,
                observe="attention0" if inspect and i == 0 else None,
            )
            proj = linear(attn, prefix + "attn.proj", rows, 1152, 1152)
            x = task(
                "gate", tokens, [(x, ROW), (proj, ROW), (mod, IMAGE)], hidden, ROW, (2,)
            )
            n = task("norm", tokens, [(x, ROW), (mod, IMAGE)], hidden, ROW, (3,))
            ff = linear(n, prefix + "mlp.fc1", rows, 1152, 4608, gang_mlp)
            ff = task("gelu", tokens, [(ff, ROW)], (batch, rows, 4608), ROW)
            ff = linear(ff, prefix + "mlp.fc2", rows, 4608, 1152, gang_mlp)
            x = task(
                "gate",
                tokens,
                [(x, ROW), (ff, ROW), (mod, IMAGE)],
                hidden,
                ROW,
                (5,),
                observe=f"block{i}" if inspect and i in (0, 13, 27) else None,
            )
        if layers == 28:
            mod = linear(c, "final_layer.adaLN_modulation.1", 1, 1152, 2304)
            n = task("norm", tokens, [(x, ROW), (mod, IMAGE)], hidden, ROW, (0,))
            patches = linear(n, "final_layer.linear", rows, 1152, 32)
            task("unpatch", tokens, [(patches, ROW)], (batch, 8, side, side), IMAGE)
        self.output = self.storage[-1]
        self.mpk.compile()

    @torch.inference_mode()
    def __call__(self, x, t, y):
        if (
            x.shape != self.latent.shape
            or t.shape != self.times.shape
            or y.shape != self.labels.shape
        ):
            raise ValueError("input shape differs from the compiled graph")
        if y.dtype not in (torch.int32, torch.int64):
            raise ValueError("class IDs must be int32 or int64")
        # Check caller-provided indices before narrowing them to the device ABI.
        torch._assert_async(
            ((y >= 0) & (y <= 1000)).all(), "class ID outside [0, 1000]"
        )
        self.latent.copy_(x)
        self.times.copy_(t)
        self.labels.copy_(y)
        self.mpk()
        return self.output
