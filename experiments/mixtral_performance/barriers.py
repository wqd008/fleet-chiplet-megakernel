"""Watch unmodified workers' dependency counters from one auxiliary scheduler wave."""

import ctypes
import json
import time
from pathlib import Path

import numpy as np
import torch


class BarrierCapture:
    def __init__(self, model="mixtral"):
        self.lib = ctypes.CDLL(
            str(next(Path("permanent_output_dir").glob("*.so")).resolve())
        )
        self.lib.watch_configure.argtypes = [ctypes.c_void_p, ctypes.c_int]
        self.lib.watch_read.argtypes = [ctypes.c_void_p, ctypes.c_int]
        graph = json.loads(Path("permanent_output_dir/task_graph.json").read_text())
        stages = {
            172: "router",
            170: "w13",
            174: "w13",
            118: "silu",
            171: "w2",
            175: "w2",
        }
        first_moe, layers = (1, 28) if model == "deepseek" else (0, 32)
        layer = first_moe - 1
        groups = {}
        for task in graph["all_tasks"]:
            stage = stages.get(task["task_type"])
            if model == "deepseek" and stage == "silu":
                if task["outputs"][0]["base_ptr"] != "expert_act":
                    continue
            if not stage:
                continue
            if stage == "router":
                layer += 1
            groups.setdefault((layer, stage), set()).add(task["trigger_event"])
        if list(groups) != [
            (i, s)
            for i in range(first_moe, layers)
            for s in ("router", "w13", "silu", "w2")
        ]:
            raise ValueError("incomplete MoE stage sequence")
        if any(i >= len(graph["all_events"]) for ids in groups.values() for i in ids):
            raise ValueError("invalid event")
        self.groups = list(groups)
        self.ends = np.cumsum([len(s) for s in groups.values()]) - 1
        self.ids = np.asarray(
            [i for s in groups.values() for i in sorted(s)], dtype=np.int32
        )
        self.ticks = np.empty(len(self.ids), np.uint64)

        def stamp():
            ticks = ctypes.c_uint64()
            t = time.perf_counter_ns()
            if self.lib.watch_clock(ctypes.byref(ticks)):
                raise RuntimeError("GPU clock")
            return (time.perf_counter_ns() + t) / 2, ticks.value

        stamp()
        rates = []
        for _ in range(3):
            a, i = stamp()
            time.sleep(0.12)
            b, j = stamp()
            rates.append((b - a) / (j - i))
        self.ns_tick = float(np.median(rates))
        self.result = []

    def reset(self, trial):
        self.trial = trial
        self.step = 0
        self.start, self.stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
        self.start.record()
        self.stop.record()
        torch.cuda.synchronize()

    def before(self, position, count):
        self.step += 1
        if self.step in (1, 8):
            if self.lib.watch_configure(self.ids.ctypes.data, len(self.ids)):
                raise RuntimeError("could not enable counters")
            self.start.record()

    def after(self, position, count):
        if self.step not in (1, 8):
            return
        self.stop.record()
        self.stop.synchronize()
        if self.lib.watch_configure(None, 0) or self.lib.watch_read(
            self.ticks.ctypes.data, len(self.ids)
        ):
            raise RuntimeError("counter read failed")
        if (self.ticks == 0).any() or (self.ticks[1:] < self.ticks[:-1]).any():
            raise ValueError("missing or unordered counter timestamps")
        ends = (self.ticks[self.ends] - self.ticks[0]) * self.ns_tick / 1000
        by_layer = []
        for i, (layer, _) in enumerate(self.groups[::4]):
            router, w13, silu, w2 = ends[4 * i : 4 * i + 4]
            by_layer.append(
                {
                    "layer": layer,
                    "router_us": router,
                    "w13_us": w13,
                    "silu_us": silu,
                    "w2_us": w2,
                }
            )
        self.result.append(
            {
                "trial": self.trial,
                "step": self.step,
                "graph_ms": self.start.elapsed_time(self.stop),
                "ns_tick": self.ns_tick,
                "layers": by_layer,
            }
        )
        reader = getattr(self.lib, "watch_dispatch", None)
        if reader is not None:
            stamps = np.zeros((8, 3), dtype=np.uint64)
            reader.argtypes = [ctypes.c_void_p]
            if (
                reader(stamps.ctypes.data)
                or (stamps == 0).any()
                or (stamps[:, 1:] < stamps[:, :-1]).any()
            ):
                raise ValueError("incomplete scheduler dispatch timestamps")
            base = int(stamps.min())
            self.result[-1]["dispatch_us_by_xcd"] = (
                (stamps - base) * self.ns_tick / 1000
            ).tolist()
        Path("barriers.json").write_text(json.dumps(self.result, indent=2) + "\n")
