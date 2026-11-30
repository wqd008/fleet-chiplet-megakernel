"""Read globally timestamped task intervals and the physical XCD register."""

import ctypes
import time
from pathlib import Path

import numpy as np


class Capture:
    def __init__(self, workers, capture_steps):
        if workers > 304:
            raise ValueError("the diagnostic buffer supports at most 304 workers")
        lib = ctypes.CDLL(
            str(next(Path("permanent_output_dir").glob("*.so")).resolve())
        )
        self.lib = lib
        lib.mix_read.argtypes = [ctypes.c_void_p] * 3
        lib.mix_clock.argtypes = [ctypes.POINTER(ctypes.c_uint64)]
        self.workers = workers
        self.capture_steps = capture_steps
        self.capacity = lib.mix_interval_capacity() if hasattr(lib, "mix_interval_capacity") else 2048
        self.rec = np.zeros(
            (304, self.capacity),
            dtype=[("a", "<u8"), ("b", "<u8"), ("task", "<u4"), ("kind", "<u4")],
        )
        self.count = np.zeros(304, np.uint32)
        self.xcd = np.zeros(304, np.uint32)

        def stamp():
            tick = ctypes.c_uint64()
            t = time.perf_counter_ns()
            if lib.mix_clock(ctypes.byref(tick)):
                raise RuntimeError("GPU clock read failed")
            return (time.perf_counter_ns() + t) / 2, tick.value

        stamp()
        estimates = []
        for _ in range(3):
            t0, d0 = stamp()
            time.sleep(0.12)
            t1, d1 = stamp()
            estimates.append((t1 - t0) / (d1 - d0))
        self.ns_tick = np.median(estimates)

    def reset(self, trial):
        self.trial = trial
        self.step = 0

    def before(self, position, count):
        self.step += 1
        if self.step in self.capture_steps and self.lib.mix_enable(1):
            raise RuntimeError("enable failed")

    def after(self, position, count):
        if self.step not in self.capture_steps:
            return
        if self.lib.mix_enable(0) or self.lib.mix_read(
            self.rec.ctypes.data, self.count.ctypes.data, self.xcd.ctypes.data
        ):
            raise RuntimeError("interval capture failed")
        if self.count.max() > self.capacity or not self.count[: self.workers].all():
            raise ValueError("incomplete worker trace")
        w, j = np.nonzero(np.arange(self.capacity) < self.count[:, None])
        r = self.rec[w, j]
        if (r["b"] < r["a"]).any() or set(self.xcd[w]) != set(range(8)):
            raise ValueError("invalid interval or XCD coverage")
        np.savez_compressed(
            f"trace-{self.trial}-{self.capture_steps[self.step]}.npz",
            worker=w.astype("uint16"),
            xcd=self.xcd[w].astype("uint8"),
            task=r["task"],
            kind=r["kind"].astype("uint16"),
            route_masks=(r["kind"] >> 16).astype("uint16"),
            begin=r["a"],
            end=r["b"],
            ns_tick=self.ns_tick,
            position=position,
            valid_rows=count,
        )
