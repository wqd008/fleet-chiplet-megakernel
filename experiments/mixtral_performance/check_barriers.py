"""Verify worker code objects and compare sparse scheduler observations to clean graph timing."""

import argparse
import hashlib
import json
import re
import statistics as st
import struct
import subprocess
from pathlib import Path

from analyze import POLICIES, worker_metadata


def worker_text(elf):
    # ELF64 little endian, AMDGPU. Resolve the worker's symbol to its section bytes.
    raw = elf.read_bytes()
    if raw[:6] != b"\x7fELF\x02\x01" or struct.unpack_from("<H", raw, 18)[0] != 224:
        raise ValueError("expected ELF64 AMDGPU")
    start = struct.unpack_from("<Q", raw, 40)[0]
    stride, count = struct.unpack_from("<HH", raw, 58)
    sec = [
        struct.unpack_from("<IIQQQQIIQQ", raw, start + i * stride) for i in range(count)
    ]
    for sym in sec:
        if sym[1] not in (2, 11):
            continue
        strings = sec[sym[6]]
        for k in range(sym[4], sym[4] + sym[5], sym[9]):
            ix, _info, _, section, va, size = struct.unpack_from("<IBBHQQ", raw, k)
            j = strings[4] + ix
            name = raw[j : raw.index(0, j)]
            if name == b"_Z13worker_kernelN6mirage7runtime13RuntimeConfigE":
                owner = sec[section]
                offset = owner[4] + va - owner[3]
                return raw[offset : offset + size]
    raise ValueError("worker symbol missing")


def worker_assembly(elf):
    output = subprocess.check_output(
        [
            "/opt/rocm/llvm/bin/llvm-objdump",
            "-d",
            "--disassemble-symbols=_Z13worker_kernelN6mirage7runtime13RuntimeConfigE",
            elf,
        ],
        text=True,
    )
    instructions = [
        line.split("//")[0].strip() for line in output.splitlines() if "//" in line
    ]
    if not instructions:
        raise ValueError("no worker instructions")
    normalized = []
    previous = ""
    for instruction in instructions:
        value = instruction
        if previous.startswith("s_getpc_b64 ") and instruction.startswith("s_add_u32 "):
            value = re.sub(r", 0x[0-9a-f]+$", ", <pc-relative offset>", value)
        normalized.append(value)
        previous = instruction
    return instructions, normalized


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--include-dispatch", action="store_true")
    p.add_argument("--dispatch-only", nargs="+", choices=POLICIES)
    args = p.parse_args()
    result = {}
    cases = [("watch", policy) for policy in POLICIES]
    if args.include_dispatch:
        cases.extend([("dispatch", "compiled"), ("dispatch", "w13")])
    if args.dispatch_only:
        cases = [("dispatch", name) for name in args.dispatch_only]
    for capture, policy in cases:
        folder = args.root / capture / policy
        samples = json.loads((folder / "barriers.json").read_text())
        original = json.loads((args.root / "main" / policy / "result.json").read_text())
        instrumented = json.loads((folder / "result.json").read_text())
        if [p["logits_sha256"] for p in original["prompts"]] != [
            p["logits_sha256"] for p in instrumented["prompts"]
        ]:
            raise ValueError("scheduler sampler changed predictions")
        blobs = []
        metadata = []
        assembly = []
        for kind in ("main", capture):
            code = args.root / kind / policy / "permanent_output_dir"
            metadata.append(worker_metadata(code))
            elf = next(code.glob("*gfx942"))
            blobs.append(worker_text(elf))
            assembly.append(worker_assembly(elf))
        sums = {}
        for step in (1, 8):
            runs = [r for r in samples if r["step"] == step]
            if len(runs) != 3:
                raise ValueError("expected three clock samples")
            clean = st.median(
                r["launch_ms"][step - 1] for r in original["prompts"][1]["samples"]
            )
            sums[step] = {
                "clean_graph_ms": clean,
                "watched_graph_ms": st.median(r["graph_ms"] for r in runs),
            }
            for stage, dep in (("w13", "router"), ("w2", "silu")):
                sums[step][stage + "_ms"] = st.median(
                    sum(l[stage + "_us"] - l[dep + "_us"] for l in r["layers"]) / 1000
                    for r in runs
                )
            if capture == "dispatch":
                for i, name in ((0, "scan"), (1, "enqueue")):
                    sums[step][name + "_envelope_ms"] = st.median(
                        (
                            max(x[i + 1] for x in r["dispatch_us_by_xcd"])
                            - min(x[i] for x in r["dispatch_us_by_xcd"])
                        )
                        / 1000
                        for r in runs
                    )
                    sums[step][name + "_slowest_xcd_ms"] = st.median(
                        max(x[i + 1] - x[i] for x in r["dispatch_us_by_xcd"]) / 1000
                        for r in runs
                    )
        result[policy if capture == "watch" else "dispatch-" + policy] = {
            "worker_text_sha256": [hashlib.sha256(blob).hexdigest() for blob in blobs],
            "worker_bytes": [len(blob) for blob in blobs],
            "worker_text_equal": blobs[0] == blobs[1],
            "metadata_equal": metadata[0] == metadata[1],
            "worker_isa_equal_except_pc_relative_offsets": assembly[0][1]
            == assembly[1][1],
            "worker_instruction_counts": [len(x[0]) for x in assembly],
            "worker_changed_instructions": sum(
                a != b for a, b in zip(assembly[0][0], assembly[1][0])
            )
            + abs(len(assembly[0][0]) - len(assembly[1][0])),
            "steps": sums,
            "samples": samples,
        }
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
