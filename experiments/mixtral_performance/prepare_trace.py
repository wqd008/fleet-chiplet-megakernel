"""Build an isolated JIT include tree with the Mixtral worker interval probe."""

import argparse
import shutil
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("fleet_root", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--scheduler-only",
        action="store_true",
        help="observe completion counters from a separate scheduler wave",
    )
    p.add_argument(
        "--dispatch",
        action="store_true",
        help="also time the scheduler's descriptor scan and queue dispatch",
    )
    p.add_argument(
        "--router-experts",
        type=int,
        choices=(8, 64),
        default=8,
        help="record two expert masks for 8 experts or two active counts for 64",
    )
    p.add_argument("--interval-capacity", type=int, default=2048, help="records per worker")
    p.add_argument("--watch-capacity", type=int, default=2048, help="completion events per run")
    args = p.parse_args()
    if min(args.interval_capacity, args.watch_capacity) < 1:
        p.error("probe capacities must be positive")
    if args.dispatch and not args.scheduler_only:
        p.error("--dispatch requires --scheduler-only")
    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(
        args.fleet_root / "include", args.output / "include", dirs_exist_ok=True
    )
    deps = args.output / "deps"
    if not deps.exists():
        deps.symlink_to((args.fleet_root / "deps").resolve(), target_is_directory=True)
    path = args.output / "include/mirage/persistent_kernel/persistent_kernel.cuh"
    source = path.read_text()

    def before(marker, code):
        nonlocal source
        if source.count(marker) != 1:
            raise ValueError(f"expected one profiling hook: {marker}")
        source = source.replace(marker, code + "\n" + marker)

    if args.scheduler_only:
        before(
            "__device__ __forceinline__ void execute_scheduler(",
            f"#define MIX_WATCH_CAPACITY {args.watch_capacity}\n"
            + Path(__file__).with_name("scheduler_watch.inc").read_text(),
        )
        before("  // CANNOT use syncthreads below", "  observe_expert_events(config);")
        if args.dispatch:
            before(
                "__device__ __forceinline__ void execute_scheduler(",
                """
__device__ uint64_t mix_dispatch_ticks[8][3];
extern "C" int watch_dispatch(uint64_t *out) {
  return hipMemcpyFromSymbol(out,HIP_SYMBOL(mix_dispatch_ticks),sizeof(mix_dispatch_ticks))!=hipSuccess;
}
""",
            )
            for j, marker in enumerate(
                (
                    "        // Pass 1: Count per-event tasks for two-level event counting",
                    "        // Pass 2: Dispatch tasks to workers",
                    "        } // end else (non-gang)",
                )
            ):
                before(
                    marker,
                    f"        if (watch_count) mix_dispatch_ticks[my_xcd][{j}]=__builtin_amdgcn_s_memrealtime();",
                )
        path.write_text(source)
        return

    before(
        "__device__ __forceinline__ void execute_worker(",
        f"#define MIX_INTERVAL_CAPACITY {args.interval_capacity}\n"
        + Path(__file__).with_name("xcd_trace.inc").read_text(),
    )
    before(
        "  worker_queues[0] = config.worker_queues[worker_id];",
        """
  unsigned int probe_next=0;
  if (mix_trace_enabled && threadIdx.x==0) {
    mix_counts[worker_id]=0;
    mix_xcd[worker_id]=get_current_xcd_id();
  }
""",
    )
    # After the input dependency wait. The end stamp follows the task's block barrier.
    marker = "#ifdef MPK_ENABLE_PROFILING\n    if (task_desc->task_type != TASK_TERMINATE) {\n      PROFILER_EVENT_START"
    before(
        marker,
        """
    unsigned long long probe_start=0;
    if (mix_trace_enabled && threadIdx.x==0)
      probe_start=__builtin_amdgcn_s_memrealtime();
""",
    )
    router_probe = """        for (int e=0;e<8;e++)
          for (int r=0;r<MPK_MAX_NUM_BATCHED_TOKENS;r++)
            if (slots[e*MPK_MAX_NUM_BATCHED_TOKENS+r]) {
              masks |= 1u << (8+e);
              if (r<valid) masks |= 1u << e;
            }"""
    if args.router_experts == 64:
        router_probe = """
        unsigned active_valid=0, active_physical=0;
        for (int e=0;e<64;e++) {
          bool real=false, physical=false;
          for (int r=0;r<MPK_MAX_NUM_BATCHED_TOKENS;r++) {
            if (slots[e*MPK_MAX_NUM_BATCHED_TOKENS+r]) {
              physical=true;
              real |= r<valid;
            }
          }
          active_valid += real;
          active_physical += physical;
        }
        masks = active_valid | (active_physical<<8);"""
    before(
        "    // Trigger event\n",
        """
    if (mix_trace_enabled && threadIdx.x==0 && task_desc->task_type!=TASK_TERMINATE) {
      const auto end=__builtin_amdgcn_s_memrealtime();
      const unsigned ix=probe_next++;
      unsigned masks=0;
      if (task_desc->task_type==TASK_MOE_TOPK_SOFTMAX_MI300) {
        const int valid=config.qo_indptr_buffer[MPK_MAX_NUM_BATCHED_REQUESTS];
        const int *slots=(const int*)task_desc->output_ptrs[1];
ROUTER_PROBE
      }
      if (ix<mix_capacity) mix_intervals[worker_id][ix]={probe_start,end,
        (uint32_t)get_task_position_index(task_ids[queue_pos]),
        (uint32_t)task_desc->task_type | (masks<<16)};
      mix_counts[worker_id]=ix+1;
    }
""",
    )
    path.write_text(source.replace("ROUTER_PROBE", router_probe))


if __name__ == "__main__":
    main()
