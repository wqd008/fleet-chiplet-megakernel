"""Paged single-request input, KV metadata and greedy decoding shared by the Fleet demos."""

import torch

import mirage as mi


class SingleRequestDecoder:
    def __init__(self, capacity, page_size, chunk_size, trace=None):
        if min(capacity, page_size, chunk_size) < 1:
            raise ValueError("capacity, page size and chunk size must be positive")
        self.trace = trace
        self.capacity, self.page_size = capacity, page_size
        self.num_pages = (capacity + page_size - 1) // page_size
        self.chunk_size = chunk_size
        device = torch.device("cuda")

        def ints(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=device)

        def longs(*shape):
            return torch.zeros(shape, dtype=torch.int64, device=device)

        self.meta = meta = {
            "step": ints(1),
            "tokens": longs(1, capacity),
            "input_tokens": longs(chunk_size, 1),
            "output_tokens": longs(chunk_size, 1),
            "num_new_tokens": ints(1),
            "prompt_lengths": ints(1),
            "qo_indptr_buffer": torch.tensor([0, 1], dtype=torch.int32, device=device),
            "paged_kv_indptr_buffer": ints(2),
            "paged_kv_indices_buffer": torch.arange(
                self.num_pages, dtype=torch.int32, device=device
            ),
            "paged_kv_last_page_len_buffer": ints(1),
        }
        workers, schedulers = mi.get_configurations_from_gpu(0)
        self.mpk = mi.PersistentKernel(
            mode="online_notoken",
            world_size=1,
            mpi_rank=0,
            num_workers=workers,
            num_local_schedulers=schedulers,
            num_remote_schedulers=0,
            max_seq_length=capacity,
            max_num_batched_requests=1,
            max_num_batched_tokens=chunk_size,
            max_num_pages=self.num_pages,
            page_size=page_size,
            meta_tensors=meta,
            profiler_tensor=None,
            trace_name="",
            spec_decode_config=None,
            use_cutlass_kernel=False,
            round_bf16_intermediates=True,
        )

    def generate(
        self, prompt, steps, eos, *, collect_logits=True, observer=None, forced=None
    ):
        if not prompt or steps < 1 or len(prompt) + steps > self.capacity:
            raise ValueError("invalid prompt or generation length for this graph")
        if forced is not None and len(forced) != steps:
            raise ValueError("one reference token per prediction is required")
        generated, trace = [], []
        position = 0
        prompt_ids = torch.tensor(prompt, dtype=torch.int64, device="cuda")
        while len(generated) < steps:
            if position < len(prompt):
                count = min(self.chunk_size, len(prompt) - position)
                self.meta["input_tokens"][:count, 0].copy_(
                    prompt_ids[position : position + count]
                )
            else:
                count = 1
                self.meta["input_tokens"][0, 0] = (
                    generated[-1] if forced is None else forced[len(generated) - 1]
                )
            position += count
            page, offset = divmod(position - 1, self.page_size)
            self.meta["qo_indptr_buffer"][1] = count
            self.meta["paged_kv_indptr_buffer"][1] = page + 1
            self.meta["paged_kv_last_page_len_buffer"].fill_(offset + 1)
            if observer is not None:
                observer.before(position, count)
            self.mpk()
            if observer is not None:
                observer.after(position, count)
            if self.trace is not None:
                self.trace.capture(count, self.logits)
            if position >= len(prompt):
                token = self.meta["output_tokens"][count - 1, 0].item()
                generated.append(token)
                if collect_logits:
                    trace.append(self.logits[count - 1].cpu())
                if forced is None and token == eos:
                    break
        return generated, torch.stack(trace) if collect_logits else None
