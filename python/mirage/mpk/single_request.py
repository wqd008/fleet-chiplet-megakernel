"""Paged input, per-request KV metadata and greedy decoding shared by the Fleet demos."""

from itertools import accumulate

import torch

import mirage as mi


class PagedDecoder:
    def __init__(self, capacity, page_size, chunk_size, trace=None, *, batch_size=1):
        if min(capacity, page_size, batch_size) < 1 or chunk_size < batch_size:
            raise ValueError("positive dimensions and at least one token row per request required")
        self.trace = trace
        self.capacity, self.page_size = capacity, page_size
        self.batch_size = batch_size
        self.pages_per_request = (capacity + page_size - 1) // page_size
        self.num_pages = self.pages_per_request * batch_size
        self.chunk_size = chunk_size
        device = torch.device("cuda")

        def ints(*shape):
            return torch.zeros(shape, dtype=torch.int32, device=device)

        def longs(*shape):
            return torch.zeros(shape, dtype=torch.int64, device=device)

        self.meta = meta = {
            "step": ints(batch_size),
            "tokens": longs(batch_size, capacity),
            "input_tokens": longs(chunk_size, 1),
            "output_tokens": longs(chunk_size, 1),
            "num_new_tokens": ints(batch_size),
            "prompt_lengths": ints(batch_size),
            "qo_indptr_buffer": torch.arange(batch_size + 1, dtype=torch.int32, device=device),
            "paged_kv_indptr_buffer": ints(batch_size + 1),
            "paged_kv_indices_buffer": torch.arange(
                self.num_pages, dtype=torch.int32, device=device
            ),
            "paged_kv_last_page_len_buffer": ints(batch_size),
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
            max_num_batched_requests=batch_size,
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
        if self.batch_size != 1:
            raise ValueError("use generate_batch for a multi-request graph")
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

    def generate_batch(self, prompts, steps, *, forced=None, collect_logits=True, observer=None):
        """Generate a fixed number of tokens per request with disjoint paged KV caches.

        Pack prompt prefixes into the graph's row budget. The last prompt token of
        every request is consumed together, so each decode launch advances all requests.
        Logits, when requested, are returned in [step, request, vocabulary] order.
        """
        batch = self.batch_size
        if len(prompts) != batch or steps < 1 or any(
            not p or len(p) + steps > self.capacity for p in prompts
        ):
            raise ValueError("invalid batch or context length")
        if forced is not None and (len(forced) != batch or any(len(row) != steps for row in forced)):
            raise ValueError("one forced token per request and prediction is required")
        positions = [0] * batch
        generated, scores = [], []
        meta = self.meta

        def launch(counts, tokens, phase):
            rows = sum(counts)
            if len(tokens) != rows or rows > self.chunk_size or rows == 0:
                raise ValueError("invalid number of packed query rows")
            page_counts = []
            page_ids = []
            tails = []
            for i, count in enumerate(counts):
                positions[i] += count
                pages = (positions[i] + self.page_size - 1) // self.page_size
                page_counts.append(pages)
                base = i * self.pages_per_request
                page_ids.extend(range(base, base + pages))
                tails.append((positions[i] - 1) % self.page_size + 1 if pages else 0)

            def copy(dst, data):
                dst.copy_(torch.as_tensor(data, dtype=dst.dtype), non_blocking=True)

            copy(meta["input_tokens"][:rows, 0], tokens)
            if rows < self.chunk_size:
                meta["input_tokens"][rows:, 0].zero_()
            copy(meta["qo_indptr_buffer"], list(accumulate(counts, initial=0)))
            copy(meta["paged_kv_indptr_buffer"], list(accumulate(page_counts, initial=0)))
            copy(meta["paged_kv_indices_buffer"][:len(page_ids)], page_ids)
            copy(meta["paged_kv_last_page_len_buffer"], tails)
            if observer is not None:
                observer.before(phase, rows)
            self.mpk()
            if observer is not None:
                observer.after(phase, rows)

        remaining = [len(p) - 1 for p in prompts]
        while any(remaining):
            budget = self.chunk_size
            counts, tokens = [], []
            for i, left in enumerate(remaining):
                count = min(budget, left)
                counts.append(count)
                start = positions[i]
                tokens.extend(prompts[i][start:start + count])
                remaining[i] -= count
                budget -= count
            launch(counts, tokens, "prefill")
        tokens = [p[-1] for p in prompts]
        for step in range(steps):
            launch([1] * batch, tokens, "decode" if step else "prefill")
            predicted = meta["output_tokens"][:batch, 0].tolist()
            generated.append(predicted)
            if collect_logits:
                scores.append(self.logits[:batch].cpu())
            tokens = predicted if forced is None else [row[step] for row in forced]
        return list(map(list, zip(*generated))), torch.stack(scores) if collect_logits else None


# Compatibility for existing single-request graphs and the DiT runtime.
SingleRequestDecoder = PagedDecoder
