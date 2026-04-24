
from __future__ import annotations

from dataclasses import dataclass
from typing import List

from .workload import Request


@dataclass
class PolicyDecision:
    decode_batch: List[Request]
    prefill_request: Request | None
    prefill_tokens: int


class BasePolicy:
    name: str = "base"

    def decide(
        self,
        now_ms: float,
        decode_ready: List[Request],
        prefill_ready: List[Request],
        max_batch_seqs: int,
        max_token_budget: int,
    ) -> PolicyDecision:
        raise NotImplementedError


class FullPrefillPolicy(BasePolicy):
    name = "full_prefill"

    def decide(self, now_ms, decode_ready, prefill_ready, max_batch_seqs, max_token_budget):
        decode_batch = sorted(decode_ready, key=lambda r: r.arrival_ms)[:max_batch_seqs]
        prefill_request = None
        prefill_tokens = 0
        if prefill_ready and len(decode_batch) < max_batch_seqs:
            prefill_request = min(prefill_ready, key=lambda r: r.arrival_ms)
            prefill_tokens = min(prefill_request.prefill_remaining, max_token_budget)
        return PolicyDecision(decode_batch, prefill_request, prefill_tokens)


class FixedChunkPolicy(BasePolicy):
    def __init__(self, chunk_size: int) -> None:
        self.chunk_size = chunk_size
        self.name = f"fixed_{chunk_size}"

    def decide(self, now_ms, decode_ready, prefill_ready, max_batch_seqs, max_token_budget):
        decode_batch = sorted(decode_ready, key=lambda r: r.arrival_ms)[:max_batch_seqs]
        prefill_request = None
        prefill_tokens = 0
        if prefill_ready and len(decode_batch) < max_batch_seqs:
            prefill_request = min(prefill_ready, key=lambda r: r.arrival_ms)
            prefill_tokens = min(prefill_request.prefill_remaining, self.chunk_size, max_token_budget)
        return PolicyDecision(decode_batch, prefill_request, prefill_tokens)


class AdaptiveChunkPolicy(BasePolicy):
    name = "adaptive"

    def decide(self, now_ms, decode_ready, prefill_ready, max_batch_seqs, max_token_budget):
        decode_batch = sorted(decode_ready, key=lambda r: r.arrival_ms)[:max_batch_seqs]
        prefill_request = None
        prefill_tokens = 0

        if prefill_ready and len(decode_batch) < max_batch_seqs:
            prefill_request = min(prefill_ready, key=lambda r: r.arrival_ms)
            decode_backlog = len(decode_ready)
            prefill_queue = len(prefill_ready)

            if decode_backlog >= 24:
                target_chunk = 64
            elif decode_backlog >= 18:
                target_chunk = 96
            elif decode_backlog >= 10:
                target_chunk = 160
            elif decode_backlog >= 4:
                target_chunk = 256
            else:
                target_chunk = 384

            # If prefills are backing up but decode pressure is still moderate,
            # enlarge the chunk to recover throughput.
            if prefill_queue > 18 and decode_backlog < 8:
                target_chunk = min(512, target_chunk + 128)

            prefill_tokens = min(prefill_request.prefill_remaining, target_chunk, max_token_budget)

        return PolicyDecision(decode_batch, prefill_request, prefill_tokens)


def build_policy(name: str) -> BasePolicy:
    if name == "full_prefill":
        return FullPrefillPolicy()
    if name == "adaptive":
        return AdaptiveChunkPolicy()
    if name.startswith("fixed_"):
        return FixedChunkPolicy(int(name.split("_", 1)[1]))
    raise ValueError(f"Unknown policy: {name}")
