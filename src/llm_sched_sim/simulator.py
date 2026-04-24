
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

from .metrics import summarize_requests
from .policies import BasePolicy
from .workload import Request


@dataclass
class SimulatorConfig:
    max_batch_seqs: int = 32
    max_token_budget: int = 2048


def _iteration_duration_ms(prefill_tokens: int, decode_contexts: List[int]) -> float:
    """
    Abstract iteration cost model.

    - Larger prefill chunks take longer because prefill work scales with prompt tokens.
    - Decode cost scales with the number of decode requests and current context lengths.
    - In a hybrid batch, decode work partially piggybacks on the prefill-dominated iteration.
    """
    base_ms = 0.45
    prefill_component = 0.082 * prefill_tokens

    if decode_contexts:
        avg_context = sum(decode_contexts) / len(decode_contexts)
        decode_component = len(decode_contexts) * (0.55 + 0.0016 * avg_context)
    else:
        decode_component = 0.0

    if prefill_tokens > 0 and decode_contexts:
        decode_component *= 0.35

    return base_ms + max(prefill_component, decode_component)


def run_simulation(
    requests: List[Request],
    policy: BasePolicy,
    sim_cfg: SimulatorConfig,
) -> Tuple[Dict[str, float], List[Request], Dict[str, float]]:
    """
    Run the scheduling loop and return:
    - summary metrics
    - completed requests with timing information
    - runtime counters that help explain the behavior of the policy
    """
    # Requests arrive in sorted order by construction.
    now_ms = 0.0
    arrival_idx = 0
    total = len(requests)

    ready: List[Request] = []
    finished: List[Request] = []

    runtime = {
        "iterations": 0,
        "prefill_iterations": 0,
        "decode_only_iterations": 0,
        "hybrid_iterations": 0,
        "avg_selected_chunk": 0.0,
    }
    chosen_chunks: List[int] = []

    while len(finished) < total:
        while arrival_idx < total and requests[arrival_idx].arrival_ms <= now_ms + 1e-9:
            ready.append(requests[arrival_idx])
            arrival_idx += 1

        if not ready:
            now_ms = requests[arrival_idx].arrival_ms
            continue

        decode_ready = [r for r in ready if r.prefill_remaining == 0 and r.decode_remaining > 0]
        prefill_ready = [r for r in ready if r.prefill_remaining > 0]

        decision = policy.decide(
            now_ms=now_ms,
            decode_ready=decode_ready,
            prefill_ready=prefill_ready,
            max_batch_seqs=sim_cfg.max_batch_seqs,
            max_token_budget=sim_cfg.max_token_budget,
        )

        if not decision.decode_batch and decision.prefill_tokens == 0:
            if arrival_idx < total:
                now_ms = requests[arrival_idx].arrival_ms
                continue
            raise RuntimeError("Scheduler made no progress at end of simulation.")

        runtime["iterations"] += 1
        if decision.prefill_tokens > 0:
            runtime["prefill_iterations"] += 1
            chosen_chunks.append(decision.prefill_tokens)
        if decision.decode_batch and decision.prefill_tokens > 0:
            runtime["hybrid_iterations"] += 1
        elif decision.decode_batch:
            runtime["decode_only_iterations"] += 1

        decode_contexts = [r.active_context_len for r in decision.decode_batch]
        duration_ms = _iteration_duration_ms(decision.prefill_tokens, decode_contexts)
        end_ms = now_ms + duration_ms

        if decision.prefill_request is not None:
            req = decision.prefill_request
            req.prefill_remaining -= decision.prefill_tokens
            req.processed_prompt += decision.prefill_tokens
            if req.prefill_remaining == 0 and req.ttft_ms is None:
                req.ttft_ms = end_ms - req.arrival_ms

        for req in decision.decode_batch:
            req.decode_remaining -= 1
            req.generated_tokens += 1
            if req.decode_remaining == 0:
                req.finish_ms = end_ms

        still_ready: List[Request] = []
        for req in ready:
            if req.complete:
                finished.append(req)
            else:
                still_ready.append(req)
        ready = still_ready
        now_ms = end_ms

    if chosen_chunks:
        runtime["avg_selected_chunk"] = sum(chosen_chunks) / len(chosen_chunks)

    metrics = summarize_requests(finished)
    metrics["policy"] = policy.name
    return metrics, finished, runtime
