
from __future__ import annotations

from collections import defaultdict
from typing import Dict, List

import numpy as np

from .workload import Request


def summarize_requests(requests: List[Request]) -> Dict[str, float]:
    arrivals = [r.arrival_ms for r in requests]
    finishes = [r.finish_ms for r in requests]
    latencies = [r.finish_ms - r.arrival_ms for r in requests]
    ttfts = [r.ttft_ms for r in requests]

    makespan_ms = max(finishes) - min(arrivals)
    throughput_rps = len(requests) / (makespan_ms / 1000.0)

    metrics = {
        "num_requests": len(requests),
        "throughput_rps": throughput_rps,
        "avg_latency_ms": float(np.mean(latencies)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "avg_ttft_ms": float(np.mean(ttfts)),
        "p95_ttft_ms": float(np.percentile(ttfts, 95)),
        "p99_ttft_ms": float(np.percentile(ttfts, 99)),
        "slo_violation_rate": float(np.mean([(r.finish_ms - r.arrival_ms) > r.total_slo_ms for r in requests])),
        "ttft_slo_violation_rate": float(np.mean([r.ttft_ms > r.ttft_slo_ms for r in requests])),
        "makespan_ms": float(makespan_ms),
        "avg_prompt_len": float(np.mean([r.prompt_len for r in requests])),
        "avg_output_len": float(np.mean([r.output_len for r in requests])),
    }
    return metrics


def classwise_summary(requests: List[Request]) -> List[Dict[str, float]]:
    groups: Dict[str, List[Request]] = defaultdict(list)
    for req in requests:
        groups[req.klass].append(req)

    rows: List[Dict[str, float]] = []
    for klass, reqs in groups.items():
        latencies = [r.finish_ms - r.arrival_ms for r in reqs]
        ttfts = [r.ttft_ms for r in reqs]
        rows.append(
            {
                "class": klass,
                "count": len(reqs),
                "avg_latency_ms": float(np.mean(latencies)),
                "p95_latency_ms": float(np.percentile(latencies, 95)),
                "avg_ttft_ms": float(np.mean(ttfts)),
                "slo_violation_rate": float(np.mean([(r.finish_ms - r.arrival_ms) > r.total_slo_ms for r in reqs])),
            }
        )
    return sorted(rows, key=lambda x: x["class"])
