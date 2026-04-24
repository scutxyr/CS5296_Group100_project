
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Dict, List


@dataclass
class Request:
    """One LLM serving request in the simulator."""
    rid: int
    arrival_ms: float
    prompt_len: int
    output_len: int
    klass: str
    total_slo_ms: float
    ttft_slo_ms: float

    prefill_remaining: int = field(init=False)
    decode_remaining: int = field(init=False)
    processed_prompt: int = 0
    generated_tokens: int = 0
    ttft_ms: float | None = None
    finish_ms: float | None = None

    def __post_init__(self) -> None:
        self.prefill_remaining = self.prompt_len
        self.decode_remaining = self.output_len

    @property
    def active_context_len(self) -> int:
        """Approximate context length currently occupying KV cache."""
        return self.prompt_len + self.generated_tokens

    @property
    def complete(self) -> bool:
        return self.finish_ms is not None


@dataclass
class WorkloadConfig:
    arrival_rate_rps: float
    num_requests: int
    seed: int
    mix_name: str = "balanced"

    # Per-class weights for synthetic traces.
    # The names are used in report plots and class-wise summaries.
    mix_weights: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.mix_weights:
            if self.mix_name == "balanced":
                self.mix_weights = {
                    "interactive": 0.45,
                    "medium": 0.25,
                    "long_context": 0.15,
                    "long_generation": 0.15,
                }
            elif self.mix_name == "context_heavy":
                self.mix_weights = {
                    "interactive": 0.25,
                    "medium": 0.20,
                    "long_context": 0.40,
                    "long_generation": 0.15,
                }
            elif self.mix_name == "generation_heavy":
                self.mix_weights = {
                    "interactive": 0.25,
                    "medium": 0.20,
                    "long_context": 0.10,
                    "long_generation": 0.45,
                }
            else:
                raise ValueError(f"Unknown mix_name: {self.mix_name}")


def _sample_class(rng: random.Random, weights: Dict[str, float]) -> str:
    x = rng.random()
    cumulative = 0.0
    for klass, weight in weights.items():
        cumulative += weight
        if x <= cumulative:
            return klass
    return list(weights.keys())[-1]


def _sample_lengths(klass: str, rng: random.Random) -> tuple[int, int, float, float]:
    """
    Return prompt length, output length, total latency SLO, TTFT SLO.
    The distributions are synthetic but chosen to reflect typical serving heterogeneity.
    """
    if klass == "interactive":
        prompt = int(rng.lognormvariate(math.log(128), 0.45))
        output = int(rng.lognormvariate(math.log(48), 0.35))
        prompt = max(16, min(prompt, 256))
        output = max(8, min(output, 96))
        return prompt, output, 1400.0, 350.0

    if klass == "medium":
        prompt = int(rng.lognormvariate(math.log(768), 0.40))
        output = int(rng.lognormvariate(math.log(128), 0.40))
        prompt = max(256, min(prompt, 1536))
        output = max(32, min(output, 256))
        return prompt, output, 3800.0, 900.0

    if klass == "long_context":
        prompt = int(rng.lognormvariate(math.log(3072), 0.25))
        output = int(rng.lognormvariate(math.log(128), 0.35))
        prompt = max(1536, min(prompt, 4096))
        output = max(48, min(output, 256))
        return prompt, output, 7000.0, 1800.0

    if klass == "long_generation":
        prompt = int(rng.lognormvariate(math.log(256), 0.35))
        output = int(rng.lognormvariate(math.log(768), 0.25))
        prompt = max(64, min(prompt, 512))
        output = max(256, min(output, 1024))
        return prompt, output, 12000.0, 700.0

    raise ValueError(f"Unknown class: {klass}")


def generate_trace(cfg: WorkloadConfig) -> List[Request]:
    """Generate a request trace using a Poisson arrival process."""
    rng = random.Random(cfg.seed)
    requests: List[Request] = []
    current_ms = 0.0
    for rid in range(cfg.num_requests):
        # Arrival rate is given in req/s, convert to per-ms.
        current_ms += rng.expovariate(cfg.arrival_rate_rps / 1000.0)
        klass = _sample_class(rng, cfg.mix_weights)
        prompt_len, output_len, total_slo_ms, ttft_slo_ms = _sample_lengths(klass, rng)
        requests.append(
            Request(
                rid=rid,
                arrival_ms=current_ms,
                prompt_len=prompt_len,
                output_len=output_len,
                klass=klass,
                total_slo_ms=total_slo_ms,
                ttft_slo_ms=ttft_slo_ms,
            )
        )
    return requests
