
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from llm_sched_sim.metrics import classwise_summary
from llm_sched_sim.policies import build_policy
from llm_sched_sim.simulator import SimulatorConfig, run_simulation
from llm_sched_sim.workload import WorkloadConfig, generate_trace


def run_one(arrival_rate_rps: float, policy_name: str, num_requests: int, seed: int, mix_name: str,
            max_batch_seqs: int, max_token_budget: int):
    trace = generate_trace(
        WorkloadConfig(
            arrival_rate_rps=arrival_rate_rps,
            num_requests=num_requests,
            seed=seed,
            mix_name=mix_name,
        )
    )
    metrics, finished, runtime = run_simulation(
        requests=trace,
        policy=build_policy(policy_name),
        sim_cfg=SimulatorConfig(max_batch_seqs=max_batch_seqs, max_token_budget=max_token_budget),
    )
    metrics["arrival_rate_rps"] = arrival_rate_rps
    metrics["mix_name"] = mix_name
    metrics["seed"] = seed
    metrics["max_batch_seqs"] = max_batch_seqs
    metrics["max_token_budget"] = max_token_budget
    metrics.update(runtime)
    class_rows = classwise_summary(finished)
    for row in class_rows:
        row["policy"] = policy_name
        row["arrival_rate_rps"] = arrival_rate_rps
        row["mix_name"] = mix_name
        row["seed"] = seed
    return metrics, class_rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    config_path = Path(args.config)
    cfg = json.loads(config_path.read_text())

    out_dir = ROOT / "results"
    out_dir.mkdir(exist_ok=True)

    # 1) Load sweep under balanced mix.
    load_rows = []
    load_class_rows = []
    for rate in cfg["load_sweep"]["arrival_rates_rps"]:
        for policy_name in cfg["policies"]:
            metrics, class_rows = run_one(
                arrival_rate_rps=rate,
                policy_name=policy_name,
                num_requests=cfg["num_requests"],
                seed=cfg["seed"],
                mix_name="balanced",
                max_batch_seqs=cfg["max_batch_seqs"],
                max_token_budget=cfg["max_token_budget"],
            )
            load_rows.append(metrics)
            load_class_rows.extend(class_rows)
    pd.DataFrame(load_rows).to_csv(out_dir / "load_sweep.csv", index=False)
    pd.DataFrame(load_class_rows).to_csv(out_dir / "load_sweep_classwise.csv", index=False)

    # 2) Workload mix sensitivity at a representative medium-high load.
    mix_rows = []
    mix_class_rows = []
    target_rate = cfg["mix_sensitivity"]["arrival_rate_rps"]
    for mix_name in cfg["mix_sensitivity"]["mixes"]:
        for policy_name in cfg["policies"]:
            metrics, class_rows = run_one(
                arrival_rate_rps=target_rate,
                policy_name=policy_name,
                num_requests=cfg["num_requests"],
                seed=cfg["seed"],
                mix_name=mix_name,
                max_batch_seqs=cfg["max_batch_seqs"],
                max_token_budget=cfg["max_token_budget"],
            )
            mix_rows.append(metrics)
            mix_class_rows.extend(class_rows)
    pd.DataFrame(mix_rows).to_csv(out_dir / "mix_sensitivity.csv", index=False)
    pd.DataFrame(mix_class_rows).to_csv(out_dir / "mix_sensitivity_classwise.csv", index=False)

    # 3) Adaptive scheduler trace summary across loads.
    adaptive_rows = []
    for rate in cfg["load_sweep"]["arrival_rates_rps"]:
        metrics, _class_rows = run_one(
            arrival_rate_rps=rate,
            policy_name="adaptive",
            num_requests=cfg["num_requests"],
            seed=cfg["seed"],
            mix_name="balanced",
            max_batch_seqs=cfg["max_batch_seqs"],
            max_token_budget=cfg["max_token_budget"],
        )
        adaptive_rows.append(
            {
                "arrival_rate_rps": rate,
                "avg_selected_chunk": metrics["avg_selected_chunk"],
                "hybrid_iterations": metrics["hybrid_iterations"],
                "prefill_iterations": metrics["prefill_iterations"],
                "decode_only_iterations": metrics["decode_only_iterations"],
                "throughput_rps": metrics["throughput_rps"],
                "p95_latency_ms": metrics["p95_latency_ms"],
                "p95_ttft_ms": metrics["p95_ttft_ms"],
            }
        )
    pd.DataFrame(adaptive_rows).to_csv(out_dir / "adaptive_trace_summary.csv", index=False)

    print(f"Wrote experiment outputs to: {out_dir}")


if __name__ == "__main__":
    main()
