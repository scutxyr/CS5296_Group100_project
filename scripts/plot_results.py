
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "figures"
OUT.mkdir(parents=True, exist_ok=True)


def save_plot(fig, filename: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / filename, dpi=220, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    load_df = pd.read_csv(ROOT / "results" / "load_sweep.csv")
    mix_df = pd.read_csv(ROOT / "results" / "mix_sensitivity.csv")
    adaptive_df = pd.read_csv(ROOT / "results" / "adaptive_trace_summary.csv")

    # Figure 1: throughput vs arrival rate
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for policy, group in load_df.groupby("policy"):
        group = group.sort_values("arrival_rate_rps")
        ax.plot(group["arrival_rate_rps"], group["throughput_rps"], marker="o", label=policy)
    ax.set_xlabel("Arrival rate (requests/s)")
    ax.set_ylabel("Achieved throughput (requests/s)")
    ax.set_title("Throughput under increasing load")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_plot(fig, "throughput_vs_load.png")

    # Figure 2: p95 latency vs arrival rate
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for policy, group in load_df.groupby("policy"):
        group = group.sort_values("arrival_rate_rps")
        ax.plot(group["arrival_rate_rps"], group["p95_latency_ms"], marker="o", label=policy)
    ax.set_xlabel("Arrival rate (requests/s)")
    ax.set_ylabel("p95 end-to-end latency (ms)")
    ax.set_title("Tail latency under increasing load")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_plot(fig, "p95_latency_vs_load.png")

    # Figure 3: p95 TTFT vs arrival rate
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    for policy, group in load_df.groupby("policy"):
        group = group.sort_values("arrival_rate_rps")
        ax.plot(group["arrival_rate_rps"], group["p95_ttft_ms"], marker="o", label=policy)
    ax.set_xlabel("Arrival rate (requests/s)")
    ax.set_ylabel("p95 TTFT (ms)")
    ax.set_title("First-token delay under increasing load")
    ax.grid(True, alpha=0.3)
    ax.legend()
    save_plot(fig, "p95_ttft_vs_load.png")

    # Figure 4: SLO violation under balanced mix at target load
    balanced = mix_df[mix_df["mix_name"] == "balanced"].copy().sort_values("policy")
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(balanced["policy"], balanced["slo_violation_rate"])
    ax.set_xlabel("Policy")
    ax.set_ylabel("SLO violation rate")
    ax.set_title("SLO violation rate at the reference load")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", alpha=0.3)
    save_plot(fig, "slo_violation_balanced.png")

    # Figure 5: workload sensitivity heatmap-like grouped bars
    interesting = mix_df[mix_df["policy"].isin(["fixed_128", "fixed_256", "adaptive"])].copy()
    fig, ax = plt.subplots(figsize=(8.2, 4.6))
    pivot = interesting.pivot(index="mix_name", columns="policy", values="p95_latency_ms")
    pivot.plot(kind="bar", ax=ax)
    ax.set_xlabel("Workload mix")
    ax.set_ylabel("p95 latency (ms)")
    ax.set_title("Policy sensitivity to workload composition")
    ax.grid(True, axis="y", alpha=0.3)
    ax.tick_params(axis="x", rotation=0)
    save_plot(fig, "mix_sensitivity_p95_latency.png")

    # Figure 6: adaptive chunk trend
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    adaptive_df = adaptive_df.sort_values("arrival_rate_rps")
    ax.plot(adaptive_df["arrival_rate_rps"], adaptive_df["avg_selected_chunk"], marker="o")
    ax.set_xlabel("Arrival rate (requests/s)")
    ax.set_ylabel("Average selected chunk size")
    ax.set_title("Adaptive scheduler chooses smaller chunks under heavier decode pressure")
    ax.grid(True, alpha=0.3)
    save_plot(fig, "adaptive_chunk_trend.png")

    print(f"Saved figures to {OUT}")


if __name__ == "__main__":
    main()
