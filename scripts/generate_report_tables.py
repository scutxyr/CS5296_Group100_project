
from __future__ import annotations

from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
TABLE_DIR = ROOT / "results" / "tables"
TABLE_DIR.mkdir(parents=True, exist_ok=True)


def latex_escape(text: str) -> str:
    return (
        str(text)
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def main() -> None:
    load_df = pd.read_csv(ROOT / "results" / "load_sweep.csv")
    mix_df = pd.read_csv(ROOT / "results" / "mix_sensitivity.csv")

    target = load_df[load_df["arrival_rate_rps"] == 5].copy()
    target = target[
        ["policy", "throughput_rps", "avg_latency_ms", "p95_latency_ms", "avg_ttft_ms", "p95_ttft_ms", "slo_violation_rate"]
    ].round(2)

    lines = []
    lines.append(r"\begin{tabular}{lrrrrrr}")
    lines.append(r"\toprule")
    lines.append(r"Policy & Throughput & Avg Lat. & p95 Lat. & Avg TTFT & p95 TTFT & SLO Viol. \\")
    lines.append(r"\midrule")
    for _, row in target.iterrows():
        lines.append(
            f"{latex_escape(row['policy'])} & {row['throughput_rps']} & {row['avg_latency_ms']} & "
            f"{row['p95_latency_ms']} & {row['avg_ttft_ms']} & {row['p95_ttft_ms']} & {row['slo_violation_rate']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    (TABLE_DIR / "table_main_comparison.tex").write_text("\n".join(lines))

    interesting = mix_df[mix_df["policy"].isin(["fixed_128", "fixed_256", "adaptive"])].copy()
    interesting = interesting[
        ["mix_name", "policy", "throughput_rps", "p95_latency_ms", "slo_violation_rate"]
    ].round(2)

    lines = []
    lines.append(r"\begin{tabular}{llrrr}")
    lines.append(r"\toprule")
    lines.append(r"Mix & Policy & Throughput & p95 Lat. & SLO Viol. \\")
    lines.append(r"\midrule")
    for _, row in interesting.iterrows():
        lines.append(
            f"{latex_escape(row['mix_name'])} & {latex_escape(row['policy'])} & {row['throughput_rps']} & "
            f"{row['p95_latency_ms']} & {row['slo_violation_rate']} \\\\"
        )
    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")
    (TABLE_DIR / "table_mix_sensitivity.tex").write_text("\n".join(lines))

    print(f"Wrote LaTeX table fragments to {TABLE_DIR}")


if __name__ == "__main__":
    main()
