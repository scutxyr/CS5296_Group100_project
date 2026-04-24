#!/usr/bin/env bash
set -euo pipefail
python scripts/run_experiments.py --config configs/default_experiments.json
python scripts/plot_results.py
python scripts/generate_report_tables.py
echo "All outputs generated under results/"
