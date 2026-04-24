# Adaptive Scheduling for Cloud-based LLM Inference Serving

This repository contains a **reproducible simulation artifact** for the CS5296 project
"Adaptive Scheduling for Cloud-based LLM Inference Serving".

## What is implemented

The artifact models a simplified cloud LLM serving system with:

- heterogeneous request arrivals
- distinct **prefill** and **decode** phases
- iteration-level scheduling
- hybrid batches that can mix one prefill chunk with many decode requests
- configurable token budget and maximum concurrent sequence slots
- multiple scheduling policies:
  - `full_prefill`: no chunking; each admitted prefill runs as one large chunk
  - `fixed_128`: fixed chunk size 128
  - `fixed_256`: fixed chunk size 256
  - `fixed_512`: fixed chunk size 512
  - `adaptive`: dynamic chunk sizing based on decode backlog and prefill queue length

## Repository layout

- `src/llm_sched_sim/`
  - `workload.py`: synthetic workload generation
  - `policies.py`: scheduling policies
  - `simulator.py`: core simulator
  - `metrics.py`: metric calculation helpers
- `scripts/`
  - `run_experiments.py`: runs all experiments and writes CSV outputs
  - `plot_results.py`: generates all figures from CSV outputs
  - `generate_report_tables.py`: exports LaTeX table fragments
- `configs/`
  - `default_experiments.json`: experiment settings
- `results/`
  - generated CSV files, figures, and table fragments

## Environment

Python 3.10+ is recommended.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Quick start

Run the full experiment suite:

```bash
python scripts/run_experiments.py --config configs/default_experiments.json
python scripts/plot_results.py
python scripts/generate_report_tables.py
```

After running, check:

- `results/load_sweep.csv`
- `results/mix_sensitivity.csv`
- `results/adaptive_trace_summary.csv`
- `results/figures/*.png`
- `results/tables/*.tex`

## Reproducibility

All experiments use fixed random seeds defined in the JSON config.
Running the above commands again should reproduce the same CSV outputs and plots.

## Docker

A simple Dockerfile is provided:

```bash
docker build -t llm-scheduler .
docker run --rm -v $(pwd):/workspace llm-scheduler
```

The container runs the experiment pipeline automatically.

## Notes on the model

This project uses a simulation-based evaluation instead of integrating with a production serving system such as vLLM or Sarathi-Serve. The cost model is abstract and is intended to capture relative scheduling trends rather than exact GPU-level performance.
