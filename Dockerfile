FROM python:3.11-slim

WORKDIR /workspace
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["bash", "-lc", "python scripts/run_experiments.py --config configs/default_experiments.json && python scripts/plot_results.py && python scripts/generate_report_tables.py && echo 'Done. Results are in results/.'"]
