PYTHON=python

all:
	$(PYTHON) scripts/run_experiments.py --config configs/default_experiments.json
	$(PYTHON) scripts/plot_results.py
	$(PYTHON) scripts/generate_report_tables.py

clean:
	rm -f results/*.csv
	rm -f results/figures/*.png
	rm -f results/tables/*.tex
