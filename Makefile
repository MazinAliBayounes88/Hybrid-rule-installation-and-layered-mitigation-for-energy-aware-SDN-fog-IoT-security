# Usage:  make help
PY ?= python3
.PHONY: help verify reanalyze test tables figures mininet-analyze mininet-unit all-checks
help:
	@echo "make verify           check every shipped file against MANIFEST.sha256"
	@echo "make reanalyze        re-run the statistics from the shipped per-seed CSVs and compare with the shipped tables"
	@echo "make test             golden-engine, baseline and Sobol tests (about 10 s)"
	@echo "make mininet-unit     unit test of the Mininet code's pure-Python part (no root, no Mininet needed)"
	@echo "make tables           rebuild paper/tables/*.tex from results/"
	@echo "make figures          rebuild paper/figures/F*.png from results/"
	@echo "make mininet-analyze  re-analyse results/mininet/runs and compare with the simulator"
	@echo "make all-checks       verify + reanalyze + mininet-unit + tables"
verify:
	$(PY) code/reanalyze.py --verify
reanalyze:
	$(PY) code/reanalyze.py
test:
	$(PY) tests/run_tests.py
mininet-unit:
	$(PY) tests/test_mininet_unit.py
tables:
	$(PY) paper/make_tables.py
figures:
	$(PY) paper/make_figures.py
mininet-analyze:
	$(PY) code/p2_mininet.py analyze --out results/mininet --sim results/FULL_data-full
all-checks: verify reanalyze mininet-unit tables
