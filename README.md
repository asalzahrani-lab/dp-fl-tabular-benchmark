# Revisiting Differentially Private Federated Learning for Tabular Data: A Matched-Accounting Benchmark of Boosting versus DP-SGD

This repository contains the analysis code, experimental configurations, privacy-accounting
parameters, result logs, and figures accompanying the paper:

> Alzahrani, A. S. (2026). Revisiting Differentially Private Federated Learning for Tabular Data: A Matched-Accounting Benchmark of Boosting Versus DP-SGD. *Electronics*, 15(16), 3597. https://doi.org/10.3390/electronics15163597

The study compares differentially private **federated gradient boosting**, a **DP-SGD
multilayer perceptron**, **DP-SGD logistic regression**, and (in the revision) a
**parallel-composition DP random forest** on tabular data, under **matched accounting**: a
single privacy-loss-distribution (PLD) accountant, cross-checked against Renyi (RDP)
accounting, calibrates every learner to identical (epsilon, delta) budgets, with symmetric
per-budget hyperparameter tuning. Benchmarks use **Diabetes 130-US-Hospitals**, **CDC BRFSS
Diabetes**, and a **synthetic mechanism task**; the analysis suite in this repository runs
end-to-end on the synthetic task with no external downloads.

---

## Repository structure

```
dp-fl-tabular-benchmark/
|-- README.md                    # This file
|-- CITATION.cff                 # Machine-readable citation metadata
|-- .zenodo.json                 # Metadata for the Zenodo archival record
|-- LICENSE                      # MIT license
|-- requirements.txt             # Python dependencies
|-- RELEASE_NOTES_v1.1.0.md      # Changelog for the archived release
|-- harness/                     # Reference benchmark harness for the real corpora
`-- revision_2026/               # Major-revision analysis suite (v1.1.0)
    |-- scripts/                 # Self-contained experiment scripts (NumPy/SciPy)
    |-- results/                 # Result logs (CSV/JSON) quoted in the revised manuscript
    `-- figures/                 # All revision figures at 300 DPI
```

---

## Requirements and setup

Tested with Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

---

## Reproducing the revision analyses

All scripts are self-contained and deterministic (fixed seeds). Run from the scripts
directory; outputs are written to the working directory. Precomputed copies of every output
are already committed under `revision_2026/results/`, so re-running is optional.

```bash
cd revision_2026/scripts

# Optimal round count T* under varying delta and sampling rate q
# (Appendix A.4, Figure A1, Table A1) - three cached stages, ~6 min total
python tstar_simulation.py 1
python tstar_simulation.py 2
python tstar_simulation.py 3

# Loss-threshold membership inference (Section 5.5, Figure 4, Table 10) - ~35 s
python mia_experiment.py

# Heterogeneity / participation / covariate-shift ablations
# (Section 5.6, Figure 5, Table 11) - ~4 min
python heterogeneity_sweep.py

# Runtime-memory-latency profiling and the DP random-forest baseline
# (Section 6.2, Table 12; Appendix B, Table B1) - ~2 min
python profiling_and_rf.py
```

Shared reference implementations of all learners - with the exact leaf-statistic,
clipping, and noise semantics of Sections 3.4-3.5 of the paper - live in
`revision_2026/scripts/dp_learners.py`. Adapter hooks for the real corpora are marked
inside each experiment script.

---

## Benchmark harness (real corpora)

`harness/` contains the reference implementation of the full benchmark
protocol of Sections 3.4-3.5 and 4.1-4.3: loaders and preprocessing for
Diabetes 130-US-Hospitals and CDC BRFSS (see `harness/data/README.md`
for the required files), frozen client partitioning (genuine by-specialty
federation for 130-US; Dirichlet for the simulated federations),
PLD-calibrated noise with an RDP cross-check, symmetric per-budget
tuning, and the Section 4.3 metric set with paired seed statistics.
One JSON configuration per table / figure lives in `harness/configs/`.

```bash
# smoke test (no downloads):
cd harness && python run_benchmark.py --config configs/synthetic_smoke.json --dataset synthetic
# main benchmark (Tables 6-7 / Figure 2), after placing the data files:
python run_benchmark.py --config configs/table6_7_main.json --dataset brfss
```

See `harness/README.md` for the complete guide.

---

## Datasets

The real-data benchmarks use two public tabular corpora, neither of which is redistributed
here: **Diabetes 130-US-Hospitals** (UCI Machine Learning Repository) and the **CDC BRFSS
Diabetes** health-indicators data. The synthetic mechanism task (15 features, 8 informative,
positive rate 0.30, Dirichlet(0.5) client partition) is generated programmatically by
`dp_learners.gen_synthetic` and requires no download.

---

## Matched privacy accounting

Both boosting and DP-SGD are calibrated with the same accountant to the same (epsilon, delta)
targets: the noise multiplier z is solved by bisection per (epsilon, q, T) configuration,
with the PLD accountant as the reference and RDP as a cross-check (the scripts here use the
`dp-accounting` implementation; the PLD-vs-RDP verification table is committed at
`revision_2026/results/pld_verification.json`). Accounting parameters - noise multipliers,
Poisson sampling rates, clipping norms, and composition settings - are set inside the
scripts and logged with every result file, so all reported guarantees are auditable.

---

## How to cite

Please cite the published article and the archived software record when using this repository.
A machine-readable citation is provided in [`CITATION.cff`](CITATION.cff).

Published article: Alzahrani, A. S. (2026). Revisiting Differentially Private Federated Learning for Tabular Data: A Matched-Accounting Benchmark of Boosting Versus DP-SGD. *Electronics*, 15(16), 3597. https://doi.org/10.3390/electronics15163597

Software archive referenced in the article: https://doi.org/10.5281/zenodo.21711522

For the current repository software version (v1.2.0), use:

```bibtex
@software{dp_fl_tabular_benchmark,
  author  = {Alzahrani, Ahmed},
  title   = {Revisiting Differentially Private Federated Learning for Tabular Data:
             A Matched-Accounting Benchmark of Boosting versus DP-SGD},
  year    = {2026},
  version = {1.2.0}
}
```

---

## License

Released under the **MIT License** - see [`LICENSE`](LICENSE).

## Contact

Ahmed Alzahrani - Faculty of Computing and Information Technology (FCIT),
King Abdulaziz University, Jeddah, Saudi Arabia.
ORCID: [0000-0003-3261-4413](https://orcid.org/0000-0003-3261-4413)
