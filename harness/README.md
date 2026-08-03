# Benchmark harness

Reference implementation of the paper's benchmark protocol
(Sections 3.4-3.5 and 4.1-4.3): data loading and preprocessing for the
two real corpora, frozen client partitioning, PLD-calibrated noise
(RDP cross-check available), symmetric per-budget tuning, and the full
metric set (AUC, AUPRC, Brier, sensitivity/specificity at the
prevalence threshold) with paired statistics.

```
harness/
|-- accounting.py      # PLD calibration by bisection (+ RDP cross-check), cached
|-- partitions.py      # by-specialty (130-US) and Dirichlet (simulated) partitions
|-- evaluate.py        # Section 4.3 metrics and paired seed statistics
|-- run_benchmark.py   # config-driven runner (per-seed split, train, log CSV)
|-- plots.py           # regenerate Figures 2 and 3 from result CSVs
|-- configs/           # one configuration per table / figure
`-- data/              # loaders + download instructions (README.md)
```

## Quick start

```bash
pip install -r ../requirements.txt pandas
# smoke test on the synthetic task (no downloads):
python run_benchmark.py --config configs/synthetic_smoke.json --dataset synthetic
# main benchmark (Tables 6-7 / Figure 2), after placing the data files:
python run_benchmark.py --config configs/table6_7_main.json --dataset brfss
python run_benchmark.py --config configs/table6_7_main.json --dataset diabetes130
python run_benchmark.py --config configs/table6_7_main.json --dataset synthetic
python plots.py --figure 2 --results results_main_diabetes130.csv \
    results_main_brfss.csv results_main_synthetic.csv
```

Modes: `selected` uses the recorded Table-5 configurations (including the
per-budget boosting round counts); `tune` re-runs the per-budget
round-count selection on a validation split (Section 4.2). The
round-sweep of Figure 3 is driven by `configs/figure3_round_sweep.json`
by overriding the boosting `T_selected` / DP-SGD `steps` per run.

Notes: partition rules are frozen across seeds (`partitions.PARTITION_SEED`);
under full participation with secure aggregation the per-round statistics
are partition-invariant (Remark 1 of the paper), so simulated-partition
choices do not affect the main results. The one-hot dimensionality of
130-US depends on the category-frequency floor `min_cat_frac`
(default 0.01, chosen to give d ~= 101 as in Table 4).
