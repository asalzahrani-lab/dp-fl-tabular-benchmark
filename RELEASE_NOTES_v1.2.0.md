# v1.2.0 - Reference benchmark harness

**Added**
- `harness/`: reference implementation of the full benchmark protocol
  (Sections 3.4-3.5, 4.1-4.3) - loaders and documented preprocessing for
  Diabetes 130-US-Hospitals and CDC BRFSS, frozen client partitioning
  (by-specialty and Dirichlet), PLD-calibrated noise with RDP cross-check,
  symmetric per-budget tuning (`selected` and `tune` modes), the full
  Section 4.3 metric set with paired seed statistics, per-table JSON
  configurations, and figure regeneration.

**Changed**
- Script headers reference paper sections; internal working notes removed;
  Figures 1-3 refreshed at 300 DPI with complete labels.
