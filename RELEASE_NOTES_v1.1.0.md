# v1.1.0 - Major-revision analysis suite

Companion release for the *Electronics* major revision of manuscript electronics-4432478.

**Added**
- `revision_2026/scripts/`: T* theory simulation (Appendix A.4), membership-inference experiment (Sec. 5.5), heterogeneity / participation / covariate-shift ablations (Sec. 5.6), runtime-memory-latency profiling and DP random-forest baseline (Sec. 6.2, Appendix B), shared DP learner implementations.
- `revision_2026/results/`: all result logs (CSV/JSON) quoted in the revised manuscript, including the PLD-vs-RDP verification table.
- `revision_2026/figures/`: all revision figures at 300 DPI, including the rebuilt Figures 1-3.
- `requirements.txt`; updated `.zenodo.json` (v1.1.0) and README.

All experiments run on a single CPU core; see the README table for runtimes.
