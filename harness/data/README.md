# Data files

The real-corpora benchmarks read two public files placed in this folder
(neither is redistributed here):

**1. Diabetes 130-US-Hospitals** — `diabetic_data.csv`
UCI Machine Learning Repository, dataset id 296
("Diabetes 130-US hospitals for years 1999-2008").
Download the archive from the UCI page and extract `diabetic_data.csv`.

**2. CDC BRFSS Diabetes** — `diabetes_012_health_indicators_BRFSS2015.csv`
The 2015 BRFSS diabetes health-indicators extract with the three-level
label (21 features + `Diabetes_012`), available from the CDC BRFSS
distribution and common mirrors of the health-indicators extract.

Expected after loading (printed by the loaders):
130-US ~ 69,974 rows, prevalence 0.090; BRFSS subsample 60,000 rows,
prevalence 0.157 — matching Table 4 of the paper.
