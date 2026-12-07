# Online Data Appendix

This directory contains the complete per-pair and per-seed empirical tables accompanying *"When Can an Auditor Certify Replay-Based Failure Attribution? Partial Identification and Own-History Replay for Stochastic Agents"* (submitted to JMLR). Every CSV file is regenerated deterministically from `../results/` by running:

```bash
python scripts/build_online_appendix.py
```

The matching LaTeX table fragments (`tabF_outcomes.tex`, `tabF_pooled.tex`, `tabF_l3.tex`, `tabF_dev.tex`) are generated into `../tables/` by `python scripts/build_tables.py` and `python scripts/build_l3_table.py`.

## Contents

| File | Rows | Description |
|---|---:|---|
| `table_S1_exact_outcomes_24pairs.csv` | 24 | Exact-kernel audit outcomes (`A > B`, `B > A`, locked-witness reversal, unresolved) for all 24 model–task–pair combinations (M1 kernels, temperature 1.0, 2,400 held-out comparisons). |
| `table_S2_pooled_reversal_24pairs.csv` | 24 | Pooled held-out reversal test for all 24 pairs (M2 kernels, 2,000 episodes per locked witness): sample contrasts, projected Clopper–Pearson 95% global intervals (`alpha = 0.05/24`), simultaneous Hoeffding intervals, and per-6 / global-24 certifications. |
| `table_S3_inventory_l3_exact.csv` | 12 | Exact cross-repair prompt invariance (L3) analysis for all 12 Inventory pairs (1,440 held-out comparisons, M1 kernels): shared edited prompt step, locked reversals surviving vs. eliminated by (L3), all sharp (L3) reversals, and pooled M1 (L3) contrast ranges. |
| `table_S4_direct_sampling_checks.csv` | 30 | Direct constrained-generation sampling checks (200 draws per prompt at temperatures 0.7, 1.0, and 1.3 on the first development seed of each model and task), comparing empirical action counts against extracted kernels. All 30 checks pass within the 0.1483 simultaneous tolerance (max deviation 0.0550). |
| `table_S5_artifact_manifest.csv` | 14 | Machine-readable provenance manifest mapping every reported table, figure, and diagnostic in the paper to its archived result files and reproduction script in this repository. |
