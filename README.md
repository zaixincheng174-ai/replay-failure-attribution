# Certifying Replay-Based Failure Attribution

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

Official code, theorem verification suite, benchmark results, and online data appendix for the paper:

> **When Can an Auditor Certify Replay-Based Failure Attribution? Partial Identification and Own-History Replay for Stochastic Agents**  
> Zaixin Cheng (Department of Computer Science, Western University)  
> Submitted to *Journal of Machine Learning Research* (2026)

---

## What This Repository Does

When a multi-step stochastic AI agent fails on a task, engineers often compare candidate repairs by replaying the failed run with shared random seeds and counting how often each repair *rescues* the failure (the original run fails while the repaired run succeeds). Once a repair changes an action, however, the original and repaired runs enter different histories, and the observable step-by-step action probabilities no longer determine how their later random draws are coupled. As a result, two valid replay harnesses that agree on every observable probability can rank the same two repairs in opposite directions.

This repository implements a **sound three-outcome replay audit** and its supporting theory:

- **Paired backward dynamic programming (`src/solver.py`)** computing sharp bicausal rescue ranges (valid outer bounds for every own-history replay harness), both without and with untouched-call masks.
- **Per-trace capped-simplex greedy DP (`src/solver.py`)** giving exact conditional rescue intervals for individual event-logged failures.
- **Finite-sample certified auditing (`src/solver.py`)** with distribution-free simultaneous confidence bands and held-out executable-witness reversal tests.
- **Benchmark tasks & kernel extraction harness (`src/tasks/`, `src/llm_runner.py`)** for two multi-step tool-use tasks (*Inventory*, 2 steps; *SQLite*, 3 steps) evaluated on `Qwen2.5-7B-Instruct` and `Mistral-7B-Instruct-v0.3`.
- **Complete reproducibility suite (`scripts/`, `results/`, `online_appendix/`)** reproducing all 76 formal theorem checks, all tables, all figures, and the complete per-pair and per-seed online data appendix directly on a standard CPU without requiring a GPU.

---

## Requirements & Installation

All theoretical checks, unit tests, diagnostics, tables, and figures run on **CPU only** (Python 3.10+, ~1–2 minutes total).

```bash
git clone https://github.com/zaixincheng174-ai/replay-failure-attribution.git
cd replay-failure-attribution

python -m venv .venv
source .venv/bin/activate   # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
pip install --no-build-isolation --no-deps -e .
```

**Optional GPU kernel re-extraction:** The archived action kernels extracted from `Qwen2.5-7B-Instruct` and `Mistral-7B-Instruct-v0.3` are already included under `results/` (every file is under 19 MB). To re-extract kernels from scratch on a CUDA GPU (tested on a single NVIDIA A40 48 GB in FP16), additionally install `torch>=2.4`, `vllm>=0.6`, and `transformers>=4.44` and invoke `src/llm_runner.py` (see [Re-extracting LLM Kernels](#re-extracting-llm-kernels-optional-gpu)).

---

## Reproducing All Paper Results (CPU)

Every command below runs from the repository root against the archived results in `results/`.

### 1. Formal Theorem & Lemma Verification (76 Checks)

Verifies every theorem, proposition, corollary, lemma, counterexample, and hardness gadget in the paper (exact rational/LP checks plus randomized stress tests):

```bash
python -W error scripts/verify_all_theorems.py
```

**Expected output:** JSON summary ending with `"n_checks": 76`, `"all_pass": true`, exit code `0` (~10 s).

### 2. Core Solver & Benchmark Unit Tests

```bash
pytest -q
python tests/verify_m0_cpu.py
```

**Expected output:** All `pytest` unit tests pass, and `verify_m0_cpu.py` confirms exact DP-vs-LP agreement, live in-memory `sqlite3` task integrity, and synthetic CPU audit invariants.

### 3. Recomputing Exact Diagnostics (L3 Prompt Invariance, Token-vs-Action Gumbel, Per-Trace Orderings)

```bash
python scripts/recompute_r1_diagnostics.py
python scripts/compute_inventory_l3_exact.py
python scripts/compute_pertrace_pairwise_exact.py
```

**Expected outputs:**
- `results/diagnostics/r1_diagnostics.json`: augmented baseline reversals (`832` combined vs. `825` locked witnesses), token-vs-action Gumbel-Max differences (`max <= 1.80e-4`), and Mistral pooled (L3) range `[-0.000594, -0.000427]`.
- `results/diagnostics/inventory_l3_exact.json`: `583 / 680` locked Inventory reversals survive (L3), `97` eliminated, `616 / 1,440` total sharp (L3) reversals.
- `results/diagnostics/pertrace_pairwise_exact.json`: per-trace pairwise ordering breakdown (`41.6%` ordered, `3.0%` tie, `55.4%` unresolved; `55.3%` agree / `2.7%` oppose among 1,502 M2 population-certified pairs) and `0` prompt collisions across 200 held-out seeds.

### 4. Rebuilding All Paper Tables & Online Data Appendix

```bash
python scripts/build_tables.py
python scripts/build_l3_table.py
python scripts/build_online_appendix.py
```

**Expected outputs:**
- `tables/tab2_exact.tex`, `tab2_finite.tex`, `tab3_repairs.tex`, `tab4_certified.tex`, `tab4_witness.tex`, `tab5_widths.tex`, `tab5_diag.tex` (main paper Tables 2–5), plus `tables/tabF_*.tex` and `tables/table_check.json` with `"mismatches": []`.
- `online_appendix/table_S1_exact_outcomes_24pairs.csv`, `table_S2_pooled_reversal_24pairs.csv`, `table_S3_inventory_l3_exact.csv`, `table_S4_direct_sampling_checks.csv`, and `table_S5_artifact_manifest.csv` (matching Online Appendix Tables S1–S5).

### 5. Rebuilding Paper Figures (Figures 2–4)

```bash
python scripts/make_paper_figures.py
```

**Expected outputs:** Vector PDFs (and 240-DPI PNG previews) written to `figures/`:
- `figures/fig_five_tier_progression.pdf` (Figure 2)
- `figures/fig_pooled_reversals_and_L3.pdf` (Figure 3)
- `figures/fig_pertrace_externalization_temp.pdf` (Figure 4)

Figure 1 (`figures/fig_framework.pdf`) is a static architecture diagram whose editable SVG source is stored at `scripts/assets/fig_framework.svg`.

---

## Re-extracting LLM Kernels (Optional GPU)

The archived JSONL files in `results/{qwen,mistral}/` were generated with `src/llm_runner.py` using vLLM in FP16 on a single NVIDIA A40 GPU (model revisions pinned in `results/logs/model_revisions.json`: `Qwen/Qwen2.5-7B-Instruct` and `mistralai/Mistral-7B-Instruct-v0.3`). The runner supports development witness locking (`m0`), held-out exact and finite-sample auditing (`m1`), and fresh held-out pooled witness replay (`m2`):

```bash
# Example (requires CUDA GPU + vLLM):
python src/llm_runner.py --help
```

Development-locked witness configurations used for all held-out runs are preserved in `configs/locked_witnesses_qwen.json` and `configs/locked_witnesses_mistral.json`.

---

## Main Empirical Results

Summary of exact-kernel audit outcomes across 2,400 held-out instance–repair comparisons (temperature 1.0, M1 kernels; matches Table 2A of the paper) and pooled held-out reversal certifications (M2 kernels, 2,000 episodes per locked witness; matches Table 4 of the paper):

| Model | Task | Pairs | Terminal | Event | Sequential | Masked (Certified) | Locked Rev. | Unresolved | Both \|contrast\| >= 0.001 | Global Pooled Rev. (CP, alpha=0.05/24) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen2.5-7B-Instruct | Inventory | 720 | 63 | 105 | 118 | 400 | 272 | 48 | 211 | 1 / 6 (`verify_fix/route_alt`) |
| Qwen2.5-7B-Instruct | SQLite | 480 | 91 | 253 | 271 | 418 | 44 | 18 | 32 | 0 / 6 |
| Mistral-7B-Instruct-v0.3 | Inventory | 720 | 32 | 44 | 44 | 312 | 408 | 0 | 138 | 1 / 6 (`verify_fix/joint_fix`) |
| Mistral-7B-Instruct-v0.3 | SQLite | 480 | 58 | 184 | 189 | 363 | 101 | 16 | 56 | 0 / 6 |
| **Total** | | **2,400** | **244** | **586** | **622** | **1,493** | **825** | **82** | **437** | **2 / 24** |

- Under cross-repair prompt invariance **(L3)**, `583 / 680` (85.7%) locked Inventory reversals survive; the Qwen pooled reversal (`verify_fix/route_alt`, disjoint edited steps) survives (L3), whereas the Mistral pooled reversal (`verify_fix/joint_fix`, shared edited step-2 prompt) vanishes with sharp pooled (L3) range `[-0.000594, -0.000427]`.
- Complete per-pair and per-seed tables are provided in [`online_appendix/`](online_appendix/README.md).

---

## Reusing the Method on Your Own Agent

`src/solver.py` exposes standalone functions for any finite-horizon stochastic agent tree:

```python
from solver import AgentTreeInstance, solve_bicausal_dp, solve_per_trace_greedy

# Build an AgentTreeInstance(menus, shocks, kernels, masks, y)
# Compute sharp bicausal rescue range [L_w, U_w] for repair w (with or without masks):
lo, hi = solve_bicausal_dp(instance, repair_name="repair_A", use_mask=True)

# Compute exact per-trace rescue bounds for a specific failing trace:
v_lo, v_hi = solve_per_trace_greedy(instance, repair_name="repair_A", trace=failed_trace)
```

See `tests/test_audit_suite.py` and `tests/verify_m0_cpu.py` for complete runnable examples of bicausal DP, contracted-forest witness extraction, finite-sample robust DP, and held-out Clopper–Pearson reversal tests.

---

## Repository Layout

```text
.
├── README.md                              # Overview, installation, reproduction guide, results
├── LICENSE                                # MIT License
├── CITATION.cff                           # Citation metadata
├── pyproject.toml                         # Package configuration
├── requirements.txt                       # Core CPU dependencies (+ optional GPU notes)
├── src/
│   ├── solver.py                          # Paired DP, per-trace greedy DP, robust DP, witness audit
│   ├── llm_runner.py                      # vLLM kernel extraction & live held-out harness
│   └── tasks/
│       ├── inventory.py                   # 2-step Inventory tool-use task & repairs
│       └── sqlite_agent.py                # 3-step SQLite tool-use task & repairs
├── tests/
│   ├── conftest.py                        # Pytest path setup
│   ├── test_audit_suite.py                # Unit & regression tests
│   └── verify_m0_cpu.py                   # CPU end-to-end M0 verification suite
├── configs/
│   ├── locked_witnesses_qwen.json         # Development-locked witnesses (Qwen2.5-7B)
│   └── locked_witnesses_mistral.json      # Development-locked witnesses (Mistral-7B)
├── results/
│   ├── qwen/                              # Archived M0/M1/M2 JSON & JSONL records (<= 19 MB each)
│   ├── mistral/                           # Archived M0/M1/M2 JSON & JSONL records (<= 19 MB each)
│   ├── logs/                              # Aggregated table/readback/revision summaries
│   └── diagnostics/                       # Exact L3, per-trace, and Gumbel sensitivity JSONs
├── scripts/
│   ├── verify_all_theorems.py             # 76-check formal theory verifier
│   ├── recompute_r1_diagnostics.py        # Token-vs-action Gumbel & augmented baseline checks
│   ├── compute_inventory_l3_exact.py      # Exact (L3) vertex/LP optimization on Inventory
│   ├── compute_pertrace_pairwise_exact.py # Per-trace pairwise ordering & prompt-only checks
│   ├── build_tables.py                    # Rebuilds LaTeX table fragments & table_check.json
│   ├── build_l3_table.py                  # Rebuilds exact (L3) LaTeX table
│   ├── build_online_appendix.py           # Rebuilds online_appendix/*.csv
│   ├── make_paper_figures.py              # Rebuilds Figures 2–4 vector PDFs
│   └── assets/fig_framework.svg           # Editable vector source for Figure 1
├── tables/                                # Generated LaTeX table bodies & table_check.json
├── figures/                               # Paper vector PDF figures (Figures 1–4)
└── online_appendix/                       # Complete per-pair, per-seed & manifest CSV tables (S1–S5)
```

---

## Citation & License

This repository is released under the [MIT License](LICENSE). If you build on this code or benchmark data, please cite:

```bibtex
@article{cheng2026certifying,
  title   = {When Can an Auditor Certify Replay-Based Failure Attribution? Partial Identification and Own-History Replay for Stochastic Agents},
  author  = {Cheng, Zaixin},
  journal = {Journal of Machine Learning Research},
  year    = {2026},
  note    = {Submitted}
}
```
