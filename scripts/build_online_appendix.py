"""Generate machine-readable CSV online-appendix tables (Tables S1-S5) from archived results."""
from __future__ import annotations

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "online_appendix"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = [("qwen", "Qwen"), ("mistral", "Mistral")]
TASKS = [("inventory", "Inventory"), ("sqlite", "SQLite")]
INV_ORDER = [
    "route_fix/verify_fix",
    "route_fix/route_alt",
    "route_fix/joint_fix",
    "verify_fix/route_alt",
    "verify_fix/joint_fix",
    "route_alt/joint_fix",
]


def write_csv(path: Path, header: list[str], rows: list[list]):
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def build_table_s1():
    rows = []
    for m, M in MODELS:
        for t, T in TASKS:
            per_pair = defaultdict(Counter)
            with (RES / m / f"m1_heldout_{t}.jsonl").open() as f:
                for ln in f:
                    rec = json.loads(ln)
                    for pair, v in rec["temperatures"]["1.0"]["pairs"].items():
                        d = v["decision"]
                        if d.startswith("Certified Ordering"):
                            per_pair[pair]["A_gt_B" if "A>B" in d else "B_gt_A"] += 1
                        elif d == "Certified Executable Reversal":
                            per_pair[pair]["reversal"] += 1
                        else:
                            per_pair[pair]["unresolved"] += 1
            for pair, c in per_pair.items():
                tot = c["A_gt_B"] + c["B_gt_A"] + c["reversal"] + c["unresolved"]
                rows.append([M, T, pair, c["A_gt_B"], c["B_gt_A"], c["reversal"], c["unresolved"], tot])
    write_csv(
        OUT / "table_S1_exact_outcomes_24pairs.csv",
        ["model", "task", "pair", "A_gt_B", "B_gt_A", "reversal", "unresolved", "total"],
        rows,
    )
    return len(rows)


def build_table_s2():
    rows = []
    for m, M in MODELS:
        d = json.loads((RES / m / "m2_reversal_pertrace_ablations.json").read_text())
        for t, T in TASKS:
            for pair, v in d["tasks"][t]["confirmatory_pooled_reversal"]["pairs"].items():
                g = v["global"]
                l6 = v["per_model_task"]
                d_hat = [(n[2] - n[0]) / sum(n) for n in g["trinomial_counts"]]
                cp = g["fixed_witness_ci"]
                hf = g["hoeffding_ci"]
                rows.append([
                    M, T, pair,
                    f"{d_hat[0]:+.4f}", f"{cp[0][0]:+.4f}", f"{cp[0][1]:+.4f}",
                    f"{d_hat[1]:+.4f}", f"{cp[1][0]:+.4f}", f"{cp[1][1]:+.4f}",
                    f"{hf[0][0]:+.4f}", f"{hf[0][1]:+.4f}",
                    f"{hf[1][0]:+.4f}", f"{hf[1][1]:+.4f}",
                    "yes" if l6["decision"].startswith("Certified Exec") else "no",
                    "yes" if g["decision"].startswith("Certified Exec") else "no",
                    "yes" if g["hoeffding_reversal"] else "no",
                ])
    write_csv(
        OUT / "table_S2_pooled_reversal_24pairs.csv",
        [
            "model", "task", "pair",
            "D1_hat", "CP_D1_lo", "CP_D1_hi",
            "D2_hat", "CP_D2_lo", "CP_D2_hi",
            "Hoeffding_D1_lo", "Hoeffding_D1_hi",
            "Hoeffding_D2_lo", "Hoeffding_D2_hi",
            "certified_per6_CP", "certified_global24_CP", "certified_global24_Hoeffding",
        ],
        rows,
    )
    return len(rows)


def build_table_s3():
    d = json.loads((RES / "diagnostics" / "inventory_l3_exact.json").read_text())
    rows = []
    for m, M in MODELS:
        for pair in INV_ORDER:
            r = d["by_model"][m][pair]
            elim = r["l3_strict_A_of_m1_rev"] + r["l3_strict_B_of_m1_rev"]
            shared = "step 1" if r["shared_step1"] else ("step 2" if r["shared_step2"] else "none")
            rows.append([
                M, pair, shared,
                r["m1_rev"], r["l3_rev_of_m1_rev"], elim, r["l3_rev_all"],
                f"{r['mean_lo']:+.6f}", f"{r['mean_hi']:+.6f}",
            ])
    write_csv(
        OUT / "table_S3_inventory_l3_exact.csv",
        [
            "model", "pair", "shared_prompt",
            "m1_locked_rev", "surviving_L3_rev", "eliminated_by_L3",
            "all_L3_rev_out_of_120", "pooled_M1_L3_lo", "pooled_M1_L3_hi",
        ],
        rows,
    )
    return len(rows)


def build_table_s4():
    rows = []
    for m, M in MODELS:
        d = json.loads((RES / m / "m0_dev_sizing.json").read_text())
        for t, T in TASKS:
            for s in d["tasks"][t]["sampling_check"]:
                exp = [f"{e:.4f}" for e in s["expected"]] + [""] * (3 - len(s["expected"]))
                cnt = [str(c) for c in s["counts"]] + [""] * (3 - len(s["counts"]))
                rows.append([
                    M, T, s["seed"], s["step"], f"{s['temperature']:.1f}",
                    *exp, *cnt,
                    f"{s['max_deviation']:.4f}", f"{s['simultaneous_limit']:.4f}",
                    f"{s['p_value']:.4f}", bool(s["passed"]),
                ])
    write_csv(
        OUT / "table_S4_direct_sampling_checks.csv",
        [
            "model", "task", "seed", "step", "temperature",
            "exp_A", "exp_B", "exp_C", "cnt_A", "cnt_B", "cnt_C",
            "max_deviation", "simultaneous_limit", "p_value", "passed",
        ],
        rows,
    )
    return len(rows)


def build_table_s5():
    rows = [
        ["Development sizing & 30 direct sampling checks (Table S4)", "results/{qwen,mistral}/m0_dev_sizing.json", "scripts/build_tables.py; scripts/build_online_appendix.py"],
        ["Prespecified development-locked witness maps", "configs/locked_witnesses_{qwen,mistral}.json", "src/llm_runner.py (m0)"],
        ["Exact-kernel tier & per-pair audit outcomes (Table 2A, Fig 2a, Table S1)", "results/{qwen,mistral}/m1_heldout_{inventory,sqlite}.jsonl", "scripts/build_tables.py; scripts/make_paper_figures.py"],
        ["Finite-sample robust-DP certifications (Table 2B, Fig 2b)", "results/{qwen,mistral}/m1_heldout_{inventory,sqlite}.jsonl; results/logs/report_tables.json", "scripts/build_tables.py; scripts/make_paper_figures.py"],
        ["Per-repair lift, rescue, and harm intervals (Table 3)", "results/logs/report_tables.json", "scripts/build_tables.py"],
        ["Pooled held-out reversal test & CIs (Table 4, Fig 3a, Table S2)", "results/{qwen,mistral}/m2_reversal_pertrace_ablations.json", "scripts/build_tables.py; scripts/make_paper_figures.py"],
        ["Per-trace widths & externalization reductions (Table 5A, Fig 4a-b)", "results/logs/report_tables.json; results/{qwen,mistral}/m2_reversal_pertrace_ablations.json", "scripts/build_tables.py; scripts/make_paper_figures.py"],
        ["Sampled propensities sensitivity (Table 5B)", "results/logs/report_tables.json", "scripts/build_tables.py"],
        ["Augmented baselines, token-vs-action Gumbel & Mistral (L3) range (Table 2A, 5B, Fig 3b-c)", "results/diagnostics/r1_diagnostics.json", "scripts/recompute_r1_diagnostics.py"],
        ["Inventory-wide exact (L3) survival across 1,440 pairs (Section 7.4, Table S3)", "results/diagnostics/inventory_l3_exact.json", "scripts/compute_inventory_l3_exact.py; scripts/build_l3_table.py"],
        ["Same-trace pairwise orderings & prompt-only attainment (Section 7.5, Appendix E)", "results/diagnostics/pertrace_pairwise_exact.json", "scripts/compute_pertrace_pairwise_exact.py"],
        ["M1-vs-M2 re-extraction kernel drift & decision stability (Table 5B, Appendix E)", "results/logs/kernel_readback.json; results/diagnostics/deep_review_diagnostics.json", "scripts/build_tables.py"],
        ["DP-vs-path-LP numerical cross-check & pinned HF model revisions", "results/logs/verified_all.json; results/logs/model_revisions.json", "src/llm_runner.py; tests/verify_m0_cpu.py"],
        ["Formal 76-check theorem/lemma verification suite (Appendix E)", "scripts/verify_all_theorems.py", "python -W error scripts/verify_all_theorems.py"],
    ]
    for _, paths, _ in rows:
        for p in [x.strip() for x in paths.split(";")]:
            expanded = [p]
            if "{qwen,mistral}" in p:
                expanded = [x.replace("{qwen,mistral}", m) for x in expanded for m in ("qwen", "mistral")]
            if "{inventory,sqlite}" in p:
                expanded = [x.replace("{inventory,sqlite}", t) for x in expanded for t in ("inventory", "sqlite")]
            for ep in expanded:
                assert (ROOT / ep).exists(), f"Missing manifest path: {ep}"
    write_csv(
        OUT / "table_S5_artifact_manifest.csv",
        ["reported_quantity", "archived_files", "reproduction_script"],
        rows,
    )
    return len(rows)


def main():
    counts = {
        "S1_exact_outcomes": build_table_s1(),
        "S2_pooled_reversal": build_table_s2(),
        "S3_inventory_l3": build_table_s3(),
        "S4_direct_sampling": build_table_s4(),
        "S5_artifact_manifest": build_table_s5(),
    }
    print("Built online appendix CSV tables:", json.dumps(counts))


if __name__ == "__main__":
    main()
