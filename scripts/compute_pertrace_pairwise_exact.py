#!/usr/bin/env python3
"""Exact failure-mass-weighted same-trace pairwise ordering analysis across all 2,400 held-out pairs.

Reads exact population M1 bicausal certificates from m1_heldout_*.jsonl and exact per-trace
Theorem 2(d) intervals [V^-_w(h), V^+_w(h)] from m2_all_*.jsonl, cross-checks Table 2
population ordering counts and Table 5A failure-weighted mean widths, and computes exact
same-trace pairwise strict ordering / exact tie / ambiguous shares (both pooled raw failure-mass
weighted matching Table 5A's failure_widths(), and equal-pair conditional failure-mass weighted).
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "results"
OUT_PATH = ROOT / "results/diagnostics/pertrace_pairwise_exact.json"

MODELS = ["qwen", "mistral"]
DOMAINS = ["sqlite", "inventory"]
TEMPS = ["0.7", "1.0", "1.3"]
EPS = 1e-12


def load_jsonl(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def classify_trace_pair(lo_a: float, hi_a: float, lo_b: float, hi_b: float, eps: float = EPS) -> str:
    if lo_a > hi_b + eps:
        return "A>B"
    if lo_b > hi_a + eps:
        return "B>A"
    if abs(hi_a - lo_a) <= eps and abs(hi_b - lo_b) <= eps and abs(lo_a - lo_b) <= eps:
        return "exact_tie"
    return "ambiguous"


def canonical_pop(order_str: str) -> str:
    if order_str == "Certified Ordering (A>B)":
        return "A>B"
    if order_str == "Certified Ordering (B>A)":
        return "B>A"
    if order_str == "Certified Executable Reversal":
        return "Reversal"
    return order_str  # e.g. "Unresolved"


def summarize_block(records_m1: List[dict], records_m2: List[dict], temp: str, eps: float = EPS) -> dict:
    assert len(records_m1) == len(records_m2) and len(records_m1) in (80, 120)
    m1_by_seed = {r["seed"]: r for r in records_m1}
    m2_by_seed = {r["seed"]: r for r in records_m2}
    assert set(m1_by_seed) == set(m2_by_seed)

    pop_counts = Counter()

    # Accumulators for raw failure-mass weighting (pooled over pair x failing trace, matching Table 5A)
    raw_all = defaultdict(float)
    raw_by_pop = defaultdict(lambda: defaultdict(float))

    # Accumulators for equal-pair conditional failure-mass weighting (each pair with >0 failure mass gets weight 1)
    eq_all = defaultdict(float)
    eq_by_pop = defaultdict(lambda: defaultdict(float))
    n_pairs_with_fail = 0
    n_pairs_by_pop_with_fail = Counter()

    # Instance-pair diagnostics: among population-certified pairs, how many have >0 opposing trace mass?
    pop_cert_pairs_total = 0
    pop_cert_pairs_with_any_agree = 0
    pop_cert_pairs_with_any_oppose = 0
    pop_cert_pairs_max_oppose_share = 0.0
    pop_cert_pairs_max_oppose_example = None

    # Width cross-check vs Table 5A
    width_acc = defaultdict(lambda: [0.0, 0.0])  # repair -> [sum(mass*w), sum(mass)]

    for seed in sorted(m1_by_seed):
        r1 = m1_by_seed[seed]["temperatures"][temp]
        r2 = m2_by_seed[seed]["temperatures"][temp]

        # Build trace lookup per repair: factual tuple -> (mass, lo, hi)
        traces_by_repair: Dict[str, Dict[tuple, tuple]] = {}
        for w, wobj in r2["repairs"].items():
            d = {}
            for tr in wobj["traces"]:
                key = tuple(tuple(step) for step in tr["factual"])
                mass = float(tr["mass"])
                lo, hi = float(tr["exact"][0]), float(tr["exact"][1])
                d[key] = (mass, lo, hi)
                width_acc[w][0] += mass * (hi - lo)
                width_acc[w][1] += mass
            traces_by_repair[w] = d

        # Check all repairs have identical failing trace sets & masses
        repairs_list = list(traces_by_repair.keys())
        base_keys = set(traces_by_repair[repairs_list[0]].keys())
        for w in repairs_list[1:]:
            assert set(traces_by_repair[w].keys()) == base_keys

        total_fail_mass = sum(traces_by_repair[repairs_list[0]][k][0] for k in base_keys)

        for pair_name, pobj in r1["pairs"].items():
            a_name, b_name = pair_name.split("/")
            pop_lbl = canonical_pop(pobj["decision"])
            pop_counts[pop_lbl] += 1
            locked = pobj["locked_A_minus_B"]
            bases = list(pobj["baseline_A_minus_B"].values())
            comb = locked + bases
            if min(locked) < -eps and max(locked) > eps:
                pop_counts["locked_rev"] += 1
            if min(bases) < -eps and max(bases) > eps:
                pop_counts["baselines_only_rev"] += 1
            if min(comb) < -eps and max(comb) > eps:
                pop_counts["combined_rev"] += 1

            if total_fail_mass <= 0.0:
                continue

            n_pairs_with_fail += 1
            n_pairs_by_pop_with_fail[pop_lbl] += 1

            is_pop_cert = pop_lbl in ("A>B", "B>A")
            if is_pop_cert:
                pop_cert_pairs_total += 1

            pair_agree = 0.0
            pair_oppose = 0.0

            for k in base_keys:
                mass_a, lo_a, hi_a = traces_by_repair[a_name][k]
                mass_b, lo_b, hi_b = traces_by_repair[b_name][k]
                assert abs(mass_a - mass_b) <= 1e-15
                mass = mass_a
                w_norm = mass / total_fail_mass

                st = classify_trace_pair(lo_a, hi_a, lo_b, hi_b, eps=eps)
                strict = st in ("A>B", "B>A")

                # Overall buckets
                raw_all["total_mass"] += mass
                raw_all[st] += mass
                if strict:
                    raw_all["strict_ordered"] += mass

                eq_all["total_pairs"] += w_norm
                eq_all[st] += w_norm
                if strict:
                    eq_all["strict_ordered"] += w_norm

                # Conditioned on population status
                raw_by_pop[pop_lbl]["total_mass"] += mass
                raw_by_pop[pop_lbl][st] += mass
                if strict:
                    raw_by_pop[pop_lbl]["strict_ordered"] += mass

                eq_by_pop[pop_lbl]["total_pairs"] += w_norm
                eq_by_pop[pop_lbl][st] += w_norm
                if strict:
                    eq_by_pop[pop_lbl]["strict_ordered"] += w_norm

                if is_pop_cert:
                    if st == pop_lbl:
                        rel = "agree_pop"
                        pair_agree += w_norm
                    elif strict:
                        rel = "oppose_pop"
                        pair_oppose += w_norm
                    else:
                        rel = st  # exact_tie or ambiguous
                    raw_by_pop["POP_CERTIFIED"]["total_mass"] += mass
                    raw_by_pop["POP_CERTIFIED"][rel] += mass
                    if strict:
                        raw_by_pop["POP_CERTIFIED"]["strict_ordered"] += mass
                    eq_by_pop["POP_CERTIFIED"]["total_pairs"] += w_norm
                    eq_by_pop["POP_CERTIFIED"][rel] += w_norm
                    if strict:
                        eq_by_pop["POP_CERTIFIED"]["strict_ordered"] += w_norm

            if is_pop_cert:
                if pair_agree > 0.0:
                    pop_cert_pairs_with_any_agree += 1
                if pair_oppose > 0.0:
                    pop_cert_pairs_with_any_oppose += 1
                    if pair_oppose > pop_cert_pairs_max_oppose_share:
                        pop_cert_pairs_max_oppose_share = pair_oppose
                        pop_cert_pairs_max_oppose_example = {
                            "seed": seed,
                            "pair": pair_name,
                            "pop_ordering": pop_lbl,
                            "oppose_fail_share": pair_oppose,
                            "agree_fail_share": pair_agree,
                        }

    def norm_dict(d: dict, denom_key: str) -> dict:
        den = d.get(denom_key, 0.0)
        if den <= 0.0:
            return {"denom": 0.0}
        out = {"denom": den}
        for k, v in d.items():
            if k != denom_key:
                out[k] = v / den
        return out

    return {
        "pop_counts": dict(pop_counts),
        "n_pairs_with_fail": n_pairs_with_fail,
        "mean_width_crosscheck": {w: (num / den if den else None) for w, (num, den) in width_acc.items()},
        "raw_fail_mass_weighted": {
            "all_pairs": norm_dict(raw_all, "total_mass"),
            "by_pop_status": {k: norm_dict(v, "total_mass") for k, v in raw_by_pop.items()},
        },
        "equal_pair_cond_fail_weighted": {
            "all_pairs": norm_dict(eq_all, "total_pairs"),
            "by_pop_status": {k: norm_dict(v, "total_pairs") for k, v in eq_by_pop.items()},
        },
        "pop_certified_pair_diagnostics": {
            "total": pop_cert_pairs_total,
            "with_any_agree": pop_cert_pairs_with_any_agree,
            "with_any_oppose": pop_cert_pairs_with_any_oppose,
            "max_oppose_share_in_pair": pop_cert_pairs_max_oppose_share,
            "max_oppose_example": pop_cert_pairs_max_oppose_example,
        },
        "_raw_counts_internal": {
            "raw_all": dict(raw_all),
            "raw_by_pop": {k: dict(v) for k, v in raw_by_pop.items()},
            "eq_all": dict(eq_all),
            "eq_by_pop": {k: dict(v) for k, v in eq_by_pop.items()},
        },
    }


def main() -> None:
    results = {"eps": EPS, "by_temp": {}}

    for temp in TEMPS:
        blocks = {}
        overall_pop = Counter()
        overall_raw_all = defaultdict(float)
        overall_raw_by_pop = defaultdict(lambda: defaultdict(float))
        overall_eq_all = defaultdict(float)
        overall_eq_by_pop = defaultdict(lambda: defaultdict(float))
        overall_cert_diag = {"total": 0, "with_any_agree": 0, "with_any_oppose": 0}

        for model in MODELS:
            for domain in DOMAINS:
                m1 = load_jsonl(LIVE / model / f"m1_heldout_{domain}.jsonl")
                m2 = [r for r in load_jsonl(LIVE / model / f"m2_all_{domain}.jsonl") if r.get("split") == "heldout"]
                blk = summarize_block(m1, m2, temp=temp, eps=EPS)
                blocks[f"{model}_{domain}"] = {k: v for k, v in blk.items() if k != "_raw_counts_internal"}

                for k, v in blk["pop_counts"].items():
                    overall_pop[k] += v
                ic = blk["_raw_counts_internal"]
                for k, v in ic["raw_all"].items():
                    overall_raw_all[k] += v
                for pop_k, d in ic["raw_by_pop"].items():
                    for k, v in d.items():
                        overall_raw_by_pop[pop_k][k] += v
                for k, v in ic["eq_all"].items():
                    overall_eq_all[k] += v
                for pop_k, d in ic["eq_by_pop"].items():
                    for k, v in d.items():
                        overall_eq_by_pop[pop_k][k] += v
                for k in ("total", "with_any_agree", "with_any_oppose"):
                    overall_cert_diag[k] += blk["pop_certified_pair_diagnostics"][k]

        def norm_dict(d: dict, denom_key: str) -> dict:
            den = d.get(denom_key, 0.0)
            if den <= 0.0:
                return {"denom": 0.0}
            out = {"denom": den}
            for k, v in d.items():
                if k != denom_key:
                    out[k] = v / den
            return out

        results["by_temp"][temp] = {
            "overall": {
                "pop_counts": dict(overall_pop),
                "raw_fail_mass_weighted": {
                    "all_pairs": norm_dict(overall_raw_all, "total_mass"),
                    "by_pop_status": {k: norm_dict(v, "total_mass") for k, v in overall_raw_by_pop.items()},
                },
                "equal_pair_cond_fail_weighted": {
                    "all_pairs": norm_dict(overall_eq_all, "total_pairs"),
                    "by_pop_status": {k: norm_dict(v, "total_pairs") for k, v in overall_eq_by_pop.items()},
                },
                "pop_certified_pair_diagnostics": overall_cert_diag,
            },
            "blocks": blocks,
        }

    # Sensitivity check at T=1.0 for eps = 1e-9 and eps = 0.0
    sens = {}
    for eps_test in (0.0, 1e-9, 1e-12):
        tot_mass = 0.0
        strict_mass = 0.0
        tie_mass = 0.0
        cert_agree = 0.0
        cert_oppose = 0.0
        cert_tot = 0.0
        for model in MODELS:
            for domain in DOMAINS:
                m1 = load_jsonl(LIVE / model / f"m1_heldout_{domain}.jsonl")
                m2 = [r for r in load_jsonl(LIVE / model / f"m2_all_{domain}.jsonl") if r.get("split") == "heldout"]
                blk = summarize_block(m1, m2, temp="1.0", eps=eps_test)
                ic = blk["_raw_counts_internal"]
                tot_mass += ic["raw_all"]["total_mass"]
                strict_mass += ic["raw_all"].get("strict_ordered", 0.0)
                tie_mass += ic["raw_all"].get("exact_tie", 0.0)
                cert_tot += ic["raw_by_pop"]["POP_CERTIFIED"]["total_mass"]
                cert_agree += ic["raw_by_pop"]["POP_CERTIFIED"].get("agree_pop", 0.0)
                cert_oppose += ic["raw_by_pop"]["POP_CERTIFIED"].get("oppose_pop", 0.0)
        sens[str(eps_test)] = {
            "all_strict": strict_mass / tot_mass,
            "all_exact_tie": tie_mass / tot_mass,
            "pop_cert_agree": cert_agree / cert_tot,
            "pop_cert_oppose": cert_oppose / cert_tot,
        }
    results["eps_sensitivity_T1"] = sens

    # Pure-M2 same-extraction analysis at T=1.0 (both population labels and per-trace intervals from M2 kernels)
    import sys as _sys
    _sys.path.insert(0, str(ROOT / "src"))
    from tasks import inventory as _inv, sqlite_agent as _sql
    from solver import (
        AgentTreeInstance as _Tree,
        solve_bicausal_dp as _dp,
        tier_margin as _tmargin,
        TIERS as _TIERS,
        named_ci as _nci,
        ordering as _ord,
        executable_rescue as _exec,
    )

    def _build_tree(domain: str, rec: dict):
        spec = _inv.build(rec["seed"]) if domain == "inventory" else _sql.build(rec["seed"])
        raw_k = rec["temperatures"]["1.0"]["kernels"]
        kernels = {w: [np.asarray(lvl, float) for lvl in lvls] for w, lvls in raw_k.items()}
        return _Tree(spec.menus, spec.shocks, kernels, spec.masks, spec.y)

    pure_m2 = {"eps": EPS, "temperature": "1.0", "extraction": "pure_M2", "blocks": {}}
    m2_pop = Counter()
    m2_raw_all = defaultdict(float)
    m2_raw_by_pop = defaultdict(lambda: defaultdict(float))
    m2_eq_all = defaultdict(float)
    m2_eq_by_pop = defaultdict(lambda: defaultdict(float))
    m2_diag = Counter()

    def _norm_m2(dd: dict) -> dict:
        den = dd.get("tot", 0.0)
        return {k: v / den for k, v in dd.items() if k != "tot"} if den else {}

    for m in MODELS:
        locks_all = json.loads((ROOT / "configs" / f"locked_witnesses_{m}.json").read_text())["tasks"]
        for d in DOMAINS:
            locks = locks_all[d]
            all_rules = sorted({rule for pair in locks.values() for xy in pair["rules"] for rule in xy})
            recs = [r for r in load_jsonl(LIVE / m / f"m2_all_{d}.jsonl") if r.get("split") == "heldout"]
            b_pop = Counter()
            b_raw_all = defaultdict(float)
            b_raw_by_pop = defaultdict(lambda: defaultdict(float))
            b_eq_all = defaultdict(float)
            b_eq_by_pop = defaultdict(lambda: defaultdict(float))
            b_diag = Counter()

            for rec in recs:
                tree = _build_tree(d, rec)
                r2 = rec["temperatures"]["1.0"]
                rep_ranges = {w: _dp(tree, w, use_mask=True)["rescue"] for w in r2["repairs"]}
                exec_res = {w: {rule: _exec(tree, w, rule) for rule in all_rules} for w in r2["repairs"]}
                traces_by_w = {
                    w: {tuple(tuple(s) for s in tr["factual"]): (float(tr["mass"]), float(tr["exact"][0]), float(tr["exact"][1])) for tr in wobj["traces"]}
                    for w, wobj in r2["repairs"].items()
                }
                w0 = next(iter(traces_by_w))
                keys = list(traces_by_w[w0].keys())
                tot_fail = sum(traces_by_w[w0][k][0] for k in keys)
                margin = _tmargin(tree, _TIERS[3])

                for pname in r2["pairs"]:
                    a, b = pname.split("/")
                    A, B = rep_ranges[a], rep_ranges[b]
                    ci = _nci([B[0] - A[1]] * 2, [B[1] - A[0]] * 2)
                    verdict = _ord(ci, margin)
                    diffs = [exec_res[a][x] - exec_res[b][y] for x, y in locks[pname]["rules"]]
                    if min(diffs) < -EPS and max(diffs) > EPS:
                        assert verdict == "Unresolved"
                        verdict = "Certified Executable Reversal"
                    pop_lbl = canonical_pop(verdict)
                    b_pop[pop_lbl] += 1
                    m2_pop[pop_lbl] += 1
                    is_cert = pop_lbl in ("A>B", "B>A")
                    if is_cert:
                        b_diag["total"] += 1
                        m2_diag["total"] += 1
                    p_ag = p_op = 0.0
                    for k in keys:
                        mass, la, ha = traces_by_w[a][k]
                        _, lb, hb = traces_by_w[b][k]
                        wn = mass / tot_fail
                        st = classify_trace_pair(la, ha, lb, hb, eps=EPS)
                        if st == "ambiguous":
                            st = "unresolved_sep"
                        strict = st in ("A>B", "B>A")
                        for acc_r, acc_e in ((m2_raw_all, m2_eq_all), (b_raw_all, b_eq_all)):
                            acc_r["tot"] += mass; acc_r[st] += mass
                            acc_e["tot"] += wn; acc_e[st] += wn
                            if strict:
                                acc_r["strict_ordered"] += mass; acc_e["strict_ordered"] += wn
                        for acc_r, acc_e in ((m2_raw_by_pop[pop_lbl], m2_eq_by_pop[pop_lbl]), (b_raw_by_pop[pop_lbl], b_eq_by_pop[pop_lbl])):
                            acc_r["tot"] += mass; acc_r[st] += mass
                            acc_e["tot"] += wn; acc_e[st] += wn
                            if strict:
                                acc_r["strict_ordered"] += mass; acc_e["strict_ordered"] += wn
                        if is_cert:
                            rel = "agree_pop" if st == pop_lbl else ("oppose_pop" if strict else st)
                            if rel == "agree_pop":
                                p_ag += wn
                            elif rel == "oppose_pop":
                                p_op += wn
                            for acc_r, acc_e in ((m2_raw_by_pop["POP_CERTIFIED"], m2_eq_by_pop["POP_CERTIFIED"]), (b_raw_by_pop["POP_CERTIFIED"], b_eq_by_pop["POP_CERTIFIED"])):
                                acc_r["tot"] += mass; acc_r[rel] += mass
                                acc_e["tot"] += wn; acc_e[rel] += wn
                                if strict:
                                    acc_r["strict_ordered"] += mass; acc_e["strict_ordered"] += wn
                    if is_cert:
                        if p_ag > 0:
                            b_diag["agree_pairs"] += 1; m2_diag["agree_pairs"] += 1
                        if p_op > 0:
                            b_diag["oppose_pairs"] += 1; m2_diag["oppose_pairs"] += 1

            pure_m2["blocks"][f"{m}_{d}"] = {
                "pop_counts": dict(b_pop),
                "raw_fail_mass_weighted": {"all_pairs": _norm_m2(b_raw_all), "by_pop_status": {k: _norm_m2(v) for k, v in b_raw_by_pop.items()}},
                "equal_pair_cond_fail_weighted": {"all_pairs": _norm_m2(b_eq_all), "by_pop_status": {k: _norm_m2(v) for k, v in b_eq_by_pop.items()}},
                "pop_certified_pair_diagnostics": dict(b_diag),
            }

    pure_m2["overall"] = {
        "pop_counts": dict(m2_pop),
        "raw_fail_mass_weighted": {"all_pairs": _norm_m2(m2_raw_all), "by_pop_status": {k: _norm_m2(v) for k, v in m2_raw_by_pop.items()}},
        "equal_pair_cond_fail_weighted": {"all_pairs": _norm_m2(m2_eq_all), "by_pop_status": {k: _norm_m2(v) for k, v in m2_eq_by_pop.items()}},
        "pop_certified_pair_diagnostics": dict(m2_diag),
    }
    results["pure_M2_T1"] = pure_m2

    # Prompt-only vs Definition 5 per-trace equivalence check across all 200 held-out seeds
    def _decode_hist(idx: int, menus, nshocks):
        steps = []
        for m_sz, ns in reversed(list(zip(menus, nshocks))):
            e = idx % ns
            idx //= ns
            a = idx % m_sz
            idx //= m_sz
            steps.append((a, e))
        return tuple(reversed(steps))

    pcheck = {}
    for dom, builder in (("sqlite", _sql.build), ("inventory", _inv.build)):
        recs = [r for r in load_jsonl(LIVE / "qwen" / f"m2_all_{dom}.jsonl") if r.get("split") == "heldout"]
        unmasked_same_h = 0
        distinct_h_same_ev = 0
        within_w_same_ev = 0
        for rec in recs:
            spec = builder(rec["seed"])
            nshocks = [len(s) for s in spec.shocks]
            for w in spec.prompts:
                if w == "orig":
                    continue
                for t in range(len(spec.prompts["orig"])):
                    p0, pw = spec.prompts["orig"][t], spec.prompts[w][t]
                    mask = spec.masks[w][t]
                    for i in range(len(p0)):
                        evi = tuple(e for _, e in _decode_hist(i, spec.menus[:t], nshocks[:t]))
                        if p0[i] == pw[i] and not mask[i]:
                            unmasked_same_h += 1
                        for j in range(len(pw)):
                            if i != j and p0[i] == pw[j]:
                                evj = tuple(e for _, e in _decode_hist(j, spec.menus[:t], nshocks[:t]))
                                if evi == evj:
                                    distinct_h_same_ev += 1
                    for i in range(len(pw)):
                        evi = tuple(e for _, e in _decode_hist(i, spec.menus[:t], nshocks[:t]))
                        for j in range(i + 1, len(pw)):
                            if pw[i] == pw[j]:
                                evj = tuple(e for _, e in _decode_hist(j, spec.menus[:t], nshocks[:t]))
                                if evi == evj:
                                    within_w_same_ev += 1
        pcheck[dom] = {
            "heldout_seeds": len(recs),
            "unmasked_same_h_same_prompt": unmasked_same_h,
            "distinct_h_same_ev_same_prompt": distinct_h_same_ev,
            "within_w_same_ev_same_prompt": within_w_same_ev,
        }
    results["prompt_only_pertrace_equivalence_200_seeds"] = pcheck

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")

    # Pretty print T=1.0 summary
    t1 = results["by_temp"]["1.0"]
    print("=== T=1.0 OVERALL POP COUNTS ===", t1["overall"]["pop_counts"])
    print("\n=== T=1.0 RAW FAIL-MASS WEIGHTED (ALL 2,400 PAIRS) ===")
    print(json.dumps(t1["overall"]["raw_fail_mass_weighted"]["all_pairs"], indent=2))
    print("\n=== T=1.0 RAW FAIL-MASS WEIGHTED (BY POP STATUS) ===")
    for k in ("POP_CERTIFIED", "Reversal", "Tie/Zero", "Indeterminate"):
        if k in t1["overall"]["raw_fail_mass_weighted"]["by_pop_status"]:
            print(f"  [{k}]:", json.dumps(t1["overall"]["raw_fail_mass_weighted"]["by_pop_status"][k], indent=2))
    print("\n=== T=1.0 EQUAL-PAIR COND FAIL WEIGHTED (ALL & POP_CERTIFIED) ===")
    print("  [ALL]:", json.dumps(t1["overall"]["equal_pair_cond_fail_weighted"]["all_pairs"], indent=2))
    print("  [POP_CERTIFIED]:", json.dumps(t1["overall"]["equal_pair_cond_fail_weighted"]["by_pop_status"]["POP_CERTIFIED"], indent=2))
    print("\n=== T=1.0 POP-CERTIFIED PAIR DIAGNOSTICS ===")
    print(json.dumps(t1["overall"]["pop_certified_pair_diagnostics"], indent=2))
    print("\n=== T=1.0 PER-BLOCK RAW FAIL-MASS WEIGHTED ===")
    for bname, blk in t1["blocks"].items():
        print(f"  -- {bname} (pop={blk['pop_counts']}) --")
        print("     ALL:", {k: round(v, 4) for k, v in blk["raw_fail_mass_weighted"]["all_pairs"].items() if k != "denom"})
        if "POP_CERTIFIED" in blk["raw_fail_mass_weighted"]["by_pop_status"]:
            print("     POP_CERT:", {k: round(v, 4) for k, v in blk["raw_fail_mass_weighted"]["by_pop_status"]["POP_CERTIFIED"].items() if k != "denom"})
        print("     DIAG:", blk["pop_certified_pair_diagnostics"])
        print("     WIDTHS:", {w: round(v, 4) for w, v in blk["mean_width_crosscheck"].items()})
    print("\n=== EPS SENSITIVITY T=1.0 ===")
    print(json.dumps(results["eps_sensitivity_T1"], indent=2))


if __name__ == "__main__":
    main()
