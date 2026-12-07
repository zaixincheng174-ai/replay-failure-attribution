"""Compute exact sharp Definition-7 (L3) contrast ranges across all 1,440 M1 Inventory pairs (CPU-only, from archived M1 JSONLs)."""
from __future__ import annotations

import json
import sys
from itertools import product
from pathlib import Path
import numpy as np
from scipy.optimize import linprog

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tasks import inventory

LIVE = ROOT / "results"
TOL = 1e-12


def step1_vertices(p0, pA, pB, lock0A, lock0B, lockAB):
    """Enumerate extreme points of valid 3-world binary step-1 joint laws q(a0, aA, aB) in Delta_8."""
    # Variables: q_{a0,aA,aB} for (a0,aA,aB) in {0,1}^3 (index = 4*a0 + 2*aA + aB)
    # Constraints:
    # sum q = 1, q >= 0
    # sum_{aA,aB} q(1,aA,aB) = p0, sum_{a0,aB} q(a0,1,aB) = pA, sum_{a0,aA} q(a0,aA,1) = pB
    # locks: if lock0A -> q(a0,aA,aB)=0 whenever a0!=aA, etc.
    # For a small polytope in R^8, we can find all vertices by solving extreme rays / enumerating basic feasible solutions!
    A_eq = [
        [1.0] * 8,
        [1.0 if ((idx >> 2) & 1) == 1 else 0.0 for idx in range(8)],
        [1.0 if ((idx >> 1) & 1) == 1 else 0.0 for idx in range(8)],
        [1.0 if (idx & 1) == 1 else 0.0 for idx in range(8)],
    ]
    b_eq = [1.0, float(p0), float(pA), float(pB)]
    allowed = []
    for idx in range(8):
        a0, aA, aB = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        ok = True
        if lock0A and a0 != aA:
            ok = False
        if lock0B and a0 != aB:
            ok = False
        if lockAB and aA != aB:
            ok = False
        allowed.append(ok)
    # Enumerate subsets of allowed variables of size <= rank(A_eq_sub)
    idxs = [i for i, ok in enumerate(allowed) if ok]
    A_full = np.array(A_eq, dtype=float)[:, idxs]
    b_full = np.array(b_eq, dtype=float)
    # Remove redundant rows via QR / SVD
    u, s, vt = np.linalg.svd(A_full, full_matrices=False)
    rank = int(np.sum(s > 1e-12))
    # Choose independent rows
    indep_rows = []
    cur = np.zeros((0, len(idxs)))
    for r in range(A_full.shape[0]):
        cand = np.vstack([cur, A_full[r : r + 1]])
        if np.linalg.matrix_rank(cand, tol=1e-12) > len(indep_rows):
            indep_rows.append(r)
            cur = cand
    A_red = A_full[indep_rows]
    b_red = b_full[indep_rows]
    m = len(indep_rows)

    from itertools import combinations
    verts = []
    for cols in combinations(range(len(idxs)), m):
        sub = A_red[:, cols]
        if abs(np.linalg.det(sub)) < 1e-12:
            continue
        x_sub = np.linalg.solve(sub, b_red)
        if np.min(x_sub) < -1e-12:
            continue
        x_sub = np.maximum(0.0, x_sub)
        q = np.zeros(8, dtype=float)
        for c, val in zip(cols, x_sub):
            q[idxs[c]] = val
        # Check all original equations
        if np.max(np.abs(np.array(A_eq) @ q - np.array(b_eq))) > 1e-10:
            continue
        # Deduplicate
        if not any(np.max(np.abs(q - v)) < 1e-10 for v in verts):
            verts.append(q)
    return verts


def solve_step2_event(p0_r, pA_r, pB_r, y_fn, lock_pairs, q_step1):
    """
    For one step-1 event e1 (with step-2 shock averaged into y_fn(a0,aA,aB, b0,bA,bB)):
    Variables: joint distribution over response tables for the distinct step-2 prompts/calls!
    Each world w in {0, A, B} and route r in {0, 1} has a binary action b_{w,r} in {0, 1}.
    Lock constraints tie b_{w,r} == b_{w',r} whenever (w, r) and (w', r) are locked (mask or L3 byte-equal prompt at same history!).
    Group tied (w, r) variables into equivalence classes (at most 6 classes -> at most 2^6 = 64 tables!).
    """
    # Build union-find over 6 nodes: (0,0),(0,1),(1,0),(1,1),(2,0),(2,1)
    parent = list(range(6))
    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    def union(x, y):
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx
    for u, v in lock_pairs:
        union(u, v)
    roots = sorted({find(i) for i in range(6)})
    cid = {r: k for k, r in enumerate(roots)}
    node_cls = [cid[find(i)] for i in range(6)]
    K = len(roots)
    n_tab = 1 << K

    # Marginal probabilities for each equivalence class (verified identical across tied members)
    probs = [p0_r[0], p0_r[1], pA_r[0], pA_r[1], pB_r[0], pB_r[1]]
    cls_p = [None] * K
    for i in range(6):
        c = node_cls[i]
        if cls_p[c] is None:
            cls_p[c] = float(probs[i])
        else:
            assert abs(cls_p[c] - float(probs[i])) < 1e-10, f"Locked kernels differ: {cls_p[c]} vs {probs[i]}"

    # Constraint matrix: sum x = 1, and for each class c, sum_{tab: bit_c=1} x_tab = cls_p[c]
    A_eq = np.zeros((1 + K, n_tab), dtype=float)
    A_eq[0, :] = 1.0
    b_eq = np.zeros(1 + K, dtype=float)
    b_eq[0] = 1.0
    for c in range(K):
        for tab in range(n_tab):
            if (tab >> c) & 1:
                A_eq[1 + c, tab] = 1.0
        b_eq[1 + c] = cls_p[c]

    # Objective vector for each table given q_step1
    # For each (a0,aA,aB) with q_step1 > 0: table gives b0 = bit[node_cls[a0]], bA = bit[node_cls[2+aA]], bB = bit[node_cls[4+aB]]
    obj = np.zeros(n_tab, dtype=float)
    for idx in range(8):
        qw = q_step1[idx]
        if qw <= 0.0:
            continue
        a0, aA, aB = (idx >> 2) & 1, (idx >> 1) & 1, idx & 1
        c0, cA, cB = node_cls[a0], node_cls[2 + aA], node_cls[4 + aB]
        for tab in range(n_tab):
            b0 = (tab >> c0) & 1
            bA = (tab >> cA) & 1
            bB = (tab >> cB) & 1
            obj[tab] += qw * y_fn(a0, aA, aB, b0, bA, bB)

    lp_opts = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
    res_min = linprog(obj, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs", options=lp_opts)
    res_max = linprog(-obj, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs", options=lp_opts)
    assert res_min.success and res_max.success
    return float(res_min.fun), float(-res_max.fun)


def exact_l3_range_inventory(spec, kernels, wA, wB):
    """Exact sharp [min, max] of R_A - R_B over all Definition-7 (L3) replays on one Inventory instance."""
    # Step 1 (t=0): single history h=0
    p0_1 = float(kernels["orig"][0][0][1])
    pA_1 = float(kernels[wA][0][0][1])
    pB_1 = float(kernels[wB][0][0][1])

    lock0A_1 = bool(spec.masks[wA][0][0])
    lock0B_1 = bool(spec.masks[wB][0][0])
    # Cross-repair L3 lock at step 1: same history (h=0) and byte-identical prompt!
    lockAB_1 = (spec.prompts[wA][0][0] == spec.prompts[wB][0][0])

    verts = step1_vertices(p0_1, pA_1, pB_1, lock0A_1, lock0B_1, lockAB_1)
    assert verts, "No step-1 vertices!"

    nu1 = spec.shocks[0]  # step-1 shock probs
    nu2 = spec.shocks[1]  # step-2 shock probs
    n_e1 = len(nu1)
    n_e2 = len(nu2)

    # Precompute step-2 payoff delta(e1, a0,aA,aB, b0,bA,bB) = E_{e2}[(1-y0)*(yA - yB)]
    # History index at t=1 (step 2): idx1(a, e1) = a * n_e1 + e1
    # Terminal index: ((a * n_e1 + e1) * 2 + b) * n_e2 + e2
    y_arr = np.asarray(spec.y, dtype=float)

    best_min = float("inf")
    best_max = float("-inf")
    for q1 in verts:
        tot_min = 0.0
        tot_max = 0.0
        for e1, pe1 in enumerate(nu1):
            if pe1 <= 0.0:
                continue
            # Step-2 history indices for route r in {0, 1}
            h_r = [0 * n_e1 + e1, 1 * n_e1 + e1]
            p0_r = [float(kernels["orig"][1][h_r[0]][1]), float(kernels["orig"][1][h_r[1]][1])]
            pA_r = [float(kernels[wA][1][h_r[0]][1]), float(kernels[wA][1][h_r[1]][1])]
            pB_r = [float(kernels[wB][1][h_r[0]][1]), float(kernels[wB][1][h_r[1]][1])]

            # Lock pairs among nodes (0,0)=0, (0,1)=1, (A,0)=2, (A,1)=3, (B,0)=4, (B,1)=5
            locks = []
            for r in (0, 1):
                hr = h_r[r]
                if spec.masks[wA][1][hr]:
                    locks.append((r, 2 + r))
                if spec.masks[wB][1][hr]:
                    locks.append((r, 4 + r))
                # L3 lock: same history (r, e1) and byte-identical step-2 prompt between A and B!
                if spec.prompts[wA][1][hr] == spec.prompts[wB][1][hr]:
                    locks.append((2 + r, 4 + r))

            def make_yfn(e1_val):
                # Precompute terminal E_{e2}[(1-y0)*(yA-yB)] for all (a0,aA,aB,b0,bA,bB)
                # Actually cache per (a,b) -> vector over e2
                yvec = {}
                for a in (0, 1):
                    for b in (0, 1):
                        base = ((a * n_e1 + e1_val) * 2 + b) * n_e2
                        yvec[(a, b)] = y_arr[base : base + n_e2]
                def fn(a0, aA, aB, b0, bA, bB):
                    return float(np.dot(nu2, (1.0 - yvec[(a0, b0)]) * (yvec[(aA, bA)] - yvec[(aB, bB)])))
                return fn

            vmin, vmax = solve_step2_event(p0_r, pA_r, pB_r, make_yfn(e1), locks, q1)
            tot_min += float(pe1) * vmin
            tot_max += float(pe1) * vmax
        if tot_min < best_min:
            best_min = tot_min
        if tot_max > best_max:
            best_max = tot_max
    return best_min, best_max


def main():
    summary = {}
    tot_m1_rev = 0
    tot_l3_rev_of_m1 = 0
    tot_l3_rev_all = 0
    tot_l3_ordered_of_m1 = 0
    for model in ("qwen", "mistral"):
        rows = [json.loads(l) for l in (LIVE / model / "m1_heldout_inventory.jsonl").read_text().splitlines() if l.strip()]
        per_pair = {}
        for rec in rows:
            seed = rec["seed"]
            spec = inventory.build(seed)
            t1 = rec["temperatures"]["1.0"]
            kernels = t1["kernels"]
            for pair, pinfo in t1["pairs"].items():
                wA, wB = pair.split("/")
                lo, hi = exact_l3_range_inventory(spec, kernels, wA, wB)
                d = per_pair.setdefault(pair, {
                    "n": 0, "m1_ordered": 0, "m1_rev": 0, "m1_unres": 0,
                    "l3_rev_of_m1_rev": 0, "l3_rev_all": 0,
                    "l3_strict_A_of_m1_rev": 0, "l3_strict_B_of_m1_rev": 0,
                    "l3_rev_ge_1e3_of_m1_rev": 0,
                    "shared_step1": 0, "shared_step2": 0,
                    "mean_lo": 0.0, "mean_hi": 0.0,
                })
                d["n"] += 1
                d["mean_lo"] += lo
                d["mean_hi"] += hi
                if spec.prompts[wA][0][0] == spec.prompts[wB][0][0] and not (spec.masks[wA][0][0] and spec.masks[wB][0][0]):
                    d["shared_step1"] += 1
                if any(spec.prompts[wA][1][h] == spec.prompts[wB][1][h] and not (spec.masks[wA][1][h] and spec.masks[wB][1][h]) for h in range(len(spec.prompts[wA][1]))):
                    d["shared_step2"] += 1
                dec = pinfo["decision"]
                l3_is_rev = (lo < -TOL and hi > TOL)
                if l3_is_rev:
                    d["l3_rev_all"] += 1
                    tot_l3_rev_all += 1
                if dec.startswith("Certified Ordering"):
                    d["m1_ordered"] += 1
                elif dec == "Certified Executable Reversal":
                    d["m1_rev"] += 1
                    tot_m1_rev += 1
                    if l3_is_rev:
                        d["l3_rev_of_m1_rev"] += 1
                        tot_l3_rev_of_m1 += 1
                        if lo <= -1e-3 and hi >= 1e-3:
                            d["l3_rev_ge_1e3_of_m1_rev"] += 1
                    elif lo > TOL:
                        d["l3_strict_A_of_m1_rev"] += 1
                        tot_l3_ordered_of_m1 += 1
                    elif hi < -TOL:
                        d["l3_strict_B_of_m1_rev"] += 1
                        tot_l3_ordered_of_m1 += 1
                else:
                    d["m1_unres"] += 1
        for pair, d in per_pair.items():
            d["mean_lo"] /= d["n"]
            d["mean_hi"] /= d["n"]
        summary[model] = per_pair

    out = {
        "totals": {
            "total_inventory_pairs": 1440,
            "m1_locked_reversals": tot_m1_rev,
            "l3_surviving_of_m1_reversals": tot_l3_rev_of_m1,
            "l3_eliminated_strict_ordered_of_m1_reversals": tot_l3_ordered_of_m1,
            "l3_reversals_across_all_1440": tot_l3_rev_all,
        },
        "by_model": summary,
    }
    (ROOT / "results/diagnostics/inventory_l3_exact.json").write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out["totals"], indent=2))
    for model in ("qwen", "mistral"):
        print(f"\n=== {model.upper()} INVENTORY ===")
        for pair, d in summary[model].items():
            print(f"  {pair:24s}: M1_rev={d['m1_rev']:3d} -> L3_rev={d['l3_rev_of_m1_rev']:3d} (all={d['l3_rev_all']:3d}, >=1e-3={d['l3_rev_ge_1e3_of_m1_rev']:3d}, elimA={d['l3_strict_A_of_m1_rev']:3d}, elimB={d['l3_strict_B_of_m1_rev']:3d}) | shared=(s1:{d['shared_step1']}, s2:{d['shared_step2']}) | pooled_L3=[{d['mean_lo']:+.6f}, {d['mean_hi']:+.6f}]")


if __name__ == "__main__":
    main()
