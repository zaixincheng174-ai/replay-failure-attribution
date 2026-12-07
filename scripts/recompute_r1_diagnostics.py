"""Independent CPU recomputation of Nightmare R1 diagnostics from archived M1/M2 JSONL files."""
from __future__ import annotations

import json
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import solver
from tasks import inventory, sqlite_agent

ROOT = Path(__file__).resolve().parents[1] / "results"
OUT = Path(__file__).resolve().parents[1] / "results/diagnostics/r1_diagnostics.json"


def exact_token_gumbel_pair_law(logw0: list[list[float]], logw1: list[list[float]]) -> np.ndarray:
    """Exact analytical joint distribution P(A0=i, A1=j) when every token ID shares ONE common Gumbel noise."""
    tok_act = []
    lw0_flat, lw1_flat = [], []
    for a, (g0, g1) in enumerate(zip(logw0, logw1)):
        for x0, x1 in zip(g0, g1):
            tok_act.append(a)
            lw0_flat.append(float(x0))
            lw1_flat.append(float(x1))
    m = len(logw0)
    k = len(tok_act)
    w0 = np.exp(np.array(lw0_flat) - max(lw0_flat))
    w1 = np.exp(np.array(lw1_flat) - max(lw1_flat))
    w0 = w0 / w0.sum()
    w1 = w1 / w1.sum()

    joint = np.zeros((m, m), dtype=float)
    for u in range(k):
        au = tok_act[u]
        if w0[u] <= 0.0:
            continue
        for v in range(k):
            av = tok_act[v]
            if w1[v] <= 0.0:
                continue
            if u == v:
                denom = np.sum(np.maximum(w0 / w0[u], w1 / w1[u]))
                joint[au, av] += 1.0 / denom
            else:
                alpha = w0 / w0[u]
                beta = w1 / w1[v]
                lo = float(alpha[v])
                hi = float(1.0 / beta[u]) if beta[u] > 0 else float("inf")
                if lo >= hi:
                    continue
                others = [t for t in range(k) if t != u and t != v]
                bps = [lo, hi]
                for t in others:
                    if beta[t] > 0:
                        r_t = float(alpha[t] / beta[t])
                        if lo < r_t < hi:
                            bps.append(r_t)
                bps.sort()
                prob_uv = 0.0
                for b0, b1 in zip(bps[:-1], bps[1:]):
                    if b1 <= b0:
                        continue
                    mid = 0.5 * (b0 + b1) if np.isfinite(b1) else b0 + 1.0
                    c = 1.0
                    d = 1.0
                    for t in others:
                        if alpha[t] >= beta[t] * mid:
                            c += float(alpha[t])
                        else:
                            d += float(beta[t])
                    val_lo = 1.0 / (c + d * b0)
                    val_hi = 0.0 if not np.isfinite(b1) else 1.0 / (c + d * b1)
                    prob_uv += (val_lo - val_hi) / d
                joint[au, av] += prob_uv
    return joint


def token_gumbel_rescue(spec, kernels_t1: dict, w: str, mlp_by_pm: dict) -> float:
    """Exact rescue R_w under step-indexed shared per-token Gumbel-Max noise."""
    horizon = len(spec.menus)
    # Index histories using solver.history_levels indexing:
    # next index at step t<T-1: idx_next = (idx * menu + a) * n_shock + e; at t=T-1: idx * menu + a
    dist = {(0, 0): 1.0}
    for t in range(horizon):
        nxt = {}
        menu_sz = spec.menus[t]
        shocks = spec.shocks[t] if t < horizon - 1 else None
        n_e = len(shocks) if shocks is not None else 1
        for (i0, iw), mass in dist.items():
            if mass == 0.0:
                continue
            if i0 == iw and spec.masks[w][t][i0]:
                p0 = np.array(kernels_t1["orig"][t][i0], dtype=float)
                cpl = np.diag(p0)
            else:
                lw0 = mlp_by_pm[(spec.prompts["orig"][t][i0], menu_sz)]
                lww = mlp_by_pm[(spec.prompts[w][t][iw], menu_sz)]
                cpl = exact_token_gumbel_pair_law(lw0, lww)
            for a0 in range(menu_sz):
                for aw in range(menu_sz):
                    p_pair = float(cpl[a0, aw])
                    if p_pair <= 0.0:
                        continue
                    if shocks is not None:
                        for e, pe in enumerate(shocks):
                            if pe <= 0.0:
                                continue
                            k_next = ((i0 * menu_sz + a0) * n_e + e, (iw * menu_sz + aw) * n_e + e)
                            nxt[k_next] = nxt.get(k_next, 0.0) + mass * p_pair * float(pe)
                    else:
                        k_next = (i0 * menu_sz + a0, iw * menu_sz + aw)
                        nxt[k_next] = nxt.get(k_next, 0.0) + mass * p_pair
        dist = nxt
    rescue = 0.0
    for (i0, iw), mass in dist.items():
        if spec.y[i0] == 0 and spec.y[iw] == 1:
            rescue += mass
    return float(rescue)


def main():
    diag = {}

    # 1. Cross-repair same-prompt bound on Mistral Inventory verify_fix vs joint_fix
    #    PLUS programmatic verification of byte-identical step-2 prompts on all 120 held-out seeds
    #    and sharp pooled (L3) range for verify_fix minus joint_fix on M2 kernels.
    m2_mis_inv = [json.loads(line) for line in (ROOT / "mistral/m2_all_inventory.jsonl").read_text().splitlines() if line.strip()]
    bounds_mis = []
    sharp_l3_min = []
    sharp_l3_max = []
    all_step2_identical = True
    all_qwen_disjoint = True
    for rec in m2_mis_inv:
        spec = inventory.build(rec["seed"])
        if spec.prompts["verify_fix"][1] != spec.prompts["joint_fix"][1]:
            all_step2_identical = False
        if not (spec.prompts["verify_fix"][0] == spec.prompts["orig"][0] and spec.prompts["route_alt"][1] == spec.prompts["orig"][1]):
            all_qwen_disjoint = False
        k_t1 = rec["temperatures"]["1.0"]["kernels"]
        p0_r = float(k_t1["orig"][0][0][1])
        pA_r = float(k_t1["verify_fix"][0][0][1])  # equals p0_r (step 1 untouched)
        pB_r = float(k_t1["joint_fix"][0][0][1])
        bounds_mis.append(min(pA_r + pB_r, 2.0 - pA_r - pB_r))

        # Sharp (L3) bounds for R_A - R_B on this 2-step instance:
        # Since verify_fix is untouched at step 1 (A1^A = A1^0), and verify_fix & joint_fix share
        # identical step-2 prompts (L3), on A1^B = A1^0 we have A2^B = A2^A so Y^A - Y^B = 0!
        # Thus Y^A - Y^B is nonzero ONLY when A1^0 != A1^B!
        # For each step-1 coupling of (A1^0, A1^B) (parameterized by q11 = P(A1^0=1, A1^B=1) in
        # [max(0, p0_r+pB_r-1), min(p0_r, pB_r)]), we get exact weights on the two disagreeing route pairs:
        #   w01 = P(A1^0=0, A1^B=1) = pB_r - q11
        #   w10 = P(A1^0=1, A1^B=0) = p0_r - q11
        # Given (A1^0=r0, A1^B=rB) with r0 != rB and shock e (prob 0.5 each), let:
        #   s0(r0, e) = P(Y^0=1 | r0, e)  [from orig step-2 kernel]
        #   sA(r0, e) = P(Y^A=1 | r0, e)  [from verify_fix step-2 kernel at route r0]
        #   sB(rB, e) = P(Y^B=1 | rB, e)  [from joint_fix step-2 kernel at route rB]
        # Note Y^0, Y^A, Y^B are binary indicators driven by fresh U_2; across the 2 shock values e in {0,1},
        # the 4 step-2 Bernoulli margins (orig at r=0, orig at r=1, verif at r=0, verif at r=1) are coupled
        # on the SAME fresh U_2! Optimizing exact min/max over all 2^4 = 16 deterministic binary response tables
        # (equivalently linear program over 16 atoms matching the 4 Bernoulli marginals!) at both endpoints of q11
        # gives the EXACT sharp (L3) min and max of R_A - R_B!
        from scipy.optimize import linprog
        q11_lo = max(0.0, p0_r + pB_r - 1.0)
        q11_hi = min(p0_r, pB_r)
        inst_min, inst_max = float("inf"), float("-inf")
        for q11 in (q11_lo, q11_hi):
            w01 = max(0.0, pB_r - q11)
            w10 = max(0.0, p0_r - q11)
            val_lo = 0.0
            val_hi = 0.0
            for e, pe in enumerate(spec.shocks[0]):
                # Success probs at (route r, shock e): idx = (0*2 + r)*2 + e
                def succ_prob(pol, r):
                    h_idx = r * 2 + e
                    probs = k_t1[pol][1][h_idx]
                    return sum(float(probs[a]) * int(spec.y[h_idx * 2 + a]) for a in range(2))
                # 4 binary variables: Z0 = Y^0(r=0,e), Z1 = Y^0(r=1,e), V0 = Y^{vf}(r=0,e), V1 = Y^{vf}(r=1,e)
                # (Since joint_fix has identical step-2 prompt/kernel as verify_fix under (L3), Y^{jf}(r,e) = V_r!)
                marg = [succ_prob("orig", 0), succ_prob("orig", 1), succ_prob("verify_fix", 0), succ_prob("verify_fix", 1)]
                # Build 16 atoms (z0, z1, v0, v1) in {0,1}^4
                A_eq = np.zeros((5, 16), dtype=float)
                c_vec = np.zeros(16, dtype=float)
                for idx in range(16):
                    z0 = (idx >> 3) & 1
                    z1 = (idx >> 2) & 1
                    v0 = (idx >> 1) & 1
                    v1 = idx & 1
                    A_eq[0, idx] = 1.0
                    A_eq[1, idx] = z0
                    A_eq[2, idx] = z1
                    A_eq[3, idx] = v0
                    A_eq[4, idx] = v1
                    # On (r0=0, rB=1): Y^0=z0, Y^A=v0, Y^B=v1 -> 1{Y^0=0}(Y^A - Y^B) = (1-z0)*(v0 - v1)
                    # On (r0=1, rB=0): Y^0=z1, Y^A=v1, Y^B=v0 -> 1{Y^0=0}(Y^A - Y^B) = (1-z1)*(v1 - v0)
                    c_vec[idx] = pe * (w01 * (1 - z0) * (v0 - v1) + w10 * (1 - z1) * (v1 - v0))
                b_eq = np.array([1.0] + marg, dtype=float)
                lp_opts = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}
                res_min = linprog(c_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs", options=lp_opts)
                res_max = linprog(-c_vec, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs", options=lp_opts)
                assert res_min.success and res_max.success
                val_lo += float(res_min.fun)
                val_hi += float(-res_max.fun)
            inst_min = min(inst_min, val_lo)
            inst_max = max(inst_max, val_hi)
        sharp_l3_min.append(inst_min)
        sharp_l3_max.append(inst_max)

    diag["mistral_cross_repair_prompt_invariance"] = {
        "pair": "verify_fix/joint_fix",
        "n_instances": len(bounds_mis),
        "step2_prompts_byte_identical_all_120": all_step2_identical,
        "pooled_upper_bound_abs_RA_minus_RB": float(np.mean(bounds_mis)),
        "max_instance_bound": float(np.max(bounds_mis)),
        "min_instance_bound": float(np.min(bounds_mis)),
        "sharp_pooled_L3_range_A_minus_B": [float(np.mean(sharp_l3_min)), float(np.mean(sharp_l3_max))],
    }
    diag["qwen_verify_fix_vs_route_alt_prompt_overlap"] = {
        "pair": "verify_fix/route_alt",
        "verify_fix_edited_steps": [2],
        "route_alt_edited_steps": [1],
        "disjoint_edited_steps_verified_all_120": all_qwen_disjoint,
        "identical_edited_prompt_conflict": not all_qwen_disjoint,
    }

    # 2. Augmented exact-kernel reversal count (locked + 4 named baselines) vs prespecified (locked only)
    aug_summary = {}
    tot_ord = tot_prespec_rev = tot_prespec_unres = tot_aug_rev = tot_aug_unres = 0
    newly_reversed = []
    for model in ("qwen", "mistral"):
        for task in ("inventory", "sqlite"):
            rows = [json.loads(line) for line in (ROOT / f"{model}/m1_heldout_{task}.jsonl").read_text().splitlines() if line.strip()]
            ord_c = pr_rev = pr_unr = au_rev = au_unr = 0
            for rec in rows:
                t1 = rec["temperatures"]["1.0"]
                for pair, pinfo in t1["pairs"].items():
                    dec = pinfo["decision"]
                    if dec.startswith("Certified Ordering"):
                        ord_c += 1
                    elif dec == "Certified Executable Reversal":
                        pr_rev += 1
                        au_rev += 1
                    else:
                        pr_unr += 1
                        vals = [(f"locked_{i+1}", float(v)) for i, v in enumerate(pinfo["locked_A_minus_B"])]
                        for bk, bv in pinfo["baseline_A_minus_B"].items():
                            vals.append((bk, float(bv)))
                        pos = [x for x in vals if x[1] > 1e-12]
                        neg = [x for x in vals if x[1] < -1e-12]
                        if pos and neg:
                            au_rev += 1
                            newly_reversed.append({
                                "model": model, "task": task, "seed": rec["seed"], "pair": pair,
                                "max_pos": max(pos, key=lambda x: x[1]),
                                "min_neg": min(neg, key=lambda x: x[1]),
                            })
                        else:
                            au_unr += 1
            aug_summary[f"{model}/{task}"] = {
                "ordered": ord_c,
                "prespec_reversal": pr_rev,
                "prespec_unresolved": pr_unr,
                "augmented_reversal": au_rev,
                "augmented_unresolved": au_unr,
            }
            tot_ord += ord_c
            tot_prespec_rev += pr_rev
            tot_prespec_unres += pr_unr
            tot_aug_rev += au_rev
            tot_aug_unres += au_unr

    diag["augmented_exact_decisions"] = {
        "by_model_task": aug_summary,
        "totals": {
            "ordered": tot_ord,
            "prespec_reversal": tot_prespec_rev,
            "prespec_unresolved": tot_prespec_unres,
            "augmented_reversal": tot_aug_rev,
            "augmented_unresolved": tot_aug_unres,
            "newly_resolved_by_named_baselines": len(newly_reversed),
        },
        "newly_reversed_examples": newly_reversed,
    }

    # 3. Action-level vs Token-level Gumbel-Max sensitivity across all 2,400 pairs
    gumbel_sens = {}
    for model in ("qwen", "mistral"):
        for task in ("inventory", "sqlite"):
            rows = [json.loads(line) for line in (ROOT / f"{model}/m1_heldout_{task}.jsonl").read_text().splitlines() if line.strip()]
            strict_reversals = 0
            tie_to_signed = 0
            signed_to_tie = 0
            total_pairs = 0
            max_abs_diff = 0.0
            for rec in rows:
                seed = rec["seed"]
                spec = inventory.build(seed) if task == "inventory" else sqlite_agent.build(seed)
                t1 = rec["temperatures"]["1.0"]
                mlp_by_pm = {(entry["prompt"], int(entry["menu"])): entry["log_weights"] for entry in rec["menu_logprobs"]}
                repairs = [w for w in spec.prompts.keys() if w != "orig"]
                r_tok = {w: token_gumbel_rescue(spec, t1["kernels"], w, mlp_by_pm) for w in repairs}
                for pair, pinfo in t1["pairs"].items():
                    wa, wb = pair.split("/")
                    diff_act = float(pinfo["baseline_A_minus_B"]["gumbel_max"])
                    diff_tok = r_tok[wa] - r_tok[wb]
                    delta = abs(diff_tok - diff_act)
                    if delta > max_abs_diff:
                        max_abs_diff = delta
                    s_act = 1 if diff_act > 1e-12 else (-1 if diff_act < -1e-12 else 0)
                    s_tok = 1 if diff_tok > 1e-12 else (-1 if diff_tok < -1e-12 else 0)
                    if s_act * s_tok == -1:
                        strict_reversals += 1
                    elif s_act == 0 and s_tok != 0:
                        tie_to_signed += 1
                    elif s_act != 0 and s_tok == 0:
                        signed_to_tie += 1
                    total_pairs += 1
            gumbel_sens[f"{model}/{task}"] = {
                "total_pairs": total_pairs,
                "strict_sign_reversals": strict_reversals,
                "tie_to_signed_changes": tie_to_signed,
                "signed_to_tie_changes": signed_to_tie,
                "total_three_label_changes": strict_reversals + tie_to_signed + signed_to_tie,
                "max_abs_contrast_diff": float(max_abs_diff),
            }
    diag["action_vs_token_gumbel_sensitivity"] = gumbel_sens

    OUT.write_text(json.dumps(diag, indent=2))
    print(json.dumps(diag, indent=2))


if __name__ == "__main__":
    main()
