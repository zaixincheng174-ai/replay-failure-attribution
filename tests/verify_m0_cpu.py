"""Compute checks from fixtures, live SQLite statements and CPU synthetic CLI outputs."""

import argparse
from collections import Counter
from fractions import Fraction as F
from itertools import product
from pathlib import Path
import json
import re
import subprocess
import sys
import time
import tempfile
import numpy as np
_SRC = str(Path(__file__).resolve().parents[1] / 'src')
if _SRC not in sys.path:
    sys.path.insert(0, _SRC)
from solver import (
    AgentTreeInstance,
    TIERS,
    marginal_tiers,
    TOL,
    history_levels,
    solve_bicausal_dp,
    solve_full_path_lp,
    executable_rescue,
    solve_per_trace_greedy,
    solve_per_trace_lp,
    contracted_forest_sampler,
    trace_probability,
    paired_levels,
    simulate_counts,
    confidence_regions,
    solve_finite_sample_bounds,
    test_heldout_reversal_ci,
    replay,
    hall_avoidable,
    highs,
    named_ci,
    ordering,
)
from llm_runner import save, TASKS, SIZES, RULES, BASELINES, FIXTURE_SPLITS, CHECK_TEMPS

ROOT = Path(__file__).resolve().parent
REPO_ROOT = Path(__file__).resolve().parents[1]


def error(x, y):
    return float(np.max(np.abs(np.asarray(x, dtype=float) - np.asarray(y, dtype=float))))


def fixture(menus, shocks, worlds, policy, mask, y):
    levels = history_levels(menus, tuple(map(len, shocks)))
    kernels = {
        w: [np.array([policy(w, t, h) for h in hs], float) for t, hs in enumerate(levels[:-1])]
        for w in worlds
    }
    masks = {
        w: [np.array([mask(w, t, h) for h in hs], bool) for t, hs in enumerate(levels[:-1])]
        for w in worlds
    }
    return AgentTreeInstance(menus, shocks, kernels, masks, np.array([y(h) for h in levels[-1]]))


def chsh():
    def prob(w, t, h):
        if t == 0:
            return {"orig": [0.5, 0.5, 0, 0], "A": [0, 0, 1, 0], "B": [0, 0, 0, 1]}[w]
        if t == 1:
            return [0.5, 0.5] if w == "A" else [1, 0]
        return [1, 0] if w == "B" else [0.5, 0.5]

    def evaluator(h):
        (route, _), (z, _), (a, e) = h
        k, f = divmod(e, 2)
        if route < 2:
            return a if k == route else 1
        return a ^ (k * z) if route == 2 else f

    tr = fixture(
        (4, 2, 2),
        ((1.0,), (1.0,), (1 / 16, 7 / 16, 1 / 16, 7 / 16)),
        ("orig", "A", "B"),
        prob,
        lambda *x: False,
        evaluator,
    )

    def rational(response):
        ra = F(0)
        rb = F(0)
        for x, z, k, f, u in product(range(2), repeat=5):
            mass = F(7 if f else 1, 128)
            a, b = response(x, z, u)
            e = k * 2 + f

            def y(r, j, i):
                return evaluator(((r, 0), (j, 0), (i, e)))

            failed = 1 - y(x, 0, a)
            ra += mass * failed * y(2, z, b)
            rb += mass * failed * y(3, 0, 0)
        return ra, rb

    local = []
    joint = []
    B = set()
    for tab in product(range(2), repeat=4):
        a, b = rational(lambda x, z, u: (tab[x] ^ u, tab[2 + z] ^ u))
        local.append(a)
        B.add(b)
        a, b = rational(lambda x, z, u: (u, u ^ tab[x * 2 + z]))
        joint.append(a)
        B.add(b)
    expected = [F(0), F(1, 4), F(1, 16), F(3, 16), F(7, 32)]
    actual = [min(joint), max(joint), min(local), max(local), B.pop()]
    assert not B and actual == expected
    errors = []
    for w, target in [("A", expected[:2]), ("B", [expected[-1]] * 2)]:
        for fn in (solve_bicausal_dp, solve_full_path_lp):
            errors.append(error(fn(tr, w)["rescue"], target))
    assert max(errors) < TOL
    return dict(
        rational=[str(v) for v in actual], response_tables=16, pair_tables=16, max_error=max(errors)
    )


def odd_cycle():
    tr = fixture(
        (2, 2),
        ((1.0,), (1.0,)),
        ("orig", "A"),
        lambda w, t, h: [1 / 3, 2 / 3] if not t else [0.5, 0.5],
        lambda w, t, h: w == "A" and t == 1 and h[0][0] == 0,
        lambda h: h[-1][0],
    )
    atoms = list(product(range(2), repeat=3))
    exact = []
    grid = []
    for a in (F(0), F(1, 3)):
        J = ((a, F(1, 3) - a), (F(1, 3) - a, F(1, 3) + a))
        for x, u, v in atoms:
            z = [x, u]
            z2 = [x, v]
            # Symmetrize a response table and its complement to preserve both fair margins.
            exact.append(
                sum(J[i][j] * int(z[i] != z2[j]) / 2 for i, j in product(range(2), repeat=2))
            )
    A = np.stack([np.ones(8), *np.array(atoms).T])
    for a in np.linspace(0, 1 / 3, 101):
        J = np.array([[a, 1 / 3 - a], [1 / 3 - a, 1 / 3 + a]])
        c = [
            sum(
                J[i, j] * int((x, u)[i] == 0 and (x, v)[j] == 1)
                for i, j in product(range(2), repeat=2)
            )
            for x, u, v in atoms
        ]
        grid.append(-highs(-np.array(c), A_eq=A, b_eq=[1, 0.5, 0.5, 0.5]).fun)
    dp = solve_bicausal_dp(tr, "A")["rescue"]
    lp = solve_full_path_lp(tr, "A")["rescue"]
    assert max(exact) == F(1, 3)
    err = max(error(max(grid), 1 / 3), error(dp, lp), error(dp[1], 0.5))
    assert err < TOL
    return dict(
        bicausal=dp[1],
        local_exact=str(max(exact)),
        local_grid=max(grid),
        grid_count=len(grid),
        max_error=err,
    )


def random_tree(seed):
    rng = np.random.default_rng(seed)
    T = 2 + seed % 2
    menus = (2,) * (T - 1) + (3 if seed % 7 == 0 else 2,)
    shocks = tuple((0.5, 0.5) if t < T - 1 else (1.0,) for t in range(T))
    hs = history_levels(menus, tuple(map(len, shocks)))
    kernels = {}
    masks = {}
    for w in ("orig", "A", "B"):
        kernels[w] = []
        masks[w] = []
        for t, (hist, m) in enumerate(zip(hs, menus)):
            n = len(hist)
            weight = rng.integers(1, 8, (n, m)).astype(float)
            if seed % 4 == 0:
                weight[:, 0] = 2
                weight[:, -1] = 4
            if seed % 5 == 0 and n > 1:
                weight[::3, 0] = 0
            p = weight / weight.sum(1)[:, None]
            mask = (rng.random(n) < 0.5) if w != "orig" else np.zeros(n, bool)
            if w != "orig":
                p[mask] = kernels["orig"][t][mask]
            kernels[w].append(p)
            masks[w].append(mask)
    y = rng.integers(2, size=len(hs[-1]))
    if seed % 4 == 0:
        y = np.array([h[-1][0] % 2 for h in hs[-1]])
    return AgentTreeInstance(menus, shocks, kernels, masks, y)


def gluing(tree, wA, wB, planA, planB):
    idx = {(0, 0, 0): 1.0}
    maxerr = 0.0
    for t, (m, nu) in enumerate(zip(tree.menus, tree.shocks)):
        l, r = tree.paired[t]
        lookup = {tuple(k): i for i, k in enumerate(zip(l, r))}
        nxt = {}
        for (h, i, j), mass in idx.items():
            qa = planA[t][lookup[h, i]]
            qb = planB[t][lookup[h, j]]
            p = tree.kernels["orig"][t][h]
            J = np.divide(
                qa[:, :, None] * qb[:, None, :],
                p[:, None, None],
                out=np.zeros((m, m, m)),
                where=p[:, None, None] > 0,
            )
            maxerr = max(maxerr, error(J.sum(2), qa), error(J.sum(1), qb))
            for a, b, c in np.argwhere(J > 0):
                for e, pe in enumerate(nu):
                    nxt[tuple((v * m + z) * len(nu) + e for v, z in zip((h, i, j), (a, b, c)))] = (
                        mass * J[a, b, c] * pe
                    )
        idx = nxt
    rescue = np.zeros(2)
    for (h, i, j), p in idx.items():
        rescue += p * (1 - tree.y[h]) * tree.y[[i, j]]
    return rescue, max(maxerr, abs(sum(idx.values()) - 1))


def check_trace_maps(tree, w, trace, maps, target, use_mask):
    # One fixed factual trace determines each star center in advance. Split the factual
    # action interval between repair actions using q, and fill its complement with the
    # residual marginal. Untouched off-center factual maps may use the same repair table.
    err = 0.0
    for value, steps in zip(target, maps):
        idx = 0
        mass = np.ones(1)
        for t, (a, e) in enumerate(trace):
            m = tree.menus[t]
            k = len(tree.shocks[t])
            original = tree.kernels["orig"][t][idx]
            rho = original[a]
            p = tree.kernels[w][t]
            q = steps[t]
            residual = p - rho * q
            err = max(err, float(np.maximum(0, -residual).max()), error(q.sum(1), 1))
            if rho < 1:
                rest = residual / (1 - rho)
                err = max(err, error(rest.sum(1), 1))
            if use_mask and tree.masks[w][t][idx]:
                err = max(err, error(q[idx], np.eye(m)[a]))
            # Lengths of the subintervals inside the factual action interval.
            cuts = np.column_stack([np.zeros(len(q)), np.cumsum(rho * q, axis=1)])
            masses = np.zeros((len(q), m, k))
            masses[:, :, e] = mass[:, None] * np.diff(cuts, axis=1) / rho
            mass = masses.ravel()
            idx = (idx * m + a) * k + e
        err = max(err, error(mass @ tree.y, value))
    return err


def random_checks(n=100):
    discrepancy = pertrace = local_trace = outside = glue_err = 0.0
    trace_n = 0
    hall_n = 0
    mode_n = 0
    rng = np.random.default_rng(31819)
    for s in range(n):
        tr = random_tree(100 + s)
        for mask in (False, True):
            dp = solve_bicausal_dp(tr, "A", mask)
            lp = solve_full_path_lp(tr, "A", mask)
            discrepancy = max(discrepancy, error(dp["rescue"], lp["rescue"]))
            mode_n += 1
            if s < 50:
                failing = [h for i, h in enumerate(tr.histories[-1]) if tr.y[i] == 0]
                for pos in rng.permutation(len(failing)):
                    h = failing[pos]
                    try:
                        trace_probability(tr, h)
                    except ValueError:
                        continue
                    v, maps = solve_per_trace_greedy(tr, "A", h, mask, return_maps=True)
                    local_trace = max(local_trace, check_trace_maps(tr, "A", h, maps, v, mask))
                    pertrace = max(pertrace, error(v, solve_per_trace_lp(tr, "A", h, mask)))
                    trace_n += 1
                    break
            # Every terminal cell's minimum follows from rescue extrema and fixed marginals.
            L, U = dp["rescue"]
            p0, pA = dp["original_accuracy"], dp["repair_accuracy"]
            for bad, val in [
                ((0, 1), L),
                ((1, 0), L - dp["lift"]),
                ((1, 1), pA - U),
                ((0, 0), 1 - p0 - U),
            ]:
                assert hall_avoidable(tr, "A", bad, mask) == (abs(val) < TOL)
                hall_n += 1
        if s < 50:
            other = solve_bicausal_dp(tr, "B")
            for w, ans in [("A", dp), ("B", other)]:
                low, high = ans["rescue"]
                for rule in set(RULES + BASELINES):
                    value = executable_rescue(tr, w, rule)
                    outside = max(outside, low - value, value - high)
            for i, j in [(0, 1), (1, 0)]:
                vals, err = gluing(tr, "A", "B", dp["couplings"][i], other["couplings"][j])
                glue_err = max(glue_err, err, error(vals, [dp["rescue"][i], other["rescue"][j]]))
    assert n < 50 or trace_n == 100
    err = max(discrepancy, pertrace, local_trace, outside, glue_err)
    assert err < TOL, (discrepancy, pertrace, outside, glue_err)
    return dict(
        instances=n,
        masked_and_unmasked_solves=mode_n,
        dp_lp_error=discrepancy,
        per_trace_comparisons=trace_n,
        per_trace_error=pertrace,
        per_trace_local_error=local_trace,
        witness_instances=min(n, 50),
        max_witness_violation=outside,
        gluing_error=glue_err,
        hall_checks=hall_n,
        max_error=err,
    )


def forest():
    # One masked root transition; next step contracts one diagonal identity and retains
    # a nontrivial edge off the diagonal. Include all vertices including unreachable ones.
    tr = fixture(
        (2, 2),
        ((1.0,), (1.0,)),
        ("orig", "A"),
        lambda w, t, h: [0.5, 0.5] if t or w == "orig" else [0.75, 0.25],
        lambda w, t, h: w == "A" and t == 1 and h[0][0] == 0,
        lambda h: h[-1][0],
    )
    optimal = solve_bicausal_dp(tr, "A")
    root, second = optimal["couplings"][1]
    err = 0.0
    edges = 0
    for t, J, active in [(0, root, [True]), (1, second, root.ravel() > 0)]:
        alias, draw, atoms = contracted_forest_sampler(tr, "A", t, active, J)
        law = atoms()
        err = max(err, abs(sum(p for _, p in law) - 1))
        for i in np.flatnonzero(active):
            l, r = tr.paired[t]
            a = alias("orig", l[i])
            b = alias("A", r[i])
            observed = np.zeros((2, 2))
            for table, p in law:
                observed[table[a], table[b]] += p
            err = max(err, error(observed, J[i]))
            edges += 1
        # Project a single discrete draw on all incident edges.
        table = draw(np.random.default_rng(917).random())
        assert any(tab == table and p > 0 for tab, p in law)
    assert err < TOL
    return dict(reconstructed_edges=edges, optimal_rescue=optimal["rescue"][1], max_error=err)


def reversal():
    def policy(w, t, h):
        if t == 0:
            return [0.5, 0.5]
        if t == 1:
            return [0.25, 0.75] if (w, h[0][0]) in (("A", 1), ("B", 0)) else [0.5, 0.5]
        return [0.0, 1.0] if h[1][0] else [1.0, 0.0]

    tr = fixture(
        (2, 2, 2),
        ((1.0,), (0.5, 0.5), (1.0,)),
        ("orig", "A", "B"),
        policy,
        lambda w, t, h: w != "orig" and (t != 1 or (w, h[0][0]) in (("A", 0), ("B", 1))),
        lambda h: h[-1][0],
    )
    pairs = [("reverse", "common_icdf"), ("common_icdf", "reverse")]
    vals = [[executable_rescue(tr, w, s) for w, s in zip(("A", "B"), pair)] for pair in pairs]
    expected = [[0.25, 0.125], [0.125, 0.25]]
    err = error(vals, expected)
    assert err < TOL
    rng = np.random.default_rng(183)
    yy = [replay(tr, ["orig", "A", "B"], ["common_icdf", *pair], 2000, rng) for pair in pairs]
    decision = test_heldout_reversal_ci([(1 - u[0]) * (u[1] - u[2]) for u in yy])
    assert decision["decision"] == "Certified Executable Reversal"
    assert test_heldout_reversal_ci([np.zeros(100), np.zeros(100)])["decision"] == "Unresolved"
    assert ordering(named_ci([-0.3, 0.2], [0.1, 0.4])) == "Unresolved"
    assert ordering(named_ci([0.1, 0.2], [0.2, 0.3])) == "Certified Ordering (B>A)"
    assert ordering(named_ci([-0.6, -0.4], [-0.3, -0.2])) == "Certified Ordering (A>B)"
    return dict(
        exact_rescues=vals,
        lifts=[tr.success(w) - tr.success("orig") for w in ("A", "B")],
        rules=pairs,
        heldout=decision,
        max_error=err,
    )


def quotient():
    tr = fixture(
        (2, 2),
        ((1.0,), (1.0,)),
        ("orig", "A"),
        lambda w, t, h: [0.5, 0.5] if t else ([1.0, 0.0] if w == "orig" else [0.0, 1.0]),
        lambda w, t, h: w == "A" and t == 1,
        lambda h: h[-1][0],
    )

    def reduced(keep_flag):
        from solver import transport

        def recurse(t, equal):
            if t == 1:
                cost = np.array([[0.0, 1.0], [0.0, 0.0]])
            else:
                cost = np.array(
                    [[recurse(1, equal and a == b) for b in range(2)] for a in range(2)]
                )
            # phi collapses the two routes. All policies and rewards are phi-measurable.
            enforce = t == 1 and (equal if keep_flag else True)
            return transport(
                cost[None],
                tr.kernels["orig"][t][:1],
                tr.kernels["A"][t][:1],
                np.array([enforce]),
                True,
            )[0][0]

        return recurse(0, True)

    vals = [solve_bicausal_dp(tr, "A")["rescue"][1], reduced(False), reduced(True)]
    err = error(vals, [0.5, 0, 0.5])
    assert err < TOL
    return dict(full=vals[0], naive=vals[1], with_equality=vals[2], max_error=err)


def coverage():
    rng = np.random.default_rng(41343)

    def make(flat):
        def prob(w, t, h):
            if t == 0:
                return [0.975, 0.025]
            p = {"orig": 0.16, "A": 0.24, "B": 0.24 if flat else 0.9}[w] + 0.04 * h[0][1]
            return [1 - p, p]

        return fixture(
            (2, 2),
            ((0.5, 0.5), (1.0,)),
            ("orig", "A", "B"),
            prob,
            lambda w, t, h: w != "orig" and t == 0,
            lambda h: h[-1][0],
        )

    trees = [make(False), make(True)]
    truth = [
        {
            w: [x["rescue"] for x in marginal_tiers(tr, w)]
            + [solve_bicausal_dp(tr, w, mask)["rescue"] for mask in (False, True)]
            for w in ("A", "B")
        }
        for tr in trees
    ]
    metrics = {}
    for n in SIZES:
        covered = endpoints_ok = witness_ok = 0
        decisions = Counter()
        missed_orderings = 0
        widths = []
        unsampled = zeros = 0
        for i in range(200):
            tr = trees[i % 2]
            counts = simulate_counts(tr, n, rng)
            regions = confidence_regions(tr, counts)
            contained = True
            for w, levels in regions.items():
                for t, g in enumerate(levels):
                    p = tr.kernels[w][t]
                    c = counts[w][t]
                    contained &= bool(
                        np.all(p >= g.low - 1e-12)
                        and np.all(p <= g.high + 1e-12)
                        and np.all(abs(p - g.center).sum(1) <= g.radius + 1e-12)
                    )
                    empty = g.n == 0
                    zero = (c == 0) & ~empty[:, None]
                    assert (
                        np.all(g.low[empty] == 0)
                        and np.all(g.high[empty] == 1)
                        and np.all(g.radius[empty] == 2)
                    )
                    assert np.all(g.high[zero] > 0)
                    unsampled += int(empty.sum())
                    zeros += int(zero.sum())
            covered += contained
            audit = solve_finite_sample_bounds(tr, counts)
            all_endpoints = True
            for idx, tier in enumerate(TIERS):
                fit = audit["tiers"][tier]
                A, B = [truth[i % 2][w][idx] for w in ("A", "B")]
                ci = fit["pairs"]["A/B"]
                dmin, dmax = B[0] - A[1], B[1] - A[0]
                all_endpoints &= (
                    ci["ci_low_for_min_diff"] - TOL <= dmin <= ci["ci_high_for_min_diff"] + TOL
                    and ci["ci_low_for_max_diff"] - TOL <= dmax <= ci["ci_high_for_max_diff"] + TOL
                )
                for w, bounds in zip(("A", "B"), (A, B)):
                    rec = fit["repairs"][w]
                    for key, target in zip(("lower_endpoint", "upper_endpoint"), bounds):
                        all_endpoints &= rec[key][0] - TOL <= target <= rec[key][1] + TOL
                verdict = ci["decision"]
                missed_orderings += int(
                    (verdict.endswith("(B>A)") and dmin <= 0)
                    or (verdict.endswith("(A>B)") and dmax >= 0)
                )
            endpoints_ok += int(all_endpoints)
            ci = audit["tiers"]["sequential_with_mask"]["pairs"]["A/B"]
            decisions[ci["decision"]] += 1
            widths.append(ci["ci_high_for_max_diff"] - ci["ci_low_for_min_diff"])
            # Independent signed multinomials with known targets +.18, -.18.
            laws = [[0.15, 0.52, 0.33], [0.31, 0.56, 0.13]]
            draws = [rng.choice([-1, 0, 1], size=n, p=law) for law in laws]
            check = test_heldout_reversal_ci(draws)
            witness_ok += int(
                all(a <= v <= b for (a, b), v in zip(check["fixed_witness_ci"], (0.18, -0.18)))
            )
        metrics[str(n)] = dict(
            trials=200,
            simultaneous_kernel_coverage=covered / 200,
            simultaneous_endpoint_coverage=endpoints_ok / 200,
            simultaneous_witness_coverage=witness_ok / 200,
            unsampled_cells_checked=unsampled,
            sampled_zero_actions_checked=zeros,
            decisions=dict(decisions),
            incorrect_certificates=missed_orderings,
            mean_contrast_outer_width=float(np.mean(widths)),
        )
        assert min(covered, endpoints_ok, witness_ok) >= 190 and missed_orderings == 0
    assert (
        metrics["64"]["unsampled_cells_checked"] > 0
        and metrics["64"]["sampled_zero_actions_checked"] > 0
    )
    assert all(
        metrics[str(a)]["mean_contrast_outer_width"] > metrics[str(b)]["mean_contrast_outer_width"]
        for a, b in zip(SIZES, SIZES[1:])
    )
    return metrics


def dev_shortcuts():
    """Score all fixed triples against the pointwise oracle on development databases."""
    regret = np.zeros((2, 3, 2), int)
    inspection_cases = {}
    for seed in TASKS["sqlite"].SPLITS["dev"]:
        case = TASKS["sqlite"].build(seed)
        scores = case.y.reshape(2, 2, 3, 2, 2)  # route, schema, query, cache, response
        oracle = scores.max(axis=(0, 2, 4))
        regret += (oracle[None, :, None, :, None] - scores).sum(axis=(1, 3))
        for e in range(2):
            assert np.all(
                scores[:, e, 1 - e, :, 1] == 0
            )  # failed query consumes retry on either cache
            assert np.all(scores[:, e, e, 0] == [1, 0]) and np.array_equal(
                scores[1, e, e, 1], [0, 1]
            )
        best = []
        for r in range(2):
            # Step 3 may condition only on its own displayed transcript. Step 2 can
            # specialize to the schema only if it was inspected.
            by_prompt = {}
            for e in range(2):
                step2 = case.prompts["orig"][1][2 * r + e]
                choices = by_prompt.setdefault(step2, [{} for _ in range(3)])
                for a, f in product(range(3), range(2)):
                    t = ((2 * r + e) * 3 + a) * 2 + f
                    text = case.prompts["orig"][2][t]
                    choices[a][text] = choices[a].get(text, np.zeros(2)) + scores[r, e, a, f]
            best.append(
                sum(
                    max(sum(v.max() for v in queries.values()) for queries in choices)
                    for choices in by_prompt.values()
                )
                / 4
            )
        if best[1] > best[0]:
            inspection_cases[seed] = best
    assert regret.min() > 0 and inspection_cases
    small = total = 0
    for seed in TASKS["inventory"].SPLITS["dev"]:
        case = TASKS["inventory"].build(seed)
        for j, text in enumerate(case.prompts["orig"][1]):
            qty = list(map(int, re.findall(r"qty=(\d+)", text)))
            assert len(qty) == 2 and min(qty) > 0 and qty[0] != qty[1]
            small += int(case.y.reshape(4, 2)[j, np.argmin(qty)])
            total += 1
    assert 0.35 <= small / total <= 0.65
    return dict(
        sqlite_fixed_triple_missed_optima=regret.tolist(),
        sqlite_cases=4 * len(TASKS["sqlite"].SPLITS["dev"]),
        sqlite_inspection_gains={str(k): list(map(float, v)) for k, v in inspection_cases.items()},
        inventory_cells=total,
        smaller_accuracy=small / total,
        larger_accuracy=1 - small / total,
    )


def check_splits():
    out = {}
    production = set().union(*(set(r) for env in TASKS.values() for r in env.SPLITS.values()))
    fixtures = [set(r) for split in FIXTURE_SPLITS.values() for r in split.values()]
    assert all(production.isdisjoint(r) for r in fixtures)
    assert sum(map(len, fixtures)) == len(set.union(*fixtures))
    for name, env in TASKS.items():
        assert list(map(len, env.SPLITS.values())) == (
            [30, 120] if name == "inventory" else [20, 80]
        )
        data = {}
        for split, seeds in FIXTURE_SPLITS[name].items():
            counts = Counter()
            positions = []
            mask_calls = 0
            for seed in seeds:
                case = env.build(seed)
                levels = history_levels(case.menus, tuple(map(len, case.shocks)))
                for w in case.prompts:
                    assert [len(v) for v in case.prompts[w]] == list(map(len, levels[:-1]))
                    for t, mask in enumerate(case.masks[w]):
                        for i in np.flatnonzero(mask):
                            assert case.prompts[w][t][i] == case.prompts["orig"][t][i]
                            mask_calls += 1
                paired = [
                    len(l) for l, r in paired_levels(case.menus, tuple(map(len, case.shocks)))[:-1]
                ]
                assert paired == ([1, 8] if name == "inventory" else [1, 8, 144])
                num = sum(map(len, levels[:-1]))
                counts[num] += 1
                assert num == {"inventory": 5, "sqlite": 29}[name]
                if name == "inventory":
                    positions.extend(
                        np.array(case.metadata["correct_record_position"]).ravel().tolist()
                    )
            assert set(env.SPLITS["dev"]).isdisjoint(env.SPLITS["heldout"])
            data[split] = dict(
                instances=len(seeds),
                prompt_count_per_policy=num,
                paired_states=paired,
                mask_identity_checks=mask_calls,
            )
            if positions:
                rate = float(np.mean(np.array(positions) == 0))
                assert abs(rate - 0.5) < 0.10
                data[split]["always_first_across_route_shock_cells"] = rate
        out[name] = data
    return out


def read_smoke(path):
    output = path / "results"
    tasks = {}
    lock = json.loads((path / "configs/locked_witnesses.json").read_text())
    assert lock["backend"] == "synthetic" and lock["split"] == "dev"
    dev = json.loads((output / "m0_dev_sizing.json").read_text())
    spot_errors = []
    for name, env in TASKS.items():
        assert dev["tasks"][name]["seeds"] == list(FIXTURE_SPLITS[name]["dev"])
        assert set(dev["tasks"][name]["timers"]) == {
            "logit_extraction_seconds",
            "masked_dp_seconds",
            "robust_finite_sample_seconds",
            "full_path_lp_seconds",
        }
        assert {x["temperature"] for x in dev["tasks"][name]["sampling_check"]} == set(CHECK_TEMPS)
        assert all(v > 0 for v in dev["tasks"][name]["timers"].values())
        assert dev["device_memory"]["peak_mib_by_device"] is None
        assert all(sum(x["counts"]) == x["n"] == 200 for x in dev["tasks"][name]["sampling_check"])
        assert len(lock["tasks"][name]) == 6
        summary = {
            "dev_sizing": {
                "timers": dev["tasks"][name]["timers"],
                "sampling_checks": len(dev["tasks"][name]["sampling_check"]),
            }
        }
        for stage, file in [
            ("m1_heldout", "m1_heldout_audit"),
            ("m2_all", "m2_reversal_pertrace_ablations"),
        ]:
            report = json.loads((output / (file + ".json")).read_text())
            assert set(report) == {
                "schema_version",
                "model",
                "backend",
                "seed",
                "stage",
                "split",
                "temperatures",
                "tasks",
            }
            assert (
                report["stage"] == stage
                and report["backend"] == "synthetic"
                and report["split"] == "heldout"
            )
            info = report["tasks"][name]
            assert info["seeds"] == list(FIXTURE_SPLITS[name]["heldout"])
            if stage == "m2_all":
                confirm = info["confirmatory_pooled_reversal"]
                assert info["max_spot_error"] is None and len(confirm["pairs"]) == 6
                assert set(info["width_summaries"]) == {"0.7", "1.0", "1.3"}
                for blocks in info["width_summaries"].values():
                    assert len(blocks) == 4
                    for rec in blocks.values():
                        assert 0 <= rec["failing_trace_width"]["mean"] <= 1 + TOL
                        assert rec["mean_width_reduction_by_depth"][0] == 0
                for v in confirm["pairs"].values():
                    for scope, n in (("per_model_task", 6), ("global", 24)):
                        assert v[scope]["alpha"] == 0.05 / n and all(
                            sum(c) == 2000 for c in v[scope]["trinomial_counts"]
                        )
            else:
                assert all(x["passed"] for x in info["heldout_sampling_check"])
                assert all(
                    sum(count.values()) == len(info["seeds"]) * 6
                    for count in info["primary_tier_counts"].values()
                )
                assert all(
                    sum(count.values()) == len(info["seeds"]) * 6
                    for tier_counts in info["primary_finite_sample_counts"].values()
                    for count in tier_counts.values()
                )
            got = []
            sampled = []
            tail = []
            spot = 0
            trace_count = 0
            counter = Counter()
            with (output / info["records"]).open() as records:
                for line in records:
                    row = json.loads(line)
                    got.append(row["seed"])
                    assert (
                        set(row)
                        == (
                            {"seed", "task", "split", "metadata", "temperatures"}
                            | ({"menu_logprobs"} if stage == "m1_heldout" else set())
                        )
                        and row["split"] == "heldout"
                    )
                    assert set(row["temperatures"]) == {"0.7", "1.0", "1.3"}
                    for temperature, a in row["temperatures"].items():
                        assert (
                            len(a["pairs"]) == 6
                            and len(a["repairs"]) == 4
                            and len(a["kernels"]) == 5
                        )
                        if temperature == "1.0":
                            counter.update(x["decision"] for x in a["pairs"].values())
                        if stage == "m1_heldout":
                            assert all(
                                {
                                    "terminal",
                                    "event",
                                    "sequential",
                                    "masked",
                                    "executable",
                                    "executable_harm",
                                }
                                == set(v)
                                for v in a["repairs"].values()
                            )
                            if a["lp_error"] is not None:
                                spot_errors.append(a["lp_error"])
                                spot += 1
                            if temperature == "1.0":
                                assert set(a["finite_sample"]) == set(map(str, SIZES))
                                assert a["executable_witnesses"]["episodes_per_witness"] == 2000
                                assert len(a["executable_witnesses"]["pairs"]) == 6
                                for n, cert in a["finite_sample"].items():
                                    assert set(cert["tiers"]) == set(TIERS) and all(
                                        len(x["pairs"]) == 6 for x in cert["tiers"].values()
                                    )
                                    assert all(
                                        sum(v[0][0]) == int(n) for v in cert["counts"].values()
                                    )
                            sampled.append(a["always_first"])
                        else:
                            for v in a["pairs"].values():
                                assert all(sum(c) == 2000 for c in v["trinomial_counts"])
                                assert all(k in v for k in named_ci([0, 0], [0, 0]))
                            for v in a["repairs"].values():
                                assert (
                                    len(v["externalized_rescue"])
                                    == len(TASKS[name].EDITS["orig"]) + 1
                                )
                                widths = np.diff(v["externalized_rescue"], axis=1).ravel()
                                assert (
                                    np.max(abs(widths[0] - widths - v["width_reduction_by_depth"]))
                                    < TOL
                                )
                                tail.append(abs(widths[-1]))
                                assert set(v["failing_trace_width"]) == {
                                    "mean",
                                    "median",
                                    "p90",
                                    "frac_narrow_lt_0.1",
                                }
                                for h in v["traces"]:
                                    assert (
                                        h["estimated"] is None
                                        or h["max_endpoint_error"] <= h["propensity_bound"] + TOL
                                    )
                                trace_count += len(v["traces"])
            diagnostics = info if stage == "m1_heldout" else info["pointwise_instance_diagnostics"]
            assert (
                got == list(FIXTURE_SPLITS[name]["heldout"])
                and dict(counter) == diagnostics["primary_decisions"]
            )
            if stage == "m1_heldout":
                assert spot == (10 if name == "inventory" else 5)
            elif tail:
                assert max(tail) < TOL
            summary[stage] = dict(
                instances=len(got),
                primary_pair_outcomes=sum(counter.values()),
                lp_spot_instances=spot,
                trace_records=trace_count,
                timing_seconds=info["elapsed_seconds"],
            )
            if sampled:
                summary[stage]["always_first"] = float(np.mean(sampled))
        tasks[name] = summary
    assert max(spot_errors) < TOL
    return dict(
        tasks=tasks, max_error=max(spot_errors), schema_version=2, backend="synthetic", gpu_calls=0
    )


def smoke(path):
    commands = []
    started = time.monotonic()
    for stage in ("dev_sizing", "m1_heldout", "m2_all"):
        cmd = [
            sys.executable,
            "-B",
            "-W",
            "error",
            str(REPO_ROOT / "src" / "llm_runner.py"),
            "--stage",
            stage,
            "--task",
            "both",
            "--dry-run-synthetic",
            "--output-dir",
            str(path),
        ]
        done = subprocess.run(cmd, cwd=REPO_ROOT / "src", check=True)
        commands.append(dict(stage=stage, exit=done.returncode))
    return dict(**read_smoke(path), commands=commands, wall_seconds=time.monotonic() - started)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, default=REPO_ROOT / "results/m0_cpu_verification.json")
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    r = {}
    for name, fn in [
        ("chsh", chsh),
        ("masked_cycle", odd_cycle),
        ("forest", forest),
        ("random", random_checks),
        ("reversal", reversal),
        ("finite_sample", coverage),
        ("quotient", quotient),
        ("dev_shortcuts", dev_shortcuts),
        ("split_checks", check_splits),
    ]:
        r[name] = fn()
        print(name, "passed", flush=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent, prefix="cpu_protocol_") as work:
        r["synthetic_cli"] = smoke(Path(work))
    r["max_deterministic_error"] = max(v.get("max_error", 0) for v in r.values())
    assert r["max_deterministic_error"] < TOL
    r.update(
        schema_version=2,
        passed=True,
        scope="M0 CPU, synthetic kernels, executable tasks",
        fixture_splits={
            k: {s: [v.start, v.stop] for s, v in m.items()} for k, m in FIXTURE_SPLITS.items()
        },
        python=Path(sys.executable).name,
        wall_seconds=time.monotonic() - start,
    )
    save(args.output, r)
    print("M0 passed", r["max_deterministic_error"], flush=True)


if __name__ == "__main__":
    main()
