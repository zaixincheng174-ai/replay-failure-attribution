"""Finite full-history audit. A history is a tuple of (action, post-action shock) pairs.
Dense level indices follow lexicographic order. Paired indices share every past shock.
"""

from dataclasses import dataclass
from functools import cached_property, lru_cache
from itertools import combinations, product
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.stats import beta

TOL = 1e-12
LP_TOL = 1e-8
TIERS = ("terminal_frechet", "event_only", "sequential_no_mask", "sequential_with_mask")


@dataclass
class AgentTreeInstance:
    menus: tuple
    shocks: tuple
    kernels: dict
    masks: dict
    y: np.ndarray

    def __post_init__(self):
        self.shocks = tuple(np.asarray(v, float) for v in self.shocks)
        self.y = np.asarray(self.y)
        assert len(self.shocks) == self.T and "orig" in self.kernels
        assert all(len(v) and np.all(v >= 0) and abs(v.sum() - 1) < TOL for v in self.shocks)
        for w, levels in self.kernels.items():
            assert len(levels) == self.T and len(self.masks[w]) == self.T
            n = 1
            for t, (p, mask) in enumerate(zip(levels, self.masks[w])):
                assert (
                    p.shape == (n, self.menus[t])
                    and np.all(p >= 0)
                    and np.max(abs(p.sum(1) - 1)) < TOL
                )
                assert mask.shape == (n,) and mask.dtype == bool
                if not np.array_equal(p[mask], self.kernels["orig"][t][mask]):
                    raise ValueError("masked action kernels must be exactly equal")
                n *= self.menus[t] * len(self.shocks[t])
        assert self.y.shape == (n,) and np.isin(self.y, [0, 1]).all()
        self.y = self.y.astype(int)

    def bind_observations(self, prompts):
        self.observation_rows = {}
        for w, levels in prompts.items():
            rows = []
            for t, level in enumerate(levels):
                first = {}
                ids = np.array([first.setdefault(text, i) for i, text in enumerate(level)])
                p, mask = self.kernels[w][t], self.masks[w][t]
                if not np.array_equal(p, p[ids]) or not np.array_equal(mask, mask[ids]):
                    raise ValueError("observationally identical calls disagree on kernel or mask")
                rows.append(ids)
            self.observation_rows[w] = rows

    @property
    def T(self):
        return len(self.menus)

    @cached_property
    def histories(self):
        return history_levels(self.menus, tuple(map(len, self.shocks)))

    @cached_property
    def paired(self):
        return paired_levels(self.menus, tuple(map(len, self.shocks)))

    def success(self, w):
        values = self.y
        for m, nu, p in reversed(list(zip(self.menus, self.shocks, self.kernels[w]))):
            values = (p * (values.reshape(-1, m, len(nu)) @ nu)).sum(1)
        return float(values[0])


@lru_cache(None)
def history_levels(menus, shock_sizes):
    levels = [((),)]
    for m, k in zip(menus, shock_sizes):
        levels.append(
            tuple(h + ((a, e),) for h in levels[-1] for a, e in product(range(m), range(k)))
        )
    return levels


@lru_cache(None)
def paired_levels(menus, shock_sizes):
    levels = [(np.array([0]), np.array([0]))]
    for m, k in zip(menus, shock_sizes):
        l, r = levels[-1]
        a, b, e = np.indices((m, m, k))
        levels.append(
            tuple(
                (v[:, None, None, None] * m * k + action * k + e).ravel()
                for v, action in [(l, a), (r, b)]
            )
        )
    return levels


def bounds_summary(rescue, p0, pw):
    d = pw - p0
    return dict(
        rescue=list(map(float, rescue)),
        harm=[float(x - d) for x in rescue],
        lift=float(d),
        original_accuracy=p0,
        repair_accuracy=pw,
    )


def frechet(p, q):
    return np.array([max(0, q - p), min(1 - p, q)])


def marginal_tiers(tree, w):
    p0, pw = tree.success("orig"), tree.success(w)
    event = np.zeros(2)
    for es in product(*(range(len(nu)) for nu in tree.shocks)):
        vals = []
        for world in ("orig", w):
            value = tree.y
            for t in reversed(range(tree.T)):
                term = value.reshape(-1, tree.menus[t], len(tree.shocks[t]))[:, :, es[t]]
                value = (tree.kernels[world][t] * term).sum(1)
            vals.append(value[0])
        event += np.prod([nu[e] for nu, e in zip(tree.shocks, es)]) * frechet(*vals)
    return [bounds_summary(v, p0, pw) for v in (frechet(p0, pw), event)]


@lru_cache(None)
def marginal_matrix(m):
    return np.vstack([np.repeat(np.eye(m), m, axis=1), np.tile(np.eye(m), m)])


def highs(c, **kw):
    ans = linprog(
        c,
        method="highs",
        options={"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10},
        **kw,
    )
    if not ans.success:
        raise ValueError(ans.message)
    return ans


def transport(cost, p, q, fixed, maximize):
    """Batch of costs/marginals, min or max. Fixed rows use exact diagonal actions."""
    n, m = p.shape
    v = np.zeros_like(cost, dtype=float)
    if m == 2:
        lo = np.maximum(0, p[:, 0] + q[:, 0] - 1)
        hi = np.minimum(p[:, 0], q[:, 0])
        slope = cost[:, 0, 0] + cost[:, 1, 1] - cost[:, 0, 1] - cost[:, 1, 0]
        z = np.where(slope > 0 if maximize else slope < 0, hi, lo)
        v[:, 0, 0] = z
        v[:, 0, 1] = p[:, 0] - z
        v[:, 1, 0] = q[:, 0] - z
        v[:, 1, 1] = 1 - p[:, 0] - q[:, 0] + z
    else:
        A = marginal_matrix(m)[:-1]
        for i in np.where(~fixed)[0]:
            ans = highs(
                (-cost[i] if maximize else cost[i]).ravel(), A_eq=A, b_eq=np.r_[p[i], q[i, :-1]]
            )
            v[i] = ans.x.reshape(m, m)
    v[fixed] = p[fixed, :, None] * np.eye(m)
    return np.einsum("nij,nij->n", cost, v), v


def solve_bicausal_dp(tree, w, use_mask=True, externalized=0):
    """Externalized prefix uses disclosed shared ordered inverse-CDF tapes for those actions."""
    l, r = tree.paired[-1]
    leaf = (1 - tree.y[l]) * tree.y[r]
    endpoints = []
    plans = []
    for maximize in (False, True):
        value = leaf
        plan = []
        for t in reversed(range(tree.T)):
            l, r = tree.paired[t]
            m, nu = tree.menus[t], tree.shocks[t]
            cost = value.reshape(-1, m, m, len(nu)) @ nu
            p, q = tree.kernels["orig"][t][l], tree.kernels[w][t][r]
            fixed = (l == r) & tree.masks[w][t][r] & use_mask
            if t < externalized:
                mat = icdf_table(
                    p, q, np.tile(np.arange(m), (len(l), 1)), np.tile(np.arange(m), (len(l), 1))
                )
                value = np.sum(cost * mat, axis=(1, 2))
            else:
                value, mat = transport(cost, p, q, fixed, maximize)
            plan.append(mat)
        endpoints.append(value[0])
        plans.append(plan[::-1])
    return dict(**bounds_summary(endpoints, tree.success("orig"), tree.success(w)), couplings=plans)


def path_problem(tree, w, use_mask=True):
    """One nonnegative variable per complete pair of paths. Constraints sum leaf masses."""
    paths = []
    for actions in product(
        *(
            tuple(product(range(m), range(m), range(len(nu))))
            for m, nu in zip(tree.menus, tree.shocks)
        )
    ):
        paths.append(actions)
    choices = np.array(paths)
    n = len(paths)
    rows = []
    cols = []
    data = []
    rhs = []

    def add(idx, coef, b):
        coef = np.broadcast_to(coef, (len(idx),))
        active = coef != 0
        rows.extend([len(rhs)] * int(active.sum()))
        cols.extend(idx[active])
        data.extend(coef[active])
        rhs.append(b)

    idx = np.arange(n)
    add(idx, 1, 1)
    left = np.zeros(n, int)
    right = left.copy()
    forbidden = np.zeros(n, bool)
    for t, (m, nu) in enumerate(zip(tree.menus, tree.shocks)):
        a, b, e = choices[:, t].T
        forbidden |= (left == right) & tree.masks[w][t][right] & (a != b) & use_mask
        # Group by the full trajectory prefix, before either current action.
        for group in np.split(
            idx, int(np.prod([mi * mi * len(v) for mi, v in zip(tree.menus[:t], tree.shocks[:t])]))
        ):
            for j in range(m - 1):
                add(group, (a[group] == j) - tree.kernels["orig"][t][left[group[0]], j], 0)
                add(group, (b[group] == j) - tree.kernels[w][t][right[group[0]], j], 0)
            for ab in np.split(group, m * m):
                for z in range(len(nu) - 1):
                    add(ab, (e[ab] == z) - nu[z], 0)
        left = (left * m + a) * len(nu) + e
        right = (right * m + b) * len(nu) + e
    A = coo_matrix((data, (rows, cols)), shape=(len(rhs), n)).tocsr()
    return A, rhs, np.column_stack([np.zeros(n), np.where(forbidden, 0.0, np.inf)]), left, right


def path_extrema(tree, w, use_mask=True, trace=None):
    A, b, box, left, right = path_problem(tree, w, use_mask)
    objective = (1 - tree.y[left]) * tree.y[right]
    den = 1.0
    if trace is not None:
        idx, den = trace_probability(tree, trace)
        objective = (left == idx) * tree.y[right]
    return [float(s * highs(s * objective, A_eq=A, b_eq=b, bounds=box).fun / den) for s in (1, -1)]


def solve_full_path_lp(tree, w, use_mask=True):
    return bounds_summary(path_extrema(tree, w, use_mask), tree.success("orig"), tree.success(w))


def trace_probability(tree, trace):
    if len(trace) != tree.T:
        raise ValueError("incomplete factual trace")
    idx = 0
    mass = 1.0
    for t, (a, e) in enumerate(trace):
        mass *= tree.kernels["orig"][t][idx, a] * tree.shocks[t][e]
        idx = (idx * tree.menus[t] + a) * len(tree.shocks[t]) + e
    if mass <= 0 or tree.y[idx]:
        raise ValueError("requires a positive-probability failing trace")
    return idx, mass


def solve_per_trace_lp(tree, w, trace, use_mask=True):
    return path_extrema(tree, w, use_mask, trace)


def solve_per_trace_greedy(
    tree, w, trace, use_mask=True, rhos=None, allow_zero_limit=False, return_maps=False
):
    trace_probability(tree, trace)
    indices = [0]
    for t, (a, e) in enumerate(trace):
        indices.append((indices[-1] * tree.menus[t] + a) * len(tree.shocks[t]) + e)
    values = []
    maps = []
    for maximize in (False, True):
        value = tree.y
        steps = []
        for t in reversed(range(tree.T)):
            a, e = trace[t]
            h = indices[t]
            m = tree.menus[t]
            rho = tree.kernels["orig"][t][h, a] if rhos is None else rhos[t]
            if rho == 0 and allow_zero_limit:
                cap = (tree.kernels[w][t] > 0).astype(float)
            elif 0 < rho <= 1:
                cap = np.minimum(1, tree.kernels[w][t] / rho)
            else:
                raise ValueError("undefined factual action propensity")
            cost = value.reshape(-1, m, len(tree.shocks[t]))[:, :, e]
            order = np.argsort(-cost if maximize else cost, axis=1)
            cap = np.take_along_axis(cap, order, axis=1)
            allocated = np.minimum(cap, np.maximum(0, 1 - (np.cumsum(cap, axis=1) - cap)))
            value = (allocated * np.take_along_axis(cost, order, axis=1)).sum(1)
            if return_maps:
                q = np.take_along_axis(allocated, np.argsort(order, axis=1), axis=1)
            if use_mask and tree.masks[w][t][h]:
                value[h] = cost[h, a]
                if return_maps:
                    q[h] = np.eye(m)[a]
            if return_maps:
                steps.append(q)
        values.append(float(value[0]))
        if return_maps:
            maps.append(steps[::-1])
    return (values, maps) if return_maps else values


def icdf_table(p, q, order0, order1):
    """Lengths of intersections of two own-history maps' labeled intervals."""

    def intervals(prob, order):
        upper = np.cumsum(np.take_along_axis(prob, order, axis=1), axis=1)
        upper[:, -1] = 1.0
        lower = np.column_stack([np.zeros(len(prob)), upper[:, :-1]])
        inv = np.argsort(order, axis=1)
        return tuple(np.take_along_axis(x, inv, axis=1) for x in (lower, upper))

    a, b = intervals(p, order0)
    c, d = intervals(q, order1)
    return np.maximum(
        0, np.minimum(b[:, :, None], d[:, None, :]) - np.maximum(a[:, :, None], c[:, None, :])
    )


def orders(tree, w, t, rule):
    """Dev-searchable order family. The factual inverse CDF always uses label order."""
    n, m = tree.kernels[w][t].shape
    base = np.tile(np.arange(m), (n, 1))
    if w == "orig":
        return base
    if isinstance(rule, dict):
        if rule.get("strategy") != "perm_icdf":
            raise ValueError("expected perm_icdf")
        result = np.broadcast_to(np.asarray(rule["orders"][t], int), (n, m)).copy()
        if not np.array_equal(np.sort(result, axis=1), base):
            raise ValueError("invalid permutation")
    elif rule == "reverse" or rule == "antithetic":
        result = base[:, ::-1].copy()
    elif rule == "rotate":
        result = np.roll(base, 1, axis=1)
    elif rule == "alternating":
        result = base.copy()
        flip = (np.arange(n) + t) % 2 == 0
        result[flip] = base[flip, ::-1]
    elif rule in ("common_icdf", "independent", "gumbel_max"):
        result = base.copy()
    else:
        raise ValueError(f"unknown replay order {rule}")
    result[tree.masks[w][t]] = base[tree.masks[w][t]]
    if hasattr(tree, "observation_rows"):
        result = result[tree.observation_rows[w][t]]
    return result


def gumbel_table(p, q):
    """Shared exponential races. For i!=j integrate over E_j/E_i between both consent thresholds."""
    m = len(p)
    mat = np.zeros((m, m))
    for i, j in product(range(m), repeat=2):
        if p[i] == 0 or q[j] == 0:
            continue
        u = p / p[i]
        v = q / q[j]
        if i == j:
            mat[i, j] = 1 / np.maximum(u, v).sum()
            continue
        lo = u[j]
        hi = 1 / v[i] if v[i] else np.inf
        if lo >= hi:
            continue
        rest = [k for k in range(m) if k not in (i, j)]
        cuts = sorted({lo, hi} | {u[k] / v[k] for k in rest if v[k] and lo < u[k] / v[k] < hi})
        for x, y in zip(cuts, cuts[1:]):
            mid = x + 1 if np.isinf(y) else (x + y) / 2
            A = 1 + sum(u[k] for k in rest if u[k] >= mid * v[k])
            B = 1 + sum(v[k] for k in rest if u[k] < mid * v[k])
            mat[i, j] += (1 / (A + B * x) - (0 if np.isinf(y) else 1 / (A + B * y))) / B
    return mat


def executable_rescue(tree, w, rule="common_icdf"):
    l, r = tree.paired[-1]
    value = (1 - tree.y[l]) * tree.y[r]
    for t in reversed(range(tree.T)):
        l, r = tree.paired[t]
        m = tree.menus[t]
        nu = tree.shocks[t]
        p = tree.kernels["orig"][t][l]
        q = tree.kernels[w][t][r]
        mat = icdf_table(p, q, orders(tree, "orig", t, rule)[l], orders(tree, w, t, rule)[r])
        if rule == "independent":
            separate = ~tree.masks[w][t][r]
            mat[separate] = p[separate, :, None] * q[separate, None, :]
        if rule == "gumbel_max" and m > 2:
            mat = np.array([gumbel_table(x, y) for x, y in zip(p, q)])
        value = ((value.reshape(-1, m, m, len(nu)) @ nu) * mat).sum((1, 2))
    return float(value[0])


def replay(tree, worlds, rules, n, rng):
    """One bank of fresh independent uniforms per step, shared across all worlds.
    Each row indexes its own history only. Masked calls use the factual map even off the diagonal.
    """
    if worlds[0] != "orig" or len(worlds) != len(rules):
        raise ValueError("orig must head joint sampler")
    gumbel = any(s == "gumbel_max" for s in rules)
    if gumbel and not all(s == "gumbel_max" for s in rules):
        raise ValueError("use a common Gumbel tape for all worlds")
    histories = np.zeros((len(worlds), n), int)
    for t, (m, nu) in enumerate(zip(tree.menus, tree.shocks)):
        shared = rng.random(n)
        noise = rng.gumbel(size=(n, m)) if gumbel else None
        actions = []
        for i, (w, rule) in enumerate(zip(worlds, rules)):
            h = histories[i]
            p = tree.kernels[w][t][h]
            mask = tree.masks[w][t][h]
            if gumbel:
                with np.errstate(divide="ignore"):
                    action = np.argmax(np.log(p) + noise, axis=1)
            else:
                u = np.where(mask, shared, rng.random(n)) if rule == "independent" and i else shared
                order = orders(tree, w, t, rule)[h]
                cum = np.cumsum(np.take_along_axis(p, order, axis=1), axis=1)
                index = np.minimum((u[:, None] >= cum).sum(1), m - 1)
                action = order[np.arange(n), index]
            if i and mask.any():
                pf = tree.kernels["orig"][t][h[mask]]
                if gumbel:
                    with np.errstate(divide="ignore"):
                        orig = np.argmax(np.log(pf) + noise[mask], axis=1)
                else:
                    orig = np.minimum((shared[mask, None] >= pf.cumsum(1)).sum(1), m - 1)
                assert np.array_equal(action[mask], orig)
            actions.append(action)
        shock = rng.choice(len(nu), n, p=nu)
        histories = (histories * m + np.stack(actions)) * len(nu) + shock
    return tree.y[histories]


@dataclass
class CellRegion:
    low: np.ndarray
    high: np.ndarray
    center: np.ndarray
    radius: np.ndarray
    n: np.ndarray


def confidence_regions(tree, counts, alpha=0.05):
    """Bonferroni over every policy, cell, and both confidence constructions."""
    if not 0 < alpha < 1 or set(counts) != set(tree.kernels):
        raise ValueError("require 0 < alpha < 1 and counts for every world")
    for w, levels in counts.items():
        if len(levels) != tree.T or any(
            c.shape != p.shape for c, p in zip(levels, tree.kernels[w])
        ):
            raise ValueError("counts must cover every full-history cell")
    cells = sum(len(level) for levels in tree.kernels.values() for level in levels)
    regions = {}
    for w, levels in counts.items():
        regions[w] = []
        for c in levels:
            if np.any(c < 0) or not np.equal(c, np.floor(c)).all():
                raise ValueError("invalid action counts")
            n = c.sum(1)
            m = c.shape[1]
            estimate = np.divide(c, n[:, None], out=np.full(c.shape, 1 / m), where=n[:, None] > 0)
            tail = alpha / (4 * cells * m)
            lo = np.zeros(c.shape)
            hi = np.ones(c.shape)
            pos = c > 0
            neg = c < n[:, None]
            nn = np.broadcast_to(n[:, None], c.shape)
            lo[pos] = beta.ppf(tail, c[pos], nn[pos] - c[pos] + 1)
            hi[neg] = beta.isf(tail, c[neg] + 1, nn[neg] - c[neg])
            radius = np.full(len(c), 2.0)
            if m > 1:
                radius[n > 0] = np.minimum(
                    2, np.sqrt(2 * np.log((2**m - 2) * 2 * cells / alpha) / n[n > 0])
                )
            # For two or three categories, TV equals the maximum singleton discrepancy.
            if m <= 3:
                lo = np.maximum(lo, estimate - radius[:, None] / 2)
                hi = np.minimum(hi, estimate + radius[:, None] / 2)
            regions[w].append(CellRegion(lo, hi, estimate, radius, n))
    return regions


def simulate_counts(tree, n, rng):
    """Grouped multinomial sampling of n complete independent trajectories in each world."""
    out = {}
    for w, levels in tree.kernels.items():
        visits = np.array([n])
        out[w] = []
        for t, p in enumerate(levels):
            c = np.array([rng.multinomial(int(v), row) for v, row in zip(visits, p)])
            out[w].append(c)
            if t + 1 < tree.T:
                visits = np.array(
                    [rng.multinomial(int(k), tree.shocks[t]) for k in c.ravel()]
                ).ravel()
    return out


def binary_robust(cost, pmin, pmax, qmin, qmax, fixed, maximize):
    # A linear objective on either side of p=q and p+q=1 attains its optimum at a corner
    # or a line/box intersection. These lines are the two Fréchet endpoint switches.
    fun = np.maximum if maximize else np.minimum
    best = np.full(len(cost), -np.inf if maximize else np.inf)
    c00, c01, c10, c11 = cost.reshape(-1, 4).T
    slope = c00 - c01 - c10 + c11
    for p in (pmin, pmax):
        for q in (qmin, qmax, np.clip(p, qmin, qmax), np.clip(1 - p, qmin, qmax)):
            zz = np.where(
                slope > 0 if maximize else slope < 0, np.minimum(p, q), np.maximum(0, p + q - 1)
            )
            best = fun(best, c11 + p * (c01 - c11) + q * (c10 - c11) + slope * zz)
    for q in (qmin, qmax):
        for p in (np.clip(q, pmin, pmax), np.clip(1 - q, pmin, pmax)):
            zz = np.where(
                slope > 0 if maximize else slope < 0, np.minimum(p, q), np.maximum(0, p + q - 1)
            )
            best = fun(best, c11 + p * (c01 - c11) + q * (c10 - c11) + slope * zz)
    low = np.maximum(pmin, qmin)
    high = np.minimum(pmax, qmax)
    if np.any(low[fixed] > high[fixed] + TOL):
        raise ValueError("empty masked confidence region")
    best[fixed] = fun((low * c00 + (1 - low) * c11)[fixed], (high * c00 + (1 - high) * c11)[fixed])
    return best


def robust_endpoint(tree, w, regions, maximize, use_mask=True):
    l, r = tree.paired[-1]
    value = (1 - tree.y[l]) * tree.y[r]
    for t in reversed(range(tree.T)):
        m = tree.menus[t]
        nu = tree.shocks[t]
        l, r = tree.paired[t]
        cost = value.reshape(-1, m, m, len(nu)) @ nu
        fixed = (l == r) & tree.masks[w][t][r] & use_mask
        P, Q = regions["orig"][t], regions[w][t]
        if m == 2:

            def interval(reg, idx):
                return (
                    np.maximum(reg.low[idx, 0], 1 - reg.high[idx, 1]),
                    np.minimum(reg.high[idx, 0], 1 - reg.low[idx, 1]),
                )

            value = binary_robust(cost, *interval(P, l), *interval(Q, r), fixed, maximize)
            continue
        value = np.zeros(len(l))
        mat = marginal_matrix(m)
        for i, (h, j) in enumerate(zip(l, r)):
            ub = [mat, -mat]
            b = [np.r_[P.high[h], Q.high[j]], -np.r_[P.low[h], Q.low[j]]]
            if m > 3:
                for reg, k, rows in [(P, h, mat[:m]), (Q, j, mat[m:])]:
                    for size in range(1, m):
                        for subset in combinations(range(m), size):
                            s = list(subset)
                            ub.append(rows[s].sum(0)[None, :])
                            b.append([reg.center[k, s].sum() + reg.radius[k] / 2])
            box = np.column_stack([np.zeros(m * m), np.eye(m).ravel()]) if fixed[i] else (0, None)
            sign = -1 if maximize else 1
            res = highs(
                sign * cost[i].ravel(),
                A_ub=np.vstack(ub),
                b_ub=np.concatenate(b),
                bounds=box,
                A_eq=np.ones((1, m * m)),
                b_eq=[1],
            )
            value[i] = sign * res.fun
    return float(value[0])


def named_ci(minimum, maximum):
    return dict(
        ci_low_for_min_diff=float(minimum[0]),
        ci_high_for_min_diff=float(minimum[1]),
        ci_low_for_max_diff=float(maximum[0]),
        ci_high_for_max_diff=float(maximum[1]),
    )


def ordering(ci, margin=LP_TOL):
    if ci["ci_low_for_min_diff"] > margin:
        return "Certified Ordering (B>A)"
    if ci["ci_high_for_max_diff"] < -margin:
        return "Certified Ordering (A>B)"
    return "Unresolved"


def success_region(tree, levels, events=None):
    """Bound one world's success for common shocks, optionally conditioned on their full vector."""
    endpoints = []
    for maximize in (False, True):
        value = tree.y.astype(float)
        for t in reversed(range(tree.T)):
            c = levels[t]
            m, nu = tree.menus[t], tree.shocks[t]
            children = value.reshape(-1, m, len(nu))
            cost = children @ nu if events is None else children[:, :, events[t]]
            if m <= 3:
                # The L1 restriction is already folded into the coordinate box for m<=3.
                order = np.argsort(-cost if maximize else cost, axis=1)
                room = np.take_along_axis(c.high - c.low, order, axis=1)
                remaining = 1 - c.low.sum(1, keepdims=True) - (room.cumsum(1) - room)
                extra = np.minimum(room, np.maximum(remaining, 0))
                value = (cost * c.low).sum(1) + (extra * np.take_along_axis(cost, order, 1)).sum(1)
            else:
                subsets = np.array(list(product((0, 1), repeat=m))[1:-1])
                sign = -1 if maximize else 1
                value = np.array(
                    [
                        sign
                        * highs(
                            sign * row,
                            A_eq=[np.ones(m)],
                            b_eq=[1],
                            A_ub=subsets,
                            b_ub=subsets @ c.center[j] + c.radius[j] / 2,
                            bounds=list(zip(c.low[j], c.high[j])),
                        ).fun
                        for j, row in enumerate(cost)
                    ]
                )
        endpoints.append(float(value[0]))
    return endpoints


def frechet_region(original, repair):
    # Both Fréchet endpoints increase with p_w and decrease with p_0.
    low = frechet(original[1], repair[0])
    high = frechet(original[0], repair[1])
    return np.stack((low, high), axis=1)


def endpoint_record(bands):
    lower, upper = np.asarray(bands).tolist()
    return dict(lower_endpoint=lower, upper_endpoint=upper, outer=[lower[0], upper[1]])


def pair_certificates(repairs, margin):
    pairs = {}
    for a, b in combinations(repairs, 2):
        A, B = repairs[a], repairs[b]

        def subtract(x, y):
            return [x[0] - y[1], x[1] - y[0]]

        ci = named_ci(
            subtract(B["lower_endpoint"], A["upper_endpoint"]),
            subtract(B["upper_endpoint"], A["lower_endpoint"]),
        )
        pairs[a + "/" + b] = dict(
            **ci, decision=ordering(ci, margin), estimand="B-A, pair order as named"
        )
    return pairs


def tier_margin(tree, tier):
    # Marginal finite-sample optimization uses LP only above three actions.
    sequential = tier in ("sequential_no_mask", "sequential_with_mask")
    return LP_TOL if max(tree.menus) > (2 if sequential else 3) else TOL


def solve_finite_sample_bounds(tree, counts, alpha=0.05):
    """Outer DP relaxes reuse of unknown kernels across paired states. TV bounds cap endpoint drift."""
    reg = confidence_regions(tree, counts, alpha)
    pooled = [c.copy() for c in counts["orig"]]
    for w in counts:
        if w != "orig":
            for t, c in enumerate(counts[w]):
                pooled[t] += c * tree.masks[w][t][:, None]

    def normalize(c):
        n = c.sum(1)[:, None]
        return np.divide(c, n, out=np.full(c.shape, 1 / c.shape[1]), where=n > 0)

    nominal = {"orig": [normalize(c) for c in pooled]}
    for w in counts:
        if w != "orig":
            nominal[w] = [
                np.where(mask[:, None], p, normalize(c))
                for mask, p, c in zip(tree.masks[w], nominal["orig"], counts[w])
            ]
    plug = AgentTreeInstance(tree.menus, tree.shocks, nominal, tree.masks, tree.y)
    tiers = {tier: {} for tier in TIERS}
    events = list(product(*(range(len(nu)) for nu in tree.shocks)))
    weights = [np.prod([nu[e] for nu, e in zip(tree.shocks, es)]) for es in events]
    orig = success_region(tree, reg["orig"])
    orig_events = [success_region(tree, reg["orig"], es) for es in events]
    for w in counts:
        if w == "orig":
            continue
        d = 0.0
        for t in range(tree.T):
            for world in ("orig", w):
                g = reg[world][t]
                p = nominal[world][t]
                d += min(1.0, np.max(np.maximum(abs(p - g.low), abs(p - g.high)).sum(1)) / 2)
        tiers["terminal_frechet"][w] = endpoint_record(
            frechet_region(orig, success_region(tree, reg[w]))
        )
        event = sum(
            weight * frechet_region(p0, success_region(tree, reg[w], es))
            for weight, p0, es in zip(weights, orig_events, events)
        )
        tiers["event_only"][w] = endpoint_record(event)
        for tier, mask in zip(TIERS[2:], (False, True)):
            L, U = solve_bicausal_dp(plug, w, use_mask=mask)["rescue"]
            try:
                low = max(0.0, robust_endpoint(tree, w, reg, False, use_mask=mask), L - d)
                high = min(1.0, robust_endpoint(tree, w, reg, True, use_mask=mask), U + d)
            except ValueError as exc:
                if "empty masked" not in str(exc) and "infeasible" not in str(exc).lower():
                    raise
                tiers[tier][w] = dict(**endpoint_record([[0, 1], [0, 1]]), empty_region=True)
                continue
            tiers[tier][w] = dict(
                **endpoint_record([[low, min(high, L + d)], [max(low, U - d), high]]),
                tv_allowance=d,
            )
    result = {
        tier: dict(repairs=repairs, pairs=pair_certificates(repairs, tier_margin(tree, tier)))
        for tier, repairs in tiers.items()
    }
    return dict(tiers=result, alpha=alpha)


def test_heldout_reversal_ci(draws, alpha=0.05):
    """Fixed signed contrasts D1,D2 (A-B). Simultaneously cover both using split CP tails.
    The multinomial projection bounds P(+1)-P(-1) via two exact binomial intervals.
    """
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between zero and one")
    cis = []
    hoeff = []
    counts = []
    for vec in draws:
        v = np.asarray(vec)
        if not len(v) or not np.isin(v, [-1, 0, 1]).all():
            raise ValueError("requires fresh signed outcomes")
        n = len(v)
        tail = alpha / 8

        def cp(k):
            return [
                0 if k == 0 else beta.ppf(tail, k, n - k + 1),
                1 if k == n else beta.isf(tail, k + 1, n - k),
            ]

        pos, neg = int(sum(v == 1)), int(sum(v == -1))
        a, b = cp(pos), cp(neg)
        cis.append([a[0] - b[1], a[1] - b[0]])
        err = np.sqrt(2 * np.log(4 / alpha) / n)
        hoeff.append(np.clip([np.mean(v) - err, np.mean(v) + err], -1, 1).tolist())
        counts.append([neg, n - pos - neg, pos])
    if len(cis) != 2:
        raise ValueError("two locked mechanisms required")
    extrema = named_ci(np.min(cis, axis=0), np.max(cis, axis=0))
    opposite = lambda v: (v[0][0] > 0 and v[1][1] < 0) or (v[1][0] > 0 and v[0][1] < 0)
    return dict(
        **extrema,
        fixed_witness_ci=cis,
        hoeffding_ci=hoeff,
        trinomial_counts=counts,
        alpha=alpha,
        estimand="min/max over the two locked witness means A-B",
        hoeffding_reversal=bool(opposite(hoeff)),
        decision="Certified Executable Reversal" if opposite(cis) else "Unresolved",
    )


test_heldout_reversal_ci.__test__ = False


def contracted_forest_sampler(tree, w, t, reachable, couplings):
    """Construct a finite table of local responses for a single forest step.

    Keys alias untouched vertices before support edges are examined. The returned
    categorical atoms can be sampled with one fresh inverse-CDF uniform per step.
    """
    left, right = tree.paired[t]
    probs = {}
    adj = {}

    def node(world, h):
        return ("orig" if world == w and tree.masks[w][t][h] else world, int(h))

    for world in ("orig", w):
        for h, p in enumerate(tree.kernels[world][t]):
            u = node(world, h)
            probs[u] = p
            adj[u] = {}
    for i in np.flatnonzero(reachable):
        u, v = node("orig", left[i]), node(w, right[i])
        J = couplings[i]
        if not (
            np.allclose(J.sum(1), probs[u], atol=TOL, rtol=0)
            and np.allclose(J.sum(0), probs[v], atol=TOL, rtol=0)
        ):
            raise ValueError("edge marginals disagree")
        if u == v:
            if np.max(abs(J - np.diag(probs[u]))) >= TOL:
                raise ValueError("nonidentity loop")
        else:
            if v in adj[u]:
                raise ValueError("parallel edges after contraction")
            adj[u][v] = J
            adj[v][u] = J.T
    vertices = list(adj)
    seen = set()
    links = []
    for root in vertices:
        if root in seen:
            continue
        seen.add(root)
        queue = [(root, None)]
        links.append((root, None, None))
        for parent, prior in queue:
            for child, edge in adj[parent].items():
                if child == prior:
                    continue
                if child in seen:
                    raise ValueError("cycle after contraction")
                seen.add(child)
                queue.append((child, parent))
                links.append((child, parent, edge))

    # Factorization is the executable sampler; enumeration is optional in small verification fixtures.
    def draw(uniform):
        if not 0 <= uniform < 1:
            raise ValueError("uniform must be in [0,1)")
        result = {}
        for u, parent, J in links:
            p = probs[u] if parent is None else J[result[parent]] / probs[parent][result[parent]]
            cuts = np.cumsum(p)
            cuts[-1] = 1.0
            action = int(np.searchsorted(cuts, uniform, side="right"))
            left = cuts[action - 1] if action else 0.0
            uniform = float(
                np.clip((uniform - left) / (cuts[action] - left), 0, np.nextafter(1.0, 0.0))
            )
            result[u] = action
        return result

    def atoms():
        states = [({}, 1.0)]
        for u, parent, J in links:
            following = []
            for assignments, mass in states:
                p = (
                    probs[u]
                    if parent is None
                    else J[assignments[parent]] / probs[parent][assignments[parent]]
                )
                for a in np.where(p > 0)[0]:
                    row = assignments.copy()
                    row[u] = int(a)
                    following.append((row, mass * p[a]))
            states = following
        return states

    return node, draw, atoms


def hall_avoidable(tree, w, bad, use_mask=True):
    """Backward Hall subset inequalities for zero probability of one bad terminal pair."""
    l, r = tree.paired[-1]
    safe = ~((tree.y[l] == bad[0]) & (tree.y[r] == bad[1]))
    for t in reversed(range(tree.T)):
        m = tree.menus[t]
        nu = tree.shocks[t]
        l, r = tree.paired[t]
        relation = safe.reshape(-1, m, m, len(nu))[:, :, :, nu > 0].all(3)
        fixed = (l == r) & tree.masks[w][t][r] & use_mask
        relation[fixed] &= np.eye(m, dtype=bool)
        p = tree.kernels["orig"][t][l]
        q = tree.kernels[w][t][r]
        safe = np.ones(len(l), bool)
        for n in range(1, m + 1):
            for subset in combinations(range(m), n):
                ids = list(subset)
                neighbours = relation[:, ids, :].any(1)
                safe &= p[:, ids].sum(1) <= (q * neighbours).sum(1) + TOL
    return bool(safe[0])
