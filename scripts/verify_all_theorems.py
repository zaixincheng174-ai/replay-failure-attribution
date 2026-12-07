#!/usr/bin/env python
"""verify_all_theorems.py -- writer handles `full-theory-proofs`, `proof-check-fixes-r1`,
`proof-check-fixes-r2`, `proof-polish-final`, `nightmare-r1-theory-addendum`.

Independent executable verification of every finite construction, witness, solver and
edge case stated in THEORY_PROOFS.md.

  * Theorem witnesses are evaluated in exact rational arithmetic (fractions.Fraction).
  * Sharpness / optimisation claims are checked with scipy.optimize.linprog (HiGHS dual
    simplex, tightened tolerances) against independent brute-force formulations
    (full joint-path LPs, local response-table LPs).
  * Universal statements are proved in THEORY_PROOFS.md; this script only checks their
    finite instances and the solver implementations.

Run:  python scripts/verify_all_theorems.py
Prints a single JSON document on stdout. Exit status 0 iff every assertion passes. Comparisons use discrepancy < 1e-12 by
default; a few checks use looser explicit thresholds (e.g. 1e-9 for parallel-edge
compatibility and 5e-8 for the copied-radius value).
"""
import itertools as it
import json
import math
import sys
import time
import warnings
from collections import defaultdict, deque
from fractions import Fraction as Fr

import numpy as np
from scipy import sparse
from scipy.integrate import quad
from scipy.optimize import linprog
from scipy.stats import beta as beta_dist
from scipy.stats import binom

TOL = 1e-12
warnings.filterwarnings("ignore", message=".*roundoff error.*")
T0 = time.time()
REPORT = {"tolerance": TOL, "python": sys.version.split()[0], "sections": {}, "failures": []}


def _js(x):
    if isinstance(x, Fr):
        return str(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.ndarray):
        return [_js(v) for v in x.tolist()]
    if isinstance(x, (list, tuple)):
        return [_js(v) for v in x]
    if isinstance(x, dict):
        return {str(k): _js(v) for k, v in x.items()}
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    return x


def record(section, name, ok, **info):
    REPORT["sections"].setdefault(section, {})[name] = {"pass": bool(ok), **{k: _js(v) for k, v in info.items()}}
    if not ok:
        REPORT["failures"].append(f"{section}/{name}")


# ----------------------------------------------------------------------------------------
# LP helpers
# ----------------------------------------------------------------------------------------
LP_OPTS = {"primal_feasibility_tolerance": 1e-10, "dual_feasibility_tolerance": 1e-10}


def lp_solve(c, A_eq=None, b_eq=None, A_ub=None, b_ub=None, sense="max", bounds=(0, None)):
    sgn = -1.0 if sense == "max" else 1.0
    r = linprog(sgn * np.asarray(c, float), A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
                bounds=bounds, method="highs-ds", options=LP_OPTS)
    if r.status != 0:
        raise RuntimeError(r.message)
    return sgn * r.fun, r.x


def transport(mu, nv, c, sense):
    n, m = len(mu), len(nv)
    A = np.zeros((n + m, n * m))
    for i in range(n):
        A[i, i * m:(i + 1) * m] = 1
    for j in range(m):
        A[n + j, j::m] = 1
    val, x = lp_solve(np.asarray(c, float).reshape(-1), A, np.concatenate([mu, nv]), sense=sense)
    return val, np.clip(x, 0, None).reshape(n, m)


# ----------------------------------------------------------------------------------------
# Generic finite full-history instance (Section 1 of THEORY_PROOFS.md)
#   histories h = (a_1, e_1, ..., a_{t-1}, e_{t-1});  s_1 is implicit (the empty tuple)
# ----------------------------------------------------------------------------------------
class Inst:
    def __init__(self, T, nA, nu, pi, y, masks):
        self.T, self.nA = T, list(nA)
        self.nu = [np.asarray(v, float) for v in nu]
        self.pi, self.y, self.masks = pi, y, masks
        self._H = {}

    def H(self, t):
        if t not in self._H:
            self._H[t] = [()] if t == 1 else [h + (a, e) for h in self.H(t - 1)
                                              for a in range(self.nA[t - 2]) for e in range(len(self.nu[t - 2]))]
        return self._H[t]

    def pairs(self, t):
        by = defaultdict(list)
        for h in self.H(t):
            by[h[1::2]].append(h)
        return [(h0, hw) for hs in by.values() for h0 in hs for hw in hs]

    def k(self, w, t, h):
        return self.pi[w][(t, h)]

    def masked(self, w, t, h):
        return (t, h) in self.masks.get(w, ())


def grid_kernel(rng, k, zeros=False, top=6):
    while True:
        wts = rng.integers(0 if zeros else 1, top + 1, size=k).astype(float)
        if wts.sum() > 0:
            return wts / wts.sum()


def random_instance(rng, T, nA, nE, worlds=("0", "A"), mask_prob=0.0, zeros=False):
    nu = [grid_kernel(rng, nE[t]) for t in range(T)]
    inst = Inst(T, nA, nu, {w: {} for w in worlds}, {}, {w: set() for w in worlds if w != "0"})
    for t in range(1, T + 1):
        for h in inst.H(t):
            inst.pi["0"][(t, h)] = grid_kernel(rng, nA[t - 1], zeros)
            for w in worlds[1:]:
                if rng.uniform() < mask_prob:
                    inst.pi[w][(t, h)] = inst.pi["0"][(t, h)].copy()
                    inst.masks[w].add((t, h))
                else:
                    inst.pi[w][(t, h)] = grid_kernel(rng, nA[t - 1], zeros)
    inst.y = {h: int(rng.integers(0, 2)) for h in inst.H(T + 1)}
    return inst


RESCUE = lambda y0, yw: float(y0 == 0 and yw == 1)
HARM = lambda y0, yw: float(y0 == 1 and yw == 0)


def pair_dp(inst, w, payoff, sense, mask=True):
    """Theorem 2(a): backward recursion over paired full histories with Cpl^fix."""
    T = inst.T
    V = {pr: payoff(inst.y[pr[0]], inst.y[pr[1]]) for pr in inst.pairs(T + 1)}
    gam = {}
    for t in range(T, 0, -1):
        Vn, V = V, {}
        nu, nA = inst.nu[t - 1], inst.nA[t - 1]
        for (h0, hw) in inst.pairs(t):
            c = np.array([[sum(nu[e] * Vn[(h0 + (a, e), hw + (b, e))] for e in range(len(nu)))
                           for b in range(nA)] for a in range(nA)])
            mu, nv = inst.k("0", t, h0), inst.k(w, t, hw)
            if mask and h0 == hw and inst.masked(w, t, h0):
                G = np.diag(mu)
                val = float((G * c).sum())
            else:
                val, G = transport(mu, nv, c, sense)
            V[(h0, hw)] = val
            gam[(t, h0, hw)] = G
    return V[((), ())], gam


def world_marginal(inst, w):
    """Path law P_w of world w's terminal history, and per-step history laws."""
    P = {(): 1.0}
    per_t = {1: dict(P)}
    for t in range(1, inst.T + 1):
        Pn = defaultdict(float)
        for h, p in P.items():
            k = inst.k(w, t, h)
            for a in range(inst.nA[t - 1]):
                for e, q in enumerate(inst.nu[t - 1]):
                    Pn[h + (a, e)] += p * k[a] * q
        P = dict(Pn)
        per_t[t + 1] = P
    return P, per_t


def pair_forward(inst, gam):
    P = {((), ()): 1.0}
    for t in range(1, inst.T + 1):
        Pn = defaultdict(float)
        for (h0, hw), p in P.items():
            if p <= 0:
                continue
            G = gam[(t, h0, hw)]
            for a in range(inst.nA[t - 1]):
                for b in range(inst.nA[t - 1]):
                    if G[a, b] <= 0:
                        continue
                    for e, q in enumerate(inst.nu[t - 1]):
                        Pn[(h0 + (a, e), hw + (b, e))] += p * G[a, b] * q
        P = dict(Pn)
    return P


# ---------------------- full joint-path LP over G^fix(W') -------------------------------
def enum_paths(inst, worlds):
    paths = []

    def rec(t, hs, steps):
        if t > inst.T:
            paths.append(tuple(steps))
            return
        supp = [[a for a in range(inst.nA[t - 1]) if inst.k(w, t, hs[i])[a] > 0] for i, w in enumerate(worlds)]
        for acts in it.product(*supp):
            if any(hs[i] == hs[0] and inst.masked(w, t, hs[0]) and acts[i] != acts[0]
                   for i, w in enumerate(worlds) if i > 0):
                continue  # mask constraint (iii): such paths carry zero mass
            for e, q in enumerate(inst.nu[t - 1]):
                if q > 0:
                    rec(t + 1, tuple(hs[i] + (acts[i], e) for i in range(len(worlds))), steps + [(acts, e)])

    rec(1, tuple(() for _ in worlds), [])
    return paths


def hist_of(steps, i):
    out = ()
    for acts, e in steps:
        out += (acts[i], e)
    return out


def path_constraints(inst, worlds, paths):
    rows, cols, vals, b = [], [], [], []
    r = 0
    for t in range(1, inst.T + 1):
        groups = defaultdict(list)
        for j, p in enumerate(paths):
            groups[p[:t - 1]].append(j)
        for pref, js in groups.items():
            hs = [hist_of(pref, i) for i in range(len(worlds))]
            for i, w in enumerate(worlds):  # condition (i): own kernel given the joint past
                pv = inst.k(w, t, hs[i])
                byA = defaultdict(list)
                for j in js:
                    byA[paths[j][t - 1][0][i]].append(j)
                for a, ja in byA.items():
                    sa = set(ja)
                    for j in js:
                        rows.append(r); cols.append(j); vals.append((1.0 if j in sa else 0.0) - pv[a])
                    b.append(0.0); r += 1
            byAl = defaultdict(list)  # condition (ii): E_t independent of past and current actions
            for j in js:
                byAl[paths[j][t - 1][0]].append(j)
            nu = inst.nu[t - 1]
            for al, ja in byAl.items():
                byE = defaultdict(list)
                for j in ja:
                    byE[paths[j][t - 1][1]].append(j)
                for e, je in byE.items():
                    se = set(je)
                    for j in ja:
                        rows.append(r); cols.append(j); vals.append((1.0 if j in se else 0.0) - nu[e])
                    b.append(0.0); r += 1
    for j in range(len(paths)):
        rows.append(r); cols.append(j); vals.append(1.0)
    b.append(1.0); r += 1
    return sparse.csr_matrix((vals, (rows, cols)), shape=(r, len(paths))), np.array(b)


class PathLP:
    def __init__(self, inst, worlds):
        self.inst, self.worlds = inst, worlds
        self.paths = enum_paths(inst, worlds)
        self.A, self.b = path_constraints(inst, worlds, self.paths)
        self.term = [tuple(hist_of(p, i) for i in range(len(worlds))) for p in self.paths]

    def opt(self, f, sense):
        c = np.array([f(*hs) for hs in self.term])
        return lp_solve(c, self.A, self.b, sense=sense)


# ----------------------------------------------------------------------------------------
# Tree gluing (Lemma 2.3 / Theorem 2(b))
# ----------------------------------------------------------------------------------------
def glue_forest(vlaw, edges, tol=1e-9):
    """vlaw: vertex -> law; edges: list of (u, v, G) with G = law of (X_u, X_v).
    Returns (ok, info, pairlaw). Parallel edges are merged iff their laws agree."""
    groups, n_par = {}, 0
    for (u, v, G) in edges:
        key = frozenset((u, v))
        if key in groups:
            u0, v0, G0 = groups[key]
            Go = G if (u, v) == (u0, v0) else G.T
            if np.abs(Go - G0).max() > tol:
                return False, "incompatible parallel edges", None
            n_par += 1
        else:
            groups[key] = (u, v, G)
    parent = {x: x for x in vlaw}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    adj = defaultdict(list)
    for (u, v, G) in groups.values():
        ru, rv = find(u), find(v)
        if ru == rv:
            return False, "cycle", None
        parent[ru] = rv
        adj[u].append((v, G))
        adj[v].append((u, G.T))
    real, edge_real, seen = {}, {}, set()
    for root in vlaw:  # BFS layers inside every component; one fresh uniform per vertex
        if root in seen:
            continue
        seen.add(root)
        real[root] = np.asarray(vlaw[root], float).copy()
        dq = deque([root])
        while dq:
            p = dq.popleft()
            for (c, Gpc) in adj[p]:
                if c in seen:
                    continue
                seen.add(c)
                K = np.zeros_like(Gpc)
                for x in range(Gpc.shape[0]):
                    m = Gpc[x].sum()
                    K[x] = Gpc[x] / m if m > 0 else vlaw[c]
                real[c] = real[p] @ K
                edge_real[(p, c)] = real[p][:, None] * K
                dq.append(c)
    dev_v = max(float(np.abs(real[v] - np.asarray(vlaw[v])).max()) for v in vlaw)
    dev_e = 0.0
    for (u, v, G) in edges:
        R = edge_real[(u, v)] if (u, v) in edge_real else edge_real[(v, u)].T
        dev_e = max(dev_e, float(np.abs(R - G).max()))

    def pairlaw(u, v):
        return edge_real[(u, v)] if (u, v) in edge_real else edge_real[(v, u)].T

    return True, {"vertex_dev": dev_v, "edge_dev": dev_e, "parallel_merged": n_par}, pairlaw


def realize_local(inst, w, gam, payoff):
    """Build the own-history maps of Theorem 2(b) step by step and evaluate the induced law."""
    P = {((), ()): 1.0}
    devs = []
    for t in range(1, inst.T + 1):
        reach = [pr for pr, p in P.items() if p > 1e-13]
        rep = lambda side, h: ("c", h) if inst.masked(w, t, h) else (side, h)
        vlaw = {}
        for h in inst.H(t):
            vlaw[rep("0", h)] = inst.k("0", t, h)
            vlaw[rep("w", h)] = inst.k(w, t, h)
        edges = []
        for (h0, hw) in reach:
            u, v = rep("0", h0), rep("w", hw)
            if u == v:  # tautological identity loop: gamma must be diagonal
                devs.append(float(np.abs(gam[(t, h0, hw)] - np.diag(vlaw[u])).max()))
                continue
            edges.append((u, v, gam[(t, h0, hw)]))
        ok, info, pairlaw = glue_forest(vlaw, edges)
        if not ok:
            return None, {"t": t, "reason": info}
        devs += [info["vertex_dev"], info["edge_dev"]]
        Pn = defaultdict(float)
        for (h0, hw) in reach:
            u, v = rep("0", h0), rep("w", hw)
            L = np.diag(vlaw[u]) if u == v else pairlaw(u, v)
            for a in range(inst.nA[t - 1]):
                for b in range(inst.nA[t - 1]):
                    if L[a, b] > 0:
                        for e, q in enumerate(inst.nu[t - 1]):
                            Pn[(h0 + (a, e), hw + (b, e))] += P[(h0, hw)] * L[a, b] * q
        P = dict(Pn)
    val = sum(p * payoff(inst.y[h0], inst.y[hw]) for (h0, hw), p in P.items())
    return val, {"max_dev": max(devs) if devs else 0.0}


def graph_cycle_kind(inst, w, gam, t):
    """Classify the contracted multigraph at step t (forest / parallel / cycle)."""
    P = pair_forward_partial(inst, gam, t)
    reach = [pr for pr, p in P.items() if p > 1e-13]
    rep = lambda side, h: ("c", h) if inst.masked(w, t, h) else (side, h)
    vlaw = {}
    for h in inst.H(t):
        vlaw[rep("0", h)] = inst.k("0", t, h)
        vlaw[rep("w", h)] = inst.k(w, t, h)
    edges = [(rep("0", h0), rep("w", hw), gam[(t, h0, hw)]) for (h0, hw) in reach if rep("0", h0) != rep("w", hw)]
    ok, info, _ = glue_forest(vlaw, edges)
    return "forest" if ok else info, len(edges)


def pair_forward_partial(inst, gam, tmax):
    P = {((), ()): 1.0}
    for t in range(1, tmax):
        Pn = defaultdict(float)
        for (h0, hw), p in P.items():
            G = gam[(t, h0, hw)]
            for a in range(inst.nA[t - 1]):
                for b in range(inst.nA[t - 1]):
                    if G[a, b] > 0:
                        for e, q in enumerate(inst.nu[t - 1]):
                            Pn[(h0 + (a, e), hw + (b, e))] += p * G[a, b] * q
        P = dict(Pn)
    return P


# ----------------------------------------------------------------------------------------
# exact helpers for piecewise-constant replay maps on [0,1)
# ----------------------------------------------------------------------------------------
def icdf(p, u):
    """inverse CDF of a finite law p (list of Fractions) at u in [0,1)."""
    s = Fr(0)
    for a, q in enumerate(p):
        s += q
        if u < s:
            return a
    return max(a for a, q in enumerate(p) if q > 0)


def cells(breaks):
    pts = sorted(set([Fr(0), Fr(1)] + [Fr(x) for x in breaks if 0 < x < 1]))
    return [((lo + hi) / 2, hi - lo) for lo, hi in zip(pts[:-1], pts[1:])]


def law_of(fn, breaks, k):
    out = [Fr(0)] * k
    for mid, ln in cells(breaks):
        out[fn(mid)] += ln
    return out


def cums(p):
    s, out = Fr(0), []
    for q in p:
        s += q
        out.append(s)
    return out


# ========================================================================================
# Proposition 0
# ========================================================================================
def check_prop0(rng):
    S = "Prop0_inclusion_and_harness_scope"
    # (a) inverse-CDF / antithetic: exact marginals and mask-identity
    worst = Fr(0)
    for _ in range(50):
        k = int(rng.integers(2, 5))
        w = [Fr(int(x)) for x in rng.integers(1, 9, size=k)]
        p = [x / sum(w) for x in w]
        br = cums(p) + [1 - c for c in cums(p)]
        L1 = law_of(lambda u: icdf(p, u), br, k)
        L2 = law_of(lambda u: icdf(p, 1 - u) if u > 0 else icdf(p, Fr(0)), br, k)
        worst = max(worst, max(abs(a - b) for a, b in zip(L1, p)), max(abs(a - b) for a, b in zip(L2, p)))
    record(S, "inverse_cdf_and_antithetic_marginals_exact", worst == 0, max_abs_error=worst, trials=50)
    # identical kernels => identical inverse-CDF maps pointwise (mask respected automatically)
    p = [Fr(1, 3), Fr(1, 6), Fr(1, 2)]
    same = all(icdf(p, m) == icdf(list(p), m) for m, _ in cells(cums(p)))
    record(S, "inverse_cdf_mask_identity", same)
    # (b) independent substreams by binary-digit interleaving: bijection on dyadic grid
    kbits, N = 4, 3
    seen = set()
    for code in range(2 ** (kbits * N)):
        bits = [(code >> (kbits * N - 1 - i)) & 1 for i in range(kbits * N)]
        streams = tuple(tuple(bits[j::N]) for j in range(N))
        seen.add(streams)
    bij = len(seen) == 2 ** (kbits * N)
    record(S, "digit_interleaving_is_measure_preserving_on_dyadic_grid", bij, bits_per_stream=kbits, streams=N)
    # dyadic kernels: substream actions are exactly independent with the right marginals
    p0, pA = [Fr(3, 8), Fr(5, 8)], [Fr(1, 4), Fr(1, 2), Fr(1, 4)]
    joint = defaultdict(Fr)
    kb = 3
    for code in range(2 ** (2 * kb)):
        bits = [(code >> (2 * kb - 1 - i)) & 1 for i in range(2 * kb)]
        v = [sum(Fr(bits[j + 2 * i], 2 ** (i + 1)) for i in range(kb)) + Fr(1, 2 ** (kb + 1)) for j in range(2)]
        joint[(icdf(p0, v[0]), icdf(pA, v[1]))] += Fr(1, 2 ** (2 * kb))
    err = max(abs(joint[(a, b)] - p0[a] * pA[b]) for a in range(2) for b in range(3))
    record(S, "independent_substreams_product_law_exact", err == 0, max_abs_error=err)
    # (c) Gumbel-max: P(argmax_a log p_a + G_a = a) = p_a  (numerical quadrature of the unsimplified integrand)
    gerr = 0.0
    for _ in range(10):
        p = rng.dirichlet(np.ones(3))
        for a in range(3):
            f = lambda x, a=a: p[a] * math.exp(-x) * math.exp(-p[a] * math.exp(-x)) * \
                np.prod([math.exp(-p[b] * math.exp(-x)) for b in range(3) if b != a])
            val = quad(f, -40, 60, epsabs=1e-15, epsrel=1e-14, limit=400)[0]
            gerr = max(gerr, abs(val - p[a]))
    record(S, "gumbel_max_marginals", gerr < TOL, max_abs_error=gerr)
    # (d) persistent asynchronously consumed stream: 2-step counterexample
    #   A_1 in {0,1}, A_2 in {0,1}; pi_1^0 = delta_0, pi_1^A = Bern(1/2); pi_2^0 = Bern(1/2), pi_2^A = delta_0;
    #   y(a1,a2) = max(a1,a2). Stream V_1, V_2, ... ; each world consumes one draw per stochastic call.
    law = defaultdict(Fr)
    for (m1, l1) in cells([Fr(1, 2)]):
        for (m2, l2) in cells([Fr(1, 2)]):
            V = [m1, m2]
            a1_0, ptr0 = 0, 0                          # deterministic call consumes nothing
            a2_0 = int(V[ptr0] < Fr(1, 2)); ptr0 += 1   # world 0 step 2 reads V_1
            a1_A = int(V[0] < Fr(1, 2))                  # world A step 1 reads V_1
            a2_A = 0
            law[(a1_0, a2_0, a1_A, a2_A)] += l1 * l2
    y = lambda a1, a2: max(a1, a2)
    R_stream = sum(p for (a10, a20, a1A, a2A), p in law.items() if y(a10, a20) == 0 and y(a1A, a2A) == 1)
    cond = sum(p for (a10, a20, a1A, a2A), p in law.items() if a20 == 1 and a1A == 1) / \
        sum(p for (a10, a20, a1A, a2A), p in law.items() if a1A == 1)
    pi = {"0": {}, "A": {}}
    inst = Inst(2, [2, 2], [[1.0], [1.0]], pi, {}, {"A": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([1.0, 0.0]); pi["A"][(1, h)] = np.array([0.5, 0.5])
    for h in inst.H(2):
        pi["0"][(2, h)] = np.array([0.5, 0.5]); pi["A"][(2, h)] = np.array([1.0, 0.0])
    inst.y = {h: y(h[0], h[2]) for h in inst.H(3)}
    lp = PathLP(inst, ("0", "A"))
    f = lambda h0, hA: RESCUE(inst.y[h0], inst.y[hA])
    lo, hi = lp.opt(f, "min")[0], lp.opt(f, "max")[0]
    ok = R_stream == 0 and cond == 1 and abs(lo - 0.25) < TOL and abs(hi - 0.25) < TOL
    record(S, "persistent_stream_violates_bicausality", ok, stream_rescue=R_stream,
           P_A2_0_eq_1_given_A1_A_eq_1=cond, bicausal_identified_set=[lo, hi])


# ========================================================================================
# Theorem 1 (CHSH)
# ========================================================================================
def chsh_instance():
    # A_1 = {f0:0, f1:1, rA:2, rB:3}; E_1 = E_2 = {0}; E_3 = (K, F) coded e = 2K + F
    nu3 = [0.5 * 1 / 8, 0.5 * 7 / 8, 0.5 * 1 / 8, 0.5 * 7 / 8]
    pi = {"0": {}, "A": {}, "B": {}}
    inst = Inst(3, [4, 2, 2], [[1.0], [1.0], nu3], pi, {}, {"A": set(), "B": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([.5, .5, 0, 0]); pi["A"][(1, h)] = np.array([0, 0, 1., 0]); pi["B"][(1, h)] = np.array([0, 0, 0, 1.])
    for h in inst.H(2):
        pi["0"][(2, h)] = np.array([1., 0]); pi["A"][(2, h)] = np.array([.5, .5]); pi["B"][(2, h)] = np.array([1., 0])
    for h in inst.H(3):
        pi["0"][(3, h)] = np.array([.5, .5]); pi["A"][(3, h)] = np.array([.5, .5]); pi["B"][(3, h)] = np.array([1., 0])

    def y(h):
        a1, a2, a3, e3 = h[0], h[2], h[4], h[5]
        K, F = e3 // 2, e3 % 2
        if a1 in (0, 1):
            return a3 if K == a1 else 1
        if a1 == 2:
            return a3 ^ (K * a2)
        return F

    inst.y = {h: y(h) for h in inst.H(4)}
    return inst, y


def check_theorem1():
    S = "Theorem1_CHSH_strict_separation"
    inst, y = chsh_instance()
    # (a) y single-valued: one value per history, route read from A_1
    record(S, "a_evaluator_total_and_single_valued", len(inst.y) == len(inst.H(4)) == 4 * 1 * 2 * 1 * 2 * 4,
           histories=len(inst.H(4)))
    # parity obstruction on all 16 deterministic response tables
    counts = {}
    for a0, a1, b0, b1 in it.product((0, 1), repeat=4):
        A, B = (a0, a1), (b0, b1)
        m = sum((A[x] ^ B[z]) == (1 ^ (x * z)) for x in (0, 1) for z in (0, 1))
        counts[(a0, a1, b0, b1)] = m
    record(S, "e_parity_matches_in_{1,3}_for_all_16_tables", set(counts.values()) <= {1, 3},
           histogram={k: list(counts.values()).count(k) for k in (0, 1, 2, 3, 4)})
    # complement mixtures: fair marginals, R_A = M(tau)/16 exactly
    okc = True
    for tau, m in counts.items():
        comp = tuple(1 - v for v in tau)
        marg_ok = all(Fr(tau[i] + comp[i], 2) == Fr(1, 2) for i in range(4))
        S_tau = sum(tau[x] == 0 and tau[2 + z] == (1 ^ (x * z)) for x in (0, 1) for z in (0, 1))
        S_comp = sum(comp[x] == 0 and comp[2 + z] == (1 ^ (x * z)) for x in (0, 1) for z in (0, 1))
        RA = Fr(1, 8) * Fr(S_tau + S_comp, 2)
        okc &= marg_ok and RA == Fr(m, 16)
    record(S, "e_complement_mixture_attains_M_over_16", okc)

    # exact R_A, R_B under an arbitrary bicausal step-3 coupling (Fractions), formula (c)
    def exact_RA_RB(tcoup):
        """tcoup[(x,z)] = Pr(a=0,b=0 | x,z) in [0,1/2] (fair 2x2 coupling)."""
        RA = RB = Fr(0); form = Fr(0)
        for x, z in it.product((0, 1), repeat=2):
            t = tcoup[(x, z)]
            cp = {(0, 0): t, (0, 1): Fr(1, 2) - t, (1, 0): Fr(1, 2) - t, (1, 1): t}
            for (a, b), pab in cp.items():
                form += Fr(1, 4) * pab * Fr(1, 4) * ((a ^ b) == (1 ^ (x * z)))
                for K, F in it.product((0, 1), repeat=2):
                    pe = Fr(1, 2) * (Fr(7, 8) if F else Fr(1, 8))
                    pr = Fr(1, 4) * pab * pe
                    h0 = (x, 0, 0, 0, a, 2 * K + F); hA = (2, 0, z, 0, b, 2 * K + F); hB = (3, 0, 0, 0, 0, 2 * K + F)
                    Y0, YA, YB = y(h0), y(hA), y(hB)
                    RA += pr * (Y0 == 0 and YA == 1); RB += pr * (Y0 == 0 and YB == 1)
        return RA, RB, form

    import random
    rr = random.Random(11)
    okf = True
    for _ in range(200):
        tc = {xz: Fr(rr.randint(0, 16), 32) for xz in it.product((0, 1), repeat=2)}
        RA, RB, form = exact_RA_RB(tc)
        okf &= (RA == form) and (RB == Fr(7, 32))
    record(S, "c_RA_formula_and_RB_7_over_32_under_200_random_bicausal_couplings", okf)
    # Gamma^+: b = a xor 1 xor xz (so a = b iff 1^xz = 0);  Gamma^-: b = a xor xz
    RA_plus, RB_plus, _ = exact_RA_RB({(x, z): (Fr(1, 2) if (1 ^ (x * z)) == 0 else Fr(0)) for x in (0, 1) for z in (0, 1)})
    RA_minus, _, _ = exact_RA_RB({(x, z): (Fr(1, 2) if (x * z) == 0 else Fr(0)) for x in (0, 1) for z in (0, 1)})
    record(S, "d_bicausal_endpoints_attained_exactly", RA_minus == 0 and RA_plus == Fr(1, 4) and RB_plus == Fr(7, 32),
           Gamma_minus_RA=RA_minus, Gamma_plus_RA=RA_plus)

    # (b)+(d) full joint-path LPs over G^fix
    lp2 = PathLP(inst, ("0", "A"))
    fA = lambda h0, hA: RESCUE(inst.y[h0], inst.y[hA])
    lo, hi = lp2.opt(fA, "min")[0], lp2.opt(fA, "max")[0]
    record(S, "d_pathLP_bicausal_RA_range_[0,1/4]", abs(lo) < TOL and abs(hi - 0.25) < TOL, lp=[lo, hi])
    dmin, g_min = pair_dp(inst, "A", RESCUE, "min")
    dmax, g_max = pair_dp(inst, "A", RESCUE, "max")
    record(S, "d_DP_equals_pathLP", abs(dmin - lo) < TOL and abs(dmax - hi) < TOL, dp=[dmin, dmax])
    # x independent of z under every Gamma: max of |Pr(x=0,z=0) - 1/4| over G is 0
    fxz = lambda h0, hA: float(h0[0] == 0 and hA[2] == 0)
    xz_lo, xz_hi = lp2.opt(fxz, "min")[0], lp2.opt(fxz, "max")[0]
    record(S, "b_x_independent_of_z_under_all_bicausal_laws", abs(xz_lo - .25) < TOL and abs(xz_hi - .25) < TOL,
           range=[xz_lo, xz_hi])
    lp3 = PathLP(inst, ("0", "A", "B"))
    fD = lambda h0, hA, hB: RESCUE(inst.y[h0], inst.y[hA]) - RESCUE(inst.y[h0], inst.y[hB])
    fB = lambda h0, hA, hB: RESCUE(inst.y[h0], inst.y[hB])
    Dlo, Dhi = lp3.opt(fD, "min")[0], lp3.opt(fD, "max")[0]
    Blo, Bhi = lp3.opt(fB, "min")[0], lp3.opt(fB, "max")[0]
    record(S, "c_RB_identically_7_over_32_pathLP", abs(Blo - 7 / 32) < TOL and abs(Bhi - 7 / 32) < TOL, range=[Blo, Bhi])
    record(S, "f_bicausal_RA_minus_RB_range_[-7/32,+1/32]", abs(Dlo + 7 / 32) < TOL and abs(Dhi - 1 / 32) < TOL,
           range=[Dlo, Dhi])
    # (e) local class: law of the response table (a_0,a_1,b_0,b_1)(U_3) = any law on {0,1}^4 with fair marginals
    tables = list(it.product((0, 1), repeat=4))
    Aeq = [[1.0] * 16] + [[1.0 if t_[i] == 1 else 0.0 for t_ in tables] for i in range(4)]
    beq = [1.0, .5, .5, .5, .5]
    cS = [sum(t_[x] == 0 and t_[2 + z] == (1 ^ (x * z)) for x in (0, 1) for z in (0, 1)) / 8 for t_ in tables]
    Llo, Lhi = lp_solve(cS, Aeq, beq, sense="min")[0], lp_solve(cS, Aeq, beq, sense="max")[0]
    record(S, "e_local_RA_range_[1/16,3/16]_LP", abs(Llo - 1 / 16) < TOL and abs(Lhi - 3 / 16) < TOL, range=[Llo, Lhi])
    # explicit shift family: a_x(u)=1{u>=1/2}, b_z(u)=1{(u+theta) mod 1 >= 1/2}: R_A=(1+4 theta)/16
    okshift = True
    for theta in [Fr(0), Fr(1, 8), Fr(1, 4), Fr(3, 8), Fr(1, 2)]:
        br = [Fr(1, 2), (Fr(1, 2) - theta) % 1, (1 - theta) % 1]
        RA = Fr(0)
        for mid, ln in cells(br):
            a = int(mid >= Fr(1, 2)); b = int((mid + theta) % 1 >= Fr(1, 2))
            for x, z in it.product((0, 1), repeat=2):
                RA += ln * Fr(1, 8) * (a == 0 and b == (1 ^ (x * z)))
        okshift &= RA == (1 + 4 * theta) / 16
    record(S, "e_local_shift_family_attains_every_value_(1+4theta)/16", okshift)
    # contracted graph at t=3 under the bicausal maximiser contains a 4-cycle (no forest)
    kind, ne = graph_cycle_kind(inst, "A", g_max, 3)
    record(S, "t3_support_graph_has_cycle", kind == "cycle", kind=kind, edges=ne)
    record(S, "f_ranking_consequence", Fr(7, 32) - Fr(3, 16) == Fr(1, 32) and Fr(1, 4) - Fr(7, 32) == Fr(1, 32),
           local_min_RB_minus_RA="1/32", bicausal_max_RA_minus_RB="1/32")


def check_cached_bit_harness():
    """Remark (synchronized one-bit cache): shared fair draws X, Z, C at steps 1-3. World 0 plays f_X, then 0,
    then a = C. Repair A plays r_A, caches X, plays Z, then b = C xor 1 xor XZ. Exact rational check that every
    call has its prescribed kernel given the joint past, that R_A = 1/4 > 7/32 = R_B, and that A's step-3 action
    is not a function of (H_3^A, U_3), so the harness lies outside G_loc^fix."""
    S = "Theorem1_CHSH_strict_separation"
    _, y = chsh_instance()
    RA = RB = Fr(0)
    cond = {}          # (X, Z) -> Pr(b = 1 | X, Z), and (X, C) -> Pr(a = 1 | X)
    own = {}           # (A's own history (r_A, 0, Z, 0), C) -> set of b values across X
    for X, Z, C in it.product((0, 1), repeat=3):
        a, b = C, C ^ 1 ^ (X * Z)
        cond.setdefault(("b", X, Z), Fr(0)); cond[("b", X, Z)] += Fr(1, 2) * b
        cond.setdefault(("a", X, Z), Fr(0)); cond[("a", X, Z)] += Fr(1, 2) * a
        own.setdefault((Z, C), set()).add(b)
        for K, F in it.product((0, 1), repeat=2):
            pe = Fr(1, 2) * (Fr(7, 8) if F else Fr(1, 8))
            pr = Fr(1, 8) * pe
            h0 = (X, 0, 0, 0, a, 2 * K + F); hA = (2, 0, Z, 0, b, 2 * K + F); hB = (3, 0, 0, 0, 0, 2 * K + F)
            Y0, YA, YB = y(h0), y(hA), y(hB)
            RA += pr * (Y0 == 0 and YA == 1); RB += pr * (Y0 == 0 and YB == 1)
    kernels_ok = all(v == Fr(1, 2) for v in cond.values())
    outside = any(len(v) > 1 for v in own.values())
    ok = kernels_ok and RA == Fr(1, 4) and RB == Fr(7, 32) and RA > RB and outside
    record(S, "cached_bit_harness_realizes_bicausal_max_outside_Gloc", ok, R_A=RA, R_B=RB,
           fair_given_joint_past=kernels_ok, step3_depends_on_unrecorded_X=outside)


def check_forest_not_necessary():
    """Section 8: forest passing is sufficient, not necessary. Keep CHSH steps 1-2 and set y = a_3. Both bicausal
    optimizers have a cycle in the step-3 contracted graph, yet the executable rules b = a and b = 1 - a attain both
    endpoints [0, 1/2]."""
    S = "Theorem2b_forest_sufficient_not_necessary"
    inst, _ = chsh_instance()
    inst.y = {h: h[4] for h in inst.H(4)}
    lo, g_lo = pair_dp(inst, "A", RESCUE, "min")
    hi, g_hi = pair_dp(inst, "A", RESCUE, "max")
    k_lo, _ = graph_cycle_kind(inst, "A", g_lo, 3)
    k_hi, _ = graph_cycle_kind(inst, "A", g_hi, 3)
    # Executable rules: world 0 plays a = C, repair A plays b = C (common) or b = 1 - C (antithetic) at step 3.
    exe = {}
    for name, rule in (("common", lambda c: c), ("antithetic", lambda c: 1 - c)):
        r = Fr(0)
        for x, z, c in it.product((0, 1), repeat=3):
            r += Fr(1, 8) * (c == 0 and rule(c) == 1)
        exe[name] = r
    ok = (abs(lo) < TOL and abs(hi - .5) < TOL and k_lo != "forest" and k_hi != "forest"
          and exe["common"] == 0 and exe["antithetic"] == Fr(1, 2))
    record(S, "chsh_routing_y_a3_cycle_yet_both_endpoints_executable", ok, bicausal=[lo, hi],
           step3_graph_min=k_lo, step3_graph_max=k_hi, executable=exe)


def coloring_instance(n, edges):
    """Three-step unmasked reduction from 3-colorability (Appendix C). World 0 draws vertex i at step 1, plays a dummy
    action at step 2 and a uniform colour a at step 3. The repair takes route n at step 1, draws vertex j at step 2 and
    a uniform colour b at step 3. The terminal event (k, c) is uniform. Y^0 = 0 iff (k, c) = (i, a); the repair succeeds
    iff (k = j and c = b) or ({k, j} in E and c != b)."""
    E = {frozenset(e) for e in edges}
    nu3 = [1.0 / (3 * n)] * (3 * n)
    pi = {"0": {}, "A": {}}
    inst = Inst(3, [n + 1, n + 1, 3], [[1.0], [1.0], nu3], pi, {}, {"A": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([1.0 / n] * n + [0.0]); pi["A"][(1, h)] = np.array([0.0] * n + [1.0])
    for h in inst.H(2):
        pi["0"][(2, h)] = np.array([1.0] + [0.0] * n); pi["A"][(2, h)] = np.array([1.0 / n] * n + [0.0])
    for h in inst.H(3):
        for w in "0A":
            pi[w][(3, h)] = np.array([1 / 3, 1 / 3, 1 / 3])

    def y(h):
        a1, a2, a3, e3 = h[0], h[2], h[4], h[5]
        k, c = divmod(e3, 3)
        if a1 < n:
            return 0 if (k, c) == (a1, a3) else 1
        return int((k == a2 and c == a3) or (frozenset((k, a2)) in E and c != a3))

    inst.y = {h: y(h) for h in inst.H(4)}
    return inst, E


def executable_coloring_max(n, E):
    """Exact executable maximum: steps 1-2 give independent uniform (i, j); a fresh U_3 induces a law on response
    tables (a_0..a_{n-1}, b_0..b_{n-1}) with uniform coordinate marginals. LP over all 3^(2n) tables."""
    tabs = list(it.product(range(3), repeat=2 * n))
    c = np.array([sum(((i == j and t[i] == t[n + j]) or (frozenset((i, j)) in E and t[i] != t[n + j]))
                      for i in range(n) for j in range(n)) for t in tabs], float) / (3 * n ** 3)
    A, b = [np.ones(len(tabs))], [1.0]
    for coord in range(2 * n):
        for col in range(2):
            A.append(np.array([float(t[coord] == col) for t in tabs])); b.append(1 / 3)
    return lp_solve(c, A_eq=np.array(A), b_eq=np.array(b), sense="max")[0]


def check_coloring_hardness():
    """Appendix C: the bicausal maximum is (n + 2m) / (3 n^3); an executable replay attains it iff G is 3-colourable."""
    S = "Remark7_executable_bounds_NP_hard_3colouring"
    out, ok = {}, True
    for name, n, edges, colourable in (("K3", 3, [(0, 1), (0, 2), (1, 2)], True),
                                       ("K4", 4, [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)], False),
                                       ("C4", 4, [(0, 1), (1, 2), (2, 3), (3, 0)], True)):
        inst, E = coloring_instance(n, edges)
        bic = pair_dp(inst, "A", RESCUE, "max")[0]
        formula = (n + 2 * len(edges)) / (3 * n ** 3)
        exe = executable_coloring_max(n, E)
        attained = abs(exe - bic) < TOL
        out[name] = dict(bicausal=bic, formula=formula, executable=exe, attained=attained)
        ok &= abs(bic - formula) < TOL and attained == colourable and exe <= bic + TOL
    ok &= abs(out["K4"]["executable"] - 7 / 96) < TOL
    record(S, "bicausal_max_formula_and_attainment_iff_3colourable", ok, cases=out)


# ========================================================================================
# Theorem 2(a): DP = full path LP (masked and unmasked)
# ========================================================================================
def check_theorem2a(rng):
    S = "Theorem2a_population_bicausal_DP"
    fams = [("T2_A2_E2", 2, [2, 2], [2, 2], 14), ("T2_A3_E2", 2, [3, 2], [2, 1], 8), ("T3_A2_E122", 3, [2, 2, 2], [1, 2, 2], 8)]
    for name, T, nA, nE, n in fams:
        worst, cnt = 0.0, 0
        for _ in range(n):
            inst = random_instance(rng, T, nA, nE, mask_prob=0.35)
            lp = PathLP(inst, ("0", "A"))
            for pay_name, pay in (("rescue", RESCUE), ("harm", HARM)):
                f = lambda h0, hA: pay(inst.y[h0], inst.y[hA])
                for sense in ("min", "max"):
                    d = pair_dp(inst, "A", pay, sense)[0]
                    l = lp.opt(f, sense)[0]
                    worst = max(worst, abs(d - l)); cnt += 1
        record(S, f"DP_vs_pathLP_{name}_masked", worst < TOL, max_abs_error=worst, comparisons=cnt)


# ========================================================================================
# Theorem 2(b) + corollaries
# ========================================================================================
def acyclic_support(G):
    n, m = G.shape
    edges = [(i, n + j) for i in range(n) for j in range(m) if G[i, j] > 1e-12]
    parent = list(range(n + m))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for u, v in edges:
        if find(u) == find(v):
            return False
        parent[find(u)] = find(v)
    return True


def check_theorem2b(rng):
    S = "Theorem2b_contracted_forest_sufficiency"
    # Corollary 2a: unmasked T=2 -> local exact with an extreme-point step-1 coupling
    worst, acyc, cnt = 0.0, True, 0
    for _ in range(20):
        inst = random_instance(rng, 2, [3, 3], [2, 2], mask_prob=0.0)
        for sense in ("max", "min"):
            v, gam = pair_dp(inst, "A", RESCUE, sense)
            acyc &= acyclic_support(gam[(1, (), ())])
            lv, info = realize_local(inst, "A", gam, RESCUE)
            if lv is None:
                acyc = False
                continue
            worst = max(worst, abs(lv - v), info["max_dev"]); cnt += 1
    record(S, "Cor2a_unmasked_T2_vertex_support_acyclic_and_local_equals_DP", acyc and worst < TOL and cnt == 40,
           max_abs_error=worst, realized=cnt)
    # masked T=2 and unmasked/masked T=3: whenever every contracted graph is a forest, local value == DP value
    stats = {}
    for name, T, nA, nE, mp in (("T2_masked", 2, [2, 2], [2, 2], .5), ("T3_unmasked", 3, [2, 2, 2], [1, 2, 2], 0.0),
                                ("T3_masked", 3, [2, 2, 2], [1, 2, 2], .4)):
        worst, forest, nonforest = 0.0, 0, 0
        for _ in range(16):
            inst = random_instance(rng, T, nA, nE, mask_prob=mp)
            for sense in ("max", "min"):
                v, gam = pair_dp(inst, "A", RESCUE, sense)
                lv, info = realize_local(inst, "A", gam, RESCUE)
                if lv is None:
                    nonforest += 1
                else:
                    forest += 1
                    worst = max(worst, abs(lv - v), info["max_dev"])
        stats[name] = {"forest": forest, "not_forest": nonforest, "max_abs_error": worst}
        record(S, f"forest_implies_local_equals_DP_{name}", worst < TOL, forest_cases=forest,
               nonforest_cases=nonforest, max_abs_error=worst)
    # parallel-edge obstruction example (T=3, masked step 2)
    inst = parallel_edge_instance()
    vmax, gam = pair_dp(inst, "A", RESCUE, "max")
    kind, ne = graph_cycle_kind(inst, "A", gam, 2)
    # local class value: step-1 coupling P00 in [0,1/2]; step-2 shared maps (X_[0], X_[1]) any fair 2x2 law
    best = -1.0
    for P00 in np.linspace(0, .5, 51):
        tabs = list(it.product((0, 1), repeat=2))
        c = [P00 * .5 * 1.0 + (.5 - P00) * (float(x0 == 0 and x1 == 0) + float(x0 == 0 and x1 == 1)) for (x0, x1) in tabs]
        # P00 * W2((0),(0)) where masked diagonal value is 1/2 (computed below), P11 contributes 0
        Aeq = [[1.0] * 4, [1.0 if t_[0] == 1 else 0.0 for t_ in tabs], [1.0 if t_[1] == 1 else 0.0 for t_ in tabs]]
        best = max(best, lp_solve(c, Aeq, [1, .5, .5], sense="max")[0])
    # exact check of the masked diagonal continuation used above
    W2 = pair_dp_values_at(inst, "A", RESCUE, "max", 2)
    W2_00, W2_11 = W2[((0, 0), (0, 0))], W2[((1, 0), (1, 0))]
    record(S, "parallel_edge_obstruction_example", kind == "incompatible parallel edges" and abs(vmax - .5) < TOL
           and abs(best - .25) < TOL and abs(W2_00 - .5) < TOL and abs(W2_11) < TOL,
           bicausal_sup=vmax, local_sup=best, graph=kind, masked_diag_values=[W2_00, W2_11])
    # compatible parallel edges are merged and realised
    vlaw = {"g": np.array([.5, .5]), "h": np.array([.3, .7])}
    G = np.array([[.3, .2], [0., .5]])
    ok, info, pl = glue_forest(vlaw, [("g", "h", G), ("h", "g", G.T)])
    record(S, "compatible_parallel_edges_merge_and_realise", ok and info["parallel_merged"] == 1 and info["edge_dev"] < TOL)
    ok2, info2, _ = glue_forest(vlaw, [("g", "h", G), ("h", "g", np.array([[0., .3], [.5, .2]]))])
    record(S, "incompatible_parallel_edges_detected", (not ok2) and info2 == "incompatible parallel edges")


def pair_dp_values_at(inst, w, payoff, sense, tstop):
    T = inst.T
    V = {pr: payoff(inst.y[pr[0]], inst.y[pr[1]]) for pr in inst.pairs(T + 1)}
    for t in range(T, tstop - 1, -1):
        Vn, V = V, {}
        nu, nA = inst.nu[t - 1], inst.nA[t - 1]
        for (h0, hw) in inst.pairs(t):
            c = np.array([[sum(nu[e] * Vn[(h0 + (a, e), hw + (b, e))] for e in range(len(nu))) for b in range(nA)] for a in range(nA)])
            mu, nv = inst.k("0", t, h0), inst.k(w, t, hw)
            if h0 == hw and inst.masked(w, t, h0):
                V[(h0, hw)] = float((np.diag(mu) * c).sum())
            else:
                V[(h0, hw)] = transport(mu, nv, c, sense)[0]
    return V


def parallel_edge_instance():
    pi = {"0": {}, "A": {}}
    inst = Inst(3, [2, 2, 2], [[1.], [1.], [1.]], pi, {}, {"A": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([.5, .5]); pi["A"][(1, h)] = np.array([.5, .5])
    for h in inst.H(2):
        pi["0"][(2, h)] = np.array([.5, .5]); pi["A"][(2, h)] = np.array([.5, .5]); inst.masks["A"].add((2, h))
    q0 = {(0, 0): 0, (0, 1): 1, (1, 0): 1, (1, 1): 0}   # world-0 deterministic step-3 action at (a1,a2)
    qA = {(1, 0): 1, (1, 1): 0, (0, 0): 1, (0, 1): 0}   # world-A deterministic step-3 action at (a1,a2)
    for h in inst.H(3):
        a1, a2 = h[0], h[2]
        pi["0"][(3, h)] = np.array([1. - q0[(a1, a2)], float(q0[(a1, a2)])])
        pi["A"][(3, h)] = np.array([1. - qA[(a1, a2)], float(qA[(a1, a2)])])
    inst.y = {h: h[4] for h in inst.H(4)}
    return inst


# ========================================================================================
# Theorem 2(c): T=2 masked odd cycle
# ========================================================================================
def check_theorem2c():
    S = "Theorem2c_T2_masked_odd_cycle"
    pi = {"0": {}, "A": {}}
    inst = Inst(2, [2, 2], [[1.], [1.]], pi, {}, {"A": {(2, (0, 0))}})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([1 / 3, 2 / 3]); pi["A"][(1, h)] = np.array([1 / 3, 2 / 3])
    for h in inst.H(2):
        pi["0"][(2, h)] = np.array([.5, .5]); pi["A"][(2, h)] = np.array([.5, .5])
    inst.y = {h: h[2] for h in inst.H(3)}
    v, gam = pair_dp(inst, "A", RESCUE, "max")
    lp = PathLP(inst, ("0", "A"))
    l = lp.opt(lambda h0, hA: RESCUE(inst.y[h0], inst.y[hA]), "max")[0]
    G1 = gam[(1, (), ())]
    record(S, "bicausal_sup_1/2_DP_and_pathLP", abs(v - .5) < TOL and abs(l - .5) < TOL,
           dp=v, lp=l, optimal_step1_coupling=G1)
    kind, ne = graph_cycle_kind(inst, "A", gam, 2)
    record(S, "contracted_graph_is_triangle_although_bipartite_support_is_a_path",
           kind == "cycle" and ne == 3 and acyclic_support(G1), kind=kind, edges=ne)
    # local class: tables (c, v, w) in {0,1}^3 with fair marginals; objective linear in q for fixed law
    tabs = list(it.product((0, 1), repeat=3))
    Aeq = [[1.0] * 8] + [[1.0 if t_[i] == 1 else 0.0 for t_ in tabs] for i in range(3)]

    def local_max(q):
        c = [q * (float(cc == 0 and ww == 1) + float(vv == 0 and cc == 1)) + (2 / 3 - q) * float(vv == 0 and ww == 1)
             for (cc, vv, ww) in tabs]
        return lp_solve(c, Aeq, [1, .5, .5, .5], sense="max")[0]

    ends = [local_max(0.0), local_max(1 / 3)]
    grid = max(local_max(q) for q in np.linspace(0, 1 / 3, 61))
    record(S, "local_sup_1/3_over_all_step1_couplings", max(ends) < 1 / 3 + TOL and abs(max(ends) - 1 / 3) < TOL
           and grid < 1 / 3 + TOL, endpoint_values=ends, grid_max=grid)
    # pointwise odd-cycle inequality: #disagreeing pairs among 3 bits is 0 or 2
    record(S, "pointwise_three_cycle_bound", all(((c_ != v_) + (v_ != w_) + (c_ != w_)) in (0, 2) for c_, v_, w_ in tabs))
    # exact attainment for every q: c = v = 1{u<1/2}, w = 1 - c
    ok = True
    for q in [Fr(0), Fr(1, 6), Fr(1, 3)]:
        R = Fr(0)
        for mid, ln in cells([Fr(1, 2)]):
            c_ = int(mid < Fr(1, 2)); v_ = c_; w_ = 1 - c_
            R += ln * (q * ((c_ == 0 and w_ == 1) + (v_ == 0 and c_ == 1)) + (Fr(2, 3) - q) * (v_ == 0 and w_ == 1))
        ok &= R == Fr(1, 3)
    record(S, "exact_local_attainment_1/3_for_q_in_{0,1/6,1/3}", ok)


# ========================================================================================
# Theorem 2(d): per-trace capped simplex
# ========================================================================================
def greedy_capped(v, caps, sense):
    order = np.argsort(-v if sense == "max" else v, kind="stable")
    kappa, mass = np.zeros(len(v)), 1.0
    for a in order:
        take = min(caps[a], mass)
        kappa[a] = take
        mass -= take
        if mass <= 1e-15:
            break
    return float(kappa @ v), kappa


def reachable_per_trace(inst, w, hfull, t, hw):
    """hw in H^{e,r}_t: events match the logged trace, and at every earlier masked factual
    prefix the history continues with the logged action (Theorem 4(e))."""
    if hw[1::2] != hfull[1::2][:t - 1]:
        return False
    for s in range(1, t):
        pre = hfull[:2 * (s - 1)]
        if hw[:2 * (s - 1)] == pre and inst.masked(w, s, pre) and hw[2 * (s - 1)] != hfull[2 * (s - 1)]:
            return False
    return True


def sharpened_4e_bound(inst, w, hfull, rho, rhoh, kernel_hat):
    """sum_t max_{h in H^{e,o}_t} (TV + |rho-rhohat|)/max(rho,rhohat) over reachable histories."""
    bound = 0.0
    for t in range(1, inst.T + 1):
        ht0 = hfull[:2 * (t - 1)]
        m = 0.0
        for hw in inst.H(t):
            if not reachable_per_trace(inst, w, hfull, t, hw):
                continue
            if hw == ht0 and inst.masked(w, t, hw):
                continue
            tv = .5 * float(np.abs(inst.k(w, t, hw) - kernel_hat(t, hw)).sum())
            m = max(m, (tv + abs(rhoh[t] - rho[t])) / max(rho[t], rhoh[t]))
        bound += m
    return bound


def per_trace_dp(inst, w, hfull, sense, pihat=None, rhohat=None):
    T = inst.T
    a0, ev = hfull[0::2], hfull[1::2]
    kw = (lambda t, h: pihat[(t, h)]) if pihat is not None else (lambda t, h: inst.k(w, t, h))

    def hw(acts):
        out = ()
        for i, a in enumerate(acts):
            out += (a, ev[i])
        return out

    V = {hw(acts): float(inst.y[hw(acts)]) for acts in it.product(*[range(inst.nA[s]) for s in range(T)])}
    kap = {}
    for t in range(T, 0, -1):
        ht0 = hfull[:2 * (t - 1)]
        rho = rhohat[t] if rhohat is not None else inst.k("0", t, ht0)[a0[t - 1]]
        Vn, V = V, {}
        for acts in it.product(*[range(inst.nA[s]) for s in range(t - 1)]):
            h = hw(acts)
            v = np.array([Vn[h + (b, ev[t - 1])] for b in range(inst.nA[t - 1])])
            if h == ht0 and inst.masked(w, t, h):
                kappa = np.zeros(len(v)); kappa[a0[t - 1]] = 1.0
                V[h] = float(v[a0[t - 1]])
            else:
                V[h], kappa = greedy_capped(v, kw(t, h) / rho, sense)
            kap[(t, h)] = kappa
    return V[()], kap


def check_theorem2d(rng):
    S = "Theorem2d_per_trace_capped_simplex"
    # single-step greedy vs LP over the capped simplex (prefix-domination argument)
    worst = 0.0
    for _ in range(300):
        k = int(rng.integers(2, 6))
        v = rng.uniform(size=k)
        rho = rng.uniform(.05, 1)
        pw = rng.dirichlet(np.ones(k))
        caps = pw / rho
        for sense in ("max", "min"):
            g = greedy_capped(v, caps, sense)[0]
            l = lp_solve(v, [np.ones(k)], [1.0], sense=sense, bounds=list(zip([0] * k, caps)))[0]
            worst = max(worst, abs(g - l))
    record(S, "greedy_equals_capped_simplex_LP", worst < TOL, max_abs_error=worst, trials=600)
    # full per-trace DP vs conditional path LP, masked instances, and star-gluing local realisation
    worst_lp, worst_loc, ntr = 0.0, 0.0, 0
    for fam in ((2, [2, 2], [2, 2]), (3, [2, 2, 2], [1, 2, 2]), (2, [3, 3], [2, 1])):
        for _ in range(6):
            inst = random_instance(rng, fam[0], fam[1], fam[2], mask_prob=.4)
            lp = PathLP(inst, ("0", "A"))
            P0, _ = world_marginal(inst, "0")
            traces = [h for h, p in P0.items() if p > 1e-6 and inst.y[h] == 0]
            for h in traces[:4]:
                for sense in ("max", "min"):
                    v, kap = per_trace_dp(inst, "A", h, sense)
                    f = lambda h0, hA, h=h: float(h0 == h) * inst.y[hA]
                    l = lp.opt(f, sense)[0] / P0[h]
                    worst_lp = max(worst_lp, abs(v - l))
                    worst_loc = max(worst_loc, star_realise(inst, "A", h, kap, v))
                    ntr += 1
    record(S, "per_trace_DP_equals_conditional_pathLP_masked", worst_lp < TOL, max_abs_error=worst_lp, cases=ntr)
    record(S, "Cor2b_star_gluing_realises_per_trace_optimum_locally", worst_loc < TOL, max_abs_error=worst_loc)


def star_realise(inst, w, hfull, kap, target):
    """Corollary 2b: complete each kappa row to a coupling, glue the star with one uniform, evaluate."""
    T = inst.T
    a0, ev = hfull[0::2], hfull[1::2]
    worst = 0.0
    eff = {}
    for t in range(1, T + 1):
        ht0 = hfull[:2 * (t - 1)]
        mu = inst.k("0", t, ht0)
        rho = mu[a0[t - 1]]
        center = ("c", ht0) if inst.masked(w, t, ht0) else ("0", ht0)
        vlaw = {center: mu}
        edges = []
        for acts in it.product(*[range(inst.nA[s]) for s in range(t - 1)]):
            h = ()
            for i, a in enumerate(acts):
                h += (a, ev[i])
            if h == ht0 and inst.masked(w, t, h):
                continue  # leaf merged into the centre (tautological loop)
            nv = inst.k(w, t, h)
            kappa = kap[(t, h)]
            G = np.zeros((len(mu), len(nv)))
            G[a0[t - 1]] = rho * kappa
            resid = nv - rho * kappa
            worst = max(worst, max(0.0, -resid.min()))
            if rho < 1:
                for a in range(len(mu)):
                    if a != a0[t - 1]:
                        G[a] = mu[a] * np.clip(resid, 0, None) / (1 - rho)
            vlaw[("w", h)] = nv
            edges.append((center, ("w", h), G))
        ok, info, pl = glue_forest(vlaw, edges)
        if not ok:
            return 1.0
        worst = max(worst, info["vertex_dev"], info["edge_dev"])
        for (_, leaf, G) in edges:
            eff[(t, leaf[1])] = pl(center, leaf)[a0[t - 1]] / rho
        if inst.masked(w, t, ht0):
            d = np.zeros(len(mu)); d[a0[t - 1]] = 1.0
            eff[(t, ht0)] = d
    # conditional value of the star-realised local SCM
    P = {(): 1.0}
    for t in range(1, T + 1):
        Pn = defaultdict(float)
        for h, p in P.items():
            for b, q in enumerate(eff[(t, h)]):
                if q > 0:
                    Pn[h + (b, ev[t - 1])] += p * q
        P = dict(Pn)
    val = sum(p * inst.y[h] for h, p in P.items())
    return max(worst, abs(val - target))


# ========================================================================================
# Theorem 3
# ========================================================================================
def glue_residual(inst, lp3, fD, gA, gB, target):
    """Theorem 3(1): explicit conditional gluing Gamma = Gamma_0A * Gamma_0B / P_0 along H^0.
    Null factual paths (P_0(h^0) = 0) get glued mass 0 BEFORE any division (zero-prefix convention);
    all arithmetic runs with divide/invalid raising, and the residual must be finite."""
    with np.errstate(divide="raise", invalid="raise", over="raise"):
        PA, PB = pair_forward(inst, gA), pair_forward(inst, gB)
        P0, _ = world_marginal(inst, "0")
        idx = {lp3.term[j]: j for j in range(len(lp3.paths))}
        x = np.zeros(len(lp3.paths)); offpath = 0.0
        byA, byB = defaultdict(list), defaultdict(list)
        for (h0, hA), p in PA.items():
            byA[h0].append((hA, p))
        for (h0, hB), p in PB.items():
            byB[h0].append((hB, p))
        for h0, la in byA.items():
            if P0.get(h0, 0.0) == 0.0:
                continue  # glued mass 0 on null factual paths; no quotient formed
            for hA, pa in la:
                for hB, pb in byB[h0]:
                    m = pa * pb / P0[h0]
                    if m <= 0:
                        continue
                    j = idx.get((h0, hA, hB))
                    if j is None:
                        offpath += m
                    else:
                        x[j] += m
        resid = float(np.abs(lp3.A @ x - lp3.b).max())
        val = float(np.array([fD(*hs) for hs in lp3.term]) @ x)
    # check every component individually BEFORE max(): Python's max() can silently drop a NaN
    if not all(math.isfinite(float(z)) for z in (resid, offpath, val, target)) or not np.isfinite(x).all():
        return math.inf
    return max(resid, offpath, abs(val - target))


def check_theorem3(rng):
    S = "Theorem3_gluing_reversal_audit"
    worst, worst_glue, n = 0.0, 0.0, 0
    for _ in range(14):
        inst = random_instance(rng, 2, [2, 2], [2, 2], worlds=("0", "A", "B"), mask_prob=.35)
        LA, gLA = pair_dp(inst, "A", RESCUE, "min"); UA, gUA = pair_dp(inst, "A", RESCUE, "max")
        LB, gLB = pair_dp(inst, "B", RESCUE, "min"); UB, gUB = pair_dp(inst, "B", RESCUE, "max")
        lp3 = PathLP(inst, ("0", "A", "B"))
        fD = lambda h0, hA, hB: RESCUE(inst.y[h0], inst.y[hA]) - RESCUE(inst.y[h0], inst.y[hB])
        Dhi, Dlo = lp3.opt(fD, "max")[0], lp3.opt(fD, "min")[0]
        worst = max(worst, abs(Dhi - (UA - LB)), abs(Dlo - (LA - UB)))
        # explicit path-level conditional gluing along H^0 of the two extremal pair laws
        for gA, gB, target in ((gUA, gLB, UA - LB), (gLA, gUB, LA - UB)):
            worst_glue = max(worst_glue, glue_residual(inst, lp3, fD, gA, gB, target))
        n += 1
    record(S, "gluing_equivalence_3world_LP_extremes", worst < TOL, max_abs_error=worst, instances=n)
    record(S, "explicit_conditional_gluing_satisfies_all_constraints", worst_glue < TOL, max_abs_residual=worst_glue)
    # reviewer case (proof_check_r2 #11): one step, event law (1, 0) -> zero-mass terminal entries
    zinst = Inst(1, [2], [[1.0, 0.0]], {"0": {(1, ()): np.array([.5, .5])}, "A": {(1, ()): np.array([.3, .7])},
                                        "B": {(1, ()): np.array([.6, .4])}}, {}, {"A": set(), "B": set()})
    zinst.y = {h: int(h[0]) for h in zinst.H(2)}
    zLA, zgLA = pair_dp(zinst, "A", RESCUE, "min"); zUA, zgUA = pair_dp(zinst, "A", RESCUE, "max")
    zLB, zgLB = pair_dp(zinst, "B", RESCUE, "min"); zUB, zgUB = pair_dp(zinst, "B", RESCUE, "max")
    zlp = PathLP(zinst, ("0", "A", "B"))
    zfD = lambda h0, hA, hB: RESCUE(zinst.y[h0], zinst.y[hA]) - RESCUE(zinst.y[h0], zinst.y[hB])
    P0z, _ = world_marginal(zinst, "0")
    n_null = sum(1 for p in P0z.values() if p == 0.0)
    zres = max(glue_residual(zinst, zlp, zfD, zgUA, zgLB, zUA - zLB), glue_residual(zinst, zlp, zfD, zgLA, zgUB, zLA - zUB))
    nan_fails = glue_residual(zinst, zlp, zfD, zgUA, zgLB, float("nan")) == math.inf  # NaN target must fail
    record(S, "gluing_zero_probability_event_null_prefix_guard",
           math.isfinite(zres) and zres < TOL and n_null > 0 and nan_fails,
           max_abs_residual=zres, null_factual_terminal_paths=n_null, nan_target_returns_inf=nan_fails)
    check_executable_reversal(S)
    check_audit_rule(S)
    check_externalisation(rng)


def reversal_instance():
    pi = {"0": {}, "A": {}, "B": {}}
    inst = Inst(2, [3, 2], [[1.], [1.]], pi, {}, {"A": set(), "B": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([.5, .5, 0]); pi["A"][(1, h)] = np.array([.5, 0, .5]); pi["B"][(1, h)] = np.array([0, .5, .5])
    q = {0: .5, 1: .5, 2: .75}
    for h in inst.H(2):
        for w in "0AB":
            pi[w][(2, h)] = np.array([1 - q[h[0]], q[h[0]]])
        inst.masks["A"].add((2, h)); inst.masks["B"].add((2, h))
    inst.y = {h: h[2] for h in inst.H(3)}
    return inst


def check_executable_reversal(S):
    """Theorem 3(2): untouched-call-preserving executable 3-world reversal (exact)."""
    half, tq = Fr(1, 2), Fr(3, 4)
    q = {0: half, 1: half, 2: tq}
    step1 = {"0": lambda u: 0 if u < half else 1, "A": lambda u: 0 if u < half else 2, "B": lambda u: 2 if u < half else 1}
    # inverse-CDF replay with per-history action listing order; phi_r shared by every world (untouched step-2 calls)
    order_maps = {
        "M1": {0: lambda u: int(u >= half), 1: lambda u: int(u < half), 2: lambda u: int(u < tq)},
        "M2": {0: lambda u: int(u < half), 1: lambda u: int(u >= half), 2: lambda u: int(u < tq)},
        "M_common": {r: (lambda u, r=r: int(u < q[r])) for r in range(3)},
    }
    out = {}
    br = [half, tq, Fr(1, 4)]
    for name, phi in order_maps.items():
        # explicit per-world step-2 maps; each world reads only its own route and U_2
        step2 = {w: {r: phi[r] for r in range(3)} for w in "0AB"}
        joint = defaultdict(Fr)
        tied_ok = True
        for m1, l1 in cells([half]):
            for m2, l2 in cells(br):
                x = {w: step1[w](m1) for w in "0AB"}
                Y = {w: step2[w][x[w]](m2) for w in "0AB"}
                joint[(x["0"], x["A"], x["B"], Y["0"], Y["A"], Y["B"])] += l1 * l2
                # untouched step-2 calls at equal histories must give world 0's answer
                tied_ok &= all(Y[w] == Y["0"] for w in "AB" if x[w] == x["0"])
        # marginal kernels: each world's law of (A1, A2) equals pi_1(a1) pi_2(a2|a1)
        pi1 = {"0": {0: half, 1: half}, "A": {0: half, 2: half}, "B": {1: half, 2: half}}
        okm = True
        for wi, w in enumerate("0AB"):
            marg = defaultdict(Fr)
            for key, p in joint.items():
                marg[(key[wi], key[3 + wi])] += p
            for (a1, a2), p in marg.items():
                okm &= p == pi1[w].get(a1, 0) * (q[a1] if a2 == 1 else 1 - q[a1])
            okm &= sum(marg.values()) == 1
        # (L2): every step-2 call is untouched, so each repair's map must equal world 0's map pointwise
        okmask = tied_ok and all(step2[w][r](m) == step2["0"][r](m)
                                 for w in "AB" for r in range(3) for m, _ in cells(br))
        RA = sum(p for k_, p in joint.items() if k_[3] == 0 and k_[4] == 1)
        RB = sum(p for k_, p in joint.items() if k_[3] == 0 and k_[5] == 1)
        pw = {w: sum(p for k_, p in joint.items() if k_[3 + i] == 1) for i, w in enumerate("0AB")}
        out[name] = {"R_A": RA, "R_B": RB, "p": pw, "marginals_ok": okm, "mask_ok": okmask}
    # independent substreams per history: d = Pr(phi_r=0) Pr(phi_r'=1)
    RA_ind = half * (1 - q[1]) * q[2]; RB_ind = half * (1 - q[0]) * q[2]
    ok = (out["M1"]["R_A"] == Fr(1, 8) and out["M1"]["R_B"] == Fr(1, 4) and out["M2"]["R_A"] == Fr(1, 4)
          and out["M2"]["R_B"] == Fr(1, 8) and out["M_common"]["R_A"] == out["M_common"]["R_B"] == Fr(1, 8)
          and RA_ind == RB_ind == Fr(3, 16)
          and all(o["marginals_ok"] and o["mask_ok"] for o in out.values())
          and all(o["p"]["A"] - o["p"]["0"] == o["p"]["B"] - o["p"]["0"] == Fr(1, 8) for o in out.values()))
    inst = reversal_instance()
    b = {w: (pair_dp(inst, w, RESCUE, "min")[0], pair_dp(inst, w, RESCUE, "max")[0]) for w in "AB"}
    okb = (abs(b["A"][0] - 1 / 8) < TOL and abs(b["A"][1] - .5) < TOL and abs(b["B"][0] - 1 / 8) < TOL
           and abs(b["B"][1] - .5) < TOL)
    record(S, "untouched_call_preserving_executable_reversal_exact", ok and okb, mechanisms=out,
           independent_substreams={"R_A": RA_ind, "R_B": RB_ind}, masked_bicausal_bounds=b)


def check_externalisation(rng):
    """Proposition 3.3: externalising a fresh internal draw into a shared logged event shrinks [L, U]."""
    S = "Theorem3_gluing_reversal_audit"
    worst, strict = -1.0, 0
    for _ in range(30):
        mp = .3
        # refined model: E_1 = Z (fair, shared, logged), step-2 kernels depend on (a1, z)
        pi_r = {"0": {}, "A": {}}
        ref = Inst(2, [2, 2], [[.5, .5], [1.]], pi_r, {}, {"A": set()})
        pi_o = {"0": {}, "A": {}}
        orig = Inst(2, [2, 2], [[1.], [1.]], pi_o, {}, {"A": set()})
        for h in ref.H(1):
            for w in "0A":
                pi_r[w][(1, h)] = grid_kernel(rng, 2); pi_o[w][(1, h)] = pi_r[w][(1, h)]
        for a1 in (0, 1):
            masked = rng.uniform() < mp
            for w in "0A":
                ks = [grid_kernel(rng, 2) for z in (0, 1)]
                if w == "A" and masked:
                    ks = [pi_r["0"][(2, (a1, z))] for z in (0, 1)]
                for z in (0, 1):
                    pi_r[w][(2, (a1, z))] = ks[z]
                pi_o[w][(2, (a1, 0))] = .5 * (ks[0] + ks[1])
            if masked:
                ref.masks["A"] |= {(2, (a1, 0)), (2, (a1, 1))}; orig.masks["A"].add((2, (a1, 0)))
        yv = {(a1, a2): int(rng.integers(0, 2)) for a1 in (0, 1) for a2 in (0, 1)}
        ref.y = {h: yv[(h[0], h[2])] for h in ref.H(3)}
        orig.y = {h: yv[(h[0], h[2])] for h in orig.H(3)}
        Lr, Ur = pair_dp(ref, "A", RESCUE, "min")[0], pair_dp(ref, "A", RESCUE, "max")[0]
        Lo, Uo = pair_dp(orig, "A", RESCUE, "min")[0], pair_dp(orig, "A", RESCUE, "max")[0]
        worst = max(worst, Lo - Lr, Ur - Uo)
        strict += (Ur - Lr) < (Uo - Lo) - 1e-9
    record(S, "externalisation_monotonicity", worst <= TOL, max_violation=worst, strictly_tighter=strict, trials=30)


def classify(LA, UA, LB, UB, local_witness_signs):
    if LA > UB:
        return "Certified Ordering (A>B)"
    if LB > UA:
        return "Certified Ordering (B>A)"
    if (+1 in local_witness_signs) and (-1 in local_witness_signs):
        return "Certified Executable Reversal"
    return "Unresolved"


def pilot_masked_instance():
    """Pilot tool-routing example (PILOT_THEORY_ANALYSIS.md) with its untouched-call masks."""
    pi = {"0": {}, "A": {}, "B": {}}
    inst = Inst(2, [2, 2], [[.25, .75], [1.]], pi, {}, {"A": set(), "B": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([.5, .5]); pi["A"][(1, h)] = np.array([0., 1.]); pi["B"][(1, h)] = np.array([.5, .5])
        inst.masks["B"].add((1, h))
    r = {"0": {1: 1., 0: 0.}, "A": {1: 1., 0: 0.}, "B": {1: 1., 0: .5}}
    for h in inst.H(2):
        Z = int(h[0] == h[1])
        for w in "0AB":
            pi[w][(2, h)] = np.array([1 - r[w][Z], r[w][Z]])
        inst.masks["A"].add((2, h))
        if Z == 1:
            inst.masks["B"].add((2, h))
    inst.y = {h: h[2] for h in inst.H(3)}
    return inst


def check_audit_rule(S):
    res = {}
    # (i) pilot example with masks: certified ordering
    inst = pilot_masked_instance()
    LA, UA = pair_dp(inst, "A", RESCUE, "min")[0], pair_dp(inst, "A", RESCUE, "max")[0]
    LB, UB = pair_dp(inst, "B", RESCUE, "min")[0], pair_dp(inst, "B", RESCUE, "max")[0]
    LBu, UBu = pair_dp(inst, "B", RESCUE, "min", mask=False)[0], pair_dp(inst, "B", RESCUE, "max", mask=False)[0]
    res["pilot_masked"] = {"bounds": [LA, UA, LB, UB], "verdict": classify(LA, UA, LB, UB, set()),
                           "B_bounds_without_mask": [LBu, UBu]}
    ok1 = (abs(LA - .375) < TOL and abs(UA - .375) < TOL and abs(LB - .25) < TOL and abs(UB - .25) < TOL
           and abs(LBu - .25) < TOL and abs(UBu - .5) < TOL and res["pilot_masked"]["verdict"] == "Certified Ordering (A>B)")
    # (ii) Theorem 3 reversal instance: executable reversal
    inst = reversal_instance()
    LA, UA = pair_dp(inst, "A", RESCUE, "min")[0], pair_dp(inst, "A", RESCUE, "max")[0]
    LB, UB = pair_dp(inst, "B", RESCUE, "min")[0], pair_dp(inst, "B", RESCUE, "max")[0]
    v2 = classify(LA, UA, LB, UB, {+1, -1})  # M2 gives A>B, M1 gives B>A
    res["reversal_instance"] = {"bounds": [LA, UA, LB, UB], "verdict": v2}
    # (iii) CHSH: bicausal overlap but every local mechanism ranks B>A -> Unresolved is the honest output
    inst, _ = chsh_instance()
    LA, UA = pair_dp(inst, "A", RESCUE, "min")[0], pair_dp(inst, "A", RESCUE, "max")[0]
    LB, UB = pair_dp(inst, "B", RESCUE, "min")[0], pair_dp(inst, "B", RESCUE, "max")[0]
    v3 = classify(LA, UA, LB, UB, {-1})
    res["chsh"] = {"bounds": [LA, UA, LB, UB], "verdict": v3}
    ok = ok1 and v2 == "Certified Executable Reversal" and v3 == "Unresolved" and abs(LB - 7 / 32) < TOL and abs(UB - 7 / 32) < TOL
    # soundness of Certified Ordering on random 3-world instances: every 3-world bicausal law ranks A>B
    rng = np.random.default_rng(99)
    nsound, worst = 0, 0.0
    for _ in range(40):
        inst = random_instance(rng, 2, [2, 2], [2, 1], worlds=("0", "A", "B"), mask_prob=.4, zeros=True)
        LA = pair_dp(inst, "A", RESCUE, "min")[0]; UB = pair_dp(inst, "B", RESCUE, "max")[0]
        if LA > UB + 1e-9:
            lp3 = PathLP(inst, ("0", "A", "B"))
            Dlo = lp3.opt(lambda h0, hA, hB: RESCUE(inst.y[h0], inst.y[hA]) - RESCUE(inst.y[h0], inst.y[hB]), "min")[0]
            worst = max(worst, abs(Dlo - (LA - UB)))
            ok &= Dlo > 0
            nsound += 1
    record(S, "audit_rule_three_outcomes_and_soundness", ok and worst < TOL and nsound > 0, cases=res,
           certified_ordering_instances_checked=nsound, max_abs_error=worst)


# ========================================================================================
# Theorem 4: finite-sample certification
# ========================================================================================
def check_theorem4(rng):
    S = "Theorem4_finite_sample"
    # (a) Weissman L1 inequality, exact multinomial enumeration
    viol, cnt = 0, 0
    for n in (5, 10, 20, 30):
        for p in (np.array([.2, .3, .5]), np.array([.6, .3, .1]), np.array([1 / 3] * 3)):
            pm = {}
            for c0 in range(n + 1):
                for c1 in range(n + 1 - c0):
                    c2 = n - c0 - c1
                    lp_ = (math.lgamma(n + 1) - math.lgamma(c0 + 1) - math.lgamma(c1 + 1) - math.lgamma(c2 + 1)
                           + sum(c * math.log(q) for c, q in zip((c0, c1, c2), p) if c > 0))
                    pm[(c0, c1, c2)] = (math.exp(lp_), np.abs(np.array([c0, c1, c2]) / n - p).sum())
            for eps in (.2, .4, .6, .8):
                prob = sum(pr for pr, d in pm.values() if d >= eps - 1e-15)
                bound = (2 ** 3 - 2) * math.exp(-n * eps ** 2 / 2)
                viol += prob > bound + TOL
                cnt += 1
    record(S, "Weissman_L1_bound_exact_multinomial", viol == 0, violations=viol, cases=cnt)
    # (b) Clopper-Pearson: exact coverage and strictly positive upper limit at zero counts
    beta_ = .05
    worst_cov, zero_ok = 1.0, True
    for n in range(1, 26):
        lo = [0.0 if x == 0 else beta_dist.ppf(beta_ / 2, x, n - x + 1) for x in range(n + 1)]
        hi = [1.0 if x == n else beta_dist.ppf(1 - beta_ / 2, x + 1, n - x) for x in range(n + 1)]
        zero_ok &= hi[0] > 0 and abs(hi[0] - (1 - (beta_ / 2) ** (1 / n))) < TOL
        for p in np.concatenate([np.linspace(0, 1, 401), [1e-6, 1 - 1e-6]]):
            cov = sum(binom.pmf(x, n, p) for x in range(n + 1) if lo[x] - 1e-15 <= p <= hi[x] + 1e-15)
            worst_cov = min(worst_cov, cov)
    record(S, "Clopper_Pearson_coverage_and_positive_zero_count_upper_limit", worst_cov >= 1 - beta_ - TOL and zero_ok,
           min_coverage=worst_cov, level=1 - beta_)
    # (c) one-step TV perturbation lemma
    worst = -1.0
    for _ in range(300):
        k = int(rng.integers(2, 5))
        mu, nv = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        mu2, nv2 = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        c = rng.uniform(size=(k, k))
        for sense in ("max", "min"):
            d = abs(transport(mu, nv, c, sense)[0] - transport(mu2, nv2, c, sense)[0])
            worst = max(worst, d - (.5 * np.abs(mu - mu2).sum() + .5 * np.abs(nv - nv2).sum()))
    record(S, "one_step_TV_perturbation_lemma", worst <= TOL, max_slack_violation=worst)
    # (d) path-level simulation lemma with masks (pooled estimates on masked cells)
    worst1, worst2, worst3 = -1.0, -1.0, -1.0
    for _ in range(14):
        inst = random_instance(rng, 2, [2, 2], [2, 2], mask_prob=.35)
        hat = perturb(inst, rng, .15)
        for sense in ("max", "min"):
            W = pair_dp(inst, "A", RESCUE, sense)[0]
            Wh = pair_dp(hat, "A", RESCUE, sense)[0]
            dP = delta_sum(inst, hat, inst)
            dPh = delta_sum(inst, hat, hat)
            if sense == "max":
                worst1 = max(worst1, (W - Wh) - dP); worst2 = max(worst2, (Wh - W) - dPh)
            else:
                worst1 = max(worst1, (Wh - W) - dP); worst2 = max(worst2, (W - Wh) - dPh)
            # Theorem 4(c), factor-free: |W(pi) - W(q)| <= min(delta(P), delta(P_hat)) <= delta(P_hat)
            worst3 = max(worst3, abs(W - Wh) - min(dP, dPh), abs(W - Wh) - dPh)
    record(S, "simulation_lemma_one_sided_bounds", worst1 <= TOL and worst2 <= TOL, slack1=worst1, slack2=worst2)
    record(S, "computable_bound_min_reach_weighted_TV_factor_free", worst3 <= TOL, slack=worst3)
    # (e) robust confidence-polytope DP contains the truth
    worst = -1.0
    for _ in range(8):
        inst = random_instance(rng, 2, [2, 2], [2, 1], mask_prob=.35)
        hat = perturb(inst, rng, .2)
        rad = {}
        for w in ("0", "A"):
            for t in (1, 2):
                for h in inst.H(t):
                    rad[(w, t, h)] = float(np.abs(inst.k(w, t, h) - hat.k(w, t, h)).sum()) + 1e-9
        # unsampled cell: full simplex (radius 2) on one random world-A step-2 cell
        hh = inst.H(2)[int(rng.integers(0, len(inst.H(2))))]
        rad[("A", 2, hh)] = 2.0
        for sense in ("max", "min"):
            W = pair_dp(inst, "A", RESCUE, sense)[0]
            Wr = robust_dp(hat, rad, sense)
            worst = max(worst, (W - Wr) if sense == "max" else (Wr - W))
    record(S, "robust_polytope_DP_brackets_true_bounds", worst <= TOL, max_violation=worst)
    # (f) per-trace denominator sensitivity, sharpened: denominator max(rho, rhohat), maximum over
    # histories reachable under the masked recursion (a masked factual prefix contributes nothing).
    worst, cases, masked_prefix_cases = -1.0, 0, 0
    for fam in ((2, [2, 2], [2, 2]), (3, [2, 2, 2], [1, 2, 2]), (2, [3, 3], [2, 1])):
        for _ in range(12):
            inst = random_instance(rng, fam[0], fam[1], fam[2], mask_prob=.5)
            hat = perturb(inst, rng, .15)
            P0, _ = world_marginal(inst, "0")
            for h in [h for h, p in P0.items() if p > 1e-3][:3]:
                a0 = h[0::2]
                T_ = inst.T
                rho = {t: float(inst.k("0", t, h[:2 * (t - 1)])[a0[t - 1]]) for t in range(1, T_ + 1)}
                for mode in ("hat", "free"):
                    if mode == "hat":
                        rhoh = {t: float(hat.k("0", t, h[:2 * (t - 1)])[a0[t - 1]]) for t in rho}
                    else:
                        rhoh = {t: float(rng.uniform(.02, 1)) for t in rho}
                    pihat = {(t, hw): (inst.k("A", t, hw) if inst.masked("A", t, hw) else hat.k("A", t, hw))
                             for t in range(1, T_ + 1) for hw in inst.H(t)}
                    bound = sharpened_4e_bound(inst, "A", h, rho, rhoh, lambda t, hw: pihat[(t, hw)])
                    masked_prefix_cases += any(inst.masked("A", t, h[:2 * (t - 1)]) for t in range(1, T_))
                    for sense in ("max", "min"):
                        V = per_trace_dp(inst, "A", h, sense)[0]
                        Vh = per_trace_dp(inst, "A", h, sense, pihat=pihat, rhohat=rhoh)[0]
                        worst = max(worst, abs(V - Vh) - bound)
                        cases += 1
    record(S, "Theorem4e_sharpened_reachable_per_trace_bound", worst <= TOL, max_violation=worst,
           dp_comparisons=cases, traces_with_masked_factual_prefix=masked_prefix_cases)
    # Lemma 5.5 (sharpened): |f(pi/rho) - f(pi'/rho')| <= (TV(pi,pi') + |rho-rho'|) / max(rho,rho')
    worst = -1.0
    for _ in range(2000):
        k = int(rng.integers(2, 6))
        v = rng.uniform(size=k)
        p1, p2 = rng.dirichlet(np.ones(k)), rng.dirichlet(np.ones(k))
        if rng.uniform() < .5:
            p2 = np.clip(p1 + .05 * rng.uniform(-1, 1, k), 1e-9, None); p2 /= p2.sum()
        r1 = rng.uniform(.01, 1); r2 = np.clip(r1 * (1 + .3 * rng.uniform(-1, 1)), .005, 1)
        for sense in ("max", "min"):
            d = abs(greedy_capped(v, p1 / r1, sense)[0] - greedy_capped(v, p2 / r2, sense)[0])
            worst = max(worst, d - (.5 * np.abs(p1 - p2).sum() + abs(r1 - r2)) / max(r1, r2))
    record(S, "Lemma5_5_sharpened_max_denominator", worst <= TOL, max_violation=worst, trials=4000)
    # amplification example: exact
    rho, eta = Fr(1, 100), Fr(1, 10)
    pw1 = rho / 2
    V = min(Fr(1), pw1 / rho); rhoh = rho * (1 + eta); Vh = min(Fr(1), pw1 / rhoh)
    bound = abs(rhoh - rho) / max(rho, rhoh)
    ok = V - Vh == abs(rhoh - rho) / (2 * rhoh) and (V - Vh) <= bound and 2 * (V - Vh) >= bound
    record(S, "one_over_rho_amplification_example_exact", ok, V=V, Vhat=Vh, ratio=(V - Vh) / (rhoh - rho),
           lemma_bound=bound, one_over_2rhohat=1 / (2 * rhoh))
    # (g) Hoeffding lower confidence bound for Z in {-1,0,1}: exact enumeration
    viol = 0
    for n in (4, 8, 12):
        eps = math.sqrt(2 * math.log(1 / .1) / n)
        for pm_, p0_ in ((.2, .3), (.4, .1), (.1, .1), (.45, .1)):
            pp = 1 - pm_ - p0_
            mu = pp - pm_
            prob = 0.0
            for nm in range(n + 1):
                for n0 in range(n + 1 - nm):
                    npl = n - nm - n0
                    zbar = (npl - nm) / n
                    if zbar - mu >= eps:
                        prob += math.exp(math.lgamma(n + 1) - math.lgamma(nm + 1) - math.lgamma(n0 + 1) - math.lgamma(npl + 1)) \
                            * pm_ ** nm * p0_ ** n0 * pp ** npl
            viol += prob > .1 + TOL
    record(S, "Hoeffding_held_out_bound_exact", viol == 0, violations=viol)
    # (h) Theorem 4(d) as implemented: simultaneous two-sided intervals for mu = p_+ - p_- of a trinomial.
    # Hoeffding radius sqrt(2 log(4/alpha)/n); projected Clopper-Pearson [L+ - U-, U+ - L-] with alpha/8 per tail.
    # Exact enumeration: per-witness miscoverage <= alpha/2, so two witnesses are covered jointly w.p. >= 1 - alpha.
    worst_h, worst_cp = 0.0, 0.0
    for alpha_ in (.2, .05):
        tail = alpha_ / 8
        for n in (6, 15, 30):
            eps = math.sqrt(2 * math.log(4 / alpha_) / n)
            lo = [0.0 if k == 0 else float(beta_dist.ppf(tail, k, n - k + 1)) for k in range(n + 1)]
            hi = [1.0 if k == n else float(beta_dist.isf(tail, k + 1, n - k)) for k in range(n + 1)]
            for pm_, p0_ in ((.2, .3), (.4, .1), (.1, .1), (.45, .1), (.0, .5), (.3, .0), (.05, .9)):
                pp = 1 - pm_ - p0_
                mu = pp - pm_
                miss_h = miss_cp = 0.0
                for nm in range(n + 1):
                    for n0 in range(n + 1 - nm):
                        npl = n - nm - n0
                        if (nm and pm_ == 0) or (n0 and p0_ == 0) or (npl and pp <= 0):
                            continue  # zero-probability outcome
                        pr = math.exp(math.lgamma(n + 1) - math.lgamma(nm + 1) - math.lgamma(n0 + 1) - math.lgamma(npl + 1)
                                      + (nm * math.log(pm_) if nm else 0) + (n0 * math.log(p0_) if n0 else 0)
                                      + (npl * math.log(pp) if npl else 0))
                        zbar = (npl - nm) / n
                        if abs(zbar - mu) > eps:
                            miss_h += pr
                        if not (lo[npl] - hi[nm] - 1e-15 <= mu <= hi[npl] - lo[nm] + 1e-15):
                            miss_cp += pr
                worst_h = max(worst_h, miss_h - alpha_ / 2)
                worst_cp = max(worst_cp, miss_cp - alpha_ / 2)
    record(S, "simultaneous_two_sided_reversal_intervals_coverage_exact", worst_h <= TOL and worst_cp <= TOL,
           hoeffding_excess=worst_h, projected_CP_excess=worst_cp)


def perturb(inst, rng, scale):
    pi = {w: {} for w in inst.pi}
    for w in inst.pi:
        for key, p in inst.pi[w].items():
            if w != "0" and key in inst.masks.get(w, ()):
                continue
            q = np.clip(p + scale * rng.uniform(-1, 1, size=len(p)) * (p > 0), 1e-3, None) * (p > 0)
            if q.sum() == 0:
                q = p.copy()
            pi[w][key] = q / q.sum()
    for w in inst.pi:
        for key in inst.masks.get(w, ()):
            pi[w][key] = pi["0"][key].copy()  # pooled estimate on untouched calls
    out = Inst(inst.T, inst.nA, inst.nu, pi, inst.y, inst.masks)
    return out


def delta_sum(inst, hat, which):
    tot = 0.0
    for w in ("0", "A"):
        _, per_t = world_marginal(which, w)
        for t in range(1, inst.T + 1):
            for h, p in per_t[t].items():
                tot += p * .5 * np.abs(inst.k(w, t, h) - hat.k(w, t, h)).sum()
    return tot


def robust_dp(hat, rad, sense):
    T = hat.T
    V = {pr: RESCUE(hat.y[pr[0]], hat.y[pr[1]]) for pr in hat.pairs(T + 1)}
    for t in range(T, 0, -1):
        Vn, V = V, {}
        nu, n = hat.nu[t - 1], hat.nA[t - 1]
        for (h0, hw) in hat.pairs(t):
            c = np.array([[sum(nu[e] * Vn[(h0 + (a, e), hw + (b, e))] for e in range(len(nu))) for b in range(n)] for a in range(n)])
            p0, pw = hat.k("0", t, h0), hat.k("A", t, hw)
            r0, rw = rad[("0", t, h0)], rad[("A", t, hw)]
            if h0 == hw and hat.masked("A", t, h0):
                # variables mu(n), s(n), s'(n)
                nv = 3 * n
                obj = np.concatenate([np.diag(c), np.zeros(2 * n)])
                Aub, bub = [], []
                for a in range(n):
                    for sg, pv, off in ((1, p0, n), (-1, p0, n), (1, pw, 2 * n), (-1, pw, 2 * n)):
                        row = np.zeros(nv); row[a] = sg; row[off + a] = -1; Aub.append(row); bub.append(sg * pv[a])
                row = np.zeros(nv); row[n:2 * n] = 1; Aub.append(row); bub.append(r0)
                row = np.zeros(nv); row[2 * n:] = 1; Aub.append(row); bub.append(rw)
                Aeq = [np.concatenate([np.ones(n), np.zeros(2 * n)])]
                V[(h0, hw)] = lp_solve(obj, Aeq, [1.0], np.array(Aub), np.array(bub), sense=sense)[0]
            else:
                nv = n * n + 2 * n
                obj = np.concatenate([c.reshape(-1), np.zeros(2 * n)])
                Aub, bub = [], []
                for a in range(n):
                    for sg in (1, -1):
                        row = np.zeros(nv); row[a * n:(a + 1) * n] = sg; row[n * n + a] = -1; Aub.append(row); bub.append(sg * p0[a])
                for b in range(n):
                    for sg in (1, -1):
                        row = np.zeros(nv); row[b:n * n:n] = sg; row[n * n + n + b] = -1; Aub.append(row); bub.append(sg * pw[b])
                row = np.zeros(nv); row[n * n:n * n + n] = 1; Aub.append(row); bub.append(r0)
                row = np.zeros(nv); row[n * n + n:] = 1; Aub.append(row); bub.append(rw)
                Aeq = [np.concatenate([np.ones(n * n), np.zeros(2 * n)])]
                V[(h0, hw)] = lp_solve(obj, Aeq, [1.0], np.array(Aub), np.array(bub), sense=sense)[0]
    return V[((), ())]


# ========================================================================================
# Theorem 5: quotient abstraction with the equality flag
# ========================================================================================
def quotient_dp(T, nA, nu, S_sizes, ft, pit, Imask, ytil, sense, use_iota=True):
    V = {}
    for s0 in range(S_sizes[T + 1]):
        for sw in range(S_sizes[T + 1]):
            for io in (0, 1):
                V[(s0, sw, io)] = RESCUE(ytil[s0], ytil[sw])
    for t in range(T, 0, -1):
        Vn, V = V, {}
        for s0 in range(S_sizes[t]):
            for sw in range(S_sizes[t]):
                for io in (0, 1):
                    c = np.array([[sum(nu[t - 1][e] * Vn[(ft[t][(s0, a, e)], ft[t][(sw, b, e)], io * int(a == b) if use_iota else 0)]
                                       for e in range(len(nu[t - 1]))) for b in range(nA[t - 1])] for a in range(nA[t - 1])])
                    mu, nv = pit["0"][(t, s0)], pit["A"][(t, sw)]
                    active = (io == 1 and s0 in Imask[t]) if use_iota else (s0 == sw and s0 in Imask[t])
                    if active:
                        V[(s0, sw, io)] = float(mu @ np.diag(c))
                    else:
                        V[(s0, sw, io)] = transport(mu, nv, c, sense)[0]
    return V


def check_theorem5(rng):
    S = "Theorem5_bisimulation_quotient"
    # counterexample: different deterministic first actions, merged quotient state, masked fair second call
    pi = {"0": {}, "A": {}}
    inst = Inst(2, [2, 2], [[1.], [1.]], pi, {}, {"A": set()})
    for h in inst.H(1):
        pi["0"][(1, h)] = np.array([1., 0.]); pi["A"][(1, h)] = np.array([0., 1.])
    for h in inst.H(2):
        pi["0"][(2, h)] = np.array([.5, .5]); pi["A"][(2, h)] = np.array([.5, .5]); inst.masks["A"].add((2, h))
    inst.y = {h: h[2] for h in inst.H(3)}
    full = pair_dp(inst, "A", RESCUE, "max")[0]
    # quotient: S_1={0}, S_2={0} (merge), S_3={0,1} (=A_2)
    ft = {1: {(0, a, 0): 0 for a in (0, 1)}, 2: {(0, a, 0): a for a in (0, 1)}}
    pit = {"0": {(1, 0): np.array([1., 0.]), (2, 0): np.array([.5, .5])}, "A": {(1, 0): np.array([0., 1.]), (2, 0): np.array([.5, .5])}}
    Imask = {1: set(), 2: {0}}
    ytil = {0: 0, 1: 1}
    Vi = quotient_dp(2, [2, 2], [np.array([1.]), np.array([1.])], {1: 1, 2: 1, 3: 2}, ft, pit, Imask, ytil, "max", True)
    Vn = quotient_dp(2, [2, 2], [np.array([1.]), np.array([1.])], {1: 1, 2: 1, 3: 2}, ft, pit, Imask, ytil, "max", False)
    record(S, "counterexample_full_1/2_naive_quotient_0_flagged_quotient_1/2",
           abs(full - .5) < TOL and abs(Vn[(0, 0, 0)]) < TOL and abs(Vi[(0, 0, 1)] - .5) < TOL,
           full_history=full, naive_quotient=Vn[(0, 0, 0)], quotient_with_iota=Vi[(0, 0, 1)])
    # random lumpable instances: full-history DP == flagged quotient DP at every paired history
    worst, naive_diff, cnt = 0.0, 0, 0
    for _ in range(12):
        T, nA, nE = 3, [2, 2, 2], [1, 2, 2]
        S_sizes = {1: 1, 2: 2, 3: 3, 4: 3}
        nu = [grid_kernel(rng, nE[t]) for t in range(T)]
        ft = {t: {(s, a, e): int(rng.integers(0, S_sizes[t + 1])) for s in range(S_sizes[t]) for a in range(2) for e in range(nE[t - 1])}
              for t in range(1, T + 1)}
        pit = {"0": {}, "A": {}}
        Imask = {}
        for t in range(1, T + 1):
            Imask[t] = set()
            for s in range(S_sizes[t]):
                pit["0"][(t, s)] = grid_kernel(rng, 2)
                if rng.uniform() < .5:
                    pit["A"][(t, s)] = pit["0"][(t, s)].copy(); Imask[t].add(s)
                else:
                    pit["A"][(t, s)] = grid_kernel(rng, 2)
        ytil = {s: int(rng.integers(0, 2)) for s in range(S_sizes[T + 1])}
        pi = {"0": {}, "A": {}}
        inst = Inst(T, nA, nu, pi, {}, {"A": set()})
        phi = {(): 0}
        for t in range(1, T + 1):
            for h in inst.H(t):
                s = phi[h]
                pi["0"][(t, h)] = pit["0"][(t, s)]; pi["A"][(t, h)] = pit["A"][(t, s)]
                if s in Imask[t]:
                    inst.masks["A"].add((t, h))
                for a in range(2):
                    for e in range(nE[t - 1]):
                        phi[h + (a, e)] = ft[t][(s, a, e)]
        inst.y = {h: ytil[phi[h]] for h in inst.H(T + 1)}
        for sense in ("max", "min"):
            Vfull = pair_dp_all(inst, "A", sense)
            Vq = quotient_dp(T, nA, nu, S_sizes, ft, pit, Imask, ytil, sense, True)
            Vnaive = quotient_dp(T, nA, nu, S_sizes, ft, pit, Imask, ytil, sense, False)
            worst = max(worst, abs(Vfull[(1, (), ())] - Vq[(0, 0, 1)]))
            naive_diff += abs(Vfull[(1, (), ())] - Vnaive[(0, 0, 0)]) > 1e-9
            cnt += 1
    record(S, "lumpable_random_instances_full_equals_flagged_quotient", worst < TOL, max_abs_error=worst, comparisons=cnt,
           naive_quotient_wrong_in=naive_diff)
    # stepwise equality at every paired history (separate pass, all t)
    worst = 0.0
    for _ in range(6):
        T, nA, nE = 3, [2, 2, 2], [1, 2, 2]
        S_sizes = {1: 1, 2: 2, 3: 2, 4: 2}
        nu = [grid_kernel(rng, nE[t]) for t in range(T)]
        ft = {t: {(s, a, e): int(rng.integers(0, S_sizes[t + 1])) for s in range(S_sizes[t]) for a in range(2) for e in range(nE[t - 1])}
              for t in range(1, T + 1)}
        pit, Imask = {"0": {}, "A": {}}, {}
        for t in range(1, T + 1):
            Imask[t] = set()
            for s in range(S_sizes[t]):
                pit["0"][(t, s)] = grid_kernel(rng, 2)
                if rng.uniform() < .5:
                    pit["A"][(t, s)] = pit["0"][(t, s)].copy(); Imask[t].add(s)
                else:
                    pit["A"][(t, s)] = grid_kernel(rng, 2)
        ytil = {s: int(rng.integers(0, 2)) for s in range(S_sizes[T + 1])}
        pi = {"0": {}, "A": {}}
        inst = Inst(T, nA, nu, pi, {}, {"A": set()})
        phi = {(): 0}
        for t in range(1, T + 1):
            for h in inst.H(t):
                s = phi[h]
                pi["0"][(t, h)] = pit["0"][(t, s)]; pi["A"][(t, h)] = pit["A"][(t, s)]
                if s in Imask[t]:
                    inst.masks["A"].add((t, h))
                for a in range(2):
                    for e in range(nE[t - 1]):
                        phi[h + (a, e)] = ft[t][(s, a, e)]
        inst.y = {h: ytil[phi[h]] for h in inst.H(T + 1)}
        Vfull = pair_dp_all(inst, "A", "max")
        Vq_all = quotient_dp_all(T, nA, nu, S_sizes, ft, pit, Imask, ytil, "max")
        for (t, h0, hw), v in Vfull.items():
            worst = max(worst, abs(v - Vq_all[(t, phi[h0], phi[hw], int(h0 == hw))]))
    record(S, "stepwise_equality_at_every_paired_history", worst < TOL, max_abs_error=worst)


def pair_dp_all(inst, w, sense):
    T = inst.T
    V = {pr: RESCUE(inst.y[pr[0]], inst.y[pr[1]]) for pr in inst.pairs(T + 1)}
    out = {(T + 1, h0, hw): v for (h0, hw), v in V.items()}
    for t in range(T, 0, -1):
        Vn, V = V, {}
        nu, nA = inst.nu[t - 1], inst.nA[t - 1]
        for (h0, hw) in inst.pairs(t):
            c = np.array([[sum(nu[e] * Vn[(h0 + (a, e), hw + (b, e))] for e in range(len(nu))) for b in range(nA)] for a in range(nA)])
            mu, nv = inst.k("0", t, h0), inst.k(w, t, hw)
            V[(h0, hw)] = float(mu @ np.diag(c)) if (h0 == hw and inst.masked(w, t, h0)) else transport(mu, nv, c, sense)[0]
            out[(t, h0, hw)] = V[(h0, hw)]
    return out


def quotient_dp_all(T, nA, nu, S_sizes, ft, pit, Imask, ytil, sense):
    V = {(s0, sw, io): RESCUE(ytil[s0], ytil[sw]) for s0 in range(S_sizes[T + 1]) for sw in range(S_sizes[T + 1]) for io in (0, 1)}
    out = {(T + 1,) + k_: v for k_, v in V.items()}
    for t in range(T, 0, -1):
        Vn, V = V, {}
        for s0 in range(S_sizes[t]):
            for sw in range(S_sizes[t]):
                for io in (0, 1):
                    c = np.array([[sum(nu[t - 1][e] * Vn[(ft[t][(s0, a, e)], ft[t][(sw, b, e)], io * int(a == b))]
                                       for e in range(len(nu[t - 1]))) for b in range(nA[t - 1])] for a in range(nA[t - 1])])
                    mu, nv = pit["0"][(t, s0)], pit["A"][(t, sw)]
                    if io == 1 and s0 in Imask[t]:
                        V[(s0, sw, io)] = float(mu @ np.diag(c))
                    else:
                        V[(s0, sw, io)] = transport(mu, nv, c, sense)[0]
                    out[(t, s0, sw, io)] = V[(s0, sw, io)]
    return out


# ========================================================================================
# Appendix A1: Hall / Strassen four-branch Frechet tightness
# ========================================================================================
def hall_avoidable(inst, w, bad):
    T = inst.T
    safe = {pr: (inst.y[pr[0]], inst.y[pr[1]]) not in bad for pr in inst.pairs(T + 1)}
    for t in range(T, 0, -1):
        new = {}
        nu = inst.nu[t - 1]
        for (h0, hw) in inst.pairs(t):
            mu, nv = inst.k("0", t, h0), inst.k(w, t, hw)
            sA = [a for a in range(len(mu)) if mu[a] > 0]
            sB = [b for b in range(len(nv)) if nv[b] > 0]
            R = {(a, b) for a in sA for b in sB if all(safe[(h0 + (a, e), hw + (b, e))] for e in range(len(nu)) if nu[e] > 0)}
            if h0 == hw and inst.masked(w, t, h0):
                ok = all((a, a) in R for a in sA)
            else:
                ok = True
                for r in range(1, len(sA) + 1):
                    for B in it.combinations(sA, r):
                        nb = {b for b in sB if any((a, b) in R for a in B)}
                        if sum(mu[a] for a in B) > sum(nv[b] for b in nb) + 1e-12:
                            ok = False
            new[(h0, hw)] = ok
        safe = new
    return safe[((), ())]


def check_appendix_A1(rng):
    S = "AppendixA1_Hall_Strassen_four_branches"
    agree, total = True, 0
    branch = {"L_harm": [0, 0], "L_rescue": [0, 0], "U_cosuccess": [0, 0], "U_cofailure": [0, 0]}
    ambiguous = 0
    sets = {"harm": {(1, 0)}, "rescue": {(0, 1)}, "cosuccess": {(1, 1)}, "cofailure": {(0, 0)}}
    pays = {k: (lambda B: (lambda y0, yw: float((y0, yw) in B)))(B) for k, B in sets.items()}
    for _ in range(70):
        T = 2 if rng.uniform() < .7 else 3
        inst = random_instance(rng, T, [2] * T, [2] + [1] * (T - 1), mask_prob=.3, zeros=True)
        Wm, WM = pair_dp(inst, "A", RESCUE, "min")[0], pair_dp(inst, "A", RESCUE, "max")[0]
        P0, _ = world_marginal(inst, "0"); PA, _ = world_marginal(inst, "A")
        p0 = sum(p for h, p in P0.items() if inst.y[h] == 1); pA = sum(p for h, p in PA.items() if inst.y[h] == 1)
        D = pA - p0
        LF, UF = max(0.0, D), min(1 - p0, pA)
        av, mins = {}, {}
        for k_ in sets:
            av[k_] = hall_avoidable(inst, "A", sets[k_])
            mins[k_] = pair_dp(inst, "A", pays[k_], "min")[0]
            if av[k_] != (mins[k_] <= TOL):
                agree = False
            if (not av[k_]) and mins[k_] <= 1e-9:
                ambiguous += 1
        okF = LF <= Wm + TOL and WM <= UF + TOL
        if D > TOL:
            crit, key = av["harm"], "L_harm"
        elif D < -TOL:
            crit, key = av["rescue"], "L_rescue"
        else:
            crit, key = av["harm"], "L_harm"; agree &= av["harm"] == av["rescue"]
        tight = abs(Wm - LF) <= TOL
        agree &= (tight == crit) and okF
        branch[key][int(tight)] += 1
        if pA < 1 - p0 - TOL:
            crit, key = av["cosuccess"], "U_cosuccess"
        elif pA > 1 - p0 + TOL:
            crit, key = av["cofailure"], "U_cofailure"
        else:
            crit, key = av["cosuccess"], "U_cosuccess"; agree &= av["cosuccess"] == av["cofailure"]
        tight = abs(WM - UF) <= TOL
        agree &= tight == crit
        branch[key][int(tight)] += 1
        total += 1
    record(S, "Hall_recursion_equals_DP_zero_and_four_branch_criterion", agree and ambiguous == 0,
           instances=total, branch_counts_strict_tight=branch, ambiguous=ambiguous)


# ========================================================================================
# Proof-check round 1 fixes (#01-#13): regression tests
# ========================================================================================
def conf_radius(k, n, C_tot, alpha):
    """Theorem 4 confidence-set radius with boundary guards (#04).
    Returns (kind, L1 radius): 'point' for singleton cells (radius 0), 'simplex' for unsampled
    cells (radius 2 = whole simplex), 'ball' otherwise. Never divides by zero, never takes log(0)."""
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must lie in (0,1)")
    if k == 1:
        return "point", 0.0
    if n == 0:
        return "simplex", 2.0
    if C_tot <= 0:
        raise ValueError("a sampled cell with k>=2 implies C_tot>=1")
    dW = alpha / (2.0 * C_tot)
    return "ball", math.sqrt(2.0 / n * (math.log(2 ** k - 2) + math.log(1.0 / dW)))


def C_total(inst, N):
    return sum(N[w] * sum(len(inst.H(t)) for t in range(1, inst.T + 1) if inst.nA[t - 1] >= 2) for w in N)


def mask_class(inst, v, t, h):
    if v == "0" or inst.masked(v, t, h):
        return [("0", t, h)] + [(w, t, h) for w in inst.pi if w != "0" and inst.masked(w, t, h)]
    return [(v, t, h)]


def b_own(inst, q, counts, emp, C_tot, alpha, v, t, h):
    k, n = inst.nA[t - 1], counts.get((v, t, h), 0)
    kind, eps = conf_radius(k, n, C_tot, alpha)
    if kind == "point":
        return 0.0
    if kind == "simplex":
        return 1.0
    return min(1.0, eps / 2 + .5 * float(np.abs(emp[(v, t, h)] - q.k(v, t, h)).sum()))


def b_valid(inst, q, counts, emp, C_tot, alpha, v, t, h):
    return min(b_own(inst, q, counts, emp, C_tot, alpha, *c) for c in mask_class(inst, v, t, h))


def b_uncorrected(inst, counts, C_tot, alpha, v, t, h):
    """The round-1 (withdrawn) radius: min(1, eps_n/2) regardless of the plug-in."""
    kind, eps = conf_radius(inst.nA[t - 1], counts.get((v, t, h), 0), C_tot, alpha)
    return 0.0 if kind == "point" else (1.0 if kind == "simplex" else min(1.0, eps / 2))


def plugin_radius(inst, q, w, bfun):
    tot = 0.0
    for v in ("0", w):
        _, per_t = world_marginal(q, v)
        for t in range(1, inst.T + 1):
            for h, p in per_t[t].items():
                if p > 0:
                    tot += p * bfun(v, t, h)
    return tot  # Theorem 4(c): no factor T


def plugin_counterexample_instance():
    """#01 reviewer counterexample: T=2, worlds 0,A,B take step-1 actions 0,1,0; all step-2 kernels delta_0;
    A's step-2 call at route 1 masked; y = a_2."""
    d0, d1 = np.array([1., 0.]), np.array([0., 1.])
    pi = {"0": {}, "A": {}, "B": {}}
    inst = Inst(2, [2, 2], [[1.], [1.]], pi, {}, {"A": set(), "B": set()})
    pi["0"][(1, ())], pi["A"][(1, ())], pi["B"][(1, ())] = d0.copy(), d1.copy(), d0.copy()
    for h in inst.H(2):
        for w in "0AB":
            pi[w][(2, h)] = d0.copy()
    inst.masks["A"].add((2, (1, 0)))
    inst.y = {h: h[2] for h in inst.H(3)}
    return inst


def check_proofcheck_r1_fixes(rng):
    S4 = "Theorem4_finite_sample"
    alpha = 0.05
    # ---- #01: reviewer's plug-in-copy counterexample ------------------------------------
    inst = plugin_counterexample_instance()
    N = {"0": 10000, "A": 10000, "B": 10000}
    counts, emp = {}, {}
    for v in "0AB":
        _, per_t = world_marginal(inst, v)
        for t in (1, 2):
            for h, p in per_t[t].items():
                if p > 0:
                    counts[(v, t, h)] = int(round(N[v] * p))
                    emp[(v, t, h)] = inst.k(v, t, h).copy()  # deterministic data: empirical centre = truth
    C_tot = C_total(inst, N)
    qpi = {w: {kk: vv.copy() for kk, vv in inst.pi[w].items()} for w in inst.pi}
    qpi["0"][(2, (1, 0))] = np.array([0., 1.])          # unsampled source cell: delta_1 (full simplex allows it)
    qpi["A"][(2, (1, 0))] = qpi["0"][(2, (1, 0))].copy()  # copied across A's declared mask
    q = Inst(2, [2, 2], [[1.], [1.]], qpi, inst.y, inst.masks)
    true = {w: (pair_dp(inst, w, RESCUE, "min")[0], pair_dp(inst, w, RESCUE, "max")[0]) for w in "AB"}
    plug = {w: (pair_dp(q, w, RESCUE, "min")[0], pair_dp(q, w, RESCUE, "max")[0]) for w in "AB"}
    old = {w: plugin_radius(inst, q, w, lambda v, t, h: b_uncorrected(inst, counts, C_tot, alpha, v, t, h)) for w in "AB"}
    new = {w: plugin_radius(inst, q, w, lambda v, t, h: b_valid(inst, q, counts, emp, C_tot, alpha, v, t, h)) for w in "AB"}
    old_declares = plug["A"][0] - old["A"] > plug["B"][1] + old["B"]
    new_declares = plug["A"][0] - new["A"] > plug["B"][1] + new["B"]
    b_copied = b_valid(inst, q, counts, emp, C_tot, alpha, "A", 2, (1, 0))
    covered = all(abs(true[w][i] - plug[w][i]) <= new[w] + TOL for w in "AB" for i in (0, 1))
    ok = (true == {"A": (0.0, 0.0), "B": (0.0, 0.0)} and plug["A"] == (1.0, 1.0) and plug["B"] == (0.0, 0.0)
          and abs(old["A"] - 0.2247814 / 2) < 5e-8 and old_declares and b_copied == 1.0 and new["A"] >= 1.0
          and not new_declares and covered)
    record(S4, "plugin_copy_counterexample_fixed_radius", ok, true_bounds=true, plugin_bounds=plug,
           uncorrected_radius=old, uncorrected_declares_A_over_B=old_declares,
           uncorrected_margin=plug["A"][0] - old["A"] - plug["B"][1] - old["B"],
           corrected_b_on_copied_cell=b_copied, corrected_radius=new, corrected_declares_A_over_B=new_declares)
    # ---- #01: randomized validity of the corrected radius with copied / arbitrary plug-ins ----------
    worst, n_inst, n_E = -1.0, 0, 0
    for _ in range(20):
        inst = random_instance(rng, 2, [2, 2], [2, 1], worlds=("0", "A"), mask_prob=.4)
        N = {"0": 400, "A": 400}
        C_tot = C_total(inst, N)
        cnt = defaultdict(lambda: np.zeros(2))
        for v in ("0", "A"):
            for _n in range(N[v]):
                h = ()
                for t in (1, 2):
                    a = int(rng.choice(2, p=inst.k(v, t, h)))
                    cnt[(v, t, h)][a] += 1
                    e = int(rng.choice(len(inst.nu[t - 1]), p=inst.nu[t - 1]))
                    h = h + (a, e)
        counts = {c: int(x.sum()) for c, x in cnt.items()}
        emp = {c: x / x.sum() for c, x in cnt.items()}
        qpi = {v: {} for v in ("0", "A")}
        for v in ("0", "A"):
            for t in (1, 2):
                for h in inst.H(t):
                    qpi[v][(t, h)] = emp[(v, t, h)].copy() if (v, t, h) in emp else rng.dirichlet(np.ones(2))
        for t in (1, 2):  # mask compatibility: copy one random member's plug-in to the whole class
            for h in inst.H(t):
                if inst.masked("A", t, h):
                    src = "0" if rng.uniform() < .5 else "A"
                    qpi["0"][(t, h)] = qpi["A"][(t, h)] = qpi[src][(t, h)].copy()
        q = Inst(2, [2, 2], inst.nu, qpi, inst.y, inst.masks)
        # coverage event (L1 part of E; the bound b_c only uses the L1 part)
        inE = all(np.abs(inst.k(v, t, h) - emp[(v, t, h)]).sum() <= conf_radius(2, counts[(v, t, h)], C_tot, alpha)[1]
                  for (v, t, h) in emp)
        n_inst += 1
        if not inE:
            continue
        n_E += 1
        rad = plugin_radius(inst, q, "A", lambda v, t, h: b_valid(inst, q, counts, emp, C_tot, alpha, v, t, h))
        for sense in ("max", "min"):
            worst = max(worst, abs(pair_dp(inst, "A", RESCUE, sense)[0] - pair_dp(q, "A", RESCUE, sense)[0]) - rad)
        # cellwise: TV(pi_c, q_c) <= b_c
        for v in ("0", "A"):
            for t in (1, 2):
                for h in inst.H(t):
                    worst = max(worst, .5 * np.abs(inst.k(v, t, h) - q.k(v, t, h)).sum()
                                - b_valid(inst, q, counts, emp, C_tot, alpha, v, t, h))
    record(S4, "corrected_radius_valid_for_arbitrary_mask_compatible_plugins", worst <= TOL and n_E > 0,
           max_violation=worst, instances=n_inst, instances_on_coverage_event=n_E)
    # ---- #04: singleton cells, C_tot = 0, alpha range ----------------------------------------------------
    ok4 = True
    sing = Inst(2, [1, 2], [[1.], [1.]], {"0": {(1, ()): np.array([1.]), (2, (0, 0)): np.array([.5, .5])}}, {}, {})
    ok4 &= C_total(sing, {"0": 5}) == 5  # only the k>=2 step counts
    ok4 &= conf_radius(1, 5, C_total(sing, {"0": 5}), alpha) == ("point", 0.0)
    ok4 &= conf_radius(1, 0, 0, alpha) == ("point", 0.0)
    ok4 &= C_total(sing, {"0": 0}) == 0 and conf_radius(2, 0, 0, alpha) == ("simplex", 2.0)
    for bad in (0.0, 1.0, -0.1, 1.5):
        try:
            conf_radius(2, 3, 10, bad); ok4 = False
        except ValueError:
            pass
    record(S4, "boundary_guards_singleton_cell_zero_budget_alpha_range", ok4)
    # ---- #07: Lemma 5.4 splitting kernel with zero-source-mass rows --------------------------------------
    def split_kernel(mu, mup):
        k = len(mu); K = np.eye(k)
        tv = .5 * np.abs(mu - mup).sum()
        if tv == 0:
            return K
        pos, neg = np.clip(mu - mup, 0, None), np.clip(mup - mu, 0, None)
        for a in range(k):
            if mu[a] == 0:
                continue  # zero-source-mass row: fixed convention delta_a
            K[a] = pos[a] / mu[a] * neg / tv
            K[a, a] = min(mu[a], mup[a]) / mu[a]
        return K
    worst7 = 0.0
    cases = [(np.array([1., 0.]), np.array([0., 1.]))]
    for _ in range(300):
        k = int(rng.integers(2, 5))
        mu = grid_kernel(rng, k, zeros=True); mup = grid_kernel(rng, k, zeros=True)
        cases.append((mu, mup))
    for mu, mup in cases:
        K = split_kernel(mu, mup)
        tv = .5 * np.abs(mu - mup).sum()
        worst7 = max(worst7, np.abs(K.sum(1) - 1).max(), (-K).max(), np.abs(mu @ K - mup).max(),
                     abs(sum(mu[a] * (1 - K[a, a]) for a in range(len(mu))) - tv))
        worst7 = max(worst7, np.abs(split_kernel(mu.copy(), mup.copy()) - K).max())  # deterministic convention
    record(S4, "Lemma5_4_zero_mass_rows_stochastic_pushforward_split_exact", worst7 < TOL, max_abs_error=worst7,
           cases=len(cases))
    # ---- #03: minimum-endpoint signs, phi == 0 example --------------------------------------------------
    inst0 = random_instance(rng, 2, [2, 2], [1, 1], mask_prob=0.)
    hat0 = perturb(inst0, rng, .3)
    zero = lambda y0, yw: 0.0
    Wm, Wmh = pair_dp(inst0, "A", zero, "min")[0], pair_dp(hat0, "A", zero, "min")[0]
    dP, dPh = delta_sum(inst0, hat0, inst0), delta_sum(inst0, hat0, hat0)
    ok3 = (Wmh <= Wm + dP + TOL and Wm <= Wmh + dPh + TOL and dP > 0 and not (Wmh <= Wm - dP - TOL))
    record(S4, "minimum_endpoint_plus_signs_phi_zero", ok3, W_min=Wm, W_min_hat=Wmh, delta_P=dP, delta_Phat=dPh)
    # ---- #02: masked equal-history pair uses logged action, not caps; singleton alphabet -----------------
    S2 = "Theorem2d_per_trace_capped_simplex"
    one = Inst(1, [2], [[1.]], {"0": {(1, ()): np.array([.5, .5])}, "A": {(1, ()): np.array([.5, .5])}},
               {(0, 0): 0, (1, 0): 1}, {"A": {(1, ())}})
    Vmask = per_trace_dp(one, "A", (0, 0), "max")[0]
    Vcaps = greedy_capped(np.array([0., 1.]), np.array([.5, .5]) / .5, "max")[0]
    single = Inst(1, [1], [[1.]], {"0": {(1, ()): np.array([1.])}, "A": {(1, ()): np.array([1.])}}, {(0, 0): 1}, {"A": set()})
    Vs = per_trace_dp(single, "A", (0, 0), "max")[0]
    record(S2, "masked_pair_returns_logged_action_value_not_capped_greedy", Vmask == 0.0 and Vcaps == 1.0 and Vs == 1.0,
           masked_value=Vmask, naive_capped_greedy=Vcaps, singleton_alphabet_value=Vs)
    # ---- #08: full Gumbel replay in the reversal instance -------------------------------------------------
    S3 = "Theorem3_gluing_reversal_audit"
    gpdf = lambda x: math.exp(-x - math.exp(-x)); gcdf = lambda x: math.exp(-math.exp(-x))
    p00 = quad(lambda x: gpdf(x) * gcdf(x) ** 2, -40, 40, epsabs=1e-14, epsrel=1e-14, limit=400)[0]
    sig = lambda x: 1.0 / (1.0 + math.exp(-x))
    thr = {0: 0.0, 1: 0.0, 2: -math.log(3)}  # phi_r = 1{L > thr_r}, L logistic
    def p_rescue(r0, rw):  # Pr(phi_r0(L)=0, phi_rw(L)=1) at different histories
        if r0 == rw:
            return 0.0
        lo, hi = thr[rw], thr[r0]  # L in (thr_rw, thr_r0]
        return max(0.0, sig(hi) - sig(lo))
    RA = RB = 0.0
    for perm in it.permutations(range(3)):  # ranking of (G_0,G_1,G_2), each with prob 1/6
        rank = {lab: i for i, lab in enumerate(perm)}  # lower index = larger
        best = lambda S_: min(S_, key=lambda l: rank[l])
        r0, rA, rB = best((0, 1)), best((0, 2)), best((1, 2))
        RA += p_rescue(r0, rA) / 6; RB += p_rescue(r0, rB) / 6
    ok8 = abs(p00 - 1 / 3) < TOL and abs(RA - 1 / 8) < TOL and abs(RB - 1 / 8) < TOL
    record(S3, "full_Gumbel_replay_ties_at_1/8_with_different_routing_law", ok8, P_A0_eq_AA_eq_0=p00, R_A=RA, R_B=RB)
    # ---- #09: Gumbel endpoint convention, pointwise (L2) --------------------------------------------------
    S0 = "Prop0_inclusion_and_harness_scope"
    def gumbel_arg(probs, thetas):
        best, bv = None, None
        for a in range(len(probs)):  # fixed label order 0<1<...: first maximiser wins
            if probs[a] <= 0:
                continue
            g = -math.inf if thetas[a] == 0 else -math.log(-math.log(thetas[a]))
            val = math.log(probs[a]) + g
            if bv is None or val > bv:
                best, bv = a, val
        return best
    ok9 = True
    for probs in (np.array([.2, .3, .5]), np.array([.5, 0., .5]), np.array([1 / 3] * 3)):
        for th in ([0., 0., 0.], [0., .4, 0.], [.3, 0., .9]):
            a0, aw = gumbel_arg(probs, th), gumbel_arg(probs.copy(), list(th))
            ok9 &= (a0 == aw) and a0 is not None and probs[a0] > 0
    record(S0, "gumbel_endpoint_convention_pointwise_L2_identity", ok9)


# ========================================================================================
# Stage-3 nightmare round 1 theory addendum (writer handle `nightmare-r1-theory-addendum`)
#   Remark 1.5A (cross-repair prompt invariance), Corollary 4(a') (pre-action visitation,
#   conditional multinomial, cell-only allocation), Corollary 4(e') (propensity-only sensitivity)
# ========================================================================================
def _rand_law_fr(rng, k, top=5):
    while True:
        wts = [int(x) for x in rng.integers(0, top + 1, size=k)]
        if sum(wts) > 0:
            return [Fr(x, sum(wts)) for x in wts]


def _icdf_ordered(p, order, u):
    s = Fr(0)
    for a in order:
        s += p[a]
        if u < s:
            return a
    return [a for a in order if p[a] > 0][-1]


def eval_local_scm_3w(T, nA, nu, spec, y):
    """Exact (Fraction) evaluation of R_0A, R_0B for a replay SCM given by ordered inverse-CDF maps.
    spec(w, t, h) -> (law, order).  One fresh uniform per step, shared events (Definition 1.5).
    Returns (R_A, R_B, Pr(A^A_1 != A^B_1))."""
    out = {"A": Fr(0), "B": Fr(0), "split": Fr(0)}

    def rec(t, hs, pr):
        if t > T:
            y0 = y[hs["0"]]
            for w in ("A", "B"):
                out[w] += pr * (y0 == 0 and y[hs[w]] == 1)
            return
        sp = {w: spec(w, t, hs[w]) for w in hs}
        breaks = []
        for p, order in sp.values():
            s = Fr(0)
            for a in order:
                s += p[a]
                breaks.append(s)
        for mid, ln in cells(breaks):
            acts = {w: _icdf_ordered(p, order, mid) for w, (p, order) in sp.items()}
            if t == 1 and acts["A"] != acts["B"]:
                out["split"] += pr * ln
            for e, pe in enumerate(nu[t - 1]):
                if pe > 0:
                    rec(t + 1, {w: hs[w] + (acts[w], e) for w in hs}, pr * ln * pe)

    rec(1, {"0": (), "A": (), "B": ()}, Fr(1))
    return out["A"], out["B"], out["split"]


def route_bound(pA, pB):
    return min(pA + pB, 2 - pA - pB)


def check_nightmare_r1_addendum(rng):
    S = "Remark1_5A_cross_repair_prompt_invariance"
    # ---- (1) Definition 1.5 alone permits repair-specific maps on a shared edited prompt: strict tightening
    # T=2. Step 1 (route): world 0 takes route 1, both repairs take route 0 (p_A=p_B=0). Step 2 (answer):
    # all three kernels fair; A and B issue the SAME edited call at history (0,e); y = answer.
    half = [Fr(1, 2), Fr(1, 2)]
    nu2 = [[Fr(1)], [Fr(1)]]
    yex = {(r, 0, a, 0): a for r in (0, 1) for a in (0, 1)}
    route = {"0": [Fr(0), Fr(1)], "A": [Fr(1), Fr(0)], "B": [Fr(1), Fr(0)]}

    def spec_factory(orderA2, orderB2):
        def spec(w, t, h):
            if t == 1:
                return route[w], [0, 1]
            return half, {"0": [0, 1], "A": orderA2, "B": orderB2}[w]
        return spec

    RA, RB, _ = eval_local_scm_3w(2, [2, 2], nu2, spec_factory([1, 0], [0, 1]), yex)   # reversed vs ordinary
    RA3, RB3, _ = eval_local_scm_3w(2, [2, 2], nu2, spec_factory([1, 0], [1, 0]), yex)  # (L3): shared map
    bnd = route_bound(Fr(0), Fr(0))
    record(S, "def15_repair_specific_maps_exceed_bound_L3_restores_tie_exact",
           RA - RB == Fr(1, 2) and RA3 == RB3 and bnd == 0 and abs(RA - RB) > bnd,
           def15_RA_minus_RB=RA - RB, L3_RA_minus_RB=RA3 - RB3, route_bound=bnd)

    # ---- (2) Random (L1)-(L3) replays: |R_A - R_B| <= Pr(routes differ) <= min(pA+pB, 2-pA-pB)
    worst, n_inst, pooled_d, pooled_b, n_viol_noL3 = Fr(-2), 0, Fr(0), Fr(0), 0
    for T in (2, 2, 3):
        for _ in range(14 if T == 2 else 6):
            nA = [2] + [int(rng.integers(2, 4)) for _ in range(T - 1)]
            nu = [_rand_law_fr(rng, int(rng.integers(1, 3)), top=3) for _ in range(T)]
            pi0, piAB, ord0, ordA, ordBfree = {}, {}, {}, {}, {}

            def hist(t):
                hs = [()]
                for s in range(1, t):
                    hs = [h + (a, e) for h in hs for a in range(nA[s - 1]) for e in range(len(nu[s - 1]))]
                return hs
            for t in range(1, T + 1):
                for h in hist(t):
                    pi0[(t, h)] = _rand_law_fr(rng, nA[t - 1])
                    piAB[(t, h)] = _rand_law_fr(rng, nA[t - 1])
                    for dct in (ord0, ordA, ordBfree):
                        dct[(t, h)] = [int(x) for x in rng.permutation(nA[t - 1])]
            r1 = {"A": _rand_law_fr(rng, 2), "B": _rand_law_fr(rng, 2)}
            ordB1 = [int(x) for x in rng.permutation(2)]
            yr = {h: int(rng.integers(0, 2)) for h in hist(T + 1)}

            def mk(L3):
                def spec(w, t, h):
                    if w == "0":
                        return pi0[(t, h)], ord0[(t, h)]
                    if t == 1:
                        return r1[w], (ordA[(1, h)] if w == "A" else ordB1)
                    return piAB[(t, h)], (ordA[(t, h)] if (w == "A" or L3) else ordBfree[(t, h)])
                return spec
            RA, RB, split = eval_local_scm_3w(T, nA, nu, mk(True), yr)
            b = route_bound(r1["A"][1], r1["B"][1])
            worst = max(worst, abs(RA - RB) - split, split - b)
            pooled_d += RA - RB
            pooled_b += b
            n_inst += 1
            RAf, RBf, _ = eval_local_scm_3w(T, nA, nu, mk(False), yr)
            n_viol_noL3 += abs(RAf - RBf) > b
    record(S, "route_disagreement_bound_random_L3_replays_exact",
           worst <= 0 and abs(pooled_d) <= pooled_b, max_slack=worst, instances=n_inst,
           pooled_abs_diff=abs(pooled_d) / n_inst, pooled_bound=pooled_b / n_inst,
           instances_violating_bound_without_L3=n_viol_noL3)

    # ---- (3) Sharpness: antithetic routes + y = route + world 0 always fails attains the bound
    def spec_sharp(w, t, h):
        if t == 1:
            return {"0": [Fr(1), Fr(0)], "A": [Fr(1, 2), Fr(1, 2)], "B": [Fr(1), Fr(0)]}[w], [0, 1]
        return [Fr(1), Fr(0)], [0, 1]
    ysh = {(r, 0, a, 0): r for r in (0, 1) for a in (0, 1)}
    RA, RB, split = eval_local_scm_3w(2, [2, 2], nu2, spec_sharp, ysh)
    b = route_bound(Fr(1, 2), Fr(0))
    # maximal-disagreement coupling of two binary laws equals the bound (antithetic inverse CDFs)
    ok_anti = True
    for pA in (Fr(1, 5), Fr(1, 2), Fr(7, 9)):
        for pB in (Fr(0), Fr(1, 3), Fr(4, 5)):
            dis = Fr(0)
            for mid, ln in cells([1 - pA, pB]):
                dis += ln * ((mid >= 1 - pA) != (mid < pB))
            ok_anti &= dis == route_bound(pA, pB)
    record(S, "route_disagreement_bound_sharp_exact", RA - RB == b == split == Fr(1, 2) and ok_anti,
           RA_minus_RB=RA - RB, bound=b, antithetic_disagreement_equals_bound=ok_anti)

    # ---- Corollary 4(a'): pre-action visitation => conditional multinomial; cell-only allocation
    S4 = "Theorem4_finite_sample"
    # tree: T=2, binary actions, binary step-1 event, trivial step-2 event; one world, N trajectories
    def compositions(N, k):
        if k == 1:
            yield (N,)
            return
        for i in range(N + 1):
            for rest in compositions(N - i, k - 1):
                yield (i,) + rest

    def path_law(p1, nu1, p2):
        return {(a, e, b): p1[a] * nu1[e] * p2[(a, e)][b] for a in (0, 1) for e in (0, 1) for b in (0, 1)}

    ok_cond, ok_joint, n_tested = True, True, 0
    for _ in range(3):
        p1, nu1 = _rand_law_fr(rng, 2), [Fr(1, 3), Fr(2, 3)]
        p2 = {(a, e): _rand_law_fr(rng, 2) for a in (0, 1) for e in (0, 1)}
        if min(min(p1), min(min(v) for v in p2.values())) == 0:
            p1 = [Fr(2, 5), Fr(3, 5)]
            p2 = {k: [Fr(1, 4), Fr(3, 4)] for k in p2}
        P = path_law(p1, nu1, p2)
        paths = sorted(P)
        N = 6
        joint = defaultdict(Fr)        # (n_c, x_c(1)) for c = (2, (0, 0))
        root_given_child = defaultdict(set)
        for m in compositions(N, len(paths)):
            coef = Fr(math.factorial(N))
            pr = Fr(1)
            for mi, pth in zip(m, paths):
                coef /= math.factorial(mi)
                pr *= P[pth] ** mi
            mm = dict(zip(paths, m))
            nc = mm[(0, 0, 0)] + mm[(0, 0, 1)]
            joint[(nc, mm[(0, 0, 1)])] += coef * pr
            child_counts = tuple(mm[(a, e, 0)] + mm[(a, e, 1)] for a in (0, 1) for e in (0, 1))
            root_given_child[child_counts].add(sum(mm[(0, e, b)] for e in (0, 1) for b in (0, 1)))
        q = p2[(0, 0)][1]
        for n in range(N + 1):
            pn = sum(v for (nn, _), v in joint.items() if nn == n)
            if pn == 0:
                continue
            for x in range(n + 1):
                ok_cond &= joint.get((n, x), Fr(0)) / pn == math.comb(n, x) * q ** x * (1 - q) ** (n - x)
                n_tested += 1
        # conditional on ALL visit counts jointly, the root's action count is a point mass (not Bin(N, p1))
        ok_joint &= all(len(s) == 1 for s in root_given_child.values()) and 0 < p1[1] < 1
    record(S4, "Cor4a_prime_pre_action_visit_conditional_multinomial_exact", ok_cond and ok_joint,
           conditional_laws_checked=n_tested, joint_conditioning_point_mass=ok_joint)

    # cell-only allocation (solver.py confidence_regions convention): delta_W = alpha/(2C), CP tails alpha/(4Ck)
    def cp_limits(n, x, tail):
        lo = 0.0 if x == 0 else float(beta_dist.ppf(tail, x, n - x + 1))
        hi = 1.0 if x == n else float(beta_dist.isf(tail, x + 1, n - x))
        return lo, hi

    worst_cov, worst_cond, runs = 1.0, -1.0, 0
    for alpha in (0.3, 0.6, 0.9):
        C = 5                                   # root + four step-2 cells, all binary
        dW, tail = alpha / (2 * C), alpha / (4 * C * 2)
        for _ in range(2):
            p1 = [float(x) for x in _rand_law_fr(rng, 2, top=4)]
            p1 = [0.35, 0.65] if min(p1) == 0 else p1
            nu1 = [0.4, 0.6]
            p2 = {(a, e): [float(x) for x in _rand_law_fr(rng, 2, top=4)] for a in (0, 1) for e in (0, 1)}
            p2 = {k: (v if min(v) > 0 else [0.3, 0.7]) for k, v in p2.items()}
            P = {(a, e, b): p1[a] * nu1[e] * p2[(a, e)][b] for a in (0, 1) for e in (0, 1) for b in (0, 1)}
            paths = sorted(P)
            for N in (6, 9):
                eps = {n: math.sqrt(2 / n * (math.log(2) + math.log(1 / dW))) for n in range(1, N + 1)}
                cp = {(n, x): cp_limits(n, x, tail) for n in range(1, N + 1) for x in range(n + 1)}

                def covered(pi, n, x1):
                    if n == 0:
                        return True
                    ph = x1 / n
                    if abs(pi[1] - ph) * 2 > eps[n] + 1e-15:
                        return False
                    lo1, hi1 = cp[(n, x1)]
                    lo0, hi0 = cp[(n, n - x1)]
                    return lo1 <= pi[1] <= hi1 and lo0 <= pi[0] <= hi0
                # per-(cell, n) conditional failure (fixed-size binomial) must be <= alpha / C
                for pi in [p1] + list(p2.values()):
                    for n in range(1, N + 1):
                        fail = sum(binom.pmf(x, n, pi[1]) for x in range(n + 1) if not covered(pi, n, x))
                        worst_cond = max(worst_cond, fail - alpha / C)
                cov = 0.0
                for m in compositions(N, len(paths)):
                    lp_ = math.lgamma(N + 1) + sum(mi * math.log(P[pth]) - math.lgamma(mi + 1) for mi, pth in zip(m, paths))
                    mm = dict(zip(paths, m))
                    ok = covered(p1, N, sum(mm[(1, e, b)] for e in (0, 1) for b in (0, 1)))
                    for a in (0, 1):
                        for e in (0, 1):
                            ok = ok and covered(p2[(a, e)], mm[(a, e, 0)] + mm[(a, e, 1)], mm[(a, e, 1)])
                    cov += math.exp(lp_) * ok
                worst_cov = min(worst_cov, cov - (1 - alpha))
                runs += 1
    record(S4, "Cor4a_prime_cell_only_allocation_exact_simultaneous_coverage",
           worst_cov >= -TOL and worst_cond <= TOL, min_coverage_margin=worst_cov,
           max_conditional_failure_minus_budget=worst_cond, designs=runs)

    # ---- Corollary 4(e'): propensity-only sensitivity sum_t |rho-rhohat|/max(rho,rhohat)
    worst_main, worst_comb, worst_lemma, cases = -1.0, -1.0, -1.0, 0
    for _ in range(1500):                                   # one-step scaling lemma
        k = int(rng.integers(2, 6))
        pw, v = rng.dirichlet(np.ones(k)), rng.uniform(size=k)
        r, rp = sorted(rng.uniform(.02, 1, size=2))
        for sense in ("max", "min"):
            fr, frp = greedy_capped(v, pw / r, sense)[0], greedy_capped(v, pw / rp, sense)[0]
            gap = (fr - frp) if sense == "max" else (frp - fr)
            worst_lemma = max(worst_lemma, -gap, gap - (1 - r / rp) * (fr if sense == "max" else 1 - fr))
    for fam in ((2, [2, 2], [2, 2]), (3, [2, 2, 2], [1, 2, 2]), (2, [3, 3], [2, 1])):
        for _ in range(6):
            inst = random_instance(rng, fam[0], fam[1], fam[2], mask_prob=.4)
            P0, _ = world_marginal(inst, "0")
            for h in [h for h, p in P0.items() if p > 1e-6 and inst.y[h] == 0][:3]:
                a0 = h[0::2]
                rho = {t: float(inst.k("0", t, h[:2 * (t - 1)])[a0[t - 1]]) for t in range(1, inst.T + 1)}
                s = {t: 0.0 if (t == 1 and inst.masked("A", 1, ())) else 1.0 for t in rho}
                for mode in ("up", "down", "free"):
                    if mode == "up":
                        rh = {t: min(1.0, rho[t] * (1 + rng.uniform(0, .8))) for t in rho}
                    elif mode == "down":
                        rh = {t: rho[t] * rng.uniform(.2, 1) for t in rho}
                    else:
                        rh = {t: rng.uniform(.02, 1) for t in rho}
                    bound = min(1.0, sum(s[t] * abs(rho[t] - rh[t]) / max(rho[t], rh[t]) for t in rho))
                    pihat = {(t, hh): 0.7 * inst.k("A", t, hh) + 0.3 * grid_kernel(rng, inst.nA[t - 1])
                             for t in range(1, inst.T + 1) for hh in inst.H(t)}
                    for (t, hh) in list(pihat):          # keep mask compatibility at masked pairs
                        if inst.masked("A", t, hh):
                            pihat[(t, hh)] = inst.k("A", t, hh)
                    comb = min(1.0, sharpened_4e_bound(inst, "A", h, rho, rh, lambda t, hh: pihat[(t, hh)]))
                    for sense in ("max", "min"):
                        V = per_trace_dp(inst, "A", h, sense)[0]
                        Vh = per_trace_dp(inst, "A", h, sense, rhohat=rh)[0]
                        Vb = per_trace_dp(inst, "A", h, sense, pihat=pihat, rhohat=rh)[0]
                        worst_main = max(worst_main, abs(V - Vh) - bound)
                        worst_comb = max(worst_comb, abs(V - Vb) - comb)
                        cases += 1
    # sharpness: one unmasked step, y(a)=a, pi^w(1) = min(rho, rhohat): equality in both directions
    sharp = 0.0
    for rho_, rh_ in ((.1, .15), (.3, .9), (.8, .2), (.5, .05)):
        m = min(rho_, rh_)
        pw = np.array([1 - m, m])
        V = greedy_capped(np.array([0., 1.]), pw / rho_, "max")[0]
        Vh = greedy_capped(np.array([0., 1.]), pw / rh_, "max")[0]
        sharp = max(sharp, abs(abs(V - Vh) - abs(rho_ - rh_) / max(rho_, rh_)))
    record(S4, "Cor4e_prime_propensity_only_sharper_sensitivity",
           worst_main <= TOL and worst_comb <= TOL and worst_lemma <= TOL and sharp < TOL,
           max_slack_propensity_only=worst_main, max_slack_combined=worst_comb,
           max_slack_one_step_scaling_lemma=worst_lemma, sharpness_error=sharp, dp_comparisons=cases)


# ========================================================================================
def main():
    rng = np.random.default_rng(20261203)
    steps = [("Prop0", lambda: check_prop0(rng)), ("Thm1", check_theorem1), ("Thm1cache", check_cached_bit_harness), ("Thm2bNec", check_forest_not_necessary), ("Rem7NP", check_coloring_hardness), ("Thm2a", lambda: check_theorem2a(rng)),
             ("Thm2b", lambda: check_theorem2b(rng)), ("Thm2c", check_theorem2c), ("Thm2d", lambda: check_theorem2d(rng)),
             ("Thm3", lambda: check_theorem3(rng)), ("Thm4", lambda: check_theorem4(rng)), ("Thm5", lambda: check_theorem5(rng)),
             ("A1", lambda: check_appendix_A1(rng)),
             ("ProofCheckR1", lambda: check_proofcheck_r1_fixes(rng)),
             ("NightmareR1", lambda: check_nightmare_r1_addendum(rng))]
    timing = {}
    for name, fn in steps:
        t0 = time.time()
        try:
            fn()
        except Exception as exc:  # any crash is a failure
            import traceback
            record("crash", name, False, error=repr(exc), trace=traceback.format_exc())
        timing[name] = round(time.time() - t0, 2)
    n_checks = sum(len(v) for v in REPORT["sections"].values())
    REPORT["timing_seconds"] = timing
    REPORT["total_seconds"] = round(time.time() - T0, 2)
    REPORT["n_checks"] = n_checks
    REPORT["all_pass"] = not REPORT["failures"]
    print(json.dumps(REPORT, indent=1))
    sys.exit(0 if REPORT["all_pass"] else 1)


if __name__ == "__main__":
    main()
