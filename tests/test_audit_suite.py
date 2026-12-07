"""Regression checks for numerical identities, timing, observability, and backend contracts."""

from itertools import product
from types import SimpleNamespace
import numpy as np
import pytest
from scipy.integrate import quad
from tasks import inventory, sqlite_agent
from solver import (
    AgentTreeInstance,
    contracted_forest_sampler,
    executable_rescue,
    gumbel_table,
    binary_robust,
    highs,
    marginal_matrix,
    confidence_regions,
    replay,
    orders,
    test_heldout_reversal_ci as reversal_ci,
    simulate_counts,
)
from verify_m0_cpu import (
    chsh,
    odd_cycle,
    forest,
    quotient,
    reversal,
    random_checks,
    random_tree,
    fixture,
)
from llm_runner import Synthetic, Vllm, extract, instantiate, label_ids, probability


@pytest.mark.parametrize("check", [chsh, odd_cycle, forest, quotient, reversal])
def test_theorem_witness(check):
    assert check()["max_error"] < 1e-12


def test_random_history_solvers():
    assert random_checks(6)["max_error"] < 1e-12


@pytest.mark.parametrize(
    "build,seed,visits", [(inventory.build, 1007, [1, 4]), (sqlite_agent.build, 3005, [1, 4, 24])]
)
def test_tasks_are_deterministic_and_masks_match(build, seed, visits):
    s = build(seed)
    again = build(seed)
    assert s.prompts == again.prompts and np.array_equal(s.y, again.y)
    for w, prompts in s.prompts.items():
        assert [len(level) for level in prompts] == visits
        for t, level in enumerate(prompts):
            for h, prompt in enumerate(level):
                if w != "orig":
                    assert (s.prompts["orig"][t][h] == prompt) == s.masks[w][t][h]
    tree = instantiate(s, extract(Synthetic("cpu"), s), 1.0)
    name = list(tree.kernels)[1]
    t = next(i for i, v in enumerate(tree.masks[name]) if v.any())
    tree.kernels[name][t][0] = np.roll(tree.kernels[name][t][0], 1)
    with pytest.raises(ValueError, match="exactly equal"):
        AgentTreeInstance(tree.menus, tree.shocks, tree.kernels, tree.masks, tree.y)


def test_sql_observations_depend_only_on_seen_actions_and_shocks():
    s = sqlite_agent.build(3006)
    direct, unseen, inspected, alias = s.prompts["orig"][1]
    assert direct == unseen and inspected != alias
    assert "PRAGMA table_info returned" in inspected and "PRAGMA" not in direct
    prompts = s.prompts["orig"][2]
    assert any("OperationalError" in p for p in prompts) and any(
        "cache expired" in p for p in prompts
    )
    end = s.y.reshape(-1, 2)
    assert any(end[:, 0] > end[:, 1]) and any(end[:, 1] > end[:, 0])


def test_contract_before_reachability_even_when_diagonal_absent():
    tr = fixture(
        (2, 2),
        ((1.0,), (1.0,)),
        ("orig", "A"),
        lambda *args: [0.5, 0.5],
        lambda w, t, h: w == "A" and t == 1 and h[0][0] == 0,
        lambda h: h[-1][0],
    )
    with pytest.raises(ValueError, match="cycle"):
        contracted_forest_sampler(
            tr, "A", 1, [False, True, True, True], np.tile(np.eye(2) / 2, (4, 1, 1))
        )


def test_history_specific_permutation_is_executable_jointly():
    tr = random_tree(105)
    w = "A"
    spec = {"strategy": "perm_icdf", "orders": [list(reversed(range(m))) for m in tr.menus]}
    assert abs(executable_rescue(tr, w, spec) - executable_rescue(tr, w, "reverse")) < 1e-12
    # Enumerate complete three-world cells with one fresh uniform per step.
    worlds = ["orig", "A", "B"]
    rules = ["common_icdf", spec, "alternating"]
    population = {(0, 0, 0): 1.0}
    for t, (m, nu) in enumerate(zip(tr.menus, tr.shocks)):
        nxt = {}
        for h, mass in population.items():
            ords = [orders(tr, w, t, r)[i] for w, r, i in zip(worlds, rules, h)]
            upper = [tr.kernels[w][t][i, o].cumsum() for w, i, o in zip(worlds, h, ords)]
            cuts = np.unique(np.clip(np.r_[0, 1, *upper], 0, 1))
            for left, right in zip(cuts, cuts[1:]):
                acts = [
                    o[min(m - 1, np.searchsorted(edges, (left + right) / 2))]
                    for o, edges in zip(ords, upper)
                ]
                for e, pe in enumerate(nu):
                    key = tuple((i * m + a) * len(nu) + e for i, a in zip(h, acts))
                    nxt[key] = nxt.get(key, 0.0) + mass * (right - left) * pe
        population = nxt
    observed = sum(mass * (1 - tr.y[h[0]]) * tr.y[list(h[1:])] for h, mass in population.items())
    np.testing.assert_allclose(
        observed,
        [executable_rescue(tr, w, r) for w, r in zip(worlds[1:], rules[1:])],
        rtol=0,
        atol=1e-12,
    )
    assert replay(tr, worlds, rules, 512, np.random.default_rng(7)).shape == (3, 512)


def test_shared_gumbel_race_integration():
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.13, 0.52, 0.35])
    table = gumbel_table(p, q)
    for i, j in product(range(3), repeat=2):
        u, v = p / p[i], q / q[j]
        if i == j:
            expected = 1 / np.maximum(u, v).sum()
        elif u[j] >= 1 / v[i]:
            expected = 0
        else:
            k = 3 - i - j

            def density(r):
                return (1 + r + max(u[k], r * v[k])) ** -2

            point = u[k] / v[k]
            expected = quad(
                density, u[j], 1 / v[i], points=[point] if u[j] < point < 1 / v[i] else []
            )[0]
        assert abs(table[i, j] - expected) < 1e-12
    np.testing.assert_allclose(table.sum(0), q, atol=1e-12, rtol=0)


def test_binary_robust_matches_generic_linear_program():
    rng = np.random.default_rng(707)
    M = marginal_matrix(2)[[0, 2]]
    for maximize in (False, True):
        for fixed in (False, True):
            for _ in range(8):
                lo = rng.uniform(0, 0.4, 2)
                hi = rng.uniform(0.6, 1, 2)
                cost = rng.normal(size=(1, 2, 2))
                ans = binary_robust(
                    cost,
                    *[np.array([v]) for v in [lo[0], hi[0], lo[1], hi[1]]],
                    np.array([fixed]),
                    maximize,
                )
                sign = -1 if maximize else 1
                bounds = [(0, 1), (0, 0), (0, 0), (0, 1)] if fixed else (0, 1)
                val = (
                    sign
                    * highs(
                        sign * cost.ravel(),
                        A_eq=[[1, 1, 1, 1]],
                        b_eq=[1],
                        A_ub=np.vstack([M, -M]),
                        b_ub=np.r_[hi, -lo],
                        bounds=bounds,
                    ).fun
                )
                assert abs(ans[0] - val) < 1e-12


def test_confidence_edges_and_ci_directions():
    tree = random_tree(101)
    counts = simulate_counts(tree, 10, np.random.default_rng(41))
    counts["orig"][1][0] = 0
    counts["orig"][1][1] = [8, 0]
    reg = confidence_regions(tree, counts)["orig"][1]
    assert (
        np.array_equal(reg.high[0], [1, 1])
        and np.array_equal(reg.low[0], [0, 0])
        and reg.high[1, 1] > 0
    )
    ci = reversal_ci([np.ones(2000), -np.ones(2000)])
    assert ci["ci_high_for_min_diff"] < 0 < ci["ci_low_for_max_diff"]
    ci = reversal_ci([np.ones(2000), np.ones(2000)])
    assert ci["decision"] == "Unresolved" and ci["ci_low_for_min_diff"] > 0


class Tokenizer:
    def get_vocab(self):
        return {"A": 1, "▁A": 2, "B": 3, "ĠB": 4, "C": 5, "<byte:41>": 7}

    def encode(self, text, add_special_tokens):
        assert text.startswith("Q>")
        return [11, 12] + {"A": [1], " A": [2], "B": [3], " B": [4], "C": [5], " C": [6, 5]}[
            text[2:]
        ]

    def decode(self, ids, **kw):
        assert ids[:2] == [11, 12]
        return "Q>" + "".join(
            {1: "A", 2: " A", 3: "B", 4: " B", 5: "C", 7: "A"}[i] for i in ids[2:]
        )

    def batch_decode(self, batch, **kw):
        return [self.decode(ids, **kw) for ids in batch]

    def apply_chat_template(self, *args, **kwargs):
        return [11, 12]


def test_disjoint_token_sets_and_forced_prompt_fallback():
    backend = object.__new__(Vllm)
    backend.tok = Tokenizer()
    backend.params = lambda **kw: kw
    backend.groups = {3: label_ids(backend.tok, 3, [11, 12])}
    assert backend.groups[3] == [[1, 2, 7], [3, 4], [5]]

    class FakeModel:
        def generate(self, reqs, params, use_tqdm):
            if isinstance(params, list):
                return [
                    SimpleNamespace(
                        outputs=[SimpleNamespace(logprobs=[{1: SimpleNamespace(logprob=-1.0)}])]
                    )
                ]
            return [
                SimpleNamespace(
                    prompt_logprobs=[
                        None,
                        None,
                        {
                            q["prompt_token_ids"][-1]: SimpleNamespace(
                                logprob=-float(q["prompt_token_ids"][-1])
                            )
                        },
                    ]
                )
                for q in reqs
            ]

    backend.llm = FakeModel()
    logits = backend.logits([("sql", 3)])["sql", 3]
    for t in (0.7, 1.0, 1.3):
        probs = probability(logits, t)
        raw = np.exp(-np.array([1.0, 2.0, 7.0, 3.0, 4.0, 5.0]) / t)
        raw /= raw.sum()
        np.testing.assert_allclose(
            probs, [sum(raw[:3]), sum(raw[3:5]), raw[-1]], rtol=0, atol=1e-12
        )


def test_development_policies_and_quantity_shortcuts():
    from verify_m0_cpu import dev_shortcuts

    stats = dev_shortcuts()
    assert np.min(stats["sqlite_fixed_triple_missed_optima"]) > 0
    assert stats["sqlite_inspection_gains"] and 0.35 < stats["smaller_accuracy"] < 0.65
    assert 0.35 < stats["larger_accuracy"] < 0.65


def test_coalesce_executes_on_both_real_schemas(monkeypatch):
    import sqlite3

    connect = sqlite3.connect
    observed = []

    class Capture(sqlite3.Connection):
        def close(self):
            zone = self.execute(
                "SELECT zone FROM normalized_feed GROUP BY zone ORDER BY zone"
            ).fetchall()
            records = {}
            for (z,) in zone:
                vals = self.execute(
                    "SELECT live_value,snapshot FROM normalized_feed WHERE zone=?", (z,)
                ).fetchall()
                expected = sum(s if v is None else v for v, s in vals)
                records[z] = (vals, expected)
            observed.append(records)
            super().close()

    monkeypatch.setattr(
        sqlite_agent.sqlite3, "connect", lambda name: connect(name, factory=Capture)
    )
    case = sqlite_agent.build(3006)
    assert len(observed) == 2
    sql = case.metadata["coalesce_sql"]
    assert "SUM(COALESCE(live_value, snapshot))" in sql
    for e, rec in enumerate(observed):
        rows, expected = rec[case.metadata["zone"]]
        assert any(v is None for v, _ in rows) and any(v is not None for v, _ in rows)
        assert any(v is not None and v != s for v, s in rows)
        for r in range(2):
            prompt = case.prompts["orig"][2][((r * 2 + e) * 3 + 2) * 2]
            assert f"Executed {sql}. Result: 1 row, total={expected}." in prompt
    assert case.prompts["orig"][1][0] == case.prompts["orig"][1][1]


def test_cpu_split_check_never_constructs_production_evaluation(monkeypatch):
    from verify_m0_cpu import check_splits
    from llm_runner import FIXTURE_SPLITS

    for env in (inventory, sqlite_agent):

        def guard(seed, build=env.build, forbidden=env.SPLITS["heldout"]):
            assert seed not in forbidden
            return build(seed)

        monkeypatch.setattr(env, "build", guard)
    measured = check_splits()
    assert all(
        measured[k][s]["instances"] == len(r)
        for k, split in FIXTURE_SPLITS.items()
        for s, r in split.items()
    )


def test_sqlite_observation_controls_all_executable_maps():
    case = sqlite_agent.build(3004)
    tr = instantiate(case, extract(Synthetic("fixture"), case), 1.0)
    assert len(tr.paired[1][0]) == 8
    explicit = {
        "strategy": "perm_icdf",
        "orders": [[0, 1], [[0, 1, 2], [2, 1, 0], [2, 0, 1], [0, 2, 1]], [0, 1]],
    }
    for w in tr.kernels:
        for rule in (
            "alternating",
            "common_icdf",
            "antithetic",
            "independent",
            "gumbel_max",
            explicit,
        ):
            maps = orders(tr, w, 1, rule)
            assert np.array_equal(maps[0], maps[1]) and np.array_equal(
                tr.kernels[w][1][0], tr.kernels[w][1][1]
            )


def test_masked_equality_rejects_subpicounit_changes_without_mutation():
    tr = random_tree(101)
    w = "A"
    t = next(t for t, mask in enumerate(tr.masks[w]) if mask.any())
    idx = np.flatnonzero(tr.masks[w][t])[0]
    tr.kernels[w][t][idx, :2] += [5e-13, -5e-13]
    actual = tr.kernels[w][t].copy()
    with pytest.raises(ValueError, match="exactly equal"):
        AgentTreeInstance(tr.menus, tr.shocks, tr.kernels, tr.masks, tr.y)
    assert np.array_equal(actual, tr.kernels[w][t])


def test_lp_near_ties_in_both_directions():
    from solver import ordering, named_ci, tier_margin, TIERS

    tr = sqlite_agent.build(3010)
    for sign in (-1, 1):

        def decide(x):
            p = sign * x
            return ordering(named_ci([p, p], [p, p]), tier_margin(tr, TIERS[-1]))

        assert decide(5e-10) == "Unresolved" and decide(1e-8) == "Unresolved"
        assert "Certified Ordering" in decide(2e-8)


def test_four_tiers_recover_exact_kernels_and_widen_for_empty_cells(monkeypatch):
    import solver

    tr = random_tree(105)
    rng = np.random.default_rng(3)
    counts = simulate_counts(tr, 256, rng)
    actual = solver.confidence_regions
    calls = []

    def singleton(tree, c, alpha):
        calls.append(1)
        reg = actual(tree, c, alpha)
        for w, levels in reg.items():
            for t, g in enumerate(levels):
                p = tree.kernels[w][t]
                g.low = g.high = g.center = p
                g.radius = np.zeros(len(p))
        return reg

    monkeypatch.setattr(solver, "confidence_regions", singleton)
    # Nominal kernels may differ from the singleton (valid TV allowance).
    result = solver.solve_finite_sample_bounds(tr, counts)
    assert len(calls) == 1 and set(result["tiers"]) == set(solver.TIERS)
    for w in ("A", "B"):
        expected = [v["rescue"] for v in solver.marginal_tiers(tr, w)]
        expected.extend(solver.solve_bicausal_dp(tr, w, m)["rescue"] for m in (False, True))
        for tier, band in zip(solver.TIERS, expected):
            np.testing.assert_allclose(
                result["tiers"][tier]["repairs"][w]["outer"], band, rtol=0, atol=1e-12
            )
            assert set(result["tiers"][tier]["pairs"]) == {"A/B"}
    monkeypatch.setattr(solver, "confidence_regions", actual)
    blank = {w: [np.zeros_like(c) for c in levels] for w, levels in counts.items()}
    result = solver.solve_finite_sample_bounds(tr, blank)
    assert all(t["pairs"]["A/B"]["decision"] == "Unresolved" for t in result["tiers"].values())


def test_token_check_catches_missing_contextual_byte_alias():
    backend = object.__new__(Vllm)
    backend.tok = Tokenizer()
    backend.groups = {3: [[1, 2], [3, 4], [5]]}
    backend.verified_menus = set()
    with pytest.raises(ValueError, match="legal chat continuation"):
        backend.sample("fixture", 3, 200, 83, 0.7)


def test_conditional_trace_widths_and_empty_failure_population():
    from llm_runner import failure_widths

    stats = failure_widths([0.05, 0.4, 1.0], [0.08, 0.01, 0.01])
    assert stats["median"] == 0.05 and stats["p90"] == 0.4
    assert abs(stats["mean"] - 0.18) < 1e-12 and abs(stats["frac_narrow_lt_0.1"] - 0.8) < 1e-12
    assert all(v is None for v in failure_widths([], []).values())


def test_scaled_full_path_spot_check_preserves_original_probabilities():
    from llm_runner import scaled_path_lp
    from solver import solve_bicausal_dp
    for seed in (100, 101, 105):
        tree = random_tree(seed)
        for levels in tree.kernels.values():
            for t, p in enumerate(levels):
                skew = p * np.geomspace(1., 1e-7, p.shape[1])
                levels[t] = skew / skew.sum(axis=1, keepdims=True)
        for mask in (False, True):
            np.testing.assert_allclose(scaled_path_lp(tree, "A", mask),
                                       solve_bicausal_dp(tree, "A", mask)["rescue"],
                                       rtol=0, atol=1e-10)
