"""Stage 2 audit CLI. The CPU fixture and live backends have incompatible lock identities."""

import argparse
import json
import os
import subprocess
import tempfile
import time
from collections import defaultdict
from contextlib import contextmanager
from itertools import combinations
from pathlib import Path
import numpy as np
from scipy.special import softmax
from scipy.stats import chisquare
from tasks import inventory, sqlite_agent
from solver import (
    marginal_tiers,
    TIERS,
    tier_margin,
    pair_certificates,
    solve_bicausal_dp,
    solve_full_path_lp,
    path_problem, highs,
    executable_rescue,
    replay,
    simulate_counts,
    confidence_regions,
    solve_finite_sample_bounds,
    solve_per_trace_greedy,
    trace_probability,
    ordering,
    named_ci,
    test_heldout_reversal_ci,
)

MODELS = ("Qwen/Qwen2.5-7B-Instruct", "mistralai/Mistral-7B-Instruct-v0.3")
TASKS = {"inventory": inventory, "sqlite": sqlite_agent}
RULES = ("common_icdf", "reverse", "rotate", "alternating")
BASELINES = ("common_icdf", "gumbel_max", "independent", "antithetic")
SIZES = (64, 256, 1024)
CHECK_TEMPS = (0.7, 1.0, 1.3)
FIXTURE_SPLITS = {
    "inventory": {"dev": range(9000, 9030), "heldout": range(9200, 9320)},
    "sqlite": {"dev": range(9100, 9120), "heldout": range(9400, 9480)},
}


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2))
    tmp.replace(path)


def publish_lock(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
        try:
            json.dump(obj, f, allow_nan=False, indent=2)
            f.flush()
            os.link(tmp, path)
        finally:
            tmp.unlink(missing_ok=True)


def label_ids(tokenizer, m, prefix):
    """Enumerate the complete vocabulary against a real chat suffix, including byte aliases."""
    base = tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
    suffix = {s: j for j, c in enumerate("ABC"[:m]) for s in (c, " " + c)}
    groups = [[] for _ in range(m)]
    vocab = sorted(set(tokenizer.get_vocab().values()))
    for offset in range(0, len(vocab), 256):
        ids = vocab[offset : offset + 256]
        decoded = tokenizer.batch_decode(
            [prefix + [i] for i in ids], clean_up_tokenization_spaces=False
        )
        for i, text in zip(ids, decoded, strict=True):
            if text.startswith(base) and text[len(base) :] in suffix:
                groups[suffix[text[len(base) :]]].append(i)
    if any(not group for group in groups):
        raise ValueError("no legal single-token continuation for an action")
    return groups


def validate_tokens(tokenizer, groups, prefix):
    base = tokenizer.decode(prefix, clean_up_tokenization_spaces=False)
    for label, ids in zip("ABC", groups):
        legal = (base + label, base + " " + label)
        if not ids or any(
            tokenizer.decode(prefix + [i], clean_up_tokenization_spaces=False) not in legal
            for i in ids
        ):
            raise ValueError("action ID is illegal after this formatted chat prompt")
        for text in legal:
            encoded = tokenizer.encode(text, add_special_tokens=False)
            if encoded[:-1] == prefix and encoded[-1] not in ids:
                raise ValueError("missing legal action-token spelling")


@contextmanager
def peak_device_memory(enabled):
    """Sample device-wide memory, including allocations in vLLM worker processes."""
    measurement = {"source": "CPU fixture", "peak_mib_by_device": None}
    if not enabled:
        yield measurement
        return
    with tempfile.TemporaryFile(mode="w+") as log:
        proc = subprocess.Popen(
            [
                "nvidia-smi",
                "--query-gpu=index,memory.used",
                "--format=csv,noheader,nounits",
                "--loop-ms=250",
            ],
            stdout=log,
        )
        try:
            yield measurement
        finally:
            proc.terminate()
            proc.wait()
            log.seek(0)
            peaks = {}
            for line in log:
                fields = line.strip().split(",")
                if len(fields) == 2 and all(x.strip().isdigit() for x in fields):
                    device, used = map(int, fields)
                    peaks[device] = max(used, peaks.get(device, 0))
            if not peaks:
                raise RuntimeError("nvidia-smi supplied no device-memory samples")
            measurement.update(
                source="nvidia-smi device-wide sampled peak (250 ms)", peak_mib_by_device=peaks
            )


class Synthetic:
    name = "synthetic"

    def __init__(self, model):
        self.model = model

    def logits(self, keys):
        out = {}
        for prompt, m in keys:
            rng = np.random.default_rng(
                np.frombuffer((self.model + prompt).encode(), dtype=np.uint8)
            )
            out[prompt, m] = [np.array([v]) for v in rng.normal(0, 1, m)]
        return out

    def sample(self, prompt, m, n, seed, temperature):
        return np.random.default_rng(seed).multinomial(
            n, probability(self.logits([(prompt, m)])[prompt, m], temperature)
        )


class Vllm:
    name = "vllm"

    def __init__(self, model):
        from vllm import LLM, SamplingParams

        self.llm = LLM(
            model=model,
            dtype="float16",
            generation_config="vllm",
            max_model_len=2048,
            enable_prefix_caching=False,
            enforce_eager=True,
        )
        self.tok = self.llm.get_tokenizer()
        self.params = SamplingParams
        self.groups = {}
        self.verified_menus = set()

    def tokens(self, prompt):
        return self.tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True,
            add_generation_prompt=True,
            return_dict=False,
        )

    def logits(self, keys):
        requests = [{"prompt_token_ids": self.tokens(p)} for p, _ in keys]
        for req, (_, m) in zip(requests, keys, strict=True):
            prefix = list(req["prompt_token_ids"])
            if m not in self.groups:
                self.groups[m] = label_ids(self.tok, m, prefix)
            validate_tokens(self.tok, self.groups[m], prefix)
        params = [
            self.params(
                max_tokens=1,
                temperature=1.0,
                logprobs=20,
                allowed_token_ids=sum(self.groups[m], []),
            )
            for _, m in keys
        ]
        results = self.llm.generate(requests, params, use_tqdm=False)
        out = {}
        for key, req, res in zip(keys, requests, results, strict=True):
            groups = self.groups[key[1]]
            ids = sum(groups, [])
            lp = res.outputs[0].logprobs[0]
            if any(i not in lp or not np.isfinite(lp[i].logprob) for i in ids):
                # Force the actual candidate as a prompt token. Its raw next-token logprob
                # is returned even outside top-k. Recompute all IDs under the same normalizer.
                forced = [{"prompt_token_ids": list(req["prompt_token_ids"]) + [i]} for i in ids]
                ans = self.llm.generate(
                    forced, self.params(prompt_logprobs=1, max_tokens=1), use_tqdm=False
                )
                lp = {i: r.prompt_logprobs[-1][i] for i, r in zip(ids, ans, strict=True)}
            out[key] = [np.array([lp[i].logprob for i in g]) for g in groups]
            if not all(np.isfinite(v).all() for v in out[key]):
                raise ValueError("nonfinite menu logit")
        return out

    def sample(self, prompt, m, n, seed, temperature):
        groups = self.groups[m]
        ids = sum(groups, [])
        prefix = list(self.tokens(prompt))
        key = (m, tuple(prefix))
        if key not in self.verified_menus:
            if groups != label_ids(self.tok, m, prefix):
                raise ValueError("menu omits or misclassifies a legal chat continuation")
            self.verified_menus.add(key)
        req = {"prompt_token_ids": prefix}
        pars = [
            self.params(max_tokens=1, temperature=temperature, allowed_token_ids=ids, seed=seed + i)
            for i in range(n)
        ]
        ans = self.llm.generate([req] * n, pars, use_tqdm=False)
        lookup = {i: k for k, g in enumerate(groups) for i in g}
        return np.bincount([lookup[x.outputs[0].token_ids[0]] for x in ans], minlength=m)


def probability(logits, temp):
    if not np.isfinite(temp) or temp <= 0:
        raise ValueError("positive finite temperature required")
    weights = softmax(np.concatenate(logits) / temp)
    return np.add.reduceat(weights, np.cumsum([0] + [len(v) for v in logits[:-1]]))


def extract(backend, case):
    keys = list(
        dict.fromkeys(
            (p, m)
            for levels in case.prompts.values()
            for texts, m in zip(levels, case.menus)
            for p in texts
        )
    )
    return backend.logits(keys)


def instantiate(case, logits, temp):
    probs = {k: probability(v, temp) for k, v in logits.items()}
    return case.tree(
        {
            w: [
                np.stack([probs[text, m] for text in levels])
                for levels, m in zip(prompts, case.menus)
            ]
            for w, prompts in case.prompts.items()
        }
    )


def sampling_check(backend, case, tr, seed, temperature):
    checks = []
    # Union bound over all menu coordinates on the two tasks in this verification subset.
    limit = float(np.sqrt(np.log(2 * 11 * len(CHECK_TEMPS) / 0.01) / (2 * 200)))
    for t, m in enumerate(tr.menus):
        prompt = case.prompts["orig"][t][0]
        p = tr.kernels["orig"][t][0]
        observed = backend.sample(
            prompt, m, 200, seed + 1000 * t + case.seed + int(10000 * temperature), temperature
        )
        positive = p > 0
        if np.any(observed[~positive]):
            raise ValueError("observed zero-probability action")
        statistic, pvalue = (
            chisquare(observed[positive], (200 * p)[positive]) if positive.sum() > 1 else (0.0, 1.0)
        )
        deviation = float(max(abs(observed / 200 - p)))
        if deviation > limit:
            raise ValueError(f"direct sampling mismatch {deviation:.4f} exceeds {limit:.4f}")
        checks.append(
            dict(
                seed=case.seed,
                step=t + 1,
                n=200,
                temperature=temperature,
                expected=p.tolist(),
                counts=observed.tolist(),
                max_deviation=deviation,
                simultaneous_limit=limit,
                passed=True,
                chi_square=float(statistic),
                p_value=float(pvalue),
            )
        )
    return checks


def dev(backend, tasks, seed, splits):
    output = {}
    locked = {}
    for name in tasks:
        env = TASKS[name]
        scores = defaultdict(lambda: np.zeros((len(RULES), len(RULES))))
        checks = []
        start = time.monotonic()
        timings = dict(logit_extraction_seconds=0.0)
        for index, s in enumerate(splits[name]["dev"]):
            case = env.build(s)
            tick = time.perf_counter()
            logits = extract(backend, case)
            timings["logit_extraction_seconds"] += time.perf_counter() - tick
            tr = instantiate(case, logits, 1.0)
            if index == 0:
                for temp in CHECK_TEMPS:
                    checks.extend(
                        sampling_check(backend, case, instantiate(case, logits, temp), seed, temp)
                    )
                repair = list(tr.kernels)[1]
                counts = simulate_counts(tr, 256, np.random.default_rng([seed, s]))
                for field, fn, args in [
                    ("masked_dp_seconds", solve_bicausal_dp, (tr, repair)),
                    ("robust_finite_sample_seconds", solve_finite_sample_bounds, (tr, counts)),
                    ("full_path_lp_seconds", solve_full_path_lp, (tr, repair)),
                ]:
                    tick = time.perf_counter()
                    fn(*args)
                    timings[field] = time.perf_counter() - tick
            repairs = list(tr.kernels)[1:]
            vals = {
                w: np.array([executable_rescue(tr, w, rule) for rule in RULES]) for w in repairs
            }
            for a, b in combinations(repairs, 2):
                scores[a + "/" + b] += vals[a][:, None] - vals[b][None, :]
        pairs = {}
        for key, mat in scores.items():
            mat /= len(splits[name]["dev"])
            ij = [np.unravel_index(op(mat), mat.shape) for op in (np.argmax, np.argmin)]
            pairs[key] = dict(
                rules=[[RULES[i], RULES[j]] for i, j in ij],
                development_contrasts=[float(mat[i, j]) for i, j in ij],
                family="perm_icdf",
            )
        locked[name] = pairs
        output[name] = dict(
            split="dev",
            seeds=list(splits[name]["dev"]),
            timing_seconds=time.monotonic() - start,
            sampling_check=checks,
            timers=timings,
            representative_seed=splits[name]["dev"].start,
        )
    return output, locked


def baseline(tree):
    mass = np.array([1.0])
    for m, nu in zip(tree.menus, tree.shocks):
        mass = (mass[:, None, None] * np.eye(m)[0][None, :, None] * nu).ravel()
    return float(mass @ tree.y)


def check_nesting(bands):
    for outer, inner in zip(bands, bands[1:]):
        if inner[0] < outer[0] - 1e-10 or inner[1] > outer[1] + 1e-10:
            raise ArithmeticError("violated identification-tier nesting")


def scaled_path_lp(tree, w, mask):
    """Express path masses in fixed units to resolve probabilities below HiGHS' absolute tolerance."""
    matrix, rhs, box, left, right = path_problem(tree, w, mask)
    objective = (1 - tree.y[left]) * tree.y[right]
    unit = 2**12
    eq_scale = 2**6
    bounds = box * unit
    endpoints = []
    for sign in (1, -1):
        solution = highs(sign * objective, A_eq=matrix * eq_scale,
                         b_eq=np.asarray(rhs) * unit * eq_scale, bounds=bounds)
        mass = solution.x / unit
        if np.max(np.abs(matrix @ mass - rhs)) >= 1e-10 or mass.min() < -1e-10:
            raise ArithmeticError("full-path solution violates original probability constraints")
        endpoints.append(float(sign * solution.fun / unit))
    return endpoints


def m1(tree, locks, spot):
    details = {}
    named = {}
    repairs = list(tree.kernels)[1:]
    discrepancy = 0.0
    for w in repairs:
        a, b = marginal_tiers(tree, w)
        c, d = [solve_bicausal_dp(tree, w, mask) for mask in (False, True)]
        for row in (c, d):
            row.pop("couplings")
        check_nesting([v["rescue"] for v in (a, b, c, d)])
        strategies = {r: executable_rescue(tree, w, r) for r in set(BASELINES + RULES)}
        if any(
            not d["rescue"][0] - 1e-10 <= v <= d["rescue"][1] + 1e-10 for v in strategies.values()
        ):
            raise ArithmeticError("executable outside bicausal interval")
        if spot:
            for enabled, row in [(False, c), (True, d)]:
                lp = scaled_path_lp(tree, w, enabled)
                discrepancy = max(discrepancy, float(max(abs(np.subtract(lp, row["rescue"])))))
        details[w] = dict(
            terminal=a,
            event=b,
            sequential=c,
            masked=d,
            executable=strategies,
            executable_harm={rule: rescue - d["lift"] for rule, rescue in strategies.items()},
        )
    for key, pair in locks.items():
        a, b = key.split("/")
        diffs = [
            details[a]["executable"][x] - details[b]["executable"][y] for x, y in pair["rules"]
        ]
        A, B = [details[w]["masked"]["rescue"] for w in (a, b)]
        ci = named_ci([B[0] - A[1]] * 2, [B[1] - A[0]] * 2)
        verdict = ordering(ci, tier_margin(tree, TIERS[3]))
        if min(diffs) < -1e-12 and max(diffs) > 1e-12:
            assert verdict == "Unresolved"
            verdict = "Certified Executable Reversal"
        tiers = {}
        for tier, canonical in zip(("terminal", "event", "sequential", "masked"), TIERS):
            X, Y = [details[w][tier]["rescue"] for w in (a, b)]
            tiers[tier] = ordering(
                named_ci([Y[0] - X[1]] * 2, [Y[1] - X[0]] * 2), tier_margin(tree, canonical)
            )
        named[key] = dict(
            locked_A_minus_B=diffs,
            decision=verdict,
            tier_orderings=tiers,
            baseline_A_minus_B={
                r: details[a]["executable"][r] - details[b]["executable"][r] for r in BASELINES
            },
            **ci,
        )
    if spot and discrepancy >= 1e-10:
        raise ArithmeticError(f"DP-LP error {discrepancy}")
    return dict(
        repairs=details,
        pairs=named,
        always_first=baseline(tree),
        lp_error=discrepancy if spot else None,
    )


def finite_audit(tree, rng):
    counts = {}
    previous = 0
    result = {}
    earlier = {}
    for n in SIZES:
        inc = simulate_counts(tree, n - previous, rng)
        previous = n
        counts = inc if not counts else {w: [a + b for a, b in zip(counts[w], inc[w])] for w in inc}
        audit = solve_finite_sample_bounds(tree, counts, alpha=0.05 / len(SIZES))
        # These investments use nested trajectory samples and a common familywise budget.
        for tier, band in audit["tiers"].items():
            for w, rec in band["repairs"].items():
                if (tier, w) in earlier:
                    for key in ("lower_endpoint", "upper_endpoint"):
                        lo, hi = rec[key]
                        old_lo, old_hi = earlier[tier, w][key]
                        lo, hi = max(lo, old_lo), min(hi, old_hi)
                        rec[key] = [lo, hi] if lo <= hi else [0.0, 1.0]
                    rec["outer"] = [rec["lower_endpoint"][0], rec["upper_endpoint"][1]]
                earlier[tier, w] = rec
            band["pairs"] = pair_certificates(band["repairs"], tier_margin(tree, tier))
        result[n] = dict(
            **audit, counts={w: [v.tolist() for v in levels] for w, levels in counts.items()}
        )
    return result


def sampled_witnesses(tree, locks, rng):
    pairs = {}
    for key, pair in locks.items():
        a, b = key.split("/")
        outcomes = []
        for x, y in pair["rules"]:
            yy = replay(tree, ["orig", a, b], ["common_icdf", x, y], 2000, rng)
            outcomes.append((1 - yy[0]) * (yy[1] - yy[2]))
        pairs[key] = test_heldout_reversal_ci(outcomes)
    return dict(
        episodes_per_witness=2000,
        estimand="A-B for two locked maps on this instance",
        scope="pointwise_instance_diagnostics",
        alpha=0.05,
        pairs=pairs,
    )


def failure_widths(widths, masses):
    rights = ("mean", "median", "p90", "frac_narrow_lt_0.1")
    masses = np.asarray(masses, float)
    if not masses.sum():
        return dict.fromkeys(rights)
    widths = np.asarray(widths, float)
    order = np.argsort(widths)
    cdf = masses[order].cumsum() / masses.sum()
    median, p90 = widths[order][np.searchsorted(cdf, [0.5, 0.9])]
    return dict(
        zip(
            rights,
            (
                float(np.average(widths, weights=masses)),
                float(median),
                float(p90),
                float(np.average(widths < 0.1, weights=masses)),
            ),
        )
    )


def m2(tree, locks, rng):
    repairs = {}
    counts = simulate_counts(tree, 256, rng)
    factual_region = confidence_regions(tree, counts)["orig"]
    witnesses = sampled_witnesses(tree, locks, rng)
    for w in list(tree.kernels)[1:]:
        bounds = [solve_bicausal_dp(tree, w, externalized=t)["rescue"] for t in range(tree.T + 1)]
        check_nesting(bounds)
        traces = []
        for h, y in zip(tree.histories[-1], tree.y):
            if y:
                continue
            try:
                _, mass = trace_probability(tree, h)
            except ValueError:
                continue
            idx = 0
            rho = []
            estimated = []
            rho_low = []
            rho_high = []
            for t, (a, e) in enumerate(h):
                rho.append(tree.kernels["orig"][t][idx, a])
                rho_low.append(factual_region[t].low[idx, a])
                rho_high.append(factual_region[t].high[idx, a])
                c = counts["orig"][t][idx]
                estimated.append(float(c[a] / c.sum()) if c.sum() else None)
                idx = (idx * tree.menus[t] + a) * len(tree.shocks[t]) + e
            exact = solve_per_trace_greedy(tree, w, h)
            fit = solve_per_trace_greedy(tree, w, h, rhos=estimated) if all(estimated) else None
            relaxed = solve_per_trace_greedy(tree, w, h, rhos=rho_low, allow_zero_limit=True)
            restricted = solve_per_trace_greedy(tree, w, h, rhos=rho_high)
            traces.append(
                dict(
                    factual=h,
                    mass=mass,
                    propensity_only_endpoint_ci={
                        "lower_endpoint": [relaxed[0], restricted[0]],
                        "upper_endpoint": [restricted[1], relaxed[1]],
                    },
                    rho=rho,
                    rho_hat=estimated,
                    exact=exact,
                    estimated=fit,
                    max_endpoint_error=None
                    if fit is None
                    else float(max(abs(np.subtract(fit, exact)))),
                    propensity_bound=None
                    if fit is None
                    else min(1.0, sum(abs(x - y) / max(x, y) for x, y in zip(rho, estimated))),
                )
            )
        widths = [hi - lo for lo, hi in bounds]
        repairs[w] = dict(
            externalized_rescue=bounds,
            width_reduction_by_depth=[widths[0] - v for v in widths],
            failing_trace_width=failure_widths(
                [x["exact"][1] - x["exact"][0] for x in traces], [x["mass"] for x in traces]
            ),
            traces=traces,
        )
    return dict(
        repairs=repairs,
        pairs=witnesses["pairs"],
        episode_count_per_witness=2000,
        scope=witnesses["scope"],
        estimand=witnesses["estimand"],
    )


def run(args):
    backend_class = Synthetic if args.dry_run_synthetic else Vllm
    tasks = list(TASKS) if args.task == "both" else [args.task]
    root = Path(args.output_dir)
    output = root / "results"
    output.mkdir(parents=True, exist_ok=True)
    lockpath = (
        Path(args.locked_witnesses)
        if args.locked_witnesses
        else root / "configs/locked_witnesses.json"
    )
    temps = [float(t) for t in args.temperatures.split(",")]
    if (
        1.0 not in temps
        or len(set(temps)) != len(temps)
        or any(not np.isfinite(t) or t <= 0 for t in temps)
    ):
        raise ValueError("temperatures must include 1.0 and be unique, finite and positive")
    splits = (
        FIXTURE_SPLITS
        if args.dry_run_synthetic
        else {name: env.SPLITS for name, env in TASKS.items()}
    )
    meta = dict(schema_version=2, model=args.model, backend=backend_class.name, seed=args.seed)
    if args.stage == "dev_sizing":
        if lockpath.exists():
            raise FileExistsError("frozen witness lock already exists")
        with peak_device_memory(backend_class is Vllm) as peak:
            backend = backend_class(args.model)
            cases, locks = dev(backend, tasks, args.seed, splits)
        if backend.name == "vllm":
            meta["menu_token_ids"] = backend.groups
        publish_lock(lockpath, dict(**meta, split="dev", selection_temperature=1.0, tasks=locks))
        save(
            output / "m0_dev_sizing.json",
            dict(**meta, stage=args.stage, tasks=cases, device_memory=peak),
        )
        return
    lock = json.loads(lockpath.read_text())
    if (
        any(lock.get(k) != meta[k] for k in ("schema_version", "model", "backend"))
        or lock["split"] != "dev"
    ):
        raise ValueError("incompatible witness lock")
    backend = backend_class(args.model)
    if backend.name == "vllm":
        meta["menu_token_ids"] = backend.groups
    report = dict(**meta, stage=args.stage, split="heldout", temperatures=temps, tasks={})
    for name in tasks:
        env = TASKS[name]
        locks = lock["tasks"][name]
        filename = f"{args.stage}_{name}.jsonl"
        path = output / filename
        tmp = path.with_suffix(".partial")
        started = time.monotonic()
        worst = 0.0
        verdicts = defaultdict(int)
        sampling = []
        tier_counts = defaultdict(lambda: defaultdict(int))
        finite_counts = defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        trace_pool = defaultdict(lambda: ([], []))
        reductions = {}
        # Sampling instance IDs with replacement makes the pooled fixed-benchmark episodes
        # IID even when different instances have different probabilities of rescue.
        mix_rng = np.random.default_rng([args.seed, splits[name]["heldout"].start, 7701])
        size = len(splits[name]["heldout"])
        mixture = {
            key: [mix_rng.multinomial(2000, np.full(size, 1 / size)) for _ in range(2)]
            for key in locks
        }
        signs = {key: [[], []] for key in locks}
        with tmp.open("w") as f:
            for index, s in enumerate(splits[name]["heldout"]):
                case = env.build(s)
                logits = extract(backend, case)
                if len(locks) != 6:
                    raise ValueError("expected all six repair pairs")
                row = dict(
                    seed=s, task=name, split="heldout", metadata=case.metadata, temperatures={}
                )
                if args.stage == "m1_heldout":
                    row["menu_logprobs"] = [
                        dict(prompt=p, menu=m, log_weights=[v.tolist() for v in values])
                        for (p, m), values in logits.items()
                    ]
                for temp in temps:
                    tr = instantiate(case, logits, temp)
                    stageid = 1 if args.stage == "m1_heldout" else 2
                    rng = np.random.default_rng([args.seed, s, stageid, int(round(temp * 1e6))])
                    if stageid == 1:
                        spot = index < (10 if name == "inventory" else 5) and temp == 1.0
                        audit = m1(tr, locks, spot)
                        if spot and index == 0:
                            sampling = sampling_check(backend, case, tr, args.seed + 50991, temp)
                        if spot:
                            worst = max(worst, audit["lp_error"])
                        if temp == 1.0:
                            audit["finite_sample"] = finite_audit(tr, rng)
                            audit["executable_witnesses"] = sampled_witnesses(tr, locks, rng)
                            for entry in audit["pairs"].values():
                                for tier, verdict in entry["tier_orderings"].items():
                                    tier_counts[tier][verdict] += 1
                            for n, cert in audit["finite_sample"].items():
                                for tier, band in cert["tiers"].items():
                                    for entry in band["pairs"].values():
                                        finite_counts[n][tier][entry["decision"]] += 1
                    else:
                        audit = m2(tr, locks, rng)
                        for w, rec in audit["repairs"].items():
                            pool = trace_pool[str(temp), w]
                            pool[0].extend(x["exact"][1] - x["exact"][0] for x in rec["traces"])
                            pool[1].extend(x["mass"] for x in rec["traces"])
                            reductions.setdefault((str(temp), w), np.zeros(tr.T + 1))[:] += rec[
                                "width_reduction_by_depth"
                            ]
                    if temp == 1.0:
                        for entry in audit["pairs"].values():
                            verdicts[entry["decision"]] += 1
                        if stageid == 2:
                            for key, params in locks.items():
                                a, b = key.split("/")
                                for k, (x, y) in enumerate(params["rules"]):
                                    n = int(mixture[key][k][index])
                                    ys = replay(
                                        tr, ["orig", a, b], ["common_icdf", x, y], n, mix_rng
                                    )
                                    signs[key][k].append((1 - ys[0]) * (ys[1] - ys[2]))
                    audit["kernels"] = {w: [v.tolist() for v in p] for w, p in tr.kernels.items()}
                    row["temperatures"][str(temp)] = audit
                f.write(json.dumps(row, allow_nan=False) + "\n")
        tmp.replace(path)
        report["tasks"][name] = dict(
            instances=len(splits[name]["heldout"]),
            seeds=list(splits[name]["heldout"]),
            records=filename,
            max_spot_error=worst if args.stage == "m1_heldout" else None,
            elapsed_seconds=time.monotonic() - started,
        )
        if args.stage == "m1_heldout":
            report["tasks"][name].update(
                primary_decisions=dict(verdicts),
                heldout_sampling_check=sampling,
                primary_tier_counts=tier_counts,
                primary_finite_sample_counts=finite_counts,
            )
        if args.stage == "m2_all":
            pooled = {}
            for key, vectors in signs.items():
                draws = [np.concatenate(v) for v in vectors]
                pooled[key] = {
                    scope: test_heldout_reversal_ci(draws, alpha=0.05 / n)
                    for scope, n in (("per_model_task", 6), ("global", 24))
                }
            report["tasks"][name].update(
                confirmatory_pooled_reversal=dict(
                    estimand="uniform held-out instance, A-B for two locked maps",
                    temperature=1.0,
                    episodes_per_witness=2000,
                    pairs=pooled,
                ),
                pointwise_instance_diagnostics=dict(
                    primary_decisions=dict(verdicts),
                    alpha=0.05,
                    note="Each interval covers two locked means for one instance, pair and temperature. No familywise guarantee across instances.",
                ),
                width_summaries={
                    str(t): {
                        w: dict(
                            failing_trace_width=failure_widths(*trace_pool[str(t), w]),
                            mean_width_reduction_by_depth=(reductions[str(t), w] / size).tolist(),
                        )
                        for w in tr.kernels
                        if w != "orig"
                    }
                    for t in temps
                },
            )
    save(
        output
        / (
            "m1_heldout_audit.json"
            if args.stage == "m1_heldout"
            else "m2_reversal_pertrace_ablations.json"
        ),
        report,
    )


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, default=MODELS[0])
    ap.add_argument("--task", choices=[*TASKS, "both"], default="both")
    ap.add_argument("--stage", choices=["dev_sizing", "m1_heldout", "m2_all"], required=True)
    ap.add_argument("--temperatures", default="0.7,1.0,1.3")
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--locked-witnesses")
    ap.add_argument("--seed", type=int, default=64131)
    ap.add_argument("--dry-run-synthetic", action="store_true")
    return ap


if __name__ == "__main__":
    run(parser().parse_args())
