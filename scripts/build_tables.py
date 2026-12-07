"""Build LaTeX table bodies for the JMLR manuscript directly from the archived raw records.

Every number printed in tables/*.tex is recomputed here from the raw JSON/JSONL files
(or, for summary statistics aggregated from those files,
read from logs/report_tables.json and cross-checked where a raw recomputation exists).
A machine-readable cross-check record is written to tables/table_check.json.
"""
import json, os, re, sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LG = os.path.join(ROOT, "results")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tables")
MODELS = [("qwen", "Qwen"), ("mistral", "Mistral")]
TASKS = [("inventory", "Inventory"), ("sqlite", "SQLite")]
check = {"mismatches": []}

def tt(s):
    return r"\texttt{" + s.replace("_", r"\_") + "}"

def pair_tex(p):
    a, b = p.split("/")
    return tt(a) + "/" + tt(b)

def md_table(key):
    s = json.load(open(LG + "/logs/report_tables.json"))[key]
    rows = [l for l in s.strip().splitlines()[2:]]
    return [[c.strip() for c in r.strip("|").split("|")] for r in rows]

def fmt_signed(x, d=4):
    s = f"{x:+.{d}f}"
    if float(s) == 0:
        return f"{0:.{d}f}"
    return s.replace("-", "$-$") if s.startswith("-") else s

def mm(x):
    return f"${x}$"

# ---------- M1: tiers, decisions, contrasts ----------
m1 = {}
for m, _ in MODELS:
    for t, _ in TASKS:
        recs = [json.loads(l) for l in open(f"{LG}/{m}/m1_heldout_{t}.jsonl")]
        m1[m, t] = recs

tier_rows, pair_rows = [], []
tot = Counter()
both_big = {}
for m, M in MODELS:
    for t, T in TASKS:
        c = Counter(); per_pair = defaultdict(Counter); big = 0
        for r in m1[m, t]:
            for p, v in r["temperatures"]["1.0"]["pairs"].items():
                c["pairs"] += 1
                for tier in ("terminal", "event", "sequential", "masked"):
                    if v["tier_orderings"][tier] != "Unresolved":
                        c[tier] += 1
                d = v["decision"]
                if d.startswith("Certified Ordering"):
                    c["order"] += 1
                    per_pair[p]["A>B" if "A>B" in d else "B>A"] += 1
                elif d == "Certified Executable Reversal":
                    c["rev"] += 1; per_pair[p]["rev"] += 1
                    if all(abs(x) >= 1e-3 for x in v["locked_A_minus_B"]):
                        big += 1
                else:
                    c["unres"] += 1; per_pair[p]["unres"] += 1
        assert c["masked"] == c["order"], (m, t)
        both_big[f"{m}/{t}"] = big
        tot.update(c); tot["big"] += big
        tier_rows.append((M, T, c))
        for p, pc in per_pair.items():
            pair_rows.append((M, T, p, pc))
check["exact_tiers"] = {f"{M}/{T}": dict(c) for M, T, c in tier_rows}
check["both_abs_contrasts_ge_0.001"] = both_big
check["totals"] = dict(tot)

# cross-check with report_tables 'exact'
for row, (M, T, c) in zip(md_table("exact"), tier_rows):
    got = [c["pairs"], c["terminal"], c["event"], c["sequential"], c["masked"], c["rev"], c["unres"]]
    exp = [int(x) for x in row[2:9]]
    if got != exp:
        check["mismatches"].append(("exact", M, T, got, exp))

r1d = json.load(open(os.path.join(LG, "diagnostics", "r1_diagnostics.json")))
aug = r1d["augmented_exact_decisions"]["by_model_task"]

# finite-sample counts from raw JSONL, cross-checked with report_tables 'finite'
fin = {}
for m, M in MODELS:
    for t, T in TASKS:
        for N in ("64", "256", "1024"):
            c = Counter()
            for r in m1[m, t]:
                tiers = r["temperatures"]["1.0"]["finite_sample"][N]["tiers"]
                for tier, band in tiers.items():
                    for p, v in band["pairs"].items():
                        if v["decision"] != "Unresolved":
                            c[tier] += 1
            fin[M, T, N] = c
fin_tiers = sorted({k for c in fin.values() for k in c} | {"terminal_frechet"})
check["finite_tier_keys"] = fin_tiers
fin_rows = md_table("finite")
for row in fin_rows:
    M = dict(qwen="Qwen", mistral="Mistral")[row[0]]; T = dict(inventory="Inventory", sqlite="SQLite")[row[1]]
    check.setdefault("finite", {})[f"{M}/{T}/{row[2]}"] = {"report": row[3:7], "raw": dict(fin[M, T, row[2]])}

# ---------- Table 2 ----------
L = []
for M, T, c in tier_rows:
    a = aug[f"{M.lower()}/{T.lower()}"]
    f = {N: [r for r in fin_rows if r[0] == M.lower() and r[1] == T.lower() and r[2] == N][0][3:7] for N in ("64", "256", "1024")}
    fs = " & ".join("/".join(f[N]) for N in ("64", "256", "1024"))
    L.append(f"{M} & {T} & {c['pairs']} & {c['terminal']} & {c['event']} & {c['sequential']} & {c['masked']} & {c['rev']}/{a['augmented_reversal']} & {c['unres']}/{a['augmented_unresolved']} & {both_big[M.lower()+'/'+T.lower()]} \\\\")
L.append(r"\midrule")
L.append(f"Total & & {tot['pairs']:,} & {tot['terminal']} & {tot['event']} & {tot['sequential']} & {tot['masked']:,} & {tot['rev']}/{r1d['augmented_exact_decisions']['totals']['augmented_reversal']} & {tot['unres']}/{r1d['augmented_exact_decisions']['totals']['augmented_unresolved']} & {tot['big']} \\\\")
open(f"{OUT}/tab2_exact.tex", "w").write("\n".join(L) + "\n")
L = []
for M, T, c in tier_rows:
    f = {N: [r for r in fin_rows if r[0] == M.lower() and r[1] == T.lower() and r[2] == N][0][3:7] for N in ("64", "256", "1024")}
    L.append(f"{M} & {T} & 720 & " if T == "Inventory" else f"{M} & {T} & 480 & ")
    L[-1] = L[-1].replace(" & 720 & ", f" & {c['pairs']} & ").replace(" & 480 & ", f" & {c['pairs']} & ")
    L[-1] += " & ".join("/".join(f[N][k] for N in ("64", "256", "1024")) for k in range(4)) + r" & & & \\"
open(f"{OUT}/tab2_finite.tex", "w").write("\n".join(L) + "\n")

# ---------- Table 3 ----------
L = []
prev = None
for row in md_table("repairs"):
    M = dict(qwen="Qwen", mistral="Mistral")[row[0]]; T = dict(inventory="Inventory", sqlite="SQLite")[row[1]]
    if prev and prev != (M, T):
        L.append(r"\addlinespace")
    prev = (M, T)
    vals = [v.replace("-0.0000", "0.0000") for v in row[3:]]
    vals = [v.replace("-", "$-$") for v in vals]
    # The always-first baseline is constant per task; it is reported in the caption instead.
    assert vals[-1] == {"Inventory": "0.4958", "SQLite": "0.2500"}[T], (T, vals[-1])
    vals = vals[:-1]
    L.append(f"{M} & {T} & {tt(row[2])} & " + " & ".join(vals) + r" \\")
open(f"{OUT}/tab3_repairs.tex", "w").write("\n".join(L) + "\n")

# ---------- M2 pooled ----------
pooled = []
for m, M in MODELS:
    d = json.load(open(f"{LG}/{m}/m2_reversal_pertrace_ablations.json"))
    for t, T in TASKS:
        for p, v in d["tasks"][t]["confirmatory_pooled_reversal"]["pairs"].items():
            g = v["global"]; l6 = v["per_model_task"]
            D = [(n[2] - n[0]) / sum(n) for n in g["trinomial_counts"]]
            pooled.append(dict(M=M, T=T, p=p, D=D, cp=g["fixed_witness_ci"], hf=g["hoeffding_ci"],
                               dec24=g["decision"], dec6=l6["decision"], hrev=g["hoeffding_reversal"],
                               alpha=g["alpha"], n=[sum(n) for n in g["trinomial_counts"]]))
check["pooled_cp_certified_24"] = sum(x["dec24"] == "Certified Executable Reversal" for x in pooled)
check["pooled_cp_certified_6"] = sum(x["dec6"] == "Certified Executable Reversal" for x in pooled)
check["pooled_hoeffding_certified_24"] = sum(bool(x["hrev"]) for x in pooled)
check["pooled_sqlite_certified_24"] = sum(x["dec24"] == "Certified Executable Reversal" for x in pooled if x["T"] == "SQLite")
check["pooled_alpha"] = sorted({x["alpha"] for x in pooled})
check["episodes"] = sorted({n for x in pooled for n in x["n"]})
for row, x in zip(md_table("pooled"), pooled):
    if f"{x['D'][0]:+.4f}" != row[3] or f"{x['D'][1]:+.4f}" != row[4]:
        check["mismatches"].append(("pooled", x["M"], x["T"], x["p"]))

def ci(c, d=4):
    return "[" + fmt_signed(c[0], d) + ", " + fmt_signed(c[1], d) + "]"

L = []; prev = None
hw = set()
for x in pooled:
    if prev != (x["M"], x["T"]):
        if prev:
            L.append(r"\midrule")
        L.append(r"\multicolumn{6}{@{}l}{\emph{" + f"{x['M']} {x['T']}" + r"}}\\")
    prev = (x["M"], x["T"])
    for j in (0, 1):
        hw.add(round((x["hf"][j][1] - x["hf"][j][0]) / 2, 4))
        assert abs((x["hf"][j][1] + x["hf"][j][0]) / 2 - x["D"][j]) < 1e-9
    d6 = x['dec6'].startswith('Certified Exec'); d24 = x['dec24'].startswith('Certified Exec')
    assert d6 == d24
    L.append(f"{pair_tex(x['p'])} & {fmt_signed(x['D'][0])} & {ci(x['cp'][0])} & {fmt_signed(x['D'][1])} & {ci(x['cp'][1])} & {'yes' if d24 else 'no'} \\\\")
check["pooled_hoeffding_halfwidths"] = sorted(hw)
open(f"{OUT}/tabF_pooled.tex", "w").write("\n".join(L) + "\n")

# main-text Table 4: two certified pairs
L = []
for x in pooled:
    if x["dec24"].startswith("Certified Exec"):
        L.append(f"{x['M']} & {x['T']} & {pair_tex(x['p'])} & {fmt_signed(x['D'][0])} & {ci(x['cp'][0])} & {fmt_signed(x['D'][1])} & {ci(x['cp'][1])} \\\\")
open(f"{OUT}/tab4_certified.tex", "w").write("\n".join(L) + "\n")
check["certified_pairs"] = [dict(M=x["M"], T=x["T"], p=x["p"], D=x["D"], cp=x["cp"]) for x in pooled if x["dec24"].startswith("Certified Exec")]

def sci(x):
    m, e = f"{x:.2e}".split("e")
    return f"${m}{{\\times}}10^{{{int(e)}}}$"

# witness summary (Table 4 lower block)
L = []
for row in md_table("witness"):
    M = dict(qwen="Qwen", mistral="Mistral")[row[0]]; T = dict(inventory="Inventory", sqlite="SQLite")[row[1]]
    k = sum(1 for x in pooled if x["M"] == M and x["T"] == T and x["hrev"])
    L.append(f"{M} & {T} & {row[2]} & {row[3]} & {row[4]} & {row[5]}/6 & {row[6]}/6 & {k}/6 \\\\")
open(f"{OUT}/tab4_witness.tex", "w").write("\n".join(L) + "\n")

# ---------- Appendix F: per-pair outcomes ----------
gpr = md_table  # noqa
L = []; prev = None
for M, T, p, pc in pair_rows:
    if prev and prev != (M, T):
        L.append(r"\addlinespace")
    prev = (M, T)
    L.append(f"{M} & {T} & {pair_tex(p)} & {pc['A>B']} & {pc['B>A']} & {pc['rev']} & {pc['unres']} & {sum(pc.values())} \\\\")
open(f"{OUT}/tabF_outcomes.tex", "w").write("\n".join(L) + "\n")
check["per_pair_outcomes"] = {f"{M}/{T}/{p}": dict(pc) for M, T, p, pc in pair_rows}

# ---------- Appendix F: development sampling checks ----------
L = []; mx = 0; npass = 0; nchk = 0; lims = set()
for m, M in MODELS:
    d = json.load(open(f"{LG}/{m}/m0_dev_sizing.json"))
    for t, T in TASKS:
        rows = d["tasks"][t]["sampling_check"]
        if L:
            L.append(r"\midrule")
        L.append(r"\multicolumn{10}{@{}l}{\emph{" + f"{M} {T}, seed {rows[0]['seed']}" + r"}}\\")
        for s in rows:
            assert s["seed"] == rows[0]["seed"]
            nchk += 1; npass += bool(s["passed"]); mx = max(mx, s["max_deviation"]); lims.add(round(s["simultaneous_limit"], 4))
            exp = [f"{e:.3f}" for e in s["expected"]] + ["--"] * (3 - len(s["expected"]))
            cnt = [str(c) for c in s["counts"]] + ["--"] * (3 - len(s["counts"]))
            L.append(f"{s['step']} & {s['temperature']:.1f} & " + " & ".join(exp) + " & " + " & ".join(cnt) + f" & {s['max_deviation']:.4f} & {s['p_value']:.3f} \\\\")
check["dev_check_limits"] = sorted(lims)
open(f"{OUT}/tabF_dev.tex", "w").write("\n".join(L) + "\n")
check["dev_checks"] = dict(n=nchk, passed=npass, max_dev=mx)

# ---------- Table 5 pieces ----------
L = []; prev = None
for row in md_table("widths"):
    M = dict(qwen="Qwen", mistral="Mistral")[row[0]]; T = dict(inventory="Inventory", sqlite="SQLite")[row[1]]
    if prev and prev != (M, T):
        L.append(r"\addlinespace")
    prev = (M, T)
    red = [v.replace("-0.0000", "0.0000") for v in row[7].split(", ")]
    assert red[0] == "0.0000" and len(red) in (3, 4)
    red = red[1:] + ["--"] * (4 - len(red))
    L.append(f"{M} & {T} & {tt(row[2])} & {row[3]} & {row[4]} & {row[5]} & {row[6]} & " + " & ".join(red) + " \\\\")
open(f"{OUT}/tab5_widths.tex", "w").write("\n".join(L) + "\n")
check["widths_negative_reductions_rounded_to_zero"] = [r[:3] for r in md_table("widths") if "-0.0000" in r[7]]

L = []
rb = json.load(open(LG + "/logs/kernel_readback.json"))
gs = r1d["action_vs_token_gumbel_sensitivity"]
sens = md_table("sensitivity")
for row in sens:
    m, t = row[0], row[1]
    M = dict(qwen="Qwen", mistral="Mistral")[m]; T = dict(inventory="Inventory", sqlite="SQLite")[t]
    g = gs[f"{m}/{t}"]; k = rb[f"{m}/{t}"]
    L.append(f"{M} & {T} & {row[3]} & {row[4]} & {row[6]} & {g['strict_sign_reversals']} & {g['tie_to_signed_changes']} & {sci(g['max_abs_contrast_diff'])} & {k['decision_changes']}/{k['compared']} & {sci(k['max_pooled_mean_change'])} \\\\")
open(f"{OUT}/tab5_diag.tex", "w").write("\n".join(L) + "\n")
check["readback_total_changes"] = sum(v["decision_changes"] for v in rb.values() if isinstance(v, dict) and "decision_changes" in v)
check["readback_max_pooled_change"] = max(v["max_pooled_mean_change"] for v in rb.values() if isinstance(v, dict) and "max_pooled_mean_change" in v)
check["gumbel_max_diff"] = max(v["max_abs_contrast_diff"] for v in gs.values())

json.dump(check, open(f"{OUT}/table_check.json", "w"), indent=1, default=str)
print(json.dumps({k: check[k] for k in check if k not in ("per_pair_outcomes", "finite")}, indent=1, default=str))
