"""Build tables/tabF_l3.tex from results/diagnostics/inventory_l3_exact.json (exact sharp (L3) ranges, all Inventory pairs)."""
import json
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "results/diagnostics/inventory_l3_exact.json"
OUT = Path(__file__).resolve().parents[1] / "tables" / "tabF_l3.tex"
ORDER = ["route_fix/verify_fix", "route_fix/route_alt", "route_fix/joint_fix",
         "verify_fix/route_alt", "verify_fix/joint_fix", "route_alt/joint_fix"]


def tt(s):
    return r"\texttt{" + s.replace("_", r"\_") + "}"


def num(x):
    s = f"{x:+.6f}"
    return s.replace("-", "$-$")


d = json.loads(SRC.read_text())
L = []
tot = {"rev": 0, "surv": 0, "elim": 0, "all": 0}
for model, name in (("qwen", "Qwen"), ("mistral", "Mistral")):
    sub = {"rev": 0, "surv": 0, "elim": 0, "all": 0}
    L.append(r"\multicolumn{7}{@{}l}{\emph{" + name + " Inventory}}\\\\")
    for pair in ORDER:
        r = d["by_model"][model][pair]
        assert r["n"] == 120 and r["m1_ordered"] + r["m1_rev"] + r["m1_unres"] == 120
        elim = r["l3_strict_A_of_m1_rev"] + r["l3_strict_B_of_m1_rev"]
        assert r["l3_rev_of_m1_rev"] + elim == r["m1_rev"]
        shared = "step 1" if r["shared_step1"] else ("step 2" if r["shared_step2"] else "none")
        assert not (r["shared_step1"] and r["shared_step2"]) and r["shared_step1"] in (0, 120) and r["shared_step2"] in (0, 120)
        a, b = pair.split("/")
        L.append(f"{tt(a)}/{tt(b)} & {shared} & {r['m1_rev']} & {r['l3_rev_of_m1_rev']} & {elim} & "
                 f"{r['l3_rev_all']} & [{num(r['mean_lo'])}, {num(r['mean_hi'])}] \\\\")
        for k, v in (("rev", r["m1_rev"]), ("surv", r["l3_rev_of_m1_rev"]), ("elim", elim), ("all", r["l3_rev_all"])):
            sub[k] += v
    L.append(f"All six pairs (/720) & & {sub['rev']} & {sub['surv']} & {sub['elim']} & {sub['all']} & \\\\")
    L.append(r"\midrule" if model == "qwen" else r"\midrule")
    for k in tot:
        tot[k] += sub[k]
L.append(f"Total (/1,440) & & {tot['rev']} & {tot['surv']} & {tot['elim']} & {tot['all']} & \\\\")
T = d["totals"]
assert (tot["rev"], tot["surv"], tot["elim"], tot["all"]) == (T["m1_locked_reversals"], T["l3_surviving_of_m1_reversals"],
                                                             T["l3_eliminated_strict_ordered_of_m1_reversals"], T["l3_reversals_across_all_1440"])
assert (tot["rev"], tot["surv"], tot["elim"], tot["all"]) == (680, 583, 97, 616)
OUT.write_text("\n".join(L) + "\n")
print(OUT, tot)
