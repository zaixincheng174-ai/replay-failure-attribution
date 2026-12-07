"""Generate publication-quality JMLR vector PDF figures at native 6.0-in page width (>= 9 pt typography)."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
import matplotlib.gridspec as gridspec

ROOT = Path(__file__).resolve().parents[1]
LIVE = ROOT / "results"
DIAG = json.loads((ROOT / "results/diagnostics/r1_diagnostics.json").read_text())
OUT = ROOT / "figures"
OUT.mkdir(parents=True, exist_ok=True)

# JMLR \textwidth = 6.0 in (432 pt). Design strictly within 6.0 in without bbox expansion
# so LaTeX embeds at 1:1 scale and every text span is >= 9.0 pt!
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.3,
    "axes.titlesize": 9.8,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.3,
    "xtick.labelsize": 9.0,
    "ytick.labelsize": 9.0,
    "legend.fontsize": 9.0,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.alpha": 0.25,
    "grid.linestyle": "--",
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})

C_TERM = "#94A3B8"    # slate
C_EVENT = "#60A5FA"   # light blue
C_SEQ = "#2563EB"     # deep blue
C_MASK = "#0D9488"    # teal
C_REV = "#D97706"     # warm amber
C_RED = "#DC2626"
C_DARK = "#1E293B"
C_PURP = "#7C3AED"


def load_json(model: str, fname: str) -> dict:
    return json.loads((LIVE / model / fname).read_text())


def make_fig2_five_tier():
    """Figure 2: Full-width 6.0-in 2-panel JMLR figure with aligned spines, all Tier-1 labels, clean callout."""
    m1_q = load_json("qwen", "m1_heldout_audit.json")
    m1_m = load_json("mistral", "m1_heldout_audit.json")

    benchmarks = [
        ("Qwen2.5-7B\nInv (n = 720)", m1_q["tasks"]["inventory"], 720, "qwen/inventory"),
        ("Qwen2.5-7B\nSQL (n = 480)", m1_q["tasks"]["sqlite"], 480, "qwen/sqlite"),
        ("Mistral-7B\nInv (n = 720)", m1_m["tasks"]["inventory"], 720, "mistral/inventory"),
        ("Mistral-7B\nSQL (n = 480)", m1_m["tasks"]["sqlite"], 480, "mistral/sqlite"),
    ]

    fig = plt.figure(figsize=(6.0, 6.95))
    # Explicit full-width axes with generous gap between Panel (a) x-labels and Panel (b) title+legend
    ax1 = fig.add_axes([0.115, 0.615, 0.870, 0.255])
    ax2 = fig.add_axes([0.115, 0.068, 0.870, 0.295])

    x = np.arange(len(benchmarks))
    w = 0.145
    t_term, t_ev, t_seq, t_mask, t_rev = [], [], [], [], []
    for _, _, total, key in benchmarks:
        model_name, task_name = key.split("/")
        rows = [json.loads(l) for l in (LIVE / model_name / f"m1_heldout_{task_name}.jsonl").read_text().splitlines() if l.strip()]
        c_term = c_ev = c_seq = c_mask = c_rev = 0
        for r in rows:
            for pinfo in r["temperatures"]["1.0"]["pairs"].values():
                to = pinfo["tier_orderings"]
                if to["terminal"].startswith("Certified"): c_term += 1
                if to["event"].startswith("Certified"): c_ev += 1
                if to["sequential"].startswith("Certified"): c_seq += 1
                if to["masked"].startswith("Certified"): c_mask += 1
                if pinfo["decision"] == "Certified Executable Reversal": c_rev += 1
        t_term.append(100.0 * c_term / total)
        t_ev.append(100.0 * c_ev / total)
        t_seq.append(100.0 * c_seq / total)
        t_mask.append(100.0 * c_mask / total)
        t_rev.append(100.0 * c_rev / total)

    offsets = [-0.31, -0.165, -0.02, 0.125, 0.32]
    bars = [
        (t_term, C_TERM, "#475569", "Tier 1: Terminal Fréchet", None, "t1"),
        (t_ev, C_EVENT, "#1D4ED8", "Tier 2: Event-Only", "..", None),
        (t_seq, C_SEQ, "white", "Tier 3: Seq. (No Mask)", None, None),
        (t_mask, C_MASK, "white", "Tier 4: Masked Seq.", None, "top"),
        (t_rev, C_REV, "white", "Exec. Reversal (Locked)", "//", "top"),
    ]
    for off, (vals, col, ecol, lbl, hatch, tag) in zip(offsets, bars):
        b = ax1.bar(
            x + off, vals, width=w, color=col, edgecolor=ecol, linewidth=0.8,
            label=lbl, hatch=hatch,
        )
        if tag == "top":
            for rect, v in zip(b, vals):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2, v + 1.8,
                    f"{v:.0f}%", ha="center", va="bottom", fontsize=9.0, color=C_DARK, fontweight="bold",
                )
        elif tag == "t1":
            for rect, v in zip(b, vals):
                ax1.text(
                    rect.get_x() + rect.get_width() / 2 - 0.01, v + 1.8,
                    f"{v:.0f}%", ha="center", va="bottom", fontsize=9.0, color="#475569",
                )

    for xi in x:
        ax1.axvline(xi + 0.222, ymin=0.0, ymax=0.92, color="#CBD5E1", linewidth=0.8, linestyle=":")

    ax1.set_xticks(x)
    ax1.set_xticklabels([b[0] for b in benchmarks], fontsize=9.0)
    ax1.set_ylabel("Pairs (%)", fontsize=9.3)
    ax1.set_ylim(0, 106)
    ax1.set_yticks([0, 20, 40, 60, 80, 100])
    ax1.set_title("(a) Exact-Kernel Orderings vs. Locked Reversals (temperature 1.0)", fontsize=9.6, pad=54)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        fontsize=9.0, frameon=True, framealpha=0.96, edgecolor="#E2E8F0",
        columnspacing=1.0, handletextpad=0.5,
    )

    # Panel (b): Finite-sample polytopes across N in {64, 256, 1024}
    sample_sizes = [64, 256, 1024]
    bench_styles = [
        ("Qwen SQLite", "qwen/sqlite", 480, C_MASK, "o"),
        ("Mistral SQLite", "mistral/sqlite", 480, C_SEQ, "s"),
        ("Qwen Inventory", "qwen/inventory", 720, C_REV, "^"),
        ("Mistral Inventory", "mistral/inventory", 720, "#64748B", "D"),
    ]
    for lbl, key, total, col, mk in bench_styles:
        model_name, task_name = key.split("/")
        rows = [json.loads(l) for l in (LIVE / model_name / f"m1_heldout_{task_name}.jsonl").read_text().splitlines() if l.strip()]
        masked_pcts, seq_pcts = [], []
        for n_sz in sample_sizes:
            c_m = c_s = 0
            for r in rows:
                fs_tiers = r["temperatures"]["1.0"]["finite_sample"][str(n_sz)]["tiers"]
                for pinfo in fs_tiers["sequential_with_mask"]["pairs"].values():
                    if pinfo["decision"].startswith("Certified"):
                        c_m += 1
                for pinfo in fs_tiers["sequential_no_mask"]["pairs"].values():
                    if pinfo["decision"].startswith("Certified"):
                        c_s += 1
            masked_pcts.append(100.0 * c_m / total)
            seq_pcts.append(100.0 * c_s / total)
        x_n = np.arange(len(sample_sizes))
        ax2.plot(x_n, masked_pcts, f"{mk}-", color=col, linewidth=2.0, markersize=6.0, label=f"{lbl} (Masked)")
        if max(seq_pcts) > 0:
            ax2.plot(x_n, seq_pcts, f"{mk}--", color=col, linewidth=1.3, markersize=4.8, alpha=0.72, label=f"{lbl} (No Mask)")
        if masked_pcts[2] > 0:
            ax2.text(2.05, masked_pcts[2], f"{masked_pcts[2]:.1f}%", va="center", ha="left", fontsize=9.0, color=col, fontweight="bold")

    # Point arrow directly onto Mistral Inventory's flat 0.0% line at x=0.50 (midway N=64..256) from open upper-left space!
    ax2.annotate(
        "Mistral Inv: 0.0% at all N",
        xy=(0.50, 0.0), xytext=(0.48, 25.0),
        ha="center", va="center", fontsize=9.0, color="#475569",
        bbox=dict(boxstyle="round,pad=0.22", facecolor="white", edgecolor="#CBD5E1", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color="#64748B", lw=1.1),
    )

    ax2.set_xticks([0, 1, 2])
    ax2.set_xticklabels(["N = 64", "N = 256", "N = 1024"], fontsize=9.1)
    ax2.set_xlim(-0.10, 2.38)
    # Use clean non-ligature spacing via explicit label string
    ax2.set_ylabel("Certi\u200bfied Orderings (%)", fontsize=9.3)
    ax2.set_ylim(-2.5, 52)
    ax2.set_yticks([0, 10, 20, 30, 40, 50])
    ax2.set_title("(b) Finite-Sample Polytopes ($N \\in \\{64, 256, 1024\\}$)", fontsize=9.6, pad=70)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        fontsize=9.0, frameon=True, framealpha=0.96, edgecolor="#E2E8F0",
        columnspacing=0.8, handlelength=1.6,
    )

    fig.savefig(OUT / "fig_five_tier_progression.pdf")
    fig.savefig(OUT / "fig_five_tier_progression.png", dpi=240)
    plt.close(fig)


def make_fig3_pooled_reversals():
    """Figure 3: Exact 6.0-in width JMLR figure — full-width bottom panels, full repair names, legend outside grid, white-boxed annotations."""
    m2_q = load_json("qwen", "m2_reversal_pertrace_ablations.json")
    m2_m = load_json("mistral", "m2_reversal_pertrace_ablations.json")

    entries = []
    for model_lbl, m2 in [("Q", m2_q), ("M", m2_m)]:
        for task_lbl, task_key in [("Inv", "inventory"), ("SQL", "sqlite")]:
            pairs = m2["tasks"][task_key]["confirmatory_pooled_reversal"]["pairs"]
            for pair_name, pinfo in pairs.items():
                g = pinfo["global"]
                tc = g["trinomial_counts"]
                d1 = (tc[0][2] - tc[0][0]) / sum(tc[0])
                d2 = (tc[1][2] - tc[1][0]) / sum(tc[1])
                ci1 = g["fixed_witness_ci"][0]
                ci2 = g["fixed_witness_ci"][1]
                rev = (g["decision"] == "Certified Executable Reversal")
                entries.append({
                    "raw": f"{model_lbl}-{task_lbl}: {pair_name}",
                    "d1": d1, "ci1": ci1,
                    "d2": d2, "ci2": ci2,
                    "rev": rev,
                })

    fig = plt.figure(figsize=(6.0, 6.85))
    # Panel (a) occupies top 58% with breathing room above Panels (b) & (c)
    ax1 = fig.add_axes([0.425, 0.388, 0.560, 0.520])
    ax2 = fig.add_axes([0.145, 0.068, 0.375, 0.205])
    ax3 = fig.add_axes([0.625, 0.068, 0.360, 0.205])

    # Panel (a): All 24 pooled pairs with full repair names, legend cleanly ABOVE plot
    y = np.arange(len(entries))[::-1]
    ax1.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--", zorder=1)
    for yi, e in zip(y, entries):
        if e["rev"]:
            ax1.axhspan(yi - 0.45, yi + 0.45, color="#FEF3C7", alpha=0.80, zorder=0)
        ax1.errorbar(e["d1"], yi + 0.16, xerr=[[e["d1"] - e["ci1"][0]], [e["ci1"][1] - e["d1"]]],
                     fmt="o", markersize=3.6, color=C_MASK, ecolor=C_MASK, elinewidth=1.2, capsize=1.8, zorder=3)
        ax1.errorbar(e["d2"], yi - 0.16, xerr=[[e["d2"] - e["ci2"][0]], [e["ci2"][1] - e["d2"]]],
                     fmt="s", markersize=3.4, color=C_REV, ecolor=C_REV, elinewidth=1.2, capsize=1.8, zorder=3)

    ax1.set_yticks(y)
    ax1.set_yticklabels([e["raw"] for e in entries], fontsize=9.0)
    ax1.set_xticks([-0.2, -0.1, 0.0, 0.1, 0.2, 0.3])
    ax1.set_xticklabels(["-0.2", "-0.1", "0.0", "0.1", "0.2", "0.3"], fontsize=9.0)
    ax1.set_xlabel("Pooled Signed Contrast (Global 95% CP CI)", fontsize=9.1)
    ax1.set_title("(a) Pooled Held-Out Reversal Audit (All 24 Pairs)", fontsize=9.6, pad=30, x=0.36)
    h1 = Line2D([0], [0], marker="o", color=C_MASK, markersize=5.2, linewidth=1.4, label="Witness 1")
    h2 = Line2D([0], [0], marker="s", color=C_REV, markersize=5.0, linewidth=1.4, label="Witness 2")
    h3 = mpatches.Patch(facecolor="#FEF3C7", edgecolor="#D97706", linewidth=0.6, label="Certified (2/24)")
    ax1.legend(
        handles=[h1, h2, h3], loc="lower center", bbox_to_anchor=(0.36, 1.01), ncol=3,
        fontsize=9.0, frameon=True, framealpha=0.96, edgecolor="#E2E8F0",
        columnspacing=0.9, handletextpad=0.4,
    )
    ax1.set_xlim(-0.20, 0.38)
    ax1.set_ylim(-0.7, 23.7)

    # Panel (b): Two Reversals & (L3) on full left half
    q_e = [e for e in entries if e["raw"] == "Q-Inv: verify_fix/route_alt"][0]
    m_e = [e for e in entries if e["raw"] == "M-Inv: verify_fix/joint_fix"][0]
    l3_bound = DIAG["mistral_cross_repair_prompt_invariance"]["pooled_upper_bound_abs_RA_minus_RB"]
    l3_sharp = DIAG["mistral_cross_repair_prompt_invariance"]["sharp_pooled_L3_range_A_minus_B"]

    ax2.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--", zorder=1)
    ax2.errorbar(q_e["d1"], 2.18, xerr=[[q_e["d1"] - q_e["ci1"][0]], [q_e["ci1"][1] - q_e["d1"]]],
                 fmt="o", ms=4.8, color=C_MASK, elinewidth=1.5, capsize=2.8)
    ax2.errorbar(q_e["d2"], 1.82, xerr=[[q_e["d2"] - q_e["ci2"][0]], [q_e["ci2"][1] - q_e["d2"]]],
                 fmt="s", ms=4.8, color=C_REV, elinewidth=1.5, capsize=2.8)
    ax2.errorbar(m_e["d1"], 1.18, xerr=[[m_e["d1"] - m_e["ci1"][0]], [m_e["ci1"][1] - m_e["d1"]]],
                 fmt="o", ms=4.8, color=C_MASK, elinewidth=1.5, capsize=2.8)
    ax2.errorbar(m_e["d2"], 0.82, xerr=[[m_e["d2"] - m_e["ci2"][0]], [m_e["ci2"][1] - m_e["d2"]]],
                 fmt="s", ms=4.8, color=C_REV, elinewidth=1.5, capsize=2.8)
    ax2.barh(0.15, 2 * l3_bound, left=-l3_bound, height=0.28, color="#BFDBFE", edgecolor=C_SEQ, linewidth=1.0)
    ax2.plot(l3_sharp, [0.15, 0.15], color=C_RED, linewidth=2.6, solid_capstyle="butt")

    ax2.set_yticks([2.0, 1.0, 0.15])
    ax2.set_yticklabels(["Qwen\n(Def. 5=L3)", "Mistral\n(Def. 5)", "Mistral\n(with L3)"], fontsize=9.0)
    ax2.set_xticks([-0.08, 0.0, 0.08])
    ax2.set_xticklabels(["-0.08", "0.00", "0.08"], fontsize=9.0)
    ax2.set_xlim(-0.095, 0.105)
    ax2.set_ylim(-0.35, 2.55)
    ax2.set_xlabel("Pooled contrast (A - B)", fontsize=9.1)
    ax2.set_title("(b) Two Reversals & (L3)", fontsize=9.6, pad=8)

    # Panel (c): Magnified near-zero view of Mistral (L3) — opaque white text boxes so dashed zero line never cuts text!
    ax3.axvline(0.0, color="#334155", linewidth=1.0, linestyle="--", zorder=1)
    ax3.barh(1.05, 2 * l3_bound, left=-l3_bound, height=0.32, color="#BFDBFE", edgecolor=C_SEQ, linewidth=1.2, zorder=2)
    ax3.barh(0.28, l3_sharp[1] - l3_sharp[0], left=l3_sharp[0], height=0.32, color=C_RED, edgecolor="#991B1B", linewidth=1.0, zorder=4)
    mid_sharp = 0.5 * (l3_sharp[0] + l3_sharp[1])
    ax3.text(
        0.0, 1.38, f"Prop. 2: ±{l3_bound:.4f}",
        ha="center", va="bottom", fontsize=9.0, color=C_SEQ, fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none", alpha=0.95),
    )
    ax3.annotate(
        f"[{l3_sharp[0]:.4f}, {l3_sharp[1]:.4f}]\n(favors joint_fix)",
        xy=(mid_sharp, 0.10), xytext=(0.00015, -0.34),
        ha="center", va="top", fontsize=9.0, color=C_RED, fontweight="bold", zorder=6,
        bbox=dict(boxstyle="round,pad=0.20", facecolor="white", edgecolor="none", alpha=0.95),
        arrowprops=dict(arrowstyle="->", color=C_RED, lw=1.1, zorder=5),
    )
    ax3.set_yticks([1.05, 0.28])
    ax3.set_yticklabels(["Prop. 2", "Sharp\n(L3)"], fontsize=9.0)
    ax3.set_xlim(-0.0033, 0.0033)
    ax3.set_xticks([-0.003, 0.0, 0.003])
    ax3.set_xticklabels(["-0.003", "0.000", "0.003"], fontsize=9.0)
    ax3.set_ylim(-1.12, 1.82)
    ax3.set_xlabel("Mistral contrast (zoom)", fontsize=9.1)
    ax3.set_title("(c) Mistral (L3) Zoom", fontsize=9.6, pad=8)

    fig.savefig(OUT / "fig_pooled_reversals_and_L3.pdf")
    fig.savefig(OUT / "fig_pooled_reversals_and_L3.png", dpi=240)
    plt.close(fig)


def make_fig4_diagnostics():
    """Figure 4: Full-width 6.0-in 3-panel JMLR figure — aligned right spines, full-width (b)&(c), legends above all panels, zero label collisions."""
    m2_q = load_json("qwen", "m2_reversal_pertrace_ablations.json")
    m2_m = load_json("mistral", "m2_reversal_pertrace_ablations.json")

    fig = plt.figure(figsize=(6.0, 7.25))
    # Generous vertical separation between all 3 stacked panels + aligned right spines at 0.985
    ax1 = fig.add_axes([0.340, 0.755, 0.645, 0.168])
    ax2 = fig.add_axes([0.125, 0.408, 0.860, 0.162])
    ax3 = fig.add_axes([0.125, 0.062, 0.860, 0.162])

    # Panel (a): Per-trace median vs mean vs P90 width — legend cleanly ABOVE plot
    pt_rows = []
    for m_lbl, m2 in [("Qwen", m2_q), ("Mistral", m2_m)]:
        for t_lbl, t_key in [("Inv", "inventory"), ("SQL", "sqlite")]:
            ws = m2["tasks"][t_key]["width_summaries"]["1.0"]
            for rep, info in ws.items():
                stats = info["failing_trace_width"]
                if stats["mean"] >= 0.03:
                    pt_rows.append((f"{m_lbl} {t_lbl} · {rep}", stats["median"], stats["mean"], stats["p90"]))
    pt_rows.sort(key=lambda r: r[3], reverse=True)
    pt_rows = pt_rows[:7]
    y1 = np.arange(len(pt_rows))[::-1]
    ax1.barh(y1 + 0.25, [r[3] for r in pt_rows], height=0.25, color=C_REV, label="90th percentile")
    ax1.barh(y1, [r[2] for r in pt_rows], height=0.25, color=C_SEQ, label="Mean width")
    ax1.barh(y1 - 0.25, [r[1] for r in pt_rows], height=0.25, color=C_MASK, label="Median width")
    ax1.set_yticks(y1)
    ax1.set_yticklabels([r[0] for r in pt_rows], fontsize=9.0)
    ax1.set_xlabel("Per-Trace Rescue Width (upper minus lower bound)", fontsize=9.1)
    ax1.set_title("(a) Event-Logged Per-Trace Rescue Widths", fontsize=9.6, pad=28, x=0.38)
    ax1.legend(
        loc="lower center", bbox_to_anchor=(0.38, 1.02), ncol=3,
        fontsize=9.0, frameon=True, framealpha=0.96, edgecolor="#E2E8F0",
        columnspacing=0.9, handletextpad=0.4,
    )

    # Panel (b): Active Randomness Externalization — full width, legend cleanly ABOVE axes
    ext_series = [
        ("Qwen Inv · route_alt", m2_q["tasks"]["inventory"]["width_summaries"]["1.0"]["route_alt"], C_SEQ, "o-"),
        ("Qwen Inv · joint_fix", m2_q["tasks"]["inventory"]["width_summaries"]["1.0"]["joint_fix"], C_MASK, "s-"),
        ("Mistral Inv · joint_fix", m2_m["tasks"]["inventory"]["width_summaries"]["1.0"]["joint_fix"], C_REV, "^--"),
        ("Qwen SQL · schema_first", m2_q["tasks"]["sqlite"]["width_summaries"]["1.0"]["schema_first"], C_RED, "D-"),
        ("Qwen SQL · query_refiner", m2_q["tasks"]["sqlite"]["width_summaries"]["1.0"]["query_refiner"], C_PURP, "v--"),
        ("Mistral SQL · full_repair", m2_m["tasks"]["sqlite"]["width_summaries"]["1.0"]["full_repair"], "#0F766E", "P--"),
    ]
    for lbl, info, col, fmt in ext_series:
        reds = [max(0.0, float(v)) for v in info["mean_width_reduction_by_depth"]]
        depths = np.arange(len(reds))
        ax2.plot(depths, reds, fmt, color=col, linewidth=1.8, markersize=5.5, label=lbl)
    ax2.set_xticks([0, 1, 2, 3])
    ax2.set_xlabel("Externalized Prefix Depth (steps)", fontsize=9.1)
    ax2.set_ylabel("Mean Width\nReduction", fontsize=9.1)
    ax2.set_ylim(-0.003, 0.072)
    ax2.set_yticks([0.00, 0.02, 0.04, 0.06])
    ax2.set_title("(b) Active Randomness Externalization", fontsize=9.6, pad=50)
    ax2.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        fontsize=9.0, frameon=True, framealpha=0.96, edgecolor="#E2E8F0",
        columnspacing=1.0, handlelength=1.8,
    )

    # Panel (c): Temperature sensitivity — full width, distinct markers & linestyles, NO colliding end-labels!
    temps = [0.7, 1.0, 1.3]
    for lbl, m_key, t_key, denom, col, ls, mk in [
        ("Qwen Inv (Order)", "qwen", "inventory", 720, C_MASK, "-", "o"),
        ("Qwen SQL (Order)", "qwen", "sqlite", 480, C_SEQ, "-", "^"),
        ("Mistral SQL (Order)", "mistral", "sqlite", 480, C_PURP, "-", "D"),
        ("Qwen Inv (Reversal)", "qwen", "inventory", 720, C_MASK, "--", "s"),
        ("Qwen SQL (Reversal)", "qwen", "sqlite", 480, C_SEQ, "--", "v"),
        ("Mistral SQL (Reversal)", "mistral", "sqlite", 480, C_PURP, "--", "P"),
    ]:
        rows = [json.loads(l) for l in (LIVE / m_key / f"m1_heldout_{t_key}.jsonl").read_text().splitlines() if l.strip()]
        vals = []
        for t in temps:
            c = 0
            for r in rows:
                for pinfo in r["temperatures"][str(t)]["pairs"].values():
                    dec = pinfo["decision"]
                    if "(Order)" in lbl and dec.startswith("Certified Ordering"):
                        c += 1
                    elif "(Reversal)" in lbl and dec == "Certified Executable Reversal":
                        c += 1
            vals.append(100.0 * c / denom)
        ax3.plot(temps, vals, linestyle=ls, marker=mk,
                 color=col, linewidth=1.8, markersize=5.4, label=lbl)
    ax3.set_xticks(temps)
    ax3.set_xticklabels(["0.7", "1.0", "1.3"], fontsize=9.1)
    ax3.set_xlim(0.66, 1.34)
    ax3.set_xlabel("Sampling Temperature", fontsize=9.1)
    ax3.set_ylabel("Pairs (%)", fontsize=9.1)
    ax3.set_ylim(0, 102)
    ax3.set_yticks([0, 25, 50, 75, 100])
    ax3.set_title("(c) Temperature Sensitivity (temperature 0.7, 1.0, 1.3)", fontsize=9.6, pad=50)
    ax3.legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), ncol=2,
        fontsize=9.0, frameon=True, framealpha=0.96, edgecolor="#E2E8F0",
        columnspacing=1.0, handlelength=1.8,
    )

    fig.savefig(OUT / "fig_pertrace_externalization_temp.pdf")
    fig.savefig(OUT / "fig_pertrace_externalization_temp.png", dpi=240)
    plt.close(fig)


if __name__ == "__main__":
    make_fig2_five_tier()
    make_fig3_pooled_reversals()
    make_fig4_diagnostics()
    print("Generated upgraded 6.0-in JMLR Figures 2, 3, 4 in", OUT)
