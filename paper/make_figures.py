"""Generate the paper's Section V figures and tables from paper_eval output.

Representative condition: the RIS hardware amplitude curve is UNKNOWN to
every optimizer (the literature-default unit-modulus assumption). The
learned policy sees the hardware only through training reward; the
refiner and the baselines plan with a flat curve. Realized rates always
use the true curve. The curve-CALIBRATED column (curve parameters given to
map, refiner, and baselines) is the secondary condition.

Reads results/section_v_data/<cell>__<scenario>.json (written by
paper_eval.py; pass --data results/reproduced for your own run), then:
  fig2_robustness.pdf        2x3 CSI / jitter / joint sweeps, curve unknown
  fig3_latency.pdf           QoS and sum vs online latency (log x), curve unknown
  fig4_ris_size.pdf          QoS / sum / latency vs N (K = M = 4), curve unknown
  fig5_user_load.pdf         QoS / sum / latency vs K (M = 8, N = 64), curve unknown
  *_calibrated.pdf           the same four figures with the curve calibrated
  table3_ablation.tex        ablation at the representative point, curve unknown
  table4_curve_columns.tex   curve unknown vs calibrated, all methods
Proposed-method statistics: mean and 95% CI across independently trained
seeds (t-distribution). Baselines are policy-independent (single value).

Styling follows the IEEE Transactions / IoT-J idiom: Times text with STIX
math, full black axes frame, inward ticks on all four sides, dashed grid,
boxed legend, series told apart by line style and marker (not colour alone),
and (a)/(b)/... panel letters under each subplot.
"""
from __future__ import annotations

import argparse
import json
import pathlib

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import AutoMinorLocator  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
DATA = HERE.parent / "results" / "section_v_data"
OUT = HERE.parent / "results" / "figures_rebuilt"
REP = "rho95_jit5"
MAIN, ALT = "_blind", ""          # representative column, secondary column
COLNAME = {"_blind": "curve unknown", "": "curve calibrated"}
CSI = ["nominal", "rho99", "rho98", "rho95", "rho90"]
JIT = ["nominal", "jit1", "jit3", "jit5", "jit10"]
JOINT = ["nominal", "rho98_jit3", "rho95_jit3", "rho95_jit5", "rho90_jit10"]
CSI_LABELS = ["1", "0.99", "0.98", "0.95", "0.90"]
JIT_X = [0, 1, 3, 5, 10]
JOINT_LABELS = ["1\n0°", "0.98\n3°", "0.95\n3°", "0.95\n5°", "0.90\n10°"]
N_CELLS = ["N16", "N36", "N64", "N100", "N144", "N196", "N256"]
N_VALS = [16, 36, 64, 100, 144, 196, 256]
K_CELLS = ["K2M8N64", "K4M8N64", "K6M8N64", "K8M8N64"]
K_VALS = [2, 4, 6, 8]

# Series styles: colour + line style + marker so identity survives grayscale.
SERIES = {
    "proposed": dict(label="Proposed (TD3 + refinement)", color="#0072BD",
                     ls="-", marker="o"),
    "saa": dict(label="Robust SAA optimizer", color="#D95319", ls="--", marker="s"),
    "classical": dict(label="Classical QoS optimizer", color="#000000", ls="-.",
                      marker="^"),
}
BKEY = {"saa": "saa_pg", "classical": "classical_qos"}
ORDER = ["proposed", "saa", "classical"]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8,
    "legend.fontsize": 7, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "axes.linewidth": 0.8, "axes.edgecolor": "black",
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "xtick.major.size": 3, "ytick.major.size": 3,
    "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.minor.width": 0.4, "ytick.minor.width": 0.4,
    "grid.color": "#b0b0b0", "grid.linestyle": "--", "grid.linewidth": 0.4,
    "lines.linewidth": 1.0, "lines.markersize": 4.5,
    "lines.markeredgewidth": 0.6,
    "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "black",
    "legend.framealpha": 1.0, "legend.handlelength": 2.4,
    "legend.borderpad": 0.4, "legend.labelspacing": 0.3,
    "legend.columnspacing": 1.2, "legend.handletextpad": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "figure.dpi": 300, "savefig.dpi": 300,
})


# -------------------------------------------------------------------- data --
def load(data_dir):
    index = {}
    for path in pathlib.Path(data_dir).glob("*.json"):
        rec = json.loads(path.read_text())
        if "cell" in rec and "scenario" in rec and "td3" in rec:  # skip study files
            index[(rec["cell"], rec["scenario"])] = rec
    return index


def seed_stats(rec, arm, family="td3", key="sum"):
    vals = np.array([m[arm][key] for m in rec[family].values() if arm in m], float)
    if vals.size == 0:
        return np.nan, 0.0, 0
    if vals.size == 1:
        return float(vals[0]), 0.0, 1
    half = stats.t.ppf(0.975, vals.size - 1) * vals.std(ddof=1) / np.sqrt(vals.size)
    return float(vals.mean()), float(half), int(vals.size)


def baseline(rec, name, key):
    return rec["baselines"].get(name, {}).get(key, np.nan) if rec.get("baselines") else np.nan


def has_col(index, cases, col, arms=("T13",), bases=("saa_pg",)):
    """True when every case has every arm (all seeds) and baseline for `col`."""
    for case in cases:
        rec = index.get(case)
        if rec is None or not rec["td3"]:
            return False
        if not all(a + col in m for a in arms for m in rec["td3"].values()):
            return False
        if not all(b + col in (rec.get("baselines") or {}) for b in bases):
            return False
    return True


# ----------------------------------------------------------------- styling --
def style_axis(ax, log_x=False, log_y=False, categorical_x=False):
    ax.grid(True, which="major", zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right", "bottom", "left"):
        ax.spines[side].set_visible(True)
    if not log_x and not categorical_x:
        ax.xaxis.set_minor_locator(AutoMinorLocator(2))
    if not log_y:
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))
    ax.tick_params(which="both", top=True, right=True, direction="in")


def panel_letter(ax, letter, dy=-0.30):
    ax.text(0.5, dy, f"({letter})", transform=ax.transAxes, ha="center", va="top",
            fontsize=8)


def plot_proposed(ax, xs, ys, hs, **kw):
    s = SERIES["proposed"]
    ax.errorbar(xs, ys, yerr=hs, color=s["color"], ls=s["ls"], marker=s["marker"],
                markerfacecolor=s["color"], markeredgecolor=s["color"],
                capsize=2.5, capthick=0.7, elinewidth=0.7, label=s["label"],
                zorder=4, **kw)


def plot_baseline(ax, name, xs, ys, **kw):
    s = SERIES[name]
    ax.plot(xs, ys, color=s["color"], ls=s["ls"], marker=s["marker"],
            markerfacecolor=s["color"], markeredgecolor=s["color"],
            label=s["label"], zorder=3, **kw)


def ordered_handles(ax):
    handles, labels = ax.get_legend_handles_labels()
    want = [SERIES[k]["label"] for k in ORDER]
    pairs = sorted(zip(handles, labels),
                   key=lambda hl: want.index(hl[1]) if hl[1] in want else 99)
    return [h for h, _ in pairs], [l for _, l in pairs]


def figure_legend(fig, ax, y=1.0):
    handles, labels = ordered_handles(ax)
    fig.legend(handles, labels, loc="upper center", ncol=len(labels),
               bbox_to_anchor=(0.5, y), borderaxespad=0.3)


def save(fig, out, stem, col):
    name = stem if col == MAIN else f"{stem}_calibrated"
    fig.savefig(out / f"{name}.pdf")
    fig.savefig(out / f"{name}.png")
    plt.close(fig)
    return name


# ----------------------------------------------------------------- figures --
def sweep_panel(ax, index, cell, scenarios, key, xlabel, ylabel, xmode, col):
    """xmode: 'csi' (categorical), 'jit' (numeric), 'joint' (categorical)."""
    categorical = xmode in ("csi", "joint")
    xs = np.arange(len(scenarios)) if categorical else np.array(JIT_X, float)
    prop, err = [], []
    for s in scenarios:
        m, h, _ = seed_stats(index[(cell, s)], "T13" + col, key=key)
        prop.append(m); err.append(h)
    plot_proposed(ax, xs, prop, err)
    for name in ("saa", "classical"):
        ys = [baseline(index[(cell, s)], BKEY[name] + col, key) for s in scenarios]
        plot_baseline(ax, name, xs, ys)
    if xmode == "csi":
        ax.set_xticks(xs); ax.set_xticklabels(CSI_LABELS)
    elif xmode == "joint":
        ax.set_xticks(xs); ax.set_xticklabels(JOINT_LABELS)
    else:
        ax.set_xticks(JIT_X)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.margins(x=0.06, y=0.12)
    style_axis(ax, categorical_x=categorical)


def fig2(index, out, col):
    fig, axes = plt.subplots(2, 3, figsize=(7.16, 4.6))
    cols = [(CSI, "CSI quality $\\rho$ ($\\sigma_j = 0^\\circ$)", "csi"),
            (JIT, "Jitter $\\sigma_j$ (deg) ($\\rho = 1$)", "jit"),
            (JOINT, "Joint impairment $(\\rho,\\ \\sigma_j)$", "joint")]
    letters = iter("abcdef")
    for j, (scen, xl, xmode) in enumerate(cols):
        sweep_panel(axes[0, j], index, "N64", scen, "qos", xl, "Joint QoS satisfaction", xmode, col)
        axes[0, j].set_ylim(-0.03, 1.05)
        axes[0, j].set_yticks(np.arange(0, 1.01, 0.2))
    for j, (scen, xl, xmode) in enumerate(cols):
        sweep_panel(axes[1, j], index, "N64", scen, "sum", xl, "Sum throughput (bps/Hz)", xmode, col)
    for row in axes:
        for ax in row:
            panel_letter(ax, next(letters), dy=-0.34)
    figure_legend(fig, axes[0, 0], y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6, w_pad=1.0)
    return save(fig, out, "fig2_robustness", col)


def fig3(index, out, col):
    rec = index[("N64", REP)]
    fig, axes = plt.subplots(1, 2, figsize=(7.16, 2.9))
    dial = [("policy", "Policy only"), ("T5" + col, "$T=5$"),
            ("T13" + col, "$T=13$"), ("T33" + col, "$T=33$")]
    for ax, key, yl, letter in ((axes[0], "qos", "Joint QoS satisfaction", "a"),
                                (axes[1], "sum", "Sum throughput (bps/Hz)", "b")):
        xs, ys, hs = [], [], []
        for arm, _ in dial:
            m, h, _ = seed_stats(rec, arm, key=key)
            lat, _, _ = seed_stats(rec, arm, key="lat_ms")
            xs.append(lat); ys.append(m); hs.append(h)
        plot_proposed(ax, xs, ys, hs)
        offsets = {0: (6, 4, "left"), 1: (6, -10, "left"), 2: (-5, 7, "right"), 3: (6, 4, "left")}
        for i, ((arm, name), x_, y_) in enumerate(zip(dial, xs, ys)):
            dx, dy, ha = offsets[i]
            ax.annotate(name, (x_, y_), textcoords="offset points", xytext=(dx, dy),
                        fontsize=7, ha=ha)
        for name in ("saa", "classical"):
            s = SERIES[name]
            ax.plot([baseline(rec, BKEY[name] + col, "lat_ms")],
                    [baseline(rec, BKEY[name] + col, key)],
                    color=s["color"], marker=s["marker"], ls="none",
                    markerfacecolor=s["color"], markeredgecolor=s["color"],
                    label=s["label"], zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel("Online latency per decision (ms)")
        ax.set_ylabel(yl)
        ax.margins(y=0.18)  # headroom for the tier labels above the top points
        style_axis(ax, log_x=True)
        panel_letter(ax, letter, dy=-0.28)
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].set_yticks(np.arange(0, 1.01, 0.2))
    figure_legend(fig, axes[0], y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.91), w_pad=1.5)
    return save(fig, out, "fig3_latency", col)


def scal_fig(index, out, cells, xvals, xlabel, stem, col):
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.6))
    xs = np.arange(len(cells))
    for ax, key, yl, letter in ((axes[0], "qos", "Joint QoS satisfaction", "a"),
                                (axes[1], "sum", "Sum throughput (bps/Hz)", "b"),
                                (axes[2], "lat_ms", "Online latency (ms)", "c")):
        prop, err = [], []
        for c in cells:
            m, h, _ = seed_stats(index[(c, REP)], "T13" + col, key=key)
            prop.append(m); err.append(h)
        plot_proposed(ax, xs, prop, err)
        for name in ("saa", "classical"):
            plot_baseline(ax, name, xs,
                          [baseline(index[(c, REP)], BKEY[name] + col, key) for c in cells])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in xvals])
        ax.margins(x=0.06, y=0.12)
        style_axis(ax, log_y=(key == "lat_ms"), categorical_x=True)
        panel_letter(ax, letter, dy=-0.30)
    axes[0].set_ylim(-0.03, 1.05)
    axes[0].set_yticks(np.arange(0, 1.01, 0.2))
    axes[2].set_yscale("log")
    figure_legend(fig, axes[0], y=1.0)
    fig.tight_layout(rect=(0, 0, 1, 0.90), w_pad=1.2)
    return save(fig, out, stem, col)


# ------------------------------------------------------------------ tables --
def fmt(m, h, digits):
    return f"${m:.{digits}f} \\pm {h:.{digits}f}$"


def table3(index, out):
    """Ablation at the representative point, curve unknown to every optimizer."""
    rec = index[("N64", REP)]
    rows = [("Full proposed method (TD3 + refinement, $T=13$)", "td3", "T13_blind", True),
            ("Policy only (no refinement)", "td3", "policy", True),
            ("Random-initialized refinement (no policy warm start)", "td3", "cold_blind", False),
            ("No planning margin", "td3", "no_margin_blind", True),
            ("DDPG backbone, policy only", "ddpg", "policy", True),
            ("DDPG backbone (+ refinement, $T=13$)", "ddpg", "T13_blind", True),
            ("Proposed with the curve calibrated ($T=13$)", "td3", "T13", True)]
    lines = ["\\begin{tabular}{lccc}", "\\toprule",
             "Configuration & Joint QoS & Sum throughput (bps/Hz) & Latency (ms) \\\\", "\\midrule"]
    for label, fam, arm, seeded in rows:
        q, qh, n = seed_stats(rec, arm, fam, "qos")
        s, sh, _ = seed_stats(rec, arm, fam, "sum")
        l, _, _ = seed_stats(rec, arm, fam, "lat_ms")
        if n == 0:
            continue
        if seeded:
            lines.append(f"{label} & {fmt(q, qh, 3)} & {fmt(s, sh, 2)} & {l:.1f} \\\\")
        else:  # policy-independent by construction: one value, no CI
            lines.append(f"{label}$^\\dagger$ & ${q:.3f}$ & ${s:.2f}$ & {l:.1f} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"% curve unknown to map, refiner, and baselines; {REP} at K=M=4, N=64; "
              "mean $\\pm$ 95\\% CI across independently trained seeds; "
              "50 contexts x 3 planning banks x 100 draws",
              "% $^\\dagger$ does not use the trained policy, so it is a single value"]
    (out / "table3_ablation.tex").write_text("\n".join(lines))


def table4(index, out):
    """Every method under both curve conditions at the representative point."""
    rec = index[("N64", REP)]
    rows = [("Proposed, policy only", "td3", "policy", "policy"),
            ("Proposed, $T=5$", "td3", "T5_blind", "T5"),
            ("Proposed, $T=13$", "td3", "T13_blind", "T13"),
            ("Proposed, $T=33$", "td3", "T33_blind", "T33"),
            ("Robust SAA optimizer (cold start)", "base", "saa_pg_blind", "saa_pg"),
            ("Classical QoS optimizer", "base", "classical_qos_blind", "classical_qos")]
    lines = ["\\begin{tabular}{lcccc}", "\\toprule",
             " & \\multicolumn{2}{c}{Curve unknown} & \\multicolumn{2}{c}{Curve calibrated} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
             "Method & Joint QoS & Sum (bps/Hz) & Joint QoS & Sum (bps/Hz) \\\\", "\\midrule"]
    for label, fam, k_unk, k_cal in rows:
        if fam == "td3":
            q1, q1h, n = seed_stats(rec, k_unk, "td3", "qos"); s1, s1h, _ = seed_stats(rec, k_unk, "td3", "sum")
            q2, q2h, _ = seed_stats(rec, k_cal, "td3", "qos"); s2, s2h, _ = seed_stats(rec, k_cal, "td3", "sum")
            if n == 0:
                continue
            lines.append(f"{label} & {fmt(q1, q1h, 3)} & {fmt(s1, s1h, 2)}"
                         f" & {fmt(q2, q2h, 3)} & {fmt(s2, s2h, 2)} \\\\")
        else:
            q1, s1 = baseline(rec, k_unk, "qos"), baseline(rec, k_unk, "sum")
            q2, s2 = baseline(rec, k_cal, "qos"), baseline(rec, k_cal, "sum")
            if np.isnan(q1):
                continue
            lines.append(f"{label} & ${q1:.3f}$ & ${s1:.2f}$ & ${q2:.3f}$ & ${s2:.2f}$ \\\\")
    lines += ["\\bottomrule", "\\end{tabular}",
              f"% {REP} at K=M=4, N=64; the policy-only row is curve-blind by construction "
              "(identical in both columns); mean $\\pm$ 95\\% CI across seeds where applicable"]
    (out / "table4_curve_columns.tex").write_text("\n".join(lines))


# -------------------------------------------------------------------- main --
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA))
    parser.add_argument("--out", default=str(OUT))
    parser.add_argument("--only", default="fig2,fig3,table3,table4,fig4,fig5")
    args = parser.parse_args()
    index = load(args.data)
    out = pathlib.Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    want = set(args.only.split(","))
    n64_all = [("N64", s) for s in sorted(set(CSI + JIT + JOINT))]
    rep = [("N64", REP)]

    for col in (MAIN, ALT):
        tiers = ("T5", "T13", "T33")
        bases = ("saa_pg", "classical_qos")
        if "fig2" in want and has_col(index, n64_all, col):
            print(fig2(index, out, col), "written")
        if "fig3" in want and has_col(index, rep, col, tiers, bases):
            print(fig3(index, out, col), "written")
        if "fig4" in want and has_col(index, [(c, REP) for c in N_CELLS], col):
            print(scal_fig(index, out, N_CELLS, N_VALS, "RIS elements $N$ ($K = M = 4$)",
                           "fig4_ris_size", col), "written")
        if "fig5" in want and has_col(index, [(c, REP) for c in K_CELLS], col):
            print(scal_fig(index, out, K_CELLS, K_VALS, "Users $K$ ($M = 8$, $N = 64$)",
                           "fig5_user_load", col), "written")
    if "table3" in want and has_col(index, rep, MAIN, ("T13", "cold", "no_margin"), ()):
        table3(index, out); print("table3 written")
    if "table4" in want and has_col(index, rep, MAIN, tiers, bases) \
            and has_col(index, rep, ALT, tiers, bases):
        table4(index, out); print("table4 written")


if __name__ == "__main__":
    main()
