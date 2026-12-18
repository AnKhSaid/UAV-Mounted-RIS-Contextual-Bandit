"""Render every panel of Figs. 2-6 as its own single-column subfigure file.

Output: results/figures_rebuilt/subfigures/fig<N><letter>.{pdf,png}, each 3.5 in wide
with a boxed legend inside the panel, so the manuscript can assemble them
with \\subfloat. Same data, styling, and helpers as make_figures.py and
make_warm_start_figure.py; no panel letters are drawn (the subfloat caption
supplies them).
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_figures as mf  # noqa: E402
import make_warm_start_figure as ws  # noqa: E402

HERE = pathlib.Path(__file__).resolve().parent
OUT = mf.OUT / "subfigures"
SIZE = (3.5, 2.5)
COL = mf.MAIN  # representative column: curve unknown


def finish(fig, ax, name, legend_loc="best"):
    handles, labels = mf.ordered_handles(ax)
    if legend_loc == "above":  # no free region inside: stack the legend above the frame
        ax.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, 1.01),
                  ncol=1, borderaxespad=0.0)
    else:
        ax.legend(handles, labels, loc=legend_loc)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.pdf")
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print(name)


def fig2_subs(index):
    cols = [(mf.CSI, "CSI quality $\\rho$ ($\\sigma_j = 0^\\circ$)", "csi"),
            (mf.JIT, "Jitter $\\sigma_j$ (deg) ($\\rho = 1$)", "jit"),
            (mf.JOINT, "Joint impairment $(\\rho,\\ \\sigma_j)$", "joint")]
    letters = iter("abcdef")
    for key, yl in (("qos", "Joint QoS satisfaction"), ("sum", "Sum throughput (bps/Hz)")):
        for scen, xl, xmode in cols:
            fig, ax = plt.subplots(figsize=SIZE)
            mf.sweep_panel(ax, index, "N64", scen, key, xl, yl, xmode, COL)
            if key == "qos":
                ax.set_ylim(-0.03, 1.05)
                ax.set_yticks(np.arange(0, 1.01, 0.2))
            finish(fig, ax, f"fig2{next(letters)}",
                   legend_loc="center left" if key == "qos" else "upper right")


def fig3_subs(index):
    rec = index[("N64", mf.REP)]
    dial = [("policy", "Policy only"), ("T5" + COL, "$T=5$"),
            ("T13" + COL, "$T=13$"), ("T33" + COL, "$T=33$")]
    offsets = {0: (6, 4, "left"), 1: (6, -10, "left"), 2: (-5, 7, "right"), 3: (6, 4, "left")}
    for letter, key, yl in (("a", "qos", "Joint QoS satisfaction"),
                            ("b", "sum", "Sum throughput (bps/Hz)")):
        fig, ax = plt.subplots(figsize=SIZE)
        xs, ys, hs = [], [], []
        for arm, _ in dial:
            m, h, _ = mf.seed_stats(rec, arm, key=key)
            lat, _, _ = mf.seed_stats(rec, arm, key="lat_ms")
            xs.append(lat); ys.append(m); hs.append(h)
        mf.plot_proposed(ax, xs, ys, hs)
        for i, ((_, name), x_, y_) in enumerate(zip(dial, xs, ys)):
            dx, dy, ha = offsets[i]
            ax.annotate(name, (x_, y_), textcoords="offset points", xytext=(dx, dy),
                        fontsize=7, ha=ha)
        for name in ("saa", "classical"):
            s = mf.SERIES[name]
            ax.plot([mf.baseline(rec, mf.BKEY[name] + COL, "lat_ms")],
                    [mf.baseline(rec, mf.BKEY[name] + COL, key)],
                    color=s["color"], marker=s["marker"], ls="none",
                    markerfacecolor=s["color"], markeredgecolor=s["color"],
                    label=s["label"], zorder=4)
        ax.set_xscale("log")
        ax.set_xlabel("Online latency per decision (ms)")
        ax.set_ylabel(yl)
        ax.margins(y=0.18)
        mf.style_axis(ax, log_x=True)
        if key == "qos":
            ax.set_ylim(-0.03, 1.05)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
        finish(fig, ax, f"fig3{letter}", legend_loc="center right")


def scal_subs(index, cells, xvals, xlabel, stem):
    xs = np.arange(len(cells))
    for letter, key, yl in (("a", "qos", "Joint QoS satisfaction"),
                            ("b", "sum", "Sum throughput (bps/Hz)"),
                            ("c", "lat_ms", "Online latency (ms)")):
        fig, ax = plt.subplots(figsize=SIZE)
        prop, err = [], []
        for c in cells:
            m, h, _ = mf.seed_stats(index[(c, mf.REP)], "T13" + COL, key=key)
            prop.append(m); err.append(h)
        mf.plot_proposed(ax, xs, prop, err)
        for name in ("saa", "classical"):
            mf.plot_baseline(ax, name, xs,
                             [mf.baseline(index[(c, mf.REP)], mf.BKEY[name] + COL, key) for c in cells])
        ax.set_xlabel(xlabel)
        ax.set_ylabel(yl)
        ax.set_xticks(xs)
        ax.set_xticklabels([str(v) for v in xvals])
        ax.margins(x=0.06, y=0.12)
        mf.style_axis(ax, log_y=(key == "lat_ms"), categorical_x=True)
        if key == "qos":
            ax.set_ylim(-0.03, 1.05)
            ax.set_yticks(np.arange(0, 1.01, 0.2))
        if key == "lat_ms":
            ax.set_yscale("log")
        loc = {("fig4", "lat_ms"): "above", ("fig5", "lat_ms"): "above", ("fig5", "qos"): "above"}.get((stem, key), "best")
        finish(fig, ax, f"{stem}{letter}", legend_loc=loc)


def fig6_subs():
    recs = {k: json.loads(p.read_text()) for k, p in ws.REP_FILES.items()}
    letters = iter("abcd")
    for cond in ("unknown", "calibrated"):
        rec = recs[cond]
        Ts = rec["T_grid"]
        for key, yl in (("qos", "Joint QoS satisfaction"), ("sum", "Sum throughput (bps/Hz)")):
            fig, ax = plt.subplots(figsize=SIZE)
            for arm, s in ws.ARMS.items():
                ys, hs = zip(*(ws.collect(rec, arm, T, key) for T in Ts))
                ax.errorbar(Ts, ys, yerr=hs, color=s["color"], ls=s["ls"], marker=s["marker"],
                            markerfacecolor=s["color"], markeredgecolor=s["color"],
                            capsize=2.5, capthick=0.7, elinewidth=0.7, label=s["label"], zorder=4)
            ax.set_xscale("symlog", linthresh=1)
            ax.set_xticks(Ts)
            ax.set_xticklabels([str(T) for T in Ts])
            ax.minorticks_off()
            ax.set_xlabel(f"Refinement rounds $T$ (curve {cond})")
            ax.set_ylabel(yl)
            mf.style_axis(ax, log_x=True)
            if key == "qos":
                ax.set_ylim(-0.03, 1.05)
                ax.set_yticks(np.arange(0, 1.01, 0.2))
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles, labels, loc="lower right")
            name = f"fig6{next(letters)}"
            fig.tight_layout()
            fig.savefig(OUT / f"{name}.pdf")
            fig.savefig(OUT / f"{name}.png")
            plt.close(fig)
            print(name)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    index = mf.load(mf.DATA)
    fig2_subs(index)
    fig3_subs(index)
    scal_subs(index, mf.N_CELLS, mf.N_VALS, "RIS elements $N$ ($K = M = 4$)", "fig4")
    scal_subs(index, mf.K_CELLS, mf.K_VALS, "Users $K$ ($M = 8$, $N = 64$)", "fig5")
    fig6_subs()


if __name__ == "__main__":
    main()
