"""Fig. 6 and Table V: does the trained policy's initialization earn its place?

Fig. 6 (2x2): QoS and sum throughput vs refinement budget T for the policy
warm start vs a random start, at the representative point (N = 64,
rho = 0.95, 5 deg). Top row: curve unknown (representative condition).
Bottom row: curve calibrated. Mean +- 95% CI across 10 trained seeds
(policy) or 5 random starts (random).

Table V: the policy-minus-random gap at T = 1, 5, 13, 33 for every
screened case (data/warm_start__<cell>__<scenario>[__curveblind].json).

Also prints the per-T table and the budget-equivalence analysis for the
representative case so the numbers can be quoted directly.
"""
from __future__ import annotations

import json
import pathlib

import numpy as np
from scipy import stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import make_figures as mf  # noqa: E402  (IEEE rcParams + helpers)

HERE = pathlib.Path(__file__).resolve().parent
DATA = mf.DATA
OUT = mf.OUT
REP_FILES = {"unknown": DATA / "warm_start__N64__rho95_jit5__curveblind.json",
             "calibrated": DATA / "warm_start__N64__rho95_jit5.json"}
ARMS = {"policy": dict(label="Policy warm start (TD3)", color="#0072BD", ls="-", marker="o"),
        "random": dict(label="Random start", color="#7E2F8E", ls="--", marker="D")}
GAP_TS = [1, 5, 13, 33]
CASE_LABEL = {"N64__nominal": "$N=64$, nominal",
              "N64__rho95": "$N=64$, $\\rho=0.95$",
              "N64__jit5": "$N=64$, $\\sigma_j=5^\\circ$",
              "N64__rho95_jit5": "$N=64$, $\\rho=0.95$, $5^\\circ$",
              "N64__rho90_jit10": "$N=64$, $\\rho=0.90$, $10^\\circ$",
              "N16__rho95_jit5": "$N=16$, $\\rho=0.95$, $5^\\circ$",
              "K8M8N64__rho95_jit5": "$K=8$, $M=8$, $\\rho=0.95$, $5^\\circ$",
              "N256__rho95_jit5": "$N=256$, $\\rho=0.95$, $5^\\circ$"}


def ci(vals):
    v = np.asarray(vals, float)
    if v.size < 2:
        return float(v.mean()), 0.0
    return float(v.mean()), float(stats.t.ppf(0.975, v.size - 1) * v.std(ddof=1) / np.sqrt(v.size))


def collect(rec, arm, T, key):
    return ci([m[str(T)][key] for m in rec[arm].values()])


def print_rep(rec, title):
    Ts = rec["T_grid"]
    print(f"\n== {title}: policy n={len(rec['policy'])}, random n={len(rec['random'])}")
    print(f"{'T':>3} | policy qos / sum / lat   | random qos / sum / lat   | gap qos / sum")
    for T in Ts:
        pq, pqh = collect(rec, "policy", T, "qos"); ps, psh = collect(rec, "policy", T, "sum")
        rq, rqh = collect(rec, "random", T, "qos"); rs, rsh = collect(rec, "random", T, "sum")
        pl, _ = collect(rec, "policy", T, "lat_ms"); rl, _ = collect(rec, "random", T, "lat_ms")
        print(f"{T:>3} | {pq:.3f}±{pqh:.3f} {ps:5.2f}±{psh:.2f} {pl:5.1f}"
              f" | {rq:.3f}±{rqh:.3f} {rs:5.2f}±{rsh:.2f} {rl:5.1f} | {pq - rq:+.3f} / {ps - rs:+.2f}")
    rq = np.array([collect(rec, "random", T, "qos")[0] for T in Ts])
    logT = np.log(np.array(Ts[1:], float))
    print("budget equivalence (same QoS): policy T -> random T_eq")
    for T in Ts[1:]:
        pq = collect(rec, "policy", T, "qos")[0]
        if pq > rq[1:].max():
            print(f"  T={T:>2}: random never reaches {pq:.3f} within T<={Ts[-1]}")
            continue
        teq = float(np.exp(np.interp(pq, rq[1:], logT)))
        print(f"  T={T:>2}: policy {pq:.3f} = random T_eq {teq:5.1f}  (x{teq / T:.2f})")


def fig6(recs):
    fig, axes = plt.subplots(2, 2, figsize=(7.16, 5.0))
    letters = iter("abcd")
    for row, cond in enumerate(("unknown", "calibrated")):
        rec = recs[cond]
        Ts = rec["T_grid"]
        for ax, key, yl in ((axes[row, 0], "qos", "Joint QoS satisfaction"),
                            (axes[row, 1], "sum", "Sum throughput (bps/Hz)")):
            for arm, s in ARMS.items():
                ys, hs = zip(*(collect(rec, arm, T, key) for T in Ts))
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
            mf.panel_letter(ax, next(letters), dy=-0.30)
            if key == "qos":
                ax.set_ylim(-0.03, 1.05)
                ax.set_yticks(np.arange(0, 1.01, 0.2))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0),
               borderaxespad=0.3)
    fig.tight_layout(rect=(0, 0, 1, 0.95), h_pad=1.6, w_pad=1.5)
    fig.savefig(OUT / "fig6_warm_start.pdf")
    fig.savefig(OUT / "fig6_warm_start.png")
    plt.close(fig)
    print("fig6 written")


def table5():
    """Policy-minus-random gap across every screened case."""
    lines = ["\\begin{tabular}{llcccc}", "\\toprule",
             "Case & Curve & " + " & ".join(f"$T={T}$" for T in GAP_TS) + " \\\\", "\\midrule"]
    files = sorted(DATA.glob("warm_start__*.json"))
    for path in files:
        rec = json.loads(path.read_text())
        if not rec["random"]:
            continue
        stem = path.stem.replace("warm_start__", "")
        blind = stem.endswith("__curveblind")
        case = stem.replace("__curveblind", "")
        label = CASE_LABEL.get(case, case)
        cells = []
        for T in GAP_TS:
            pq, _ = collect(rec, "policy", T, "qos"); rq, _ = collect(rec, "random", T, "qos")
            ps, _ = collect(rec, "policy", T, "sum"); rs, _ = collect(rec, "random", T, "sum")
            cells.append(f"${pq - rq:+.3f}$ / ${ps - rs:+.2f}$")
        lines.append(f"{label} & {'unknown' if blind else 'calibrated'} & " + " & ".join(cells)
                     + f" \\\\ % policy n={len(rec['policy'])}, random n={len(rec['random'])}")
    lines += ["\\bottomrule", "\\end{tabular}",
              "% each cell: joint-QoS gap / sum-throughput gap (bps/Hz), policy warm start "
              "minus random start, same refiner, same contexts, same planning draws; "
              "representative case uses 10 seeds vs 5 starts, screening cases 5 seeds vs 3 starts"]
    (OUT / "table5_warm_start_gap.tex").write_text("\n".join(lines))
    print("table5 written")


def main():
    recs = {k: json.loads(p.read_text()) for k, p in REP_FILES.items() if p.exists()}
    for cond, rec in recs.items():
        print_rep(rec, f"N64 rho95_jit5, curve {cond}")
    OUT.mkdir(parents=True, exist_ok=True)
    if len(recs) == 2:
        fig6(recs)
    table5()


if __name__ == "__main__":
    main()
