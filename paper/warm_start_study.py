"""Warm-start study: does the trained policy's initialization earn its place?

Same refiner, same contexts, same planning banks and outer draws as
paper_eval; the ONLY difference between arms is the phase initialization:
    policy   theta_0 from each of the 10 trained TD3 seeds (N64)
    random   theta_0 ~ U(-pi, pi)^N, 5 independent random-start seeds
Both are swept over the refinement budget T in T_GRID. At T = 0 the arm is
the one-shot structured map at the initial phases (no refinement).

Output: results/reproduced/warm_start__N64__rho95_jit5.json with, per arm and T, the
per-seed metrics (sum, qos, lat_ms) so CIs can be formed across seeds
(policy) or across random starts (random).

Usage (from the repository root). Fig. 6 (N64, rho95_jit5) uses the
defaults; the other screened cases in Table V use WS_SEEDS=5 WS_STARTS=3:
    python paper/warm_start_study.py
    WS_CURVE_KNOWN=0 python paper/warm_start_study.py
    WS_CELL=N16 WS_SCEN=rho95_jit5 WS_SEEDS=5 WS_STARTS=3 python paper/warm_start_study.py
"""
from __future__ import annotations

import json
import os
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import paper_eval as pe  # noqa: E402  (module-level path setup + helpers)

import gymnasium as gym  # noqa: E402
import yaml  # noqa: E402
from TD3 import ConstrainedTD3  # noqa: E402

# Case selection via env vars so lanes can screen several cells/scenarios.
CELL = os.environ.get("WS_CELL", "N64")
SCEN = os.environ.get("WS_SCEN", "rho95_jit5")
T_GRID = [0, 1, 2, 3, 5, 8, 13, 21, 33]
RANDOM_STARTS = int(os.environ.get("WS_STARTS", "5"))
MAX_SEEDS = int(os.environ.get("WS_SEEDS", "99"))
RANDOM_BASE = 530_000_000
# CURVE_KNOWN=False repeats the study with the hardware curve unknown to the
# map AND the refiner (curve-blind column); set via env var WS_CURVE_KNOWN=0.
CURVE_KNOWN = os.environ.get("WS_CURVE_KNOWN", "1") != "0"
OUT = pe.DATA / f"warm_start__{CELL}__{SCEN}{'' if CURVE_KNOWN else '__curveblind'}.json"


def one_shot(raw, act, obs, outer):
    raw.pda_known = False
    t0 = time.perf_counter()
    G, v = raw._parse_action(np.asarray(act, np.float64))
    lat = time.perf_counter() - t0
    r = pe.rates_on_draws(outer, G, np.angle(v), raw)
    raw.pda_known = CURVE_KNOWN
    return r, lat


def sweep(raw, model, ctxs, cell_index, scenario_index, label):
    store = {T: ([], []) for T in T_GRID}
    for c, (obs, outer, snap) in enumerate(ctxs):
        pe.restore(raw, snap)
        raw.pda_known = CURVE_KNOWN
        for T in T_GRID:
            if T == 0:
                act, _ = model.predict(obs, deterministic=True)
                r, l = one_shot(raw, act, obs, outer)
            else:
                r, l = pe.refined_over_banks(raw, model, obs, outer, cell_index,
                                             scenario_index, c, T=T)
            store[T][0].append(r)
            store[T][1].append(l)
        raw.pda_known = False
    out = {str(T): pe.metrics(store[T][0], store[T][1], raw) for T in T_GRID}
    for T in T_GRID:
        out[str(T)].pop("sum_ctx", None)
        out[str(T)].pop("qos_ctx", None)
    print(f"  {label}: " + " ".join(f"T{T}={out[str(T)]['qos']:.3f}/{out[str(T)]['sum']:.2f}"
                                    for T in T_GRID), flush=True)
    return out


def main():
    cell_index, dims, td3_tags, _ = pe.CELLS[CELL]
    scenario_index = list(pe.SCENARIOS).index(SCEN)
    rho, jitter = pe.SCENARIOS[SCEN]
    cfg = yaml.safe_load(open(pe.REPO / "config.yaml"))["env_parameters"]
    env_config = dict(cfg)
    env_config.update(dims)
    env_config.update(cascaded_error_rho=rho, sigma_jitt_deg=jitter, pda_known=False)
    env = gym.make("UAV-RIS-v0", **env_config)
    raw = env.unwrapped
    ctxs = pe.contexts_for(env, raw, cell_index, scenario_index)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    rec = json.loads(OUT.read_text()) if OUT.exists() else {
        "cell": CELL, "scenario": SCEN, "T_grid": T_GRID, "contexts": pe.CONTEXTS,
        "banks": pe.BANKS, "outer": pe.OUTER, "policy": {}, "random": {}}

    for tag in td3_tags[:MAX_SEEDS]:
        if tag in rec["policy"] or not pe.model_path(tag).exists():
            continue
        model = ConstrainedTD3.load(pe.model_path(tag), device="cpu")
        rec["policy"][tag] = sweep(raw, model, ctxs, cell_index, scenario_index, tag)
        OUT.write_text(json.dumps(rec))

    for s in range(RANDOM_STARTS):
        key = f"start{s}"
        if key in rec["random"]:
            continue

        # per-context random phases: build a per-context action table
        acts = []
        for c in range(pe.CONTEXTS):
            rng = np.random.default_rng(RANDOM_BASE + s * 1_000_000
                                        + cell_index * 10_000 + scenario_index * 100 + c)
            th = rng.uniform(-np.pi, np.pi, raw.N)
            acts.append(np.column_stack((np.cos(th), np.sin(th))).reshape(-1))

        class _Table:
            def __init__(self, acts):
                self.acts = acts
                self.i = 0

            def set_ctx(self, c):
                self.i = c

            def predict(self, obs, deterministic=True):
                return self.acts[self.i], None

        model = _Table(acts)
        store = {T: ([], []) for T in T_GRID}
        for c, (obs, outer, snap) in enumerate(ctxs):
            model.set_ctx(c)
            pe.restore(raw, snap)
            raw.pda_known = CURVE_KNOWN
            for T in T_GRID:
                if T == 0:
                    r, l = one_shot(raw, acts[c], obs, outer)
                else:
                    r, l = pe.refined_over_banks(raw, model, obs, outer, cell_index,
                                                 scenario_index, c, T=T)
                store[T][0].append(r)
                store[T][1].append(l)
            raw.pda_known = False
        out = {str(T): pe.metrics(store[T][0], store[T][1], raw) for T in T_GRID}
        for T in T_GRID:
            out[str(T)].pop("sum_ctx", None)
            out[str(T)].pop("qos_ctx", None)
        print(f"  random {key}: " + " ".join(
            f"T{T}={out[str(T)]['qos']:.3f}/{out[str(T)]['sum']:.2f}" for T in T_GRID),
            flush=True)
        rec["random"][key] = out
        OUT.write_text(json.dumps(rec))
    env.close()
    print("WARM-START-STUDY-COMPLETE", flush=True)


if __name__ == "__main__":
    main()
