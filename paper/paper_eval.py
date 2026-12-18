"""Unified evaluator for the paper's Section V results.

Every method, seed, ablation arm, and baseline is scored on the SAME
contexts and outer draws (matrix seed formulas), so cross-method comparisons
share evaluation randomness by construction. One JSON per (cell, scenario),
merged incrementally (resumable; new seeds are added as they finish).

Per (cell, scenario), for each TD3 seed model:
    policy          one-shot (curve-blind map, as deployed)
    T5 / T13 / T33  refinement tiers (S = 64, curve-aware), 3 planning banks
  ablation arms (representative scenario only, T13):
    cold            refinement from random phases (no policy warm start)
    no_margin       planning floor = r_min (no robustness margin)
    curve_blind     planning without the amplitude curve
For each DDPG seed model (representative scenario): policy, T13.
Policy-independent baselines, computed once per context:
    saa_pg          robust SAA optimizer: COLD random starts only, 2500 Adam
                    steps, S = 192 elementwise draws, curve-aware, same
                    planning floors as the proposed method
    classical_qos   AO-WMMSE eigen phases + textbook RZF + QoS power solve
Metrics per method: mean sum rate, joint QoS satisfaction probability, mean
online latency (ms), plus per-context sum/QoS arrays.

Usage (from the repository root, models downloaded into models/):
    python paper/paper_eval.py --case N64:rho95_jit5
    python paper/paper_eval.py --jobs fig2,fig3,fig4,fig5
Results go to results/reproduced/ (override with --out) and can be compared
with the published records in results/section_v_data/. The SAA baseline
uses CUDA when available, as in the paper.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import yaml  # noqa: E402
import gymnasium as gym  # noqa: E402

import env_registration  # noqa: F401,E402
import saa_baseline as frb  # noqa: E402
from TD3 import ConstrainedTD3  # noqa: E402
from ddpg import ConstrainedDDPG  # noqa: E402
from classical_optimizers import AO_WMMSE_Eig  # noqa: E402
from refine import _curve, policy_refine, sample_channel_draws, v_and_dv  # noqa: E402

torch.set_num_threads(2)

DATA = REPO / "results" / "reproduced"
MODELS = REPO / "models"
# Seed bases of the evaluation matrix (contexts, refiner planning banks, and
# outer evaluation draws are all derived from these).
EVAL_BASE = 310_000_000
PLAN_BASE = 320_000_000
OUTER_BASE = 330_000_000
# Scenario order matters: the index enters the seed formulas.
SCENARIOS = {
    "nominal": (1.00, 0.0),
    "rho99": (0.99, 0.0),
    "rho98": (0.98, 0.0),
    "rho95": (0.95, 0.0),
    "rho90": (0.90, 0.0),
    "jit1": (1.00, 1.0),
    "jit3": (1.00, 3.0),
    "jit5": (1.00, 5.0),
    "jit10": (1.00, 10.0),
    "rho98_jit3": (0.98, 3.0),
    "rho95_jit3": (0.95, 3.0),
    "rho95_jit5": (0.95, 5.0),
    "rho90_jit10": (0.90, 10.0),
}
CONTEXTS, BANKS, OUTER = 50, 3, 100
TIERS = {"T5": 5, "T13": 13, "T33": 33}
# Curve-unknown column: same tiers with the hardware curve hidden from the
# map and the refiner (pda_known=False). Realized rates always use the true
# curve. Baselines get matching blind variants (flat curve 1, 1, 0).
BLIND_TIERS = {"T5_blind": 5, "T13_blind": 13, "T33_blind": 33}
REPRESENTATIVE = "rho95_jit5"
SAA_COLD_STARTS = 2
SAA_PLANNING_BASE = 500_000_000
SAA_COLD_BASE = 510_000_000
ABLATION_COLD_BASE = 520_000_000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
AO_PARAMS = {"ao_max": 70, "wmmse_inner": 12, "wmmse_bisection_steps": 30,
             "wmmse_bisection_lam_high": 1e6}

# cell -> (cell_index for seed formulas, env dims, TD3 seed tags, DDPG seed tags)
CELLS = {
    "N16": (0, dict(RIS_elements=16),
            ["cs_n16_ft_150k"] + [f"p_n16_s{s}_ft" for s in range(1, 5)], []),
    "N36": (1, dict(RIS_elements=36),
            ["cs_n36_ft_150k"] + [f"p_n36_s{s}_ft" for s in range(1, 5)], []),
    "N64": (2, dict(RIS_elements=64),
            ["cs_n64_ft_150k"] + [f"p_n64_s{s}_ft150k" for s in range(1, 10)],
            ["cs_ddpg_n64_ft150k"] + [f"p_ddpg_n64_s{s}_ft" for s in range(1, 10)]),
    "N100": (3, dict(RIS_elements=100),
             ["cs_n100_ft_lowactor_150k"] + [f"p_n100_s{s}_ft" for s in range(1, 5)], []),
    "N144": (4, dict(RIS_elements=144),
             ["cs_n144_ft_lowactor_150k"] + [f"p_n144_s{s}_ft" for s in range(1, 5)], []),
    "N196": (5, dict(RIS_elements=196),
             ["cs_n196_A_s123_2M"] + [f"p_n196_s{s}_base" for s in range(1, 5)], []),
    "N256": (6, dict(RIS_elements=256),
             ["cs_n256_A_2600k"] + [f"p_n256_s{s}_base" for s in range(1, 5)], []),
    "K2M8N64": (13, dict(RIS_elements=64, num_users=2, BS_antennas=8),
                [f"p_k2m8_s{s}_ft150k" for s in (48, 1, 2, 3, 4)], []),
    "K4M8N64": (8, dict(RIS_elements=64, num_users=4, BS_antennas=8),
                ["cs_km_k4m8_A_ft150k"] + [f"p_k4m8_s{s}_ft" for s in range(1, 5)], []),
    "K6M8N64": (9, dict(RIS_elements=64, num_users=6, BS_antennas=8),
                ["cs_km_k6m8_A_ft150k"] + [f"p_k6m8_s{s}_ft" for s in range(1, 5)], []),
    "K8M8N64": (10, dict(RIS_elements=64, num_users=8, BS_antennas=8),
                ["cs_km_k8m8_A_ft150k"] + [f"p_k8m8_s{s}_ft" for s in range(1, 5)], []),
}
# The first-listed seed of each cell is released under its short name.
MODEL_FILES = {
    "cs_n16_ft_150k": "td3_N16", "cs_n36_ft_150k": "td3_N36",
    "cs_n64_ft_150k": "td3_N64", "cs_n100_ft_lowactor_150k": "td3_N100",
    "cs_n144_ft_lowactor_150k": "td3_N144", "cs_n196_A_s123_2M": "td3_N196",
    "cs_n256_A_2600k": "td3_N256", "p_k2m8_s48_ft150k": "td3_K2M8N64",
    "cs_km_k4m8_A_ft150k": "td3_K4M8N64", "cs_km_k6m8_A_ft150k": "td3_K6M8N64",
    "cs_km_k8m8_A_ft150k": "td3_K8M8N64", "cs_ddpg_n64_ft150k": "ddpg_N64",
}


def model_path(tag):
    return MODELS / f"{MODEL_FILES.get(tag, tag)}.zip"


def rates_on_draws(channels, beams, theta, raw):
    """Per-draw, per-user rates of a decision; realized with the true curve."""
    beta_min, alpha, phi = _curve(raw, known=True)
    vector, _ = v_and_dv(
        np.asarray(theta, np.float64), beta_min, alpha, phi)
    projected = np.einsum(
        "dknm,mj->dknj", channels, np.asarray(beams, np.complex128))
    signal = np.einsum("dknj,n->dkj", projected, vector)
    power = signal.real * signal.real + signal.imag * signal.imag
    diagonal = np.arange(power.shape[1])
    desired = power[:, diagonal, diagonal]
    total = power.sum(axis=2)
    noise = float(raw.awgn_power_watts)
    return np.log2((total + noise) / (total - desired + noise))


SNAP_KEYS = ("h1_los_est", "h2_los_est", "h1_nlos_est", "h2_nlos_est",
             "user_positions", "dists_ris_to_users", "unit_vecs_ris_to_users",
             "sqrt_path_loss_2_vec")


class _FixedAction:
    """Stand-in policy returning a fixed action (random-start ablation)."""

    def __init__(self, action):
        self.action = action

    def predict(self, obs, deterministic=True):
        return self.action, None


def planning_floor(raw, rho, jitter):
    return 1.4 if rho < 1.0 else (1.1 if jitter > 0.0 else float(raw.r_min))


def metrics(rates_list, lats, raw):
    sums = np.array([float(r.sum(1).mean()) for r in rates_list])
    qos = np.array([float((r >= raw.r_min).all(1).mean()) for r in rates_list])
    lat = np.array(lats, float) * 1e3
    return {"sum": float(sums.mean()), "qos": float(qos.mean()),
            "lat_ms": float(lat[min(3, len(lat) - 1):].mean()),
            "sum_ctx": sums.round(4).tolist(), "qos_ctx": qos.round(4).tolist()}


def contexts_for(env, raw, cell_index, scenario_index):
    out = []
    for c in range(CONTEXTS):
        key = cell_index * 10_000 + scenario_index * 100 + c
        obs, _ = env.reset(seed=EVAL_BASE + key)
        outer = sample_channel_draws(
            raw, OUTER, np.random.default_rng(OUTER_BASE + key))
        snap = {k: np.copy(getattr(raw, k)) for k in SNAP_KEYS}
        out.append((obs, np.array(outer, copy=True), snap))
    return out


def restore(raw, snap):
    for k, v in snap.items():
        setattr(raw, k, v)
    # the env caches the cascaded estimate; a replayed context must rebuild it
    raw._Hc_est = None


def plan_seed(cell_index, scenario_index, bank, c):
    return (PLAN_BASE + cell_index * 100_000 + scenario_index * 1_000
            + bank * 100 + c)


def refined_over_banks(raw, model, obs, outer, cell_index, scenario_index, c,
                       **kwargs):
    rates, lats = [], []
    for b in range(BANKS):
        rng = np.random.default_rng(plan_seed(cell_index, scenario_index, b, c))
        t0 = time.perf_counter()
        G, th = policy_refine(raw, model, obs, rng=rng, **kwargs)
        lats.append(time.perf_counter() - t0)
        rates.append(rates_on_draws(outer, G, th, raw))
    return np.concatenate(rates), float(np.mean(lats))


def eval_td3(raw, model, ctxs, cell_index, scenario_index, ablation):
    arms = ["policy"] + list(TIERS)
    if ablation:
        arms += ["cold", "no_margin", "curve_blind"]
    store = {a: ([], []) for a in arms}
    for c, (obs, outer, snap) in enumerate(ctxs):
        restore(raw, snap)
        raw.pda_known = False
        t0 = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        G, v = raw._parse_action(np.asarray(action, np.float64))
        store["policy"][1].append(time.perf_counter() - t0)
        store["policy"][0].append(
            rates_on_draws(outer, G, np.angle(v), raw))
        raw.pda_known = True
        for name, T in TIERS.items():
            r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                      scenario_index, c, T=T)
            store[name][0].append(r)
            store[name][1].append(l)
        if ablation:
            crng = np.random.default_rng(
                ABLATION_COLD_BASE + cell_index * 10_000 + scenario_index * 100 + c)
            theta_r = crng.uniform(-np.pi, np.pi, raw.N)
            act = np.column_stack((np.cos(theta_r), np.sin(theta_r))).reshape(-1)
            r, l = refined_over_banks(raw, _FixedAction(act), obs, outer,
                                      cell_index, scenario_index, c)
            store["cold"][0].append(r)
            store["cold"][1].append(l)
            r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                      scenario_index, c, rmin_plan=float(raw.r_min))
            store["no_margin"][0].append(r)
            store["no_margin"][1].append(l)
            raw.pda_known = False
            r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                      scenario_index, c)
            raw.pda_known = True
            store["curve_blind"][0].append(r)
            store["curve_blind"][1].append(l)
        raw.pda_known = False
    return {a: metrics(store[a][0], store[a][1], raw) for a in arms}


def eval_td3_blind(raw, model, ctxs, cell_index, scenario_index, ablation):
    """Refinement tiers with the curve unknown to map and refiner.

    At the representative scenario also the blind ablation arms:
      cold_blind       random phases (same seeds as `cold`) -> blind T13
      no_margin_blind  blind T13 planning at r_min (no robustness margin)"""
    arms = list(BLIND_TIERS) + (["cold_blind", "no_margin_blind"] if ablation else [])
    store = {a: ([], []) for a in arms}
    for c, (obs, outer, snap) in enumerate(ctxs):
        restore(raw, snap)
        raw.pda_known = False
        for name, T in BLIND_TIERS.items():
            r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                      scenario_index, c, T=T)
            store[name][0].append(r)
            store[name][1].append(l)
        if ablation:
            crng = np.random.default_rng(
                ABLATION_COLD_BASE + cell_index * 10_000 + scenario_index * 100 + c)
            theta_r = crng.uniform(-np.pi, np.pi, raw.N)
            act = np.column_stack((np.cos(theta_r), np.sin(theta_r))).reshape(-1)
            r, l = refined_over_banks(raw, _FixedAction(act), obs, outer,
                                      cell_index, scenario_index, c)
            store["cold_blind"][0].append(r)
            store["cold_blind"][1].append(l)
            r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                      scenario_index, c, rmin_plan=float(raw.r_min))
            store["no_margin_blind"][0].append(r)
            store["no_margin_blind"][1].append(l)
    return {a: metrics(store[a][0], store[a][1], raw) for a in store}


def eval_baselines_blind(raw, env_config, ctxs, cell_index, scenario_index, rho, jitter):
    """Cold-start SAA and classical QoS with the curve unknown (flat 1, 1, 0).

    Same planning draws, cold starts, and AO seeds as the calibrated
    baselines, so the only difference is curve knowledge."""
    floor = planning_floor(raw, rho, jitter)
    saa, cls = ([], []), ([], [])
    for c, (obs, outer, snap) in enumerate(ctxs):
        restore(raw, snap)
        raw.pda_known = False
        key = cell_index * 100_000 + scenario_index * 1_000 + c
        planning = sample_channel_draws(
            raw, frb.SAA_DRAWS,
            np.random.default_rng(SAA_PLANNING_BASE + key)).astype(np.complex128)
        t0 = time.perf_counter()
        th0, G0 = frb.cold_starts(
            np.random.default_rng(SAA_COLD_BASE + key), SAA_COLD_STARTS,
            raw.N, raw.M, raw.K, float(raw.p_max))
        th, G, _ = frb.optimize_serial(
            planning, th0, G0, float(raw.awgn_power_watts), float(raw.lam),
            floor, 1.0, 1.0, 0.0, float(raw.p_max), frb.SAA_STEPS, DEVICE)
        saa[1].append(time.perf_counter() - t0)
        saa[0].append(rates_on_draws(outer, G, th, raw))

        h1 = raw.sqrt_path_loss_1 * (
            raw.k_term_los_1 * raw.h1_los_est + raw.k_term_nlos_1 * raw.h1_nlos_est)
        h2 = raw.sqrt_path_loss_2_vec[np.newaxis, :] * (
            raw.k_term_los_2 * raw.h2_los_est + raw.k_term_nlos_2 * raw.h2_nlos_est)
        t0 = time.perf_counter()
        _, vec = AO_WMMSE_Eig(env_config, AO_PARAMS).optimize(
            h1, h2, float(raw.awgn_power_watts), seed=key)
        v = np.asarray(vec, np.complex128)
        v = v / np.maximum(np.abs(v), 1e-12)
        act = np.empty(2 * raw.N)
        act[0::2] = v.real
        act[1::2] = v.imag
        G, vo = raw._parse_action(act)
        cls[1].append(time.perf_counter() - t0)
        cls[0].append(rates_on_draws(
            outer, np.asarray(G, np.complex128),
            np.angle(np.asarray(vo, np.complex128)), raw))
    return {"saa_pg_blind": metrics(saa[0], saa[1], raw),
            "classical_qos_blind": metrics(cls[0], cls[1], raw)}


def eval_ddpg(raw, model, ctxs, cell_index, scenario_index):
    store = {"policy": ([], []), "T13": ([], []), "T13_blind": ([], [])}
    for c, (obs, outer, snap) in enumerate(ctxs):
        restore(raw, snap)
        raw.pda_known = False
        t0 = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        G, v = raw._parse_action(np.asarray(action, np.float64))
        store["policy"][1].append(time.perf_counter() - t0)
        store["policy"][0].append(
            rates_on_draws(outer, G, np.angle(v), raw))
        r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                  scenario_index, c)
        store["T13_blind"][0].append(r)
        store["T13_blind"][1].append(l)
        raw.pda_known = True
        r, l = refined_over_banks(raw, model, obs, outer, cell_index,
                                  scenario_index, c)
        store["T13"][0].append(r)
        store["T13"][1].append(l)
        raw.pda_known = False
    return {a: metrics(store[a][0], store[a][1], raw) for a in store}


def eval_baselines(raw, env_config, ctxs, cell_index, scenario_index, rho, jitter):
    floor = planning_floor(raw, rho, jitter)
    bmin, alpha, phi = (float(raw.pda_beta_min), float(raw.pda_alpha),
                        float(raw.pda_phi))
    saa, cls = ([], []), ([], [])
    for c, (obs, outer, snap) in enumerate(ctxs):
        restore(raw, snap)
        raw.pda_known = True
        key = cell_index * 100_000 + scenario_index * 1_000 + c
        planning = sample_channel_draws(
            raw, frb.SAA_DRAWS,
            np.random.default_rng(SAA_PLANNING_BASE + key)).astype(np.complex128)
        t0 = time.perf_counter()
        th0, G0 = frb.cold_starts(
            np.random.default_rng(SAA_COLD_BASE + key), SAA_COLD_STARTS,
            raw.N, raw.M, raw.K, float(raw.p_max))
        th, G, _ = frb.optimize_serial(
            planning, th0, G0, float(raw.awgn_power_watts), float(raw.lam),
            floor, bmin, alpha, phi, float(raw.p_max), frb.SAA_STEPS, DEVICE)
        saa[1].append(time.perf_counter() - t0)
        saa[0].append(rates_on_draws(outer, G, th, raw))

        h1 = raw.sqrt_path_loss_1 * (
            raw.k_term_los_1 * raw.h1_los_est + raw.k_term_nlos_1 * raw.h1_nlos_est)
        h2 = raw.sqrt_path_loss_2_vec[np.newaxis, :] * (
            raw.k_term_los_2 * raw.h2_los_est + raw.k_term_nlos_2 * raw.h2_nlos_est)
        t0 = time.perf_counter()
        _, vec = AO_WMMSE_Eig(env_config, AO_PARAMS).optimize(
            h1, h2, float(raw.awgn_power_watts), seed=key)
        v = np.asarray(vec, np.complex128)
        v = v / np.maximum(np.abs(v), 1e-12)
        act = np.empty(2 * raw.N)
        act[0::2] = v.real
        act[1::2] = v.imag
        G, vo = raw._parse_action(act)
        cls[1].append(time.perf_counter() - t0)
        cls[0].append(rates_on_draws(
            outer, np.asarray(G, np.complex128),
            np.angle(np.asarray(vo, np.complex128)), raw))
        raw.pda_known = False
    return {"saa_pg": metrics(saa[0], saa[1], raw),
            "classical_qos": metrics(cls[0], cls[1], raw)}


def run_case(cell, scenario, want_baselines=True):
    cell_index, dims, td3_tags, ddpg_tags = CELLS[cell]
    scenario_index = list(SCENARIOS).index(scenario)
    rho, jitter = SCENARIOS[scenario]
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{cell}__{scenario}.json"
    if path.exists():
        rec = json.loads(path.read_text())
    else:
        rec = {"cell": cell, "scenario": scenario, "rho": rho,
               "jitter_deg": jitter,
               "protocol": {"contexts": CONTEXTS, "banks": BANKS, "outer": OUTER,
                            "tiers": TIERS,
                            "saa_pg": {"cold_starts": SAA_COLD_STARTS,
                                       "steps": frb.SAA_STEPS,
                                       "draws": frb.SAA_DRAWS,
                                       "floor": "same as proposed"},
                            "classical_qos": ("AO-WMMSE-Eig(70) phases + "
                                              "textbook RZF + QoS floor solve")},
               "td3": {}, "ddpg": {}, "baselines": {}}
    cfg = yaml.safe_load(open(REPO / "config.yaml"))["env_parameters"]
    env_config = dict(cfg)
    env_config.update(dims)
    env_config.update(cascaded_error_rho=rho, sigma_jitt_deg=jitter,
                      pda_known=False)
    env = gym.make("UAV-RIS-v0", **env_config)
    raw = env.unwrapped
    rec.update(K=int(raw.K), M=int(raw.M), N=int(raw.N))
    ctxs = contexts_for(env, raw, cell_index, scenario_index)
    ablation = scenario == REPRESENTATIVE
    changed = False

    for tag in td3_tags:
        need = tag not in rec["td3"] or (ablation and "cold" not in rec["td3"][tag])
        have_b = rec["td3"].get(tag, {})
        need_blind = "T13_blind" not in have_b or (ablation and "cold_blind" not in have_b)
        if (need or need_blind) and model_path(tag).exists():
            model = ConstrainedTD3.load(model_path(tag), device="cpu")
            if need:
                rec["td3"][tag] = eval_td3(raw, model, ctxs, cell_index,
                                           scenario_index, ablation)
                m = rec["td3"][tag]["T13"]
                print(f"  td3 {tag}: T13 {m['sum']:.2f}/{m['qos']:.3f}", flush=True)
            if need_blind:
                rec["td3"][tag].update(
                    eval_td3_blind(raw, model, ctxs, cell_index, scenario_index, ablation))
                m = rec["td3"][tag]["T13_blind"]
                print(f"  td3 {tag}: T13_blind {m['sum']:.2f}/{m['qos']:.3f}", flush=True)
            changed = True
    if ablation:
        for tag in ddpg_tags:
            if ("T13_blind" not in rec["ddpg"].get(tag, {})
                    and model_path(tag).exists()):
                model = ConstrainedDDPG.load(model_path(tag), device="cpu")
                rec["ddpg"][tag] = eval_ddpg(raw, model, ctxs, cell_index,
                                             scenario_index)
                changed = True
                m = rec["ddpg"][tag]["T13"]
                print(f"  ddpg {tag}: T13 {m['sum']:.2f}/{m['qos']:.3f}", flush=True)
    if want_baselines and not rec["baselines"]:
        rec["baselines"] = eval_baselines(raw, env_config, ctxs, cell_index,
                                          scenario_index, rho, jitter)
        changed = True
        b = rec["baselines"]
        print(f"  baselines: saa {b['saa_pg']['sum']:.2f}/{b['saa_pg']['qos']:.3f}"
              f"@{b['saa_pg']['lat_ms']:.0f}ms  classical "
              f"{b['classical_qos']['sum']:.2f}/{b['classical_qos']['qos']:.3f}"
              f"@{b['classical_qos']['lat_ms']:.0f}ms", flush=True)
    if want_baselines and rec["baselines"] and "saa_pg_blind" not in rec["baselines"]:
        rec["baselines"].update(eval_baselines_blind(
            raw, env_config, ctxs, cell_index, scenario_index, rho, jitter))
        changed = True
        b = rec["baselines"]
        print(f"  blind baselines: saa {b['saa_pg_blind']['sum']:.2f}/"
              f"{b['saa_pg_blind']['qos']:.3f}  classical "
              f"{b['classical_qos_blind']['sum']:.2f}/{b['classical_qos_blind']['qos']:.3f}",
              flush=True)
    env.close()
    if changed:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(rec))
        os.replace(tmp, path)
    print(f"DONE {cell} {scenario}: {len(rec['td3'])} td3 seeds, "
          f"{len(rec['ddpg'])} ddpg seeds, "
          f"baselines={'yes' if rec['baselines'] else 'no'}", flush=True)


def main():
    global CONTEXTS, DATA
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", default="fig2,fig3,fig4,fig5")
    parser.add_argument("--case", action="append", default=[],
                        help="CELL:SCENARIO, e.g. N64:rho95_jit5 (repeatable;"
                             " replaces --jobs)")
    parser.add_argument("--no-baselines", action="store_true")
    parser.add_argument("--contexts", type=int)
    parser.add_argument("--out", default=str(DATA))
    args = parser.parse_args()
    if args.contexts:
        CONTEXTS = args.contexts
    DATA = pathlib.Path(args.out)
    jobs = set() if args.case else set(args.jobs.split(","))
    cases = [tuple(c.split(":")) for c in args.case]
    if "fig2" in jobs:
        cases += [("N64", s) for s in SCENARIOS]
    if "fig3" in jobs:
        cases += [("N64", REPRESENTATIVE)]
    if "fig4" in jobs:
        cases += [(c, REPRESENTATIVE) for c in
                  ("N16", "N36", "N100", "N144", "N196", "N256")]
    if "fig5" in jobs:
        cases += [(c, REPRESENTATIVE) for c in
                  ("K2M8N64", "K4M8N64", "K6M8N64", "K8M8N64")]
    seen = set()
    for cell, scen in cases:
        if (cell, scen) in seen:
            continue
        seen.add((cell, scen))
        print(f"CASE {cell} {scen}", flush=True)
        run_case(cell, scen, want_baselines=not args.no_baselines)


if __name__ == "__main__":
    main()
