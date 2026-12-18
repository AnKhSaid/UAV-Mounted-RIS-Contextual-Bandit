"""Evaluate one cell under one impairment scenario. Usage:
    python evaluate.py --family td3 --cell N64 --scenario rho95
Reports the one-shot policy, the three refinement tiers
(bank fixed at S = 64; rounds T = 5 / 13 / 33), and random phases through the same map. Protocol: 50 contexts
x 3 planning banks x 100 fresh outer channel draws per decision.

This is a quick check of one released model with its own random seeds, so
its numbers are close to, but not identical with, the paper. The paper's
numbers (all seeds, baselines, ablations) come from paper/paper_eval.py."""
import argparse
import pathlib
import time

import numpy as np
import yaml
import gymnasium as gym

import env_registration  # noqa: F401
from TD3 import ConstrainedTD3
from ddpg import ConstrainedDDPG
from refine import _curve, policy_refine, sample_channel_draws, v_and_dv

HERE = pathlib.Path(__file__).resolve().parent
SCENARIOS = {
    "nominal": (1.00, 0.0), "rho99": (0.99, 0.0), "rho98": (0.98, 0.0),
    "rho95": (0.95, 0.0), "rho90": (0.90, 0.0), "jit1": (1.00, 1.0),
    "jit3": (1.00, 3.0), "jit5": (1.00, 5.0), "jit10": (1.00, 10.0),
    "rho98_jit3": (0.98, 3.0), "rho95_jit3": (0.95, 3.0),
    "rho95_jit5": (0.95, 5.0), "rho90_jit10": (0.90, 10.0),
}
TIERS = {"tier1": (5, 64), "tier2": (13, 64), "tier3": (33, 64)}
CONTEXTS, BANKS, OUTER = 50, 3, 100


def rates_on_draws(channels, beams, theta, raw):
    beta_min, alpha, phi = _curve(raw, known=True)
    vector, _ = v_and_dv(np.asarray(theta, np.float64), beta_min, alpha, phi)
    projected = np.einsum("dknm,mj->dknj", channels,
                          np.asarray(beams, np.complex128))
    signal = np.einsum("dknj,n->dkj", projected, vector)
    power = signal.real ** 2 + signal.imag ** 2
    diag = np.arange(power.shape[1])
    desired = power[:, diag, diag]
    total = power.sum(axis=2)
    noise = float(raw.awgn_power_watts)
    return np.log2((total + noise) / (total - desired + noise))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", choices=("td3", "ddpg"), default="td3")
    parser.add_argument("--cell", required=True)
    parser.add_argument("--scenario", choices=SCENARIOS, default="nominal")
    args = parser.parse_args()

    config = yaml.safe_load((HERE / "config.yaml").read_text())
    import json
    recipe = json.loads((HERE / "recipes.json").read_text())[
        args.family][args.cell]
    rho, jitter = SCENARIOS[args.scenario]
    env_cfg = dict(config["env_parameters"])
    env_cfg.update(recipe["env"])
    env_cfg.update(cascaded_error_rho=rho, sigma_jitt_deg=jitter,
                   pda_known=False)
    env = gym.make("UAV-RIS-v0", **env_cfg)
    raw = env.unwrapped
    cls = ConstrainedTD3 if args.family == "td3" else ConstrainedDDPG
    model = cls.load(HERE / "models" / f"{args.family}_{args.cell}.zip",
                     device="cpu")

    uncertain = rho < 1.0 or jitter > 0.0
    stats = {name: {"sums": [], "sats": [], "lat": []}
             for name in ["policy", *TIERS, "random"]}
    for context in range(CONTEXTS):
        obs, _ = env.reset(seed=1_000_000 + context)
        channels = sample_channel_draws(
            raw, OUTER, np.random.default_rng(2_000_000 + context))

        start = time.perf_counter()
        action, _ = model.predict(obs, deterministic=True)
        G, v = raw._parse_action(np.asarray(action, np.float64))
        lat = time.perf_counter() - start
        rates = rates_on_draws(channels, G, np.angle(v), raw)
        stats["policy"]["sums"].append(rates.sum(1).mean())
        stats["policy"]["sats"].append(
            (rates >= raw.r_min).all(1).mean())
        stats["policy"]["lat"].append(lat)

        theta_rand = np.random.default_rng(
            3_000_000 + context).uniform(-np.pi, np.pi, raw.N)
        act = np.column_stack(
            (np.cos(theta_rand), np.sin(theta_rand))).reshape(-1)
        G, v = raw._parse_action(act)
        rates = rates_on_draws(channels, G, np.angle(v), raw)
        stats["random"]["sums"].append(rates.sum(1).mean())
        stats["random"]["sats"].append((rates >= raw.r_min).all(1).mean())
        stats["random"]["lat"].append(0.0)

        raw.pda_known = True
        for name, (rounds, bank) in TIERS.items():
            for planning_bank in range(BANKS):
                start = time.perf_counter()
                G, theta = policy_refine(
                    raw, model, obs, T=rounds,
                    n_saa=bank if uncertain else None,
                    rng=np.random.default_rng(
                        4_000_000 + planning_bank * 1_000 + context))
                lat = time.perf_counter() - start
                rates = rates_on_draws(channels, G, theta, raw)
                stats[name]["sums"].append(rates.sum(1).mean())
                stats[name]["sats"].append(
                    (rates >= raw.r_min).all(1).mean())
                stats[name]["lat"].append(lat)
        raw.pda_known = False

    print(f"{args.family.upper()} {args.cell} {args.scenario} "
          f"({CONTEXTS} contexts x {BANKS} banks x {OUTER} draws)")
    for name, row in stats.items():
        print(f"  {name:7s} sum={np.mean(row['sums']):8.3f} "
              f"qos={np.mean(row['sats']):.4f} "
              f"latency={1e3 * np.mean(row['lat']):7.2f} ms")


if __name__ == "__main__":
    main()
