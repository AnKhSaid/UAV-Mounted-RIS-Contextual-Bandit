"""Shipped decision path: policy warm start -> collapsed-IID SAA refinement."""
import numpy as np

LN2 = np.log(2.0)


def _curve(env, known=True):
    if not env.pda or not known:
        return 1.0, 1.0, 0.0
    return env.pda_beta_min, env.pda_alpha, env.pda_phi


def sample_channel_draws(env, n_draws, rng=None):
    """Draw full cascaded channels from the environment's uncertainty models
    (physical jitter rotation + elementwise CSI error). Used for evaluation."""
    if int(n_draws) < 1:
        raise ValueError("n_draws must be positive")
    rho = float(env.cascaded_error_rho)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("cascaded_error_rho must be in [0, 1]")
    rng = rng or np.random.default_rng()
    n_draws = int(n_draws)
    Hc = env._estimated_cascaded().astype(np.complex128)
    K, N, M = Hc.shape

    if float(env.uav_jitter_std_rad) == 0.0:
        base = np.broadcast_to(Hc, (n_draws, K, N, M))
    else:
        base = np.empty((n_draws, K, N, M), dtype=np.complex128)
        for s in range(n_draws):
            roll, pitch, yaw = rng.normal(
                0.0, float(env.uav_jitter_std_rad), 3)
            cr, sr = np.cos(roll), np.sin(roll)
            cp, sp = np.cos(pitch), np.sin(pitch)
            cy, sy = np.cos(yaw), np.sin(yaw)
            rotation = np.array([
                [cy * cp, cy * sp * sr - sy * cr,
                 cy * sp * cr + sy * sr],
                [sy * cp, sy * sp * sr + cy * cr,
                 sy * sp * cr - cy * sr],
                [-sp, cp * sr, cp * cr],
            ])
            pos = env.ris_elem_pos.astype(np.float64) @ rotation.T
            a_ris = env._calculate_steering_vector(
                pos, env.unit_vec_bs_to_ris).flatten()
            h1_los = np.outer(
                a_ris, env.a_bs_tx_los_nominal.conj())
            h2_los = env._calculate_steering_vector(
                pos, env.unit_vecs_ris_to_users)
            h1 = env.sqrt_path_loss_1 * (
                env.k_term_los_1 * h1_los
                + env.k_term_nlos_1 * env.h1_nlos_est)
            h2 = env.sqrt_path_loss_2_vec[np.newaxis, :] * (
                env.k_term_los_2 * h2_los
                + env.k_term_nlos_2 * env.h2_nlos_est)
            base[s] = h1[None, :, :] * h2.T.conj()[:, :, None]

    if rho == 1.0:
        return np.asarray(base)

    pl1 = float(env.sqrt_path_loss_1 ** 2)
    pl2 = np.asarray(env.sqrt_path_loss_2_vec, dtype=np.float64) ** 2
    std = np.sqrt(pl1 * pl2 / 2.0)[:, None, None]
    error = (rng.standard_normal((n_draws, K, N, M)) +
             1j * rng.standard_normal((n_draws, K, N, M))) * std[None]
    return rho * base + np.sqrt(1.0 - rho ** 2) * error


def v_and_dv(th, bmin, alpha, phi):
    u = (np.sin(th - phi) + 1) / 2
    beta = (1 - bmin) * u ** alpha + bmin
    dbeta = (1 - bmin) * alpha * u ** (alpha - 1) * np.cos(th - phi) / 2
    e = np.exp(1j * th)
    return beta * e, (dbeta + 1j * beta) * e


def policy_refine(env, model, obs, T=13, inner=4, lr=0.15, n_saa=None,
                  rng=None, rmin_plan=None):
    """Full decision: policy warm start -> collapsed-IID SAA refinement.

    Defaults are the published controls: T = 13 rounds, four phase steps at
    lr 0.15, 64 planning draws under any declared uncertainty (1 nominal),
    planning floor 1.4 under CSI error / 1.1 under pure jitter."""
    a, _ = model.predict(obs, deterministic=True)
    G0, phases = env._parse_action(np.asarray(a, float))
    th0 = np.angle(np.asarray(phases, np.complex128))
    rho = float(env.cascaded_error_rho)
    uncertain = rho < 1.0 or float(env.uav_jitter_std_rad) > 0.0
    if n_saa is None:
        n_saa = 64 if uncertain else 1
    if rmin_plan is None and uncertain:
        rmin_plan = 1.4 if rho < 1.0 else 1.1
    bmin, alpha, phi = _curve(env, bool(env.pda_known))
    rmin = float(env.r_min if rmin_plan is None else rmin_plan)
    from collapsed_refine import sample_iid_uncertainty, refine_collapsed
    bases, z, sigma_k = sample_iid_uncertainty(env, n_saa, rng)
    return refine_collapsed(
        bases, z, rho, sigma_k, th0, np.asarray(G0, np.complex128),
        float(env.awgn_power_watts), float(env.lam), rmin, T, inner, lr,
        bmin, alpha, phi, p_max=float(env.p_max))
