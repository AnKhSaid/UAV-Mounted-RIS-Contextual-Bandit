"""Universal collapsed S64 post-policy refiner.

The CSI-error term is collapsed exactly after RIS combination, so each
planning draw uses K x M complex Gaussian values instead of K x N x M.
Jittered channels are still sampled from the environment's physical model;
for combined jitter and CSI error, the collapse is exact conditional on each
jitter draw. All planning randomness is plain IID.
"""
from __future__ import annotations

import numpy as np


LN2 = np.log(2.0)


def curve_beta(theta, beta_min, alpha, phi):
    unit = (np.sin(theta - phi) + 1.0) * 0.5
    beta = (1.0 - beta_min) * unit ** alpha + beta_min
    derivative = (
        (1.0 - beta_min) * alpha * unit ** (alpha - 1.0)
        * np.cos(theta - phi) * 0.5
    )
    return beta, derivative


def _jitter_bases(env, samples, rng):
    """Return estimated/jittered cascaded channels before CSI error."""
    estimate = env._estimated_cascaded().astype(np.complex128)
    if float(env.uav_jitter_std_rad) == 0.0:
        return estimate

    users, elements, antennas = estimate.shape
    _angles = rng.normal(
        0.0, float(env.uav_jitter_std_rad), size=(samples, 3))
    bases = np.empty(
        (samples, users, elements, antennas), dtype=np.complex128)
    for sample in range(samples):
        roll, pitch, yaw = _angles[sample]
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
        positions = env.ris_elem_pos.astype(np.float64) @ rotation.T
        ris_steering = env._calculate_steering_vector(
            positions, env.unit_vec_bs_to_ris).flatten()
        h1_los = np.outer(
            ris_steering, env.a_bs_tx_los_nominal.conj())
        h2_los = env._calculate_steering_vector(
            positions, env.unit_vecs_ris_to_users)
        h1 = env.sqrt_path_loss_1 * (
            env.k_term_los_1 * h1_los
            + env.k_term_nlos_1 * env.h1_nlos_est)
        h2 = env.sqrt_path_loss_2_vec[np.newaxis, :] * (
            env.k_term_los_2 * h2_los
            + env.k_term_nlos_2 * env.h2_nlos_est)
        bases[sample] = h1[None, :, :] * h2.T.conj()[:, :, None]
    return bases


def sample_iid_uncertainty(env, samples, rng=None):
    """Sample the exact collapsed planning law.

    Returns ``(bases, z, sigma_k)``. ``bases`` is KxNxM without jitter and
    SxKxNxM with jitter (IID physical angle draws). ``z`` is SxKxM IID
    standard complex normal. The CSI contribution after the RIS is

      sqrt(1-rho^2) * ||beta(theta)|| * sigma_k * z.
    """
    samples = int(samples)
    if samples < 1:
        raise ValueError("samples must be positive")
    rho = float(env.cascaded_error_rho)
    if not 0.0 <= rho <= 1.0:
        raise ValueError("cascaded_error_rho must be in [0, 1]")
    rng = np.random.default_rng() if rng is None else rng
    bases = _jitter_bases(env, samples, rng)
    if rho < 1.0:
        z = ((rng.standard_normal((samples, int(env.K), int(env.M)))
              + 1j * rng.standard_normal((samples, int(env.K), int(env.M))))
             / np.sqrt(2.0))
    else:
        z = np.zeros(
            (samples, int(env.K), int(env.M)), dtype=np.complex128)
    path_loss_1 = float(env.sqrt_path_loss_1 ** 2)
    path_loss_2 = (
        np.asarray(env.sqrt_path_loss_2_vec, dtype=np.float64) ** 2)
    sigma_k = np.sqrt(path_loss_1 * path_loss_2)
    return bases, z, sigma_k


def effective_channels(bases, z, theta, rho, sigma_k,
                       beta_min, alpha, phi):
    beta, _ = curve_beta(theta, beta_min, alpha, phi)
    vector = beta * np.exp(1j * theta)
    if bases.ndim == 3:
        users, elements, antennas = bases.shape
        channel_map = np.ascontiguousarray(
            bases.transpose(0, 2, 1)).reshape(
                users * antennas, elements)
        estimate = (channel_map @ vector).reshape(users, antennas)[None]
    else:
        estimate = np.einsum('sknm,n->skm', bases, vector)
    error_scale = (
        np.sqrt(1.0 - rho * rho) * np.sqrt(np.sum(beta * beta)))
    return (
        rho * estimate
        + error_scale * sigma_k[None, :, None] * z
    )


def wmmse_beams_fast(effective, beams, noise, penalty, floor, p_max=1.0):
    """The existing WMMSE equations using contiguous matrix products."""
    samples, users, antennas = effective.shape
    diagonal = np.arange(users)
    signal = np.matmul(effective, beams)
    power = signal.real * signal.real + signal.imag * signal.imag
    desired_signal = signal[:, diagonal, diagonal]
    desired_power = power[:, diagonal, diagonal]
    total_power = power.sum(axis=2)
    rates = np.log2(
        1.0 + desired_power / (total_power - desired_power + noise))
    smooth = np.clip((rates - floor) / 0.05, -700.0, 700.0)
    multiplier = 1.0 + penalty / (1.0 + np.exp(smooth))
    receiver = desired_signal.conj() / (total_power + noise)
    error = 1.0 - (receiver * desired_signal).real
    weight = multiplier / np.maximum(error, 1e-9)

    flat_channel = effective.reshape(samples * users, antennas)
    covariance_weight = (weight * np.abs(receiver) ** 2).reshape(-1)
    covariance = (
        flat_channel.conj().T
        @ (covariance_weight[:, None] * flat_channel)
    ) / samples
    linear_weight = weight * receiver.conj()
    target = np.sum(
        linear_weight[:, :, None] * effective.conj(), axis=0).T / samples

    eigenvalue, eigenvector = np.linalg.eigh(covariance)
    rotated_target = eigenvector.conj().T @ target
    numerator = np.abs(rotated_target) ** 2

    def power_at(mu):
        return float(np.sum(
            numerator / (eigenvalue[:, None] + mu) ** 2))

    low, high = 1e-12, 1.0
    while power_at(high) > p_max:
        high *= 4.0
    if power_at(low) > p_max:
        for _ in range(40):
            middle = 0.5 * (low + high)
            if power_at(middle) > p_max:
                low = middle
            else:
                high = middle
        mu = 0.5 * (low + high)
    else:
        mu = low
    result = eigenvector @ (
        rotated_target / (eigenvalue[:, None] + mu))
    norm = np.linalg.norm(result)
    if norm > 0.0:
        result *= np.sqrt(p_max) / norm
    return result


def phase_adam_fast(bases, z, beams, theta, rho, sigma_k, noise,
                    penalty, floor, steps, lr, beta_min, alpha, phi,
                    state):
    """Factored phase gradient with persistent Adam state."""
    samples = z.shape[0]
    users = int(bases.shape[-3])
    diagonal = np.arange(users)
    root = np.sqrt(1.0 - rho * rho)
    error_signal = sigma_k[None, :, None] * np.matmul(z, beams)

    if bases.ndim == 3:
        estimate_beam = np.matmul(bases, beams)
        elements = estimate_beam.shape[1]
        signal_map = np.ascontiguousarray(
            estimate_beam.transpose(0, 2, 1)).reshape(
                users * users, elements)
        gradient_map = np.ascontiguousarray(
            estimate_beam.transpose(1, 0, 2)).reshape(
                elements, users * users)
    else:
        estimate_beam = np.matmul(bases, beams)

    moment = state["moment"]
    second = state["second"]
    step_base = int(state["step"])
    beta1, beta2, epsilon = 0.9, 0.999, 1e-8
    for local_step in range(1, int(steps) + 1):
        step = step_base + local_step
        beta, derivative = curve_beta(theta, beta_min, alpha, phi)
        exponential = np.exp(1j * theta)
        vector = beta * exponential
        vector_derivative = (derivative + 1j * beta) * exponential
        norm = np.sqrt(np.sum(beta * beta))
        error_scale = root * norm
        scale_derivative = (
            root * beta * derivative / max(norm, 1e-12))
        if bases.ndim == 3:
            estimate_signal = (signal_map @ vector).reshape(users, users)
            signal = rho * estimate_signal[None] + error_scale * error_signal
        else:
            estimate_signal = np.einsum(
                'sknj,n->skj', estimate_beam, vector)
            signal = rho * estimate_signal + error_scale * error_signal

        power = signal.real * signal.real + signal.imag * signal.imag
        desired = power[:, diagonal, diagonal]
        total = power.sum(axis=2)
        denominator = total - desired + noise
        rates = np.log2((total + noise) / denominator)
        rate_weight = 1.0 + penalty * (rates < floor)
        desired_coeff = rate_weight / ((total + noise) * LN2)
        interference_coeff = rate_weight * (
            1.0 / (total + noise) - 1.0 / denominator) / LN2
        weighted_signal = interference_coeff[:, :, None] * signal.conj()
        weighted_signal[:, diagonal, diagonal] = (
            desired_coeff * signal[:, diagonal, diagonal].conj())

        if bases.ndim == 3:
            estimate_gradient = -2.0 * rho * np.real(
                (gradient_map @ weighted_signal.sum(axis=0).reshape(-1))
                * vector_derivative
            ) / samples
        else:
            estimate_gradient = -2.0 * rho * np.real(
                np.einsum(
                    'skj,sknj->n', weighted_signal, estimate_beam)
                * vector_derivative
            ) / samples
        error_scalar = np.real(np.sum(weighted_signal * error_signal))
        error_gradient = -2.0 * scale_derivative * error_scalar / samples
        gradient = estimate_gradient + error_gradient
        moment = beta1 * moment + (1.0 - beta1) * gradient
        second = beta2 * second + (1.0 - beta2) * gradient * gradient
        theta = theta - lr * (
            moment / (1.0 - beta1 ** step)
        ) / (np.sqrt(second / (1.0 - beta2 ** step)) + epsilon)

    state.update(
        moment=moment, second=second, step=step_base + int(steps))
    return theta


def refine_collapsed(bases, z, rho, sigma_k, theta0, beams0, noise,
                     penalty, floor, rounds, phase_steps, phase_lr,
                     beta_min, alpha, phi, p_max=1.0):
    """Run the universal collapsed alternating refiner."""
    if int(rounds) < 0 or int(phase_steps) < 0:
        raise ValueError("rounds and phase_steps must be nonnegative")
    if float(phase_lr) <= 0.0 or float(p_max) <= 0.0:
        raise ValueError("phase_lr and p_max must be positive")
    bases = np.asarray(bases, np.complex128)
    z = np.asarray(z, np.complex128)
    theta = np.asarray(theta0, np.float64).copy()
    beams = np.asarray(beams0, np.complex128).copy()
    state = {
        "moment": np.zeros_like(theta),
        "second": np.zeros_like(theta),
        "step": 0,
    }
    for _ in range(int(rounds)):
        effective = effective_channels(
            bases, z, theta, rho, sigma_k, beta_min, alpha, phi)
        beams = wmmse_beams_fast(
            effective, beams, noise, penalty, floor, p_max)
        theta = phase_adam_fast(
            bases, z, beams, theta, rho, sigma_k, noise,
            penalty, floor, phase_steps, phase_lr,
            beta_min, alpha, phi, state)
    effective = effective_channels(
        bases, z, theta, rho, sigma_k, beta_min, alpha, phi)
    beams = wmmse_beams_fast(
        effective, beams, noise, penalty, floor, p_max)
    return beams, theta
