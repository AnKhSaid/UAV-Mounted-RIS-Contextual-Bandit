"""Robust SAA optimizer baseline (Section V, "SAA").

Projected Adam on the RIS phases and the beams jointly, maximizing the
sample-average QoS-penalized throughput over planning draws of the declared
uncertainty. Several cold starts are optimized in one batch and the best
start is returned. Used by paper_eval.py with S = 192 draws, 2500 steps and
2 cold starts.
"""
from __future__ import annotations

import numpy as np
import torch

SAA_STEPS = 2500
SAA_DRAWS = 192
LEARNING_RATE = 0.02


def _objective(theta, beam_real, beam_imag, channels, noise, penalty, floor,
               beta_min, alpha, phi):
    beta = (1.0 - beta_min) * (
        (torch.sin(theta - phi) + 1.0) / 2.0
    ) ** alpha + beta_min
    vector = beta * torch.exp(1j * theta)
    beams = torch.complex(beam_real, beam_imag)
    effective = torch.einsum("sknm,bn->bskm", channels, vector)
    signal = torch.einsum("bskm,bmj->bskj", effective, beams)
    power = signal.real.square() + signal.imag.square()
    desired = torch.diagonal(power, dim1=2, dim2=3)
    total = power.sum(dim=3)
    rate = torch.log2((total + noise) / (total - desired + noise))
    violation = torch.clamp(floor - rate, min=0.0)
    return (rate.sum(dim=2) - penalty * violation.sum(dim=2)).mean(dim=1)


def optimize_serial(channels: np.ndarray, theta0: np.ndarray,
                    beams0: np.ndarray, noise: float, penalty: float,
                    floor: float, beta_min: float, alpha: float, phi: float,
                    p_max: float, steps: int, device: str):
    """Optimize all starts for one context; return the best start."""
    channels_t = torch.as_tensor(
        channels, dtype=torch.complex64, device=device)
    theta = torch.as_tensor(
        theta0, dtype=torch.float32, device=device).clone().requires_grad_(True)
    real = torch.as_tensor(
        beams0.real, dtype=torch.float32, device=device).clone().requires_grad_(True)
    imag = torch.as_tensor(
        beams0.imag, dtype=torch.float32, device=device).clone().requires_grad_(True)
    optimizer = torch.optim.Adam([theta, real, imag], lr=LEARNING_RATE)
    for _ in range(int(steps)):
        optimizer.zero_grad(set_to_none=True)
        value = _objective(
            theta, real, imag, channels_t, noise, penalty, floor,
            beta_min, alpha, phi)
        (-value.sum()).backward()
        optimizer.step()
        with torch.no_grad():
            power = (real.square() + imag.square()).sum(
                dim=(1, 2), keepdim=True)
            scale = torch.minimum(
                torch.ones_like(power),
                torch.sqrt(float(p_max) / torch.clamp(power, min=1e-30)),
            )
            real.mul_(scale)
            imag.mul_(scale)
    with torch.no_grad():
        value = _objective(
            theta, real, imag, channels_t, noise, penalty, floor,
            beta_min, alpha, phi)
        best = int(torch.argmax(value).item())
        theta_best = theta[best].detach().cpu().numpy().astype(np.float64)
        beams_best = torch.complex(real[best], imag[best]).detach().cpu().numpy()
    del optimizer, theta, real, imag, channels_t
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    return theta_best, beams_best.astype(np.complex128), float(value[best].item())


def cold_starts(rng: np.random.Generator, starts: int, elements: int,
                antennas: int, users: int, p_max: float):
    theta = rng.uniform(-np.pi, np.pi, (starts, elements))
    beams = (
        rng.standard_normal((starts, antennas, users))
        + 1j * rng.standard_normal((starts, antennas, users))
    )
    norms = np.sqrt(np.sum(np.abs(beams) ** 2, axis=(1, 2), keepdims=True))
    beams *= np.sqrt(p_max) / np.maximum(norms, 1e-30)
    return theta, beams
