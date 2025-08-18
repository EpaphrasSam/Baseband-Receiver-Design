from __future__ import annotations

import numpy as np
from typing import Tuple

from config import SystemConfig


def generate_exponential_power_profile(num_taps: int, tau_rms_s: float, sample_rate_hz: float) -> np.ndarray:
    Ts = 1.0 / sample_rate_hz
    l = np.arange(num_taps, dtype=float)
    p = np.exp(-l * Ts / tau_rms_s)
    p = p / np.sum(p)
    return p


def generate_rayleigh_channel_taps(cfg: SystemConfig,
                                   num_taps: int = 5,
                                   tau_rms_s: float = 200e-9,
                                   rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    power = generate_exponential_power_profile(num_taps, tau_rms_s, cfg.sample_rate_hz)
    h = (rng.standard_normal(num_taps) + 1j * rng.standard_normal(num_taps)) * np.sqrt(power / 2.0)
    return h.astype(np.complex128)


def apply_channel_time_domain(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    return np.convolve(x, h)


def add_awgn(x: np.ndarray, noise_variance: float, rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    w = (np.sqrt(noise_variance / 2.0) * (rng.standard_normal(x.size) + 1j * rng.standard_normal(x.size)))
    return x + w


def compute_noise_variance_for_ebn0(cfg: SystemConfig,
                                    tx_time_signal: np.ndarray,
                                    ebn0_db: float,
                                    bits_per_symbol: int) -> float:
    Ps = float(np.mean(np.abs(tx_time_signal) ** 2))
    bits_per_sample = bits_per_symbol / float(cfg.fft_size + cfg.cp_len)
    ebn0_linear = 10 ** (ebn0_db / 10.0)
    Eb = Ps / bits_per_sample
    N0 = Eb / ebn0_linear
    sigma2 = N0  # complex variance equals N0
    return sigma2


def apply_time_varying_channel_time_domain(x: np.ndarray,
                                           h0: np.ndarray,
                                           doppler_hz: float,
                                           sample_rate_hz: float,
                                           rng: np.random.Generator | None = None) -> np.ndarray:
    if rng is None:
        rng = np.random.default_rng()
    L = h0.size
    N = x.size
    thetas = 2 * np.pi * rng.random(L)
    f_l = doppler_hz * np.cos(thetas)
    n = np.arange(N, dtype=float)
    y = np.zeros(N + L - 1, dtype=np.complex128)
    for l in range(L):
        phase = np.exp(1j * 2 * np.pi * f_l[l] * n / sample_rate_hz)
        hl_n = h0[l] * phase
        y[:N] += x * hl_n
    x = np.concatenate([np.array([0.0+0j]), x[:-1]])
    return y


