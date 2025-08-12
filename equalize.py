from __future__ import annotations

import numpy as np


def equalize_zf(Y: np.ndarray, H_hat: np.ndarray) -> np.ndarray:
    """Per-tone ZF equalization: X_hat = Y / H_hat (with small bias for stability)."""
    eps = 1e-12
    return Y / (H_hat + eps)


def equalize_mmse(Y: np.ndarray, H_hat: np.ndarray, noise_var: float, Es: float = 1.0) -> np.ndarray:
    """Per-tone MMSE equalization: G = H*/(|H|^2 + σ^2/Es); X_hat = G * Y."""
    denom = (np.abs(H_hat) ** 2 + noise_var / Es)
    G = np.conj(H_hat) / denom
    return G * Y


