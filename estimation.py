from __future__ import annotations

import numpy as np
from typing import Tuple

from config import SystemConfig


def ls_channel_estimate_from_pilots(used_indices: np.ndarray,
                                    pilot_indices: np.ndarray,
                                    Y_used: np.ndarray,
                                    X_pilots: np.ndarray) -> np.ndarray:
    used_bins = np.asarray(used_indices)
    pilot_bins = np.asarray(pilot_indices)
    H_p = Y_used[np.isin(used_bins, pilot_bins)] / X_pilots
    return H_p


def interpolate_channel_ls(cfg: SystemConfig,
                           H_p: np.ndarray,
                           pilot_bins_logical: np.ndarray,
                           used_bins_logical: np.ndarray) -> np.ndarray:
    k_p = pilot_bins_logical.astype(float)
    k_u = used_bins_logical.astype(float)
    H_u_real = np.interp(k_u, k_p, H_p.real)
    H_u_imag = np.interp(k_u, k_p, H_p.imag)
    return H_u_real + 1j * H_u_imag


def lmmse_channel_estimate_from_pilots(cfg: SystemConfig,
                                       H_p_ls: np.ndarray,
                                       pilot_bins_logical: np.ndarray,
                                       used_bins_logical: np.ndarray,
                                       noise_var: float,
                                       tau_rms_s: float = 200e-9) -> np.ndarray:
    k_p = pilot_bins_logical.astype(float)
    k_u = used_bins_logical.astype(float)
    df = cfg.subcarrier_spacing_hz
    def R(delta_k: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + 1j * 2 * np.pi * (delta_k * df) * tau_rms_s)

    Kpp = k_p[None, :] - k_p[:, None]   # shape: (Np, Np)
    Kup = k_u[:, None] - k_p[None, :]   # shape: (Nu, Np)
    R_pp = R(Kpp)
    R_up = R(Kup)

    C_n = noise_var * np.eye(len(k_p), dtype=np.complex128)
    W = R_up @ np.linalg.inv(R_pp + C_n)
    H_u = W @ H_p_ls
    return H_u


