from __future__ import annotations

import numpy as np


def sc_metric(r: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    r = np.asarray(r)
    if r.ndim != 1:
        r = r.reshape(-1)
    N = r.size
    if N < 2 * L:
        return np.zeros(0, dtype=np.complex128), np.zeros(0), np.zeros(0)

    a = r[:-L]
    b = r[L:]
    prod = b * np.conj(a)
    pow_a = np.abs(a) ** 2
    pow_b = np.abs(b) ** 2

    w = np.ones(L, dtype=np.float64)
    P = np.convolve(prod, w, mode='valid')
    R = np.convolve(pow_a + pow_b, w, mode='valid')
    M = np.zeros_like(R)
    nz = R > 0
    M[nz] = (np.abs(P[nz]) ** 2) / (R[nz] ** 2)
    return P, R, M


def detect_timing_from_sc(M: np.ndarray) -> int:
    if M.size == 0:
        return 0
    return int(np.argmax(M))


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x.copy()
    w = np.ones(win, dtype=float) / float(win)
    return np.convolve(x, w, mode='same')


def detect_plateau_first(M: np.ndarray, window: int = 4, rel_threshold: float = 0.8) -> int:
    if M.size == 0:
        return 0
    Ms = moving_average(M, window)
    mmax = float(np.max(Ms))
    thr = rel_threshold * mmax
    N = Ms.size
    for i in range(0, N - window + 1):
        if np.all(Ms[i:i + window] >= thr):
            return i
    return int(np.argmax(M))


def estimate_fractional_cfo_from_P(P_at_peak: complex, L: int, Nfft: int) -> float:
    phase = np.angle(P_at_peak)
    eps = float(Nfft * phase / (2.0 * np.pi * L))
    eps_wrapped = ((eps + 0.5) % 1.0) - 0.5
    return eps_wrapped


def correct_cfo_time_domain(r: np.ndarray, eps_sc: float, Nfft: int) -> np.ndarray:
    n = np.arange(r.size, dtype=float)
    rot = np.exp(-1j * 2 * np.pi * eps_sc * n / Nfft)
    return r * rot


def find_plateau_start(M: np.ndarray, d_peak: int, threshold: float = 0.9) -> int:
    d = int(d_peak)
    while d > 0 and M[d] >= threshold:
        d -= 1
    return d + 1


def find_plateau_end(M: np.ndarray, d_peak: int, threshold: float = 0.9) -> int:
    d = int(d_peak)
    N = M.size
    while d < N - 1 and M[d] >= threshold:
        d += 1
    return d - 1


