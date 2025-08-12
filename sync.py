from __future__ import annotations

import numpy as np


def sc_metric(r: np.ndarray, L: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute Schmidl & Cox sliding metric over sequence r.

    P(d) = sum_{n=0}^{L-1} r[d+n+L] * conj(r[d+n])
    R(d) = sum_{n=0}^{L-1} (|r[d+n]|^2 + |r[d+n+L]|^2)
    M(d) = |P(d)|^2 / R(d)^2

    Returns (P, R, M) with length len(r) - 2L + 1.
    """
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

    # Moving sum with convolution
    w = np.ones(L, dtype=np.float64)
    P = np.convolve(prod, w, mode='valid')
    R = np.convolve(pow_a + pow_b, w, mode='valid')
    M = np.zeros_like(R)
    nz = R > 0
    M[nz] = (np.abs(P[nz]) ** 2) / (R[nz] ** 2)
    return P, R, M


def detect_timing_from_sc(M: np.ndarray) -> int:
    """Coarse timing from the S&C metric: return index of maximum M(d)."""
    if M.size == 0:
        return 0
    return int(np.argmax(M))


def moving_average(x: np.ndarray, win: int) -> np.ndarray:
    if win <= 1:
        return x.copy()
    w = np.ones(win, dtype=float) / float(win)
    return np.convolve(x, w, mode='same')


def detect_plateau_first(M: np.ndarray, window: int = 4, rel_threshold: float = 0.8) -> int:
    """Return earliest index where M stays above rel_threshold * max(M) for 'window' samples."""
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
    """Estimate fractional CFO (in subcarrier spacings) from P(d_peak).

    angle(P) ≈ 2π ε L / N => ε_hat = N * angle(P) / (2π L)
    """
    # For r[n+L] ≈ r[n] e^{j 2π ε L / N}, P ≈ sum e^{j 2π ε L / N}
    # angle(P) gives +2π ε L / N; fractional CFO estimate in subcarrier spacings:
    phase = np.angle(P_at_peak)
    eps = float(Nfft * phase / (2.0 * np.pi * L))
    # Wrap to principal fractional range [-0.5, 0.5)
    eps_wrapped = ((eps + 0.5) % 1.0) - 0.5
    return eps_wrapped


def correct_cfo_time_domain(r: np.ndarray, eps_sc: float, Nfft: int) -> np.ndarray:
    """Rotate time-domain samples to correct CFO.

    eps_sc is in subcarrier spacings; multiply by exp(-j 2π eps_sc n / N).
    """
    n = np.arange(r.size, dtype=float)
    rot = np.exp(-1j * 2 * np.pi * eps_sc * n / Nfft)
    return r * rot


def find_plateau_start(M: np.ndarray, d_peak: int, threshold: float = 0.9) -> int:
    """Given S&C metric M and a peak index, find the start of the plateau.

    Scans left from d_peak until M falls below threshold, then returns the
    next index. If never falls, returns 0.
    """
    d = int(d_peak)
    while d > 0 and M[d] >= threshold:
        d -= 1
    return d + 1


def find_plateau_end(M: np.ndarray, d_peak: int, threshold: float = 0.9) -> int:
    """Scan right from d_peak until M falls below threshold; return last index above."""
    d = int(d_peak)
    N = M.size
    while d < N - 1 and M[d] >= threshold:
        d += 1
    return d - 1


