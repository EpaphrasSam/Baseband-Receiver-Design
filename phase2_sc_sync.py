from __future__ import annotations

import os
import numpy as np

from config import SystemConfig
from utils import get_rng, ensure_dir
from preamble import generate_stf
from sync import (
    sc_metric,
    detect_timing_from_sc,
    estimate_fractional_cfo_from_P,
    correct_cfo_time_domain,
    find_plateau_start,
    find_plateau_end,
    detect_plateau_first,
)


def synthesize_preamble_burst(cfg: SystemConfig, cfo_hz: float = 0.0, snr_db: float = 30.0) -> tuple[np.ndarray, int]:
    """Create a receive-like preamble sequence: noise + CFO applied.

    Returns (r, true_start_idx) where true_start_idx is where STF begins.
    """
    rng = get_rng(cfg.rng_seed + 2)
    stf = generate_stf(cfg)
    pre_pad = 64
    post_pad = 64
    s = np.concatenate([np.zeros(pre_pad, dtype=np.complex128), stf, np.zeros(post_pad, dtype=np.complex128)])

    # Apply CFO (time-domain rotation): exp(+j 2π f_off n / Fs) = exp(+j 2π (ε/N) n)
    n = np.arange(s.size, dtype=float)
    eps = cfo_hz / cfg.subcarrier_spacing_hz  # in subcarrier spacings
    s_cfo = s * np.exp(1j * 2 * np.pi * eps * n / cfg.fft_size)

    # Add AWGN per complex dim with SNR per sample ~ snr_db (unit signal power where nonzero)
    noise_var = 10 ** (-snr_db / 10.0)
    w = (np.sqrt(noise_var / 2) * (rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size)))
    r = s_cfo + w
    return r, pre_pad


def main() -> None:
    cfg = SystemConfig()
    print("Phase-2 | S&C timing + fractional CFO (synthetic preamble)")
    print(f"- Config: N={cfg.fft_size}, CP={cfg.cp_len}, Δf={cfg.subcarrier_spacing_hz/1e3:.1f} kHz")

    # Synthesize with a known CFO to test estimator
    true_cfo_hz = 5000.0  # ~1.6% of subcarrier spacing
    r, start_idx = synthesize_preamble_burst(cfg, cfo_hz=true_cfo_hz, snr_db=35.0)

    L = 16
    P, R, M = sc_metric(r, L)
    # Find longest contiguous region above threshold and pick its start
    Mmax = float(np.max(M))
    thr = 0.90 * Mmax
    above = np.where(M >= thr)[0]
    if above.size == 0:
        d_abs = int(np.argmax(M))
        region = (d_abs, d_abs)
    else:
        # Split into contiguous runs
        splits = np.where(np.diff(above) > 1)[0]
        starts = np.r_[0, splits + 1]
        ends = np.r_[splits, above.size - 1]
        lengths = ends - starts + 1
        best = int(np.argmax(lengths))
        region = (int(above[starts[best]]), int(above[ends[best]]))
        d_abs = region[0]
    print(f"- Timing: true start={start_idx}, detected d={d_abs}, error={d_abs - start_idx}")
    print(f"- M plateau (>=0.9 max) region: {region[0]}..{region[1]} (len={region[1]-region[0]+1})")

    # Fractional CFO: average P(d) phase over plateau to reduce bias/noise
    d_start, d_end = region
    # Trim 1L from each end to avoid boundary artifacts if possible
    trim = 1  # now using new R(d), less trimming
    d0 = max(d_start + trim, d_start)
    d1 = max(d0, min(d_end - trim, d_end))
    P_sum = np.sum(P[d0:d1 + 1]) if d1 >= d0 else P[int(np.argmax(M))]
    eps_hat = estimate_fractional_cfo_from_P(P_sum, L=L, Nfft=cfg.fft_size)
    cfo_hat_hz = eps_hat * cfg.subcarrier_spacing_hz
    print(f"- CFO: true={true_cfo_hz:.1f} Hz, est={cfo_hat_hz:.1f} Hz, err={cfo_hat_hz - true_cfo_hz:.1f} Hz")

    # Correct CFO and re-evaluate metric sharpness at plateau start
    r_corr = correct_cfo_time_domain(r, eps_hat, cfg.fft_size)
    P2, R2, M2 = sc_metric(r_corr, L)
    idx = min(d_abs, M2.size - 1, M.size - 1)
    M_gain = float(M2[idx] - M[idx])
    print(f"- Metric improvement at detected start after CFO correction: {M_gain:.3e}")

    # Simple acceptance: small timing error and CFO error << Δf
    ok_timing = abs(d_abs - start_idx) <= 1
    ok_cfo = abs(cfo_hat_hz - true_cfo_hz) < 0.05 * cfg.subcarrier_spacing_hz
    if ok_timing and ok_cfo:
        print("Status: PASS (proceed to Phase-3: integer CFO via LTF + initial channel LS)")
    else:
        print("Status: FAIL — refine S&C or CFO fractional estimator.")


if __name__ == "__main__":
    main()


