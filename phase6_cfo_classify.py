from __future__ import annotations

import numpy as np

from config import SystemConfig
from utils import get_rng
from preamble import generate_stf, generate_ltf_tx
from sync import sc_metric, find_plateau_start, estimate_fractional_cfo_from_P, correct_cfo_time_domain
from phase3_integer_cfo_channel_ls import estimate_integer_cfo_via_ltf


def fine_align_ltf(cfg: SystemConfig, r: np.ndarray, coarse_start: int) -> int:
    N = cfg.fft_size
    Ncp = cfg.cp_len
    used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
    search = 32
    best_off = 0
    best_val = -1.0
    for off in range(-search, search + 1):
        s = coarse_start + off
        seg1 = r[s: s + (Ncp + N)]
        seg2 = r[s + (Ncp + N): s + 2 * (Ncp + N)]
        if seg1.size != (Ncp + N) or seg2.size != (Ncp + N):
            continue
        x1 = np.fft.fft(seg1[Ncp:])
        x2 = np.fft.fft(seg2[Ncp:])
        # Coherent energy across used bins
        val = float(np.sum(np.abs(x1[used_bins % N] + x2[used_bins % N])))
        if val > best_val:
            best_val = val
            best_off = off
    return coarse_start + best_off


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed + 10)
    print("Phase-6 | CFO-only classification (STF+LTF)")

    L = 16
    N = cfg.fft_size
    pre_pad = 64
    post_pad = 4 * (cfg.cp_len + N)
    df = cfg.subcarrier_spacing_hz

    # Confusion matrix for integer CFO in {-1,0,1}
    idx = { -1: 0, 0: 1, 1: 2 }
    conf = np.zeros((3, 3), dtype=int)
    resid_list_hz = []
    ltf_eq_list = []

    trials = 1000
    for _ in range(trials):
        stf = generate_stf(cfg)
        ltf_tx = generate_ltf_tx(cfg)
        s = np.concatenate([np.zeros(pre_pad, dtype=np.complex128), stf, ltf_tx, np.zeros(post_pad, dtype=np.complex128)])

        # True CFO
        eps_frac_true = float(rng.uniform(-0.02, 0.02))
        eps_int_true = int(rng.integers(-1, 2))
        n = np.arange(s.size, dtype=float)
        r = s * np.exp(1j * 2 * np.pi * (eps_frac_true + eps_int_true) * n / N)
        # Light noise
        r += (np.sqrt(1e-6/2) * (rng.standard_normal(r.size) + 1j * rng.standard_normal(r.size)))

        # S&C fractional CFO
        P, R, M = sc_metric(r, L)
        d_peak = int(np.argmax(M))
        d0 = find_plateau_start(M, d_peak, threshold=0.9)
        P_sum = np.sum(P[d0:d0 + L])
        eps_frac_hat = estimate_fractional_cfo_from_P(P_sum, L=L, Nfft=N)
        r_frac = correct_cfo_time_domain(r, eps_frac_hat, N)

        # LTF start is known in synthetic build: right after STF
        coarse = pre_pad + len(stf)
        ltf_start = coarse
        r_ltf = r_frac[ltf_start: ltf_start + 2 * (cfg.cp_len + N)]

        # Integer CFO
        m_hat = estimate_integer_cfo_via_ltf(cfg, r_ltf, search_range=1)

        # Residual
        eps_total_hat = eps_frac_hat + m_hat
        eps_res = (eps_frac_true + eps_int_true) - eps_total_hat
        # wrap to [-0.5,0.5)
        eps_res = ((eps_res + 0.5) % 1.0) - 0.5
        resid_list_hz.append(eps_res * df)

        # Update confusion
        if eps_int_true in idx and m_hat in idx:
            conf[idx[eps_int_true], idx[m_hat]] += 1

        # LTF equality at selected offset (after frac correction, no int correction)
        seg1 = r_frac[ltf_start: ltf_start + (cfg.cp_len + N)]
        seg2 = r_frac[ltf_start + (cfg.cp_len + N): ltf_start + 2 * (cfg.cp_len + N)]
        X1 = np.fft.fft(seg1[cfg.cp_len:])
        X2 = np.fft.fft(seg2[cfg.cp_len:])
        used = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices)) % N
        eq_err = float(np.max(np.abs(X1[used] - X2[used])))
        ltf_eq_list.append(eq_err)

    conf_pct = conf / np.maximum(1, conf.sum(axis=1, keepdims=True))
    acc = (conf[0,0] + conf[1,1] + conf[2,2]) / np.sum(conf)
    resid = np.array(resid_list_hz)
    p95 = float(np.percentile(np.abs(resid), 95))
    ltf_eq = float(np.median(ltf_eq_list))

    print("Integer CFO confusion (rows=true -1,0,1; cols=est -1,0,1):")
    print(conf)
    print(f"- Integer CFO accuracy: {acc*100:.2f}%")
    print(f"- Residual CFO |p| 95th percentile: {p95:.1f} Hz")
    print(f"- Median LTF equality max|X1-X2| on used bins: {ltf_eq:.3e}")
    print("Status:", "PASS" if acc > 0.98 and p95 < 6250 else "FAIL")


if __name__ == "__main__":
    main()


