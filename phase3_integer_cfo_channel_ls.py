from __future__ import annotations

import numpy as np

from config import SystemConfig
from utils import get_rng
from preamble import generate_ltf_packet_80211a
from sync import correct_cfo_time_domain
from ofdm import remove_cyclic_prefix, extract_subcarriers, logical_indices_to_fft_bins


def estimate_integer_cfo_via_ltf(cfg: SystemConfig, r_ltf: np.ndarray, search_range: int = 1) -> int:
    N = cfg.fft_size
    cp = cfg.cp_len
    if r_ltf.size == 32 + 2 * N:
        s1_td = r_ltf[32:32 + N]
        s2_td = r_ltf[32 + N:32 + 2 * N]
    elif r_ltf.size == 2 * (N + cp):
        s1_td = r_ltf[cp:cp + N]
        s2_td = r_ltf[N + 2 * cp: N + 2 * cp + N]
    else:
        raise ValueError("Expected GI32+2N or two CP+N LTF symbols.")

    X1 = np.fft.fft(s1_td)
    X2 = np.fft.fft(s2_td)
    Xavg = 0.5 * (X1 + X2)

    used_logical = list(range(-26, 0)) + list(range(1, 27))
    ref_bins = logical_indices_to_fft_bins(N, used_logical)
    Xref = np.zeros(N, dtype=np.complex128)
    signs = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(len(used_logical))], dtype=np.float64)
    Xref[ref_bins] = signs

    best_m = 0
    best_score = -1.0
    for m in range(-search_range, search_range + 1):
        Y_shift = np.roll(Xavg, -m)
        score = np.abs(np.vdot(Xref[ref_bins], Y_shift[ref_bins]))
        if float(score) > best_score:
            best_score = float(score)
            best_m = m
    return int(best_m)


def initial_channel_ls_from_ltf(cfg: SystemConfig, r_ltf: np.ndarray, eps_int: int) -> np.ndarray:
    N = cfg.fft_size
    cp = cfg.cp_len
    if r_ltf.size == 32 + 2 * N:
        s1_td = r_ltf[32:32 + N]
        s2_td = r_ltf[32 + N:32 + 2 * N]
    elif r_ltf.size == 2 * (N + cp):
        s1_td = r_ltf[cp:cp + N]
        s2_td = r_ltf[N + 2 * cp: N + 2 * cp + N]
    else:
        raise ValueError("Expected GI32+2N or two CP+N LTF symbols.")

    X1 = np.fft.fft(s1_td)
    X2 = np.fft.fft(s2_td)
    X1c = np.roll(X1, +eps_int)
    X2c = np.roll(X2, +eps_int)
    X_avg = 0.5 * (X1c + X2c)

    used_all = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(len(used_all))], dtype=np.float64)
    sign_map = {k: signs[i] for i, k in enumerate(used_all)}

    data_bins_vals, pilot_bins_vals = extract_subcarriers(cfg, X_avg)
    data_indices = cfg.data_subcarrier_indices
    pilot_indices = list(cfg.pilot_subcarrier_indices)

    data_signs = np.array([sign_map[k] for k in data_indices], dtype=np.float64)
    pilot_signs = np.array([sign_map[k] for k in pilot_indices], dtype=np.float64)

    H_data = data_bins_vals / data_signs
    H_pilots = pilot_bins_vals / pilot_signs
    H_used = np.concatenate([H_data, H_pilots])
    return H_used


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed + 3)
    print("Phase-3 | Integer CFO via LTF + initial channel LS (synthetic)")

    tx = generate_ltf_packet_80211a(cfg, cp_len_ltf=32)

    eps_frac_sc = 0.016
    eps_int_true = 1
    N = cfg.fft_size
    n = np.arange(tx.size, dtype=float)
    rot = np.exp(1j * 2 * np.pi * (eps_frac_sc / N) * n) * np.exp(1j * 2 * np.pi * (eps_int_true / N) * n)
    r = tx * rot

    w = (np.sqrt(1e-4 / 2) * (rng.standard_normal(r.size) + 1j * rng.standard_normal(r.size)))
    r += w

    r_corr_frac = correct_cfo_time_domain(r, eps_frac_sc, N)

    m_hat = estimate_integer_cfo_via_ltf(cfg, r_corr_frac, search_range=3)
    print(f"- Integer CFO: true={eps_int_true}, est={m_hat}, err={m_hat - eps_int_true}")

    H_used = initial_channel_ls_from_ltf(cfg, r_corr_frac, m_hat)
    if H_used.size > 48:
        H_data = H_used[:48]
        H_pil = H_used[48:]
        scale = np.mean(np.abs(H_pil)) if H_pil.size > 0 else np.mean(np.abs(H_data))
        if scale > 0:
            H_used = H_used / scale
    if r_corr_frac.size == 32 + 2 * N:
        s1_td = r_corr_frac[32:32 + N]
        s2_td = r_corr_frac[32 + N:32 + 2 * N]
    else:
        cp = cfg.cp_len
        s1_td = r_corr_frac[cp:cp + N]
        s2_td = r_corr_frac[N + 2 * cp: N + 2 * cp + N]
    X1 = np.fft.fft(s1_td)
    X2 = np.fft.fft(s2_td)
    X1c = np.roll(X1, +m_hat)
    X2c = np.roll(X2, +m_hat)
    used_all = list(range(-26, 0)) + list(range(1, 27))
    used_bins = logical_indices_to_fft_bins(N, used_all)
    num = float(np.mean(np.abs(X1c[used_bins] - X2c[used_bins]) ** 2))
    den = float(np.mean(np.abs(X1c[used_bins]) ** 2) + 1e-12)
    rel_err = num / den

    mse = float(np.mean((np.abs(H_used) - 1.0) ** 2))
    print(f"- Initial LS channel MSE (should be small near 0 in AWGN): {mse:.3e}")

    ok_cfo = (m_hat == eps_int_true)
    ok_consistency = rel_err < 3e-2
    ok_ls = mse < 7e-2
    if ok_cfo and ok_consistency and ok_ls:
        print("Status: PASS (proceed to Phase-4: pilot LS/MMSE and equalisation)")
    else:
        print("Status: FAIL — refine integer CFO search or LS pipeline.")


if __name__ == "__main__":
    main()


