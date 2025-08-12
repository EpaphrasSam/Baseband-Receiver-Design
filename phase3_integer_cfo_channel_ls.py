from __future__ import annotations

import numpy as np

from config import SystemConfig
from utils import get_rng
from preamble import generate_ltf_tx
from sync import correct_cfo_time_domain
from ofdm import remove_cyclic_prefix, extract_subcarriers, logical_indices_to_fft_bins


def estimate_integer_cfo_via_ltf(cfg: SystemConfig, r_ltf: np.ndarray, search_range: int = 1) -> int:
    """Estimate integer CFO using time-domain correlation between two LTF symbols.

    Remove CP from each LTF symbol to obtain s1_td and s2_td (each length N).
    Under CFO ε (in subcarrier spacings), the phase between corresponding samples
    contains a rotation of 2π ε (N+CP)/N. Therefore:

        ε_total ≈ (N / (2π (N+CP))) · angle( Σ_n s2[n] · conj(s1[n]) )

    The integer CFO estimate is round(ε_total), clamped to [-search_range, +search_range].
    """
    N = cfg.fft_size
    cp = cfg.cp_len
    # Support either 802.11a-style GI32 + two long symbols (size 32+2N) or two (CP+N) windows
    if r_ltf.size == 32 + 2 * N:
        s1_td = r_ltf[32:32 + N]
        s2_td = r_ltf[32 + N:32 + 2 * N]
    elif r_ltf.size == 2 * (N + cp):
        s1_td = r_ltf[cp:cp + N]
        s2_td = r_ltf[N + cp: N + cp + N]
    else:
        raise ValueError("Expected GI32+2N or two CP+N LTF symbols.")

    # Use known LTF frequency pattern as reference; compare averaged spectrum to shifted reference
    X1 = np.fft.fft(s1_td)
    X2 = np.fft.fft(s2_td)
    Xavg = 0.5 * (X1 + X2)

    # Build reference LTF pattern: alternating ±1 on used tones in logical order
    used_logical = list(range(-26, 0)) + list(range(1, 27))
    ref_bins = logical_indices_to_fft_bins(N, used_logical)
    Xref = np.zeros(N, dtype=np.complex128)
    signs = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(len(used_logical))], dtype=np.float64)
    Xref[ref_bins] = signs

    best_m = 0
    best_score = -1.0
    for m in range(-search_range, search_range + 1):
        # If true CFO is +m, received spectrum is circularly shifted by -m.
        # To hypothesize correction +m, shift received by +m -> roll by -m to compare to reference.
        Y_shift = np.roll(Xavg, -m)
        score = np.abs(np.vdot(Xref[ref_bins], Y_shift[ref_bins]))
        if float(score) > best_score:
            best_score = float(score)
            best_m = m
    return int(best_m)


def initial_channel_ls_from_ltf(cfg: SystemConfig, r_ltf: np.ndarray, eps_int: int) -> np.ndarray:
    """After integer CFO correction, compute LS channel estimate H_k from LTF.

    Assumes LTF transmitted with unit values on used subcarriers."""
    N = cfg.fft_size
    cp = cfg.cp_len
    if r_ltf.size == 32 + 2 * N:
        s1_td = r_ltf[32:32 + N]
        s2_td = r_ltf[32 + N:32 + 2 * N]
    elif r_ltf.size == 2 * (N + cp):
        s1_td = r_ltf[cp:cp + N]
        s2_td = r_ltf[N + cp: N + cp + N]
    else:
        raise ValueError("Expected GI32+2N or two CP+N LTF symbols.")

    # Correct integer CFO per symbol relative to its own start (no absolute index bias)
    n = np.arange(N, dtype=float)
    rot = np.exp(-1j * 2 * np.pi * eps_int * n / N)
    X1 = np.fft.fft(s1_td * rot)
    X2 = np.fft.fft(s2_td * rot)
    X_avg = 0.5 * (X1 + X2)

    # Divide out known LTF pattern (alternating ±1 on used tones)
    used_all = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1.0 if (i % 2 == 0) else -1.0 for i in range(len(used_all))], dtype=np.float64)
    sign_map = {k: signs[i] for i, k in enumerate(used_all)}

    # Extract in config-defined order and divide by sign per tone
    data_bins_vals, pilot_bins_vals = extract_subcarriers(cfg, X_avg)
    data_indices = cfg.data_subcarrier_indices
    pilot_indices = list(cfg.pilot_subcarrier_indices)

    # Build sign arrays aligned with extracted orders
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

    # Synthesize two LTF symbols (TX known)
    tx = generate_ltf_tx(cfg)

    # Apply combined CFO: use previous fractional example plus an integer offset
    eps_frac_sc = 0.016  # ~0.016 subcarrier spacing (~5 kHz)
    eps_int_true = 1      # integer CFO (1 subcarrier)
    N = cfg.fft_size
    n = np.arange(tx.size, dtype=float)
    rot = np.exp(1j * 2 * np.pi * (eps_frac_sc / N) * n) * np.exp(1j * 2 * np.pi * (eps_int_true / N) * n)
    r = tx * rot

    # Add small noise
    w = (np.sqrt(1e-4 / 2) * (rng.standard_normal(r.size) + 1j * rng.standard_normal(r.size)))
    r += w

    # First, pretend fractional CFO already corrected (remove known frac for this test)
    r_corr_frac = correct_cfo_time_domain(r, eps_frac_sc, N)

    # Estimate integer CFO via search
    m_hat = estimate_integer_cfo_via_ltf(cfg, r_corr_frac, search_range=3)
    print(f"- Integer CFO: true={eps_int_true}, est={m_hat}, err={m_hat - eps_int_true}")

    # LS channel estimate on used subcarriers after integer CFO correction
    H_used = initial_channel_ls_from_ltf(cfg, r_corr_frac, m_hat)
    # Expect near 1 on used tones, excluding DC/unused; check magnitude only
    mse = float(np.mean(np.abs(np.abs(H_used) - 1.0) ** 2))
    print(f"- Initial LS channel MSE (should be small near 0 in AWGN): {mse:.3e}")

    ok_cfo = (m_hat == eps_int_true)
    ok_ls = mse < 1e-2
    if ok_cfo and ok_ls:
        print("Status: PASS (proceed to Phase-4: pilot LS/MMSE and equalisation)")
    else:
        print("Status: FAIL — refine integer CFO search or LS pipeline.")


if __name__ == "__main__":
    main()


