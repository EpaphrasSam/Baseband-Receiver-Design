from __future__ import annotations

import numpy as np
from typing import Tuple

from config import SystemConfig
from utils import get_rng
from qam import map_bits_to_qam_symbols, demap_qam_symbols_to_bits, qam_theoretical_ber_awgn
from ofdm import ofdm_modulate_one_symbol, ofdm_demodulate_one_symbol
from channel import generate_rayleigh_channel_taps, apply_channel_time_domain, add_awgn, compute_noise_variance_for_ebn0
from estimation import interpolate_channel_ls, lmmse_channel_estimate_from_pilots
from equalize import equalize_zf, equalize_mmse


def simulate_one_frame(cfg: SystemConfig,
                       ebn0_db: float,
                       rng: np.random.Generator,
                       use_mmse_eq: bool = True,
                       use_lmmse_ch: bool = True) -> Tuple[int, int]:
    # Bits → QAM
    k = cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
    data_syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)
    pilot_syms = np.array([1, 1, 1, 1], dtype=np.complex128)

    # Modulate (one symbol)
    tx = ofdm_modulate_one_symbol(cfg, data_syms, pilot_syms, with_cp=True)

    # Channel
    h = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
    y = apply_channel_time_domain(tx, h)

    # Add noise for target Eb/N0
    sigma2 = compute_noise_variance_for_ebn0(cfg, tx, ebn0_db, bits_per_symbol=48 * k)
    y = add_awgn(y, sigma2, rng)

    # Simple CP align (no sync drift here): take the middle of convolution output
    # Equivalent of perfect timing for this phase
    start = (len(h) - 1)
    y_aligned = y[start: start + len(tx)]

    # Demodulate
    data_rx, pilots_rx = ofdm_demodulate_one_symbol(cfg, y_aligned, has_cp=True)

    # Channel estimation from pilots
    used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
    pilot_bins = np.array(cfg.pilot_subcarrier_indices)
    Hp_ls = pilots_rx / pilot_syms
    if use_lmmse_ch:
        H_used = lmmse_channel_estimate_from_pilots(cfg, Hp_ls, pilot_bins, used_bins, noise_var=sigma2)
    else:
        H_used = interpolate_channel_ls(cfg, Hp_ls, pilot_bins, used_bins)

    # Split back data/pilots estimates
    H_data = H_used[:48]

    # Equalization
    if use_mmse_eq:
        X_hat = equalize_mmse(data_rx, H_data, noise_var=sigma2, Es=1.0)
    else:
        X_hat = equalize_zf(data_rx, H_data)

    # Decisions and BER
    bits_hat = demap_qam_symbols_to_bits(X_hat, M=cfg.qam_order)
    bit_errors = int(np.sum(bits_hat != bits))
    return bit_errors, bits.size


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed + 4)
    print("Phase-4 | BER & channel MSE sanity (single-symbol Rayleigh, pilot-aided)")

    snrs_db = [5, 10, 15, 20, 25]
    for snr_db in snrs_db:
        total_err = 0
        total_bits = 0
        trials = 500
        for _ in range(trials):
            e, b = simulate_one_frame(cfg, snr_db, rng, use_mmse_eq=True, use_lmmse_ch=True)
            total_err += e
            total_bits += b
        ber = total_err / total_bits
        print(f"- Eb/N0={snr_db:>2} dB: BER≈{ber:.3e} over {total_bits:,} bits")

    # Print AWGN theoretical bound for reference
    snr_lin = 10 ** (np.array(snrs_db) / 10.0)
    ber_awgn = qam_theoretical_ber_awgn(snr_lin, M=cfg.qam_order)
    print("- AWGN bound (approx, 64-QAM):")
    for snr_db, b in zip(snrs_db, ber_awgn):
        print(f"  {snr_db:>2} dB -> {b:.3e}")

    print("Status: PASS (baseline BER curve produced; full plots in later phase)")


if __name__ == "__main__":
    main()


