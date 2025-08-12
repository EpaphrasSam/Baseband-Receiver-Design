from __future__ import annotations

import numpy as np

from config import SystemConfig
from utils import get_rng
from qam import map_bits_to_qam_symbols, demap_qam_symbols_to_bits
from ofdm import (
    ofdm_modulate_one_symbol,
    ofdm_demodulate_one_symbol,
    logical_indices_to_fft_bins,
)
from channel import generate_rayleigh_channel_taps, apply_channel_time_domain


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed + 42)
    print("Debug | Oracle-ZF on single symbol through channel (no CFO/no noise)")

    # Prepare one OFDM symbol
    k = cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
    data_syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)
    pilots = np.array([1, 1, 1, 1], dtype=np.complex128)
    x_cp = ofdm_modulate_one_symbol(cfg, data_syms, pilots, with_cp=True)

    # Case A: identity channel
    h_id = np.zeros(5, dtype=np.complex128)
    h_id[0] = 1.0 + 0j
    y_id = apply_channel_time_domain(x_cp, h_id)
    y_id_aligned = y_id[0: x_cp.size]
    data_rx_id, _ = ofdm_demodulate_one_symbol(cfg, y_id_aligned, has_cp=True)

    data_logical = cfg.data_subcarrier_indices
    data_bins = logical_indices_to_fft_bins(cfg.fft_size, data_logical)
    X_hat_id = data_rx_id  # H=1 on all bins
    bits_hat_id = demap_qam_symbols_to_bits(X_hat_id, M=cfg.qam_order)
    ber_id = float(np.mean(bits_hat_id != bits))

    print(f"- Identity channel BER: {ber_id:.3e} (expect 0)")

    # Case B: Rayleigh channel with true H
    h = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
    y = apply_channel_time_domain(x_cp, h)
    # Align to start of block; CP removal handles multipath as long as CP ≥ L-1
    y_aligned = y[0: x_cp.size]
    data_rx, _ = ofdm_demodulate_one_symbol(cfg, y_aligned, has_cp=True)

    H = np.fft.fft(h, n=cfg.fft_size)
    H_data = H[data_bins]
    X_hat = data_rx / (H_data + 1e-12)
    bits_hat = demap_qam_symbols_to_bits(X_hat, M=cfg.qam_order)
    ber = float(np.mean(bits_hat != bits))

    # Estimate any residual linear phase slope across subcarriers
    ratio = data_rx / (H_data * (X_hat + 1e-12))
    k = np.array(data_logical, dtype=float)
    phase = np.unwrap(np.angle(ratio))
    coeff = np.polyfit(k, phase, 1)
    slope = coeff[0]

    print(f"- Data logical indices (len={len(data_logical)}): {data_logical[:8]} ... {data_logical[-8:]}")
    print(f"- Data FFT bin indices (len={len(data_bins)}): {data_bins[:8]} ... {data_bins[-8:]}")
    print(f"- Rayleigh oracle-ZF BER: {ber:.3e}")
    print(f"- Residual phase slope across k: {slope:.3e} rad/index (expect ~0)")
    if ber_id == 0.0 and ber < 1e-6:
        print("Status: PASS — mapping correct; channel ZF consistent")
    else:
        print("Status: FAIL — investigate mapping/order or phase slope")


if __name__ == "__main__":
    main()


