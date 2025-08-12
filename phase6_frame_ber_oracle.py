from __future__ import annotations

import numpy as np

from config import SystemConfig
from utils import get_rng
from qam import qam_theoretical_ber_awgn
from phase6_frame_ber import (
    build_tx_frame,
    transmit_over_channel,
    receive_frame,
)


def run_ber_oracle(cfg: SystemConfig, snrs_db: list[int], frames: int = 50, syms_per_frame: int = 10):
    rng = get_rng(cfg.rng_seed + 7)
    ber = []
    for snr_db in snrs_db:
        total_err = 0
        total_bits = 0
        for _ in range(frames):
            tx, bits_list, meta = build_tx_frame(cfg, syms_per_frame, rng)
            # Channel
            from channel import generate_rayleigh_channel_taps
            h = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
            eps_frac = float(rng.uniform(-0.02, 0.02))
            eps_int = int(rng.integers(-1, 2))
            r, sigma2_t, ch_delay, eps_frac_true, eps_int_true = transmit_over_channel(cfg, tx, h, ebn0_db=snr_db, rng=rng, meta=meta, eps_frac=eps_frac, eps_int=eps_int)

            # Oracle H on used bins
            H_true = np.fft.fft(h, n=cfg.fft_size)
            used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
            H_true_used = H_true[np.mod(used_bins, cfg.fft_size)]

            bits_hat_list = receive_frame(cfg, r, syms_per_frame, sigma2_t, ch_delay, H_true_used=H_true_used, freeze_pilot_updates=True, eps_frac_true=eps_frac_true, eps_int_true=eps_int_true, debug_print=False)
            for bits_true, bits_hat in zip(bits_list, bits_hat_list):
                total_err += int(np.sum(bits_true != bits_hat))
                total_bits += bits_true.size
        ber.append(total_err / total_bits if total_bits > 0 else 1.0)
        print(f"- Eb/N0={snr_db:>2} dB: BER≈{ber[-1]:.3e} over {total_bits:,} bits (oracle)")
    return np.array(snrs_db), np.array(ber)


def main() -> None:
    cfg = SystemConfig()
    print("Phase-6 (oracle) | Frame BER using true channel (diagnostic)")
    snrs_db = [5, 10, 15, 20, 25]
    run_ber_oracle(cfg, snrs_db, frames=30, syms_per_frame=8)
    awgn = qam_theoretical_ber_awgn(10 ** (np.array(snrs_db) / 10.0), M=cfg.qam_order)
    print("- AWGN bound:")
    for s, b in zip(snrs_db, awgn):
        print(f"  {s:>2} dB -> {b:.3e}")


if __name__ == "__main__":
    main()


