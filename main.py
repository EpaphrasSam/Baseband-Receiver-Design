from __future__ import annotations

import argparse
import os
import numpy as np

from config import SystemConfig
from utils import ensure_dir, get_rng
from qam import qam_theoretical_ber_awgn, map_bits_to_qam_symbols, demap_qam_symbols_to_bits
from ofdm import ofdm_modulate_one_symbol, ofdm_demodulate_one_symbol
from channel import generate_rayleigh_channel_taps, apply_time_varying_channel_time_domain
from equalize import equalize_mmse

# Phase modules (functions reused)
import phase1_ofdm_preamble as p1
import phase4_ber_mse as p4
import phase5_results as p5
import phase6_frame_ber as p6
import phase2_sc_sync as p2
import phase3_integer_cfo_channel_ls as p3


def run_timing_variance(cfg: SystemConfig) -> None:
    rng = get_rng(cfg.rng_seed + 5)
    eb_list = [5, 7, 9, 11, 13, 15]
    x, var_y = p5.timing_variance_vs_ebn0(cfg, rng, eb_list, trials=2000)
    out = os.path.join("diagnostic_plots", "timing_variance_vs_ebn0.png")
    p5.save_plot(x, [var_y], ["Var(samples)"], "Eb/N0 (dB)", "Timing variance (samples^2)", "S&C timing variance vs Eb/N0", out)
    print(f"[timing] saved {out}")


def run_cfo_residual(cfg: SystemConfig) -> None:
    rng = get_rng(cfg.rng_seed + 5)
    residuals_hz = p5.cfo_residual_hist(cfg, rng, trials=3000)
    out = os.path.join("diagnostic_plots", "cfo_residual_hist.png")
    p5.save_hist(residuals_hz, bins=50, xlabel="Residual CFO (Hz)", ylabel="Count", title="Residual CFO after 2-stage estimate", out_path=out)
    p95 = float(np.percentile(np.abs(residuals_hz), 95))
    print(f"[cfo] |residual| p95 = {p95:.1f} Hz (target < 6250 Hz)")
    print(f"[cfo] saved {out}")


def run_channel_mse(cfg: SystemConfig) -> None:
    rng = get_rng(cfg.rng_seed + 5)
    snr_list = [0, 5, 10, 15, 20, 25]
    xs, mse_ls, mse_mm = p5.channel_mse_vs_snr(cfg, rng, snr_list, trials=500)
    out = os.path.join("diagnostic_plots", "channel_mse_vs_snr.png")
    p5.save_plot(xs, [mse_ls, mse_mm], ["LS interp", "LMMSE"], "SNR (dB)", "MSE", "Channel estimation MSE vs SNR", out)
    print(f"[chan] saved {out}")


def run_ber_vs_awgn(cfg: SystemConfig) -> None:
    rng = get_rng(cfg.rng_seed + 5)
    snr_list = [5, 10, 15, 20, 25]
    xb, ber_meas = p5.ber_vs_snr(cfg, rng, snr_list, frames=50, syms_per_frame=5)
    awgn = qam_theoretical_ber_awgn(10 ** (np.array(snr_list) / 10.0), M=cfg.qam_order)
    out = os.path.join("diagnostic_plots", "ber_vs_awgn.png")
    p5.save_plot(xb, [ber_meas, awgn], ["Measured (Rayleigh)", "AWGN bound"], "Eb/N0 (dB)", "BER", "BER vs AWGN (64-QAM)", out)
    print(f"[ber] saved {out}")


def run_preamble_checks(cfg: SystemConfig) -> None:
    print("[preamble] running Phase-1 sanity checks…")
    p1.main()


def run_single_symbol_baseline(cfg: SystemConfig) -> None:
    print("[baseline] running Phase-4 single-symbol baseline…")
    p4.main()


def run_frame_pipeline(cfg: SystemConfig) -> None:
    print("[frame] running Phase-6 frame pipeline BER…")
    p6.main()


def run_phase2(cfg: SystemConfig) -> None:
    print("[phase2] running S&C timing + fractional CFO demo…")
    p2.main()


def run_phase3(cfg: SystemConfig) -> None:
    print("[phase3] running integer CFO via LTF + LS channel demo…")
    p3.main()


def run_ber_vs_doppler(cfg: SystemConfig, dopplers: list[float] | None = None, trials: int = 50) -> None:
    if dopplers is None:
        dopplers = [0, 25, 50, 75, 100, 150, 200, 300]
    rng = get_rng(cfg.rng_seed + 8)
    bers = []
    for doppler in dopplers:
        total_err = 0
        total_bits = 0
        for _ in range(trials):
            h0 = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
            k = cfg.bits_per_qam_symbol
            bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
            data_syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)
            pilots = np.ones(4, dtype=np.complex128)
            tx = ofdm_modulate_one_symbol(cfg, data_syms, pilots, with_cp=True)
            y = apply_time_varying_channel_time_domain(tx, h0, doppler_hz=doppler, sample_rate_hz=cfg.sample_rate_hz, rng=rng)
            y = y[:tx.size]
            data_rx, _ = ofdm_demodulate_one_symbol(cfg, y, has_cp=True)
            H = np.fft.fft(h0, n=cfg.fft_size)
            used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
            H_used = H[np.mod(used_bins, cfg.fft_size)]
            X_hat = equalize_mmse(data_rx, H_used[:48], noise_var=1e-12, Es=1.0)
            bits_hat = demap_qam_symbols_to_bits(X_hat, M=cfg.qam_order)
            total_err += int(np.sum(bits != bits_hat))
            total_bits += bits.size
        bers.append(total_err / total_bits if total_bits > 0 else 1.0)
    out = os.path.join('diagnostic_plots', 'ber_vs_doppler.png')
    p5.save_plot(np.array(dopplers), [np.array(bers)], ["BER"], "Doppler f_D (Hz)", "BER", "BER vs Doppler (ICI-limited, high SNR)", out)
    print(f"[doppler-ber] saved {out}")


def run_all(cfg: SystemConfig) -> None:
    ensure_dir("diagnostic_plots")
    run_preamble_checks(cfg)
    run_phase2(cfg)
    run_phase3(cfg)
    run_timing_variance(cfg)
    run_cfo_residual(cfg)
    run_channel_mse(cfg)
    run_ber_vs_awgn(cfg)
    run_ber_vs_doppler(cfg)
    run_frame_pipeline(cfg)
    print("[done] artifacts in diagnostic_plots/")


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Run OFDM baseband receiver experiments")
    ap.add_argument("task", nargs="?", default="all",
                    choices=[
                        "all", "preamble", "timing", "cfo", "channel", "ber", "baseline", "frame", "phase2", "phase3", "doppler-ber"
                    ], help="Which experiment to run")
    return ap


def main() -> None:
    cfg = SystemConfig()
    ensure_dir("diagnostic_plots")
    ap = build_arg_parser()
    args = ap.parse_args()
    if args.task == "all":
        run_all(cfg)
    elif args.task == "preamble":
        run_preamble_checks(cfg)
    elif args.task == "timing":
        run_timing_variance(cfg)
    elif args.task == "cfo":
        run_cfo_residual(cfg)
    elif args.task == "channel":
        run_channel_mse(cfg)
    elif args.task == "ber":
        run_ber_vs_awgn(cfg)
    elif args.task == "baseline":
        run_single_symbol_baseline(cfg)
    elif args.task == "frame":
        run_frame_pipeline(cfg)
    elif args.task == "phase2":
        run_phase2(cfg)
    elif args.task == "phase3":
        run_phase3(cfg)
    elif args.task == "doppler-ber":
        run_ber_vs_doppler(cfg)


if __name__ == "__main__":
    main()
