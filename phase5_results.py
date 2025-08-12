from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt

from config import SystemConfig
from utils import get_rng, ensure_dir
from qam import map_bits_to_qam_symbols, demap_qam_symbols_to_bits, qam_theoretical_ber_awgn
from ofdm import ofdm_modulate_one_symbol, ofdm_demodulate_one_symbol
from preamble import generate_stf, generate_ltf_tx
from sync import sc_metric, find_plateau_start, find_plateau_end, estimate_fractional_cfo_from_P, correct_cfo_time_domain
from phase3_integer_cfo_channel_ls import estimate_integer_cfo_via_ltf
from channel import generate_rayleigh_channel_taps, apply_channel_time_domain, add_awgn, apply_time_varying_channel_time_domain
from estimation import lmmse_channel_estimate_from_pilots
from equalize import equalize_mmse


def timing_variance_vs_ebn0(cfg: SystemConfig, rng: np.random.Generator, ebn0_list_db: list[int], trials: int = 2000):
    L = 16
    errs_var = []
    for eb in ebn0_list_db:
        errs = []
        for _ in range(trials):
            stf = generate_stf(cfg)
            s = np.concatenate([np.zeros(64, dtype=complex), stf, np.zeros(64, dtype=complex)])
            Ps = float(np.mean(np.abs(s) ** 2))
            bits_per_sample = (48 * cfg.bits_per_qam_symbol) / (cfg.fft_size + cfg.cp_len)
            sigma2 = (Ps / bits_per_sample) / (10 ** (eb / 10.0))
            w = (np.sqrt(sigma2 / 2) * (rng.standard_normal(s.size) + 1j * rng.standard_normal(s.size)))
            r = s + w
            P, R, M = sc_metric(r, L)
            d_peak = int(np.argmax(M))
            d0 = find_plateau_start(M, d_peak, threshold=0.9)
            errs.append(d0 - 64)
        errs = np.array(errs)
        errs_var.append(np.var(errs))
    x = np.array(ebn0_list_db)
    y = np.array(errs_var)
    return x, y


def cfo_residual_hist(cfg: SystemConfig, rng: np.random.Generator, trials: int = 2000):
    L = 16
    residuals_hz = []
    for _ in range(trials):
        # Build preamble: STF + two LTF symbols with CP
        stf = generate_stf(cfg)
        ltf_tx = generate_ltf_tx(cfg)
        pre_pad = 32
        post_pad = 2 * (cfg.cp_len + cfg.fft_size)
        pre = np.concatenate([np.zeros(pre_pad, dtype=complex), stf, ltf_tx, np.zeros(post_pad, dtype=complex)])
        # Apply CFO: fractional in [-0.4,0.4], integer in [-2,2]
        eps_frac = float(rng.uniform(-0.4, 0.4))
        eps_int = int(rng.integers(-2, 3))
        N = cfg.fft_size
        n = np.arange(pre.size, dtype=float)
        r = pre * np.exp(1j * 2 * np.pi * (eps_frac + eps_int) * n / N)
        # Add light noise
        r += (np.sqrt(1e-4 / 2) * (rng.standard_normal(r.size) + 1j * rng.standard_normal(r.size)))

        # Fractional CFO from STF
        P, R, M = sc_metric(r, L)
        d_peak = int(np.argmax(M))
        d0 = find_plateau_start(M, d_peak, threshold=0.9)
        P_sum = np.sum(P[d0:d0 + 16])
        eps_hat_frac = estimate_fractional_cfo_from_P(P_sum, L=L, Nfft=N)
        r1 = correct_cfo_time_domain(r, eps_hat_frac, N)

        # Integer CFO from LTF: we know exact insertion point after STF
        ltf_start_true = pre_pad + len(stf)
        r_ltf = r1[ltf_start_true: ltf_start_true + 2 * (cfg.cp_len + N)]
        m_hat = estimate_integer_cfo_via_ltf(cfg, r_ltf, search_range=3)

        # Residual
        eps_res = (eps_frac + eps_int) - (eps_hat_frac + m_hat)
        # Wrap to [-0.5,0.5)
        eps_res = ((eps_res + 0.5) % 1.0) - 0.5
        residuals_hz.append(eps_res * cfg.subcarrier_spacing_hz)
    return np.array(residuals_hz)


def channel_mse_vs_snr(cfg: SystemConfig, rng: np.random.Generator, snrs_db: list[int], trials: int = 1000):
    mse_ls = []
    mse_lmmse = []
    for snr_db in snrs_db:
        e_ls = []
        e_mm = []
        for _ in range(trials):
            # One OFDM symbol through channel
            k = cfg.bits_per_qam_symbol
            bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
            data_syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)
            pilots = np.array([1, 1, 1, 1], dtype=complex)
            tx = ofdm_modulate_one_symbol(cfg, data_syms, pilots, with_cp=True)
            h = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
            y = apply_channel_time_domain(tx, h)
            # AWGN
            bits_per_sample = (48 * k) / (cfg.fft_size + cfg.cp_len)
            Ps = float(np.mean(np.abs(tx) ** 2))
            sigma2 = (Ps / bits_per_sample) / (10 ** (snr_db / 10.0))
            y = add_awgn(y, sigma2, rng)
            # Align and FFT
            start = (len(h) - 1)
            y_aligned = y[start: start + len(tx)]
            data_rx, pilots_rx = ofdm_demodulate_one_symbol(cfg, y_aligned, has_cp=True)
            # True H on used bins from FFT of taps
            H_true = np.fft.fft(h, n=cfg.fft_size)
            used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
            H_true_used = H_true[np.mod(used_bins, cfg.fft_size)]
            # LS from pilots + linear interp
            k_p = np.array(cfg.pilot_subcarrier_indices)
            Hp_ls = pilots_rx / pilots
            # Linear interp baseline (real/imag separately)
            k_u = used_bins
            H_ls_all = np.interp(k_u, k_p, Hp_ls.real) + 1j * np.interp(k_u, k_p, Hp_ls.imag)
            # LMMSE
            H_mm_all = lmmse_channel_estimate_from_pilots(cfg, Hp_ls, k_p, k_u, noise_var=sigma2 * cfg.fft_size)
            # MSE
            e_ls.append(np.mean(np.abs(H_ls_all - H_true_used) ** 2))
            e_mm.append(np.mean(np.abs(H_mm_all - H_true_used) ** 2))
        mse_ls.append(np.mean(e_ls))
        mse_lmmse.append(np.mean(e_mm))
    return np.array(snrs_db), np.array(mse_ls), np.array(mse_lmmse)


def ber_vs_snr(cfg: SystemConfig, rng: np.random.Generator, snrs_db: list[int], frames: int = 200, syms_per_frame: int = 10):
    bers = []
    for snr_db in snrs_db:
        total_err = 0
        total_bits = 0
        for _ in range(frames):
            for _ in range(syms_per_frame):
                k = cfg.bits_per_qam_symbol
                bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
                data_syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)
                pilots = np.array([1, 1, 1, 1], dtype=complex)
                tx = ofdm_modulate_one_symbol(cfg, data_syms, pilots, with_cp=True)
                h = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
                y = apply_channel_time_domain(tx, h)
                # AWGN
                bits_per_sample = (48 * k) / (cfg.fft_size + cfg.cp_len)
                Ps = float(np.mean(np.abs(tx) ** 2))
                sigma2 = (Ps / bits_per_sample) / (10 ** (snr_db / 10.0))
                y = add_awgn(y, sigma2, rng)
                # Align and FFT
                start = (len(h) - 1)
                y_aligned = y[start: start + len(tx)]
                data_rx, pilots_rx = ofdm_demodulate_one_symbol(cfg, y_aligned, has_cp=True)
                # LMMSE channel estimate on used
                used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
                k_p = np.array(cfg.pilot_subcarrier_indices)
                Hp_ls = pilots_rx / pilots
                H_u = lmmse_channel_estimate_from_pilots(cfg, Hp_ls, k_p, used_bins, noise_var=sigma2 * cfg.fft_size)
                H_d = H_u[:48]
                X_hat = equalize_mmse(data_rx, H_d, noise_var=sigma2 * cfg.fft_size, Es=1.0)
                bits_hat = demap_qam_symbols_to_bits(X_hat, M=cfg.qam_order)
                total_err += int(np.sum(bits != bits_hat))
                total_bits += bits.size
        bers.append(total_err / total_bits)
    return np.array(snrs_db), np.array(bers)


def save_plot(x, y_list, labels, xlabel, ylabel, title, out_path):
    ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure(dpi=120)
    for y, lab in zip(y_list, labels):
        plt.plot(x, y, marker='o', label=lab)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle=':')
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def save_hist(data, bins, xlabel, ylabel, title, out_path):
    ensure_dir(os.path.dirname(out_path) or ".")
    plt.figure(dpi=120)
    plt.hist(data, bins=bins, edgecolor='k', alpha=0.7)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.title(title)
    plt.grid(True, linestyle=':')
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed + 5)
    print("Phase-5 | Full experiments: timing variance, CFO residual, channel MSE, BER vs AWGN")

    # 1) Timing variance vs Eb/N0
    eb_list = [5, 7, 9, 11, 13, 15]
    x, var_y = timing_variance_vs_ebn0(cfg, rng, eb_list, trials=2000)
    out1 = os.path.join("diagnostic_plots", "timing_variance_vs_ebn0.png")
    save_plot(x, [var_y], ["Var(samples)"], "Eb/N0 (dB)", "Timing variance (samples^2)", "S&C timing variance vs Eb/N0", out1)
    print(f"- Saved: {out1}")

    # 2) CFO residual histogram after two-stage estimator
    residuals_hz = cfo_residual_hist(cfg, rng, trials=3000)
    out2 = os.path.join("diagnostic_plots", "cfo_residual_hist.png")
    save_hist(residuals_hz, bins=50, xlabel="Residual CFO (Hz)", ylabel="Count", title="Residual CFO after 2-stage estimate", out_path=out2)
    p95 = float(np.percentile(np.abs(residuals_hz), 95))
    print(f"- Residual CFO |p| 95th percentile: {p95:.1f} Hz (target < 6250 Hz)")
    print(f"- Saved: {out2}")

    # 3) Channel MSE vs SNR (pilot LS interp vs LMMSE)
    snr_list = [0, 5, 10, 15, 20, 25]
    xs, mse_ls, mse_mm = channel_mse_vs_snr(cfg, rng, snr_list, trials=500)
    out3 = os.path.join("diagnostic_plots", "channel_mse_vs_snr.png")
    save_plot(xs, [mse_ls, mse_mm], ["LS interp", "LMMSE"], "SNR (dB)", "MSE", "Channel estimation MSE vs SNR", out3)
    print(f"- Saved: {out3}")

    # 4) BER curves vs AWGN bound
    snr_list2 = [5, 10, 15, 20, 25]
    xb, ber_meas = ber_vs_snr(cfg, rng, snr_list2, frames=50, syms_per_frame=5)
    ber_awgn = qam_theoretical_ber_awgn(10 ** (np.array(snr_list2) / 10.0), M=cfg.qam_order)
    out4 = os.path.join("diagnostic_plots", "ber_vs_awgn.png")
    save_plot(xb, [ber_meas, ber_awgn], ["Measured (Rayleigh)", "AWGN bound"], "Eb/N0 (dB)", "BER", "BER vs AWGN (64-QAM)", out4)
    print(f"- Saved: {out4}")

    # 5) ICI vs Doppler (EVM sweep with static equalizer)
    dopplers = np.array([0, 25, 50, 75, 100, 150, 200, 300], dtype=float)
    evms = []
    for doppler in dopplers:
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
        X_hat = equalize_mmse(data_rx, H_used[:48], noise_var=1e-9, Es=1.0)
        evm = float(np.mean(np.abs(X_hat - data_syms) ** 2))
        evms.append(evm)
    evms = np.array(evms)
    out5 = os.path.join('diagnostic_plots', 'doppler_evm_vs_fd.png')
    ensure_dir(os.path.dirname(out5) or '.')
    plt.figure(dpi=120)
    plt.plot(dopplers, evms, marker='o')
    plt.xlabel('Doppler f_D (Hz)')
    plt.ylabel('EVM (mean |Xhat - X|^2)')
    plt.title('ICI vs Doppler (static equalizer, single OFDM symbol)')
    plt.grid(True, linestyle=':')
    plt.tight_layout()
    plt.savefig(out5)
    plt.close()
    print(f"- Saved: {out5}")

    print("Status: DONE (plots saved in diagnostic_plots)")


if __name__ == "__main__":
    main()


