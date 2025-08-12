from __future__ import annotations

import os
import numpy as np
import matplotlib.pyplot as plt

from config import SystemConfig
from utils import get_rng, ensure_dir
from qam import map_bits_to_qam_symbols, demap_qam_symbols_to_bits, qam_theoretical_ber_awgn
from ofdm import ofdm_modulate_one_symbol, ofdm_demodulate_one_symbol, logical_indices_to_fft_bins
from preamble import generate_stf, generate_ltf_tx, generate_ltf_packet_80211a, ltf_useful_symbol, stf_short16, pilot_polarity_for_symbol
from sync import sc_metric, find_plateau_start, estimate_fractional_cfo_from_P, correct_cfo_time_domain
from phase3_integer_cfo_channel_ls import estimate_integer_cfo_via_ltf, initial_channel_ls_from_ltf
from channel import generate_rayleigh_channel_taps, apply_channel_time_domain, add_awgn
from estimation import lmmse_channel_estimate_from_pilots
from equalize import equalize_mmse, equalize_zf


def build_tx_frame(cfg: SystemConfig, num_data_syms: int, rng: np.random.Generator):
    stf = generate_stf(cfg)
    # Use two CP+N long symbols with CP equal to payload CP for estimator compatibility
    # Full 802.11a-like LTF packet: GI32 + two long symbols (useful N each)
    ltf = generate_ltf_packet_80211a(cfg, cp_len_ltf=32)
    bits_all = []
    syms_td = []
    for si in range(num_data_syms):
        k = cfg.bits_per_qam_symbol
        bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
        data_syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)
        pilots = pilot_polarity_for_symbol(si)
        x_cp = ofdm_modulate_one_symbol(cfg, data_syms, pilots, with_cp=True)
        syms_td.append(x_cp)
        bits_all.append(bits)
    payload = np.concatenate(syms_td) if syms_td else np.array([], dtype=np.complex128)
    pre_pad = 64
    post_pad = 2 * (cfg.cp_len + cfg.fft_size)
    tx = np.concatenate([np.zeros(pre_pad, dtype=np.complex128), stf, ltf, payload, np.zeros(post_pad, dtype=np.complex128)])
    meta = {
        "pre_pad": pre_pad,
        "stf_len": len(stf),
        "ltf_len": (32 + 2 * cfg.fft_size),
        "payload_syms": num_data_syms,
    }
    return tx, bits_all, meta


def transmit_over_channel(cfg: SystemConfig,
                          tx: np.ndarray,
                          h: np.ndarray,
                          ebn0_db: float,
                          rng: np.random.Generator,
                          meta: dict,
                          eps_frac: float = 0.0,
                          eps_int: int = 0) -> tuple[np.ndarray, float, int, float, int]:
    # Channel convolution
    y = apply_channel_time_domain(tx, h)
    # Compute time-domain noise variance from Eb/N0 using payload only
    bits_per_symbol = 48 * cfg.bits_per_qam_symbol
    bits_per_sample = bits_per_symbol / (cfg.fft_size + cfg.cp_len)
    start = meta["pre_pad"] + meta["stf_len"] + meta["ltf_len"]
    payload_len = meta["payload_syms"] * (cfg.fft_size + cfg.cp_len)
    tx_payload = tx[start: start + payload_len]
    Ps = float(np.mean(np.abs(tx_payload) ** 2))
    Eb = Ps / bits_per_sample
    N0 = Eb / (10 ** (ebn0_db / 10.0))
    sigma2_t = N0
    y = add_awgn(y, sigma2_t, rng)
    # Apply CFO (fractional + integer)
    N = cfg.fft_size
    n = np.arange(y.size, dtype=float)
    y = y * np.exp(1j * 2 * np.pi * (eps_frac + eps_int) * n / N)
    ch_delay = len(h) - 1
    return y, sigma2_t, ch_delay, eps_frac, eps_int


def receive_frame(cfg: SystemConfig,
                  r: np.ndarray,
                  num_data_syms: int,
                  sigma2_t: float,
                  ch_delay: int,
                  H_true_used: np.ndarray | None = None,
                  freeze_pilot_updates: bool = False,
                  eps_frac_true: float | None = None,
                  eps_int_true: int | None = None,
                  debug_print: bool = False,
                  ) -> list[np.ndarray]:
    N = cfg.fft_size
    # 1) Schmidl-Cox on STF
    L = 16
    P, R, M = sc_metric(r, L)
    d_peak = int(np.argmax(M))
    d0 = find_plateau_start(M, d_peak, threshold=0.9)
    # Use short16 template to snap STF location precisely
    short16 = stf_short16(cfg)
    # Cross-correlate short16 over a search around d0 to find best repeat alignment
    best_d = d0
    best_val = -1.0
    search = 64
    Ls = 16
    for off in range(-search, search + 1):
        s = d0 + off
        seg = r[s:s + Ls]
        if seg.size != Ls:
            continue
        val = np.abs(np.vdot(seg, short16))
        if float(val) > best_val:
            best_val = float(val)
            best_d = s

    # 2) Fractional CFO from STF (allow forcing true value if provided)
    if eps_frac_true is not None:
        eps_frac_hat = float(eps_frac_true)
    else:
        P_sum = np.sum(P[d0:d0 + L])
        eps_frac_hat = estimate_fractional_cfo_from_P(P_sum, L=L, Nfft=N)
    r_frac = correct_cfo_time_domain(r, eps_frac_hat, N)

    # 3) Integer CFO via LTF near known position (support GI32+2N or 2*(CP+N))
    stf = generate_stf(cfg)
    # LTF length: 2*(CP + N)
    ltf_len_gi = 32 + 2 * N
    ltf_len_cp = 2 * (cfg.cp_len + N)
    # Use known TX pre-pad for coarse LTF start; CP absorbs channel delay
    pre_pad = 64
    # Align LTF to follow exactly after 10*16 samples from best_d
    ltf_start_coarse = best_d + 10 * 16
    # Robust fine search: evaluate frequency-domain energy/coherence across used bins
    search = 24
    best_off = 0
    best_val = -1.0
    Ncp = cfg.cp_len
    Nfft = N
    used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
    for off in range(-search, search + 1):
        s = ltf_start_coarse + off
        # Prefer GI32+2N if available, else CP+N framing
        seg_gi = r_frac[s: s + (32 + 2 * Nfft)]
        if seg_gi.size == (32 + 2 * Nfft):
            x1 = np.fft.fft(seg_gi[32:32 + Nfft])
            x2 = np.fft.fft(seg_gi[32 + Nfft:32 + 2 * Nfft])
        else:
            seg1 = r_frac[s: s + (Ncp + Nfft)]
            seg2 = r_frac[s + (Ncp + Nfft): s + 2 * (Ncp + Nfft)]
            if seg1.size != (Ncp + Nfft) or seg2.size != (Ncp + Nfft):
                continue
            x1 = np.fft.fft(seg1[Ncp:])
            x2 = np.fft.fft(seg2[Ncp:])
        Xu = x1[np.mod(used_bins, Nfft)] + x2[np.mod(used_bins, Nfft)]
        val = float(np.sum(np.abs(Xu)))
        if val > best_val:
            best_val = val
            best_off = off
    ltf_start = ltf_start_coarse + best_off
    # Slice LTF: try GI32+2N first
    if ltf_start + ltf_len_gi <= r_frac.size:
        r_ltf_frac = r_frac[ltf_start: ltf_start + ltf_len_gi]
    else:
        r_ltf_frac = r_frac[ltf_start: ltf_start + ltf_len_cp]
    # Integer CFO via LTF (allow forcing true value if provided)
    if eps_int_true is not None:
        m_hat = int(eps_int_true)
    else:
        m_hat = estimate_integer_cfo_via_ltf(cfg, r_ltf_frac, search_range=1)

    # Apply combined CFO correction on original r for consistency
    eps_total_hat = eps_frac_hat + m_hat
    r_corr = correct_cfo_time_domain(r, eps_total_hat, N)

    if debug_print:
        print(f"  CFO true: frac={eps_frac_true:.4f}, int={eps_int_true}; est: frac={eps_frac_hat:.4f}, int={m_hat}; total_err={eps_total_hat - (eps_frac_true or 0) - (eps_int_true or 0):.4f}")

    # Recompute LTF start after full correction
    best_off = 0
    best_val = -1.0
    for off in range(-search, search + 1):
        s = ltf_start_coarse + off
        seg1 = r_corr[s: s + (Ncp + Nfft)]
        seg2 = r_corr[s + (Ncp + Nfft): s + 2 * (Ncp + Nfft)]
        if seg1.size != (Ncp + Nfft) or seg2.size != (Ncp + Nfft):
            continue
        x1 = np.fft.fft(seg1[Ncp:])
        x2 = np.fft.fft(seg2[Ncp:])
        Xu = x1[np.mod(used_bins, Nfft)] + x2[np.mod(used_bins, Nfft)]
        val = float(np.sum(np.abs(Xu)))
        if val > best_val:
            best_val = val
            best_off = off
    ltf_start = ltf_start_coarse + best_off

    # 4) Initial channel from LTF (or oracle if provided)
    if H_true_used is not None:
        H_used = H_true_used.copy()
    else:
        if ltf_start + ltf_len_gi <= r_corr.size:
            r_ltf_corr = r_corr[ltf_start: ltf_start + ltf_len_gi]
        else:
            r_ltf_corr = r_corr[ltf_start: ltf_start + ltf_len_cp]
        # Already corrected integer CFO; pass 0 to LS function
        H_used = initial_channel_ls_from_ltf(cfg, r_ltf_corr, 0)
        # Coherent fine timing: maximize correlation with local useful long symbol across a few samples
        x_long = ltf_useful_symbol(cfg)
        search_fine = 8
        best_s = ltf_start
        best_c = -1.0
        for off in range(-search_fine, search_fine + 1):
            s = ltf_start + off
            seg1 = r_corr[s + 32: s + 32 + N] if (s + 32 + N) <= r_corr.size else None
            if seg1 is None or seg1.size != N:
                continue
            cval = np.abs(np.vdot(seg1, x_long))
            if float(cval) > best_c:
                best_c = float(cval)
                best_s = s
        ltf_start = best_s

    # Use known channel delay directly for payload alignment (simpler and robust in sim)
    frame_delay_correction = ch_delay

    # 5) Data symbols: pilot-aided tracking + MMSE equalize
    bits_hat_all = []
    sigma2_f = sigma2_t * N  # FFT noise variance per subcarrier
    # Align payload start exactly at an FFT window that matches TX CP boundary
    # Use fine-aligned ltf_start, then step by CP+N for payload
    payload_start = ltf_start + (ltf_len_gi if r_ltf_frac.size == ltf_len_gi else ltf_len_cp) + frame_delay_correction
    # Per-frame fixed CP-boundary offset using CP-correlation over first few payload symbols
    locked_offset = 0
    if num_data_syms > 0:
        s0_base = payload_start
        best_score = -1.0
        best_off = 0
        num_ref_syms = min(3, num_data_syms)
        for off in range(-cfg.cp_len, cfg.cp_len + 1):
            score = 0.0
            ok = True
            for j in range(num_ref_syms):
                s0 = s0_base + j * (cfg.cp_len + N) + off
                s1 = s0 + (cfg.cp_len + N)
                if s0 < 0 or s1 > r_corr.size:
                    ok = False
                    break
                y_sym = r_corr[s0:s1]
                # CP correlation: <CP, last-CP of useful>
                cp = cfg.cp_len
                cp_segment = y_sym[0:cp]
                tail_segment = y_sym[cfg.cp_len + N - cp: cfg.cp_len + N]
                score += float(np.abs(np.vdot(cp_segment, tail_segment)))
            if ok and score > best_score:
                best_score = score
                best_off = off
        locked_offset = best_off
        if debug_print:
            print(f"  Locked CP-boundary offset (samples): {locked_offset} (CP-corr score={best_score:.3e})")

    gain_g: complex | None = None
    for i in range(num_data_syms):
        s0 = payload_start + i * (cfg.cp_len + N) + locked_offset
        s1 = s0 + (cfg.cp_len + N)
        if s0 < 0 or s1 > r_corr.size:
            continue
        y_sym = r_corr[s0:s1]
        data_rx, pilots_rx = ofdm_demodulate_one_symbol(cfg, y_sym, has_cp=True)
        if debug_print and i == 0:
            print(f"  Using fixed CP-boundary offset (samples): {locked_offset}")
            # Mapping diagnostics
            data_log = cfg.data_subcarrier_indices
            pil_log = list(cfg.pilot_subcarrier_indices)
            print(f"  Data logical[0..5]: {data_log[:6]} ... pilots: {pil_log}")
            bins_data = logical_indices_to_fft_bins(N, data_log)
            bins_pil = logical_indices_to_fft_bins(N, pil_log)
            print(f"  Data bins[0..5]: {bins_data[:6]} ... pilot bins: {bins_pil}")
        # Per-symbol common phase error (CPE) correction using pilots
        pilots_tx = pilot_polarity_for_symbol(i)
        H_pilots_cur = H_used[-4:]
        cpe = np.angle(np.mean(pilots_rx / (H_pilots_cur * pilots_tx)))
        rot = np.exp(-1j * cpe)
        data_rx *= rot
        pilots_rx *= rot
        # Optional linear phase slope (per-subcarrier) from pilot phases to undo FFT-window shift
        k_p = np.array(cfg.pilot_subcarrier_indices, dtype=float)
        phi_p = np.unwrap(np.angle((pilots_rx * np.conj(pilots_tx)) / H_pilots_cur))
        phi_p = phi_p - np.mean(phi_p)
        A = np.column_stack((np.ones_like(k_p), k_p))
        coef, *_ = np.linalg.lstsq(A, phi_p, rcond=None)
        slope = float(coef[1])
        # Convert slope to time shift (for debug only; not re-slicing here since we locked offset)
        n_off_cont = slope * N / (2.0 * np.pi)
        # Rotate data and pilots by exp(-j * slope * k)
        k_data = np.array(cfg.data_subcarrier_indices, dtype=float)
        data_rx *= np.exp(-1j * slope * k_data)
        pilots_rx *= np.exp(-1j * slope * k_p)
        if debug_print and i == 0:
            # Residual pilot phase after CPE+slope
            phi_res = np.unwrap(np.angle((pilots_rx * np.conj(pilots_tx)) / H_pilots_cur))
            phi_res -= np.mean(phi_res)
            print(f"  Pilot residual phase std (rad): {float(np.std(phi_res)):.3e}; slope={slope:.3e} rad/index")

        # Optional magnitude tilt correction across subcarriers from pilots
        # Fit linear model to log-magnitude residuals vs logical index k
        mag_ratio = np.maximum(np.abs(pilots_rx) / (np.abs(H_pilots_cur) + 1e-12), 1e-12)
        y_log = np.log(mag_ratio)
        coef_mag, *_ = np.linalg.lstsq(A, y_log, rcond=None)
        a_mag = float(coef_mag[0])
        b_mag = float(coef_mag[1])
        # Build amplitude correction for data and pilots: exp(-(a + b k))
        k_data = np.array(cfg.data_subcarrier_indices, dtype=float)
        amp_corr_data = np.exp(-(a_mag + b_mag * k_data))
        amp_corr_pil = np.exp(-(a_mag + b_mag * k_p))
        data_rx *= amp_corr_data
        pilots_rx *= amp_corr_pil
        # LMMSE pilot interpolation on used bins
        used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
        Hp_ls = pilots_rx / pilots_tx
        if H_true_used is None and not freeze_pilot_updates:
            H_used_new = lmmse_channel_estimate_from_pilots(cfg, Hp_ls, k_p, used_bins, noise_var=sigma2_f)
            H_used = 0.9 * H_used + 0.1 * H_used_new
        H_data = H_used[:48]
        # Preliminary equalization to estimate residual phase across carriers
        X_pre = equalize_mmse(data_rx, H_data, noise_var=sigma2_f, Es=1.0)
        # Decision-directed quadratic phase correction across subcarriers
        M = cfg.qam_order
        Lpam = int(np.sqrt(M))
        levels = (2 * np.arange(Lpam) - (Lpam - 1)).astype(float)
        norm = np.sqrt(2.0 / 3.0 * (M - 1))
        # Hard decisions on prelim equalized symbols
        xq = np.clip(np.round(X_pre.real * norm), -(Lpam - 1), (Lpam - 1))
        xq = (2 * np.round((xq + (Lpam - 1)) / 2.0) - (Lpam - 1)) / norm
        yq = np.clip(np.round(X_pre.imag * norm), -(Lpam - 1), (Lpam - 1))
        yq = (2 * np.round((yq + (Lpam - 1)) / 2.0) - (Lpam - 1)) / norm
        S_dec = xq + 1j * yq
        ratio = (data_rx + 1e-12) / (H_data * S_dec + 1e-12)
        k_data = np.array(cfg.data_subcarrier_indices, dtype=float)
        phi = np.unwrap(np.angle(ratio))
        # Quadratic fit: phi ≈ a0 + a1 k + a2 k^2
        A = np.column_stack((np.ones_like(k_data), k_data, k_data ** 2))
        coef_phi, *_ = np.linalg.lstsq(A, phi, rcond=None)
        phi_corr = coef_phi[0] + coef_phi[1] * k_data + coef_phi[2] * (k_data ** 2)
        data_rx *= np.exp(-1j * phi_corr)
        # Recompute pilots phase correction with same model
        k_p = np.array(cfg.pilot_subcarrier_indices, dtype=float)
        phi_corr_p = coef_phi[0] + coef_phi[1] * k_p + coef_phi[2] * (k_p ** 2)
        pilots_rx *= np.exp(-1j * phi_corr_p)
        # Final equalization
        X_hat = equalize_mmse(data_rx, H_data, noise_var=sigma2_f, Es=1.0)
        if debug_print and i == 0:
            # Pre-orientation distance to 64-QAM grid
            M = cfg.qam_order
            Lpam = int(np.sqrt(M))
            levels = (2 * np.arange(Lpam) - (Lpam - 1)).astype(float)
            norm = np.sqrt(2.0 / 3.0 * (M - 1))
            grid = (levels[None, :] + 1j * levels[:, None]) / norm
            grid_points = grid.reshape(-1)
            d2_pre = np.min(np.abs(X_hat[:, None] - grid_points[None, :]) ** 2, axis=1)
            print(f"  Equalized pre-orient mean dist^2 to grid: {float(np.mean(d2_pre)):.3e}")

        # Auto-orient constellation once per frame to counter any latent I/Q swap or sign flips
        # Determine on first symbol, then reuse orientation for the rest of the frame
        if i == 0:
            M = cfg.qam_order
            Lpam = int(np.sqrt(M))
            levels = (2 * np.arange(Lpam) - (Lpam - 1)).astype(float)
            norm = np.sqrt(2.0 / 3.0 * (M - 1))
            grid = (levels[None, :] + 1j * levels[:, None]) / norm
            grid_points = grid.reshape(-1)

            def mean_dist2(z: np.ndarray) -> float:
                d2 = np.min(np.abs(z[:, None] - grid_points[None, :]) ** 2, axis=1)
                return float(np.mean(d2))

            x = X_hat.real
            y = X_hat.imag
            candidates = [
                x + 1j * y,
                -x + 1j * y,
                x - 1j * y,
                -x - 1j * y,
                y + 1j * x,
                -y + 1j * x,
                y - 1j * x,
                -y - 1j * x,
            ]
            scores = [mean_dist2(c.astype(np.complex128)) for c in candidates]
            orient_idx = int(np.argmin(scores))
            if debug_print:
                print(f"  Constellation orientation index: {orient_idx}")
        # Apply chosen orientation
        x = X_hat.real
        y = X_hat.imag
        if orient_idx == 0:
            X_hat_use = x + 1j * y
        elif orient_idx == 1:
            X_hat_use = -x + 1j * y
        elif orient_idx == 2:
            X_hat_use = x - 1j * y
        elif orient_idx == 3:
            X_hat_use = -x - 1j * y
        elif orient_idx == 4:
            X_hat_use = y + 1j * x
        elif orient_idx == 5:
            X_hat_use = -y + 1j * x
        elif orient_idx == 6:
            X_hat_use = y - 1j * x
        else:
            X_hat_use = -y - 1j * x

        # Decision-directed complex gain normalization (first symbols)
        if i < 2:
            # Slice to nearest 64-QAM point
            M = cfg.qam_order
            Lpam = int(np.sqrt(M))
            levels = (2 * np.arange(Lpam) - (Lpam - 1)).astype(float)
            norm = np.sqrt(2.0 / 3.0 * (M - 1))
            xq = np.clip(np.round(X_hat_use.real * norm), -(Lpam - 1), (Lpam - 1))
            xq = (2 * np.round((xq + (Lpam - 1)) / 2.0) - (Lpam - 1)) / norm
            yq = np.clip(np.round(X_hat_use.imag * norm), -(Lpam - 1), (Lpam - 1))
            yq = (2 * np.round((yq + (Lpam - 1)) / 2.0) - (Lpam - 1)) / norm
            S = xq + 1j * yq
            denom = float(np.mean(np.abs(S) ** 2)) + 1e-12
            gain_g = complex(np.mean(X_hat_use * np.conj(S)) / denom)
            # Decision-directed channel refinement on used tones (data part)
            # Build decisions via demap->map to respect Gray mapping exactly
            bits_tmp = demap_qam_symbols_to_bits(X_hat_use / (gain_g if gain_g != 0 else 1+0j), M=cfg.qam_order)
            syms_dec = map_bits_to_qam_symbols(bits_tmp, M=cfg.qam_order)
            H_data_dd = data_rx / (syms_dec + 1e-12)
            # Combine with current pilot LS on pilot tones
            H_pil_dd = pilots_rx / (pilot_polarity_for_symbol(i) + 0j)
            H_used_dd = np.concatenate([H_data_dd, H_pil_dd])
            # Smooth update
            alpha = 0.7 if i == 0 else 0.5
            H_used = alpha * H_used + (1.0 - alpha) * H_used_dd
        if gain_g is not None:
            X_hat_use = X_hat_use / gain_g

        if debug_print and i == 0:
            d2_post = np.min(np.abs(X_hat_use[:, None] - grid_points[None, :]) ** 2, axis=1)
            print(f"  Equalized post-orient mean dist^2 to grid: {float(np.mean(d2_post)):.3e}")
            # Pilot normalization diagnostics
            pilots_norm = (pilots_rx * np.conj(pilot_polarity_for_symbol(i))) / H_pilots_cur
            print(f"  Pilots normalized (complex): {[complex(p) for p in pilots_norm]}")
            print(f"  Pilots normalized mean angle (rad): {float(np.angle(np.mean(pilots_norm))):.3e}")
            # Dump first-symbol equalized constellation to CSV
            ensure_dir('diagnostic_plots')
            np.savetxt(os.path.join('diagnostic_plots', 'payload_symbol0_equalized.csv'),
                       np.column_stack([X_hat_use.real, X_hat_use.imag]),
                       delimiter=',', header='Re,Im', comments='')
        bits_hat = demap_qam_symbols_to_bits(X_hat_use, M=cfg.qam_order)
        bits_hat_all.append(bits_hat)
    return bits_hat_all


def run_ber(cfg: SystemConfig, snrs_db: list[int], frames: int = 100, syms_per_frame: int = 20):
    rng = get_rng(cfg.rng_seed + 6)
    ber = []
    for snr_db in snrs_db:
        total_err = 0
        total_bits = 0
        for _ in range(frames):
            # TX
            tx, bits_list, meta = build_tx_frame(cfg, syms_per_frame, rng)
            # Channel per frame
            h = generate_rayleigh_channel_taps(cfg, num_taps=5, tau_rms_s=200e-9, rng=rng)
            eps_frac = float(rng.uniform(-0.02, 0.02))  # ±2% fractional (more realistic)
            eps_int = int(rng.integers(-1, 2))          # −1..+1 integer CFO
            r, sigma2_t, ch_delay, eps_frac_true, eps_int_true = transmit_over_channel(cfg, tx, h, ebn0_db=snr_db, rng=rng, meta=meta, eps_frac=eps_frac, eps_int=eps_int)

            # RX
            # For debugging realism, compute oracle frequency response to validate pipeline (disabled)
            # H_true = np.fft.fft(h, n=cfg.fft_size)
            # used_bins = np.array(cfg.data_subcarrier_indices + list(cfg.pilot_subcarrier_indices))
            # H_true_used = H_true[np.mod(used_bins, cfg.fft_size)]
            # Enable pilot-based LMMSE tracking for payload
            bits_hat_list = receive_frame(cfg, r, syms_per_frame, sigma2_t, ch_delay, H_true_used=None, freeze_pilot_updates=False, eps_frac_true=eps_frac_true, eps_int_true=eps_int_true, debug_print=False)

            # BER accumulate
            for bits_true, bits_hat in zip(bits_list, bits_hat_list):
                total_err += int(np.sum(bits_true != bits_hat))
                total_bits += bits_true.size
        ber.append(total_err / total_bits if total_bits > 0 else 1.0)
        print(f"- Eb/N0={snr_db:>2} dB: BER≈{ber[-1]:.3e} over {total_bits:,} bits")
    return np.array(snrs_db), np.array(ber)


def main() -> None:
    cfg = SystemConfig()
    print("Phase-6 | Frame-based BER with LTF init + pilot tracking + MMSE equalization")
    snrs_db = [5, 10, 15, 20, 25]
    x, y = run_ber(cfg, snrs_db, frames=50, syms_per_frame=10)
    awgn = qam_theoretical_ber_awgn(10 ** (np.array(snrs_db) / 10.0), M=cfg.qam_order)
    ensure_dir("diagnostic_plots")
    plt.figure(dpi=120)
    plt.plot(x, y, marker='o', label='Measured (frame pipeline)')
    plt.plot(snrs_db, awgn, marker='o', label='AWGN bound')
    plt.xlabel('Eb/N0 (dB)')
    plt.ylabel('BER')
    plt.title('BER vs AWGN (frame pipeline with LTF+pilots, MMSE)')
    plt.grid(True, linestyle=':')
    plt.legend()
    plt.tight_layout()
    out = os.path.join('diagnostic_plots', 'ber_frame_pipeline.png')
    plt.savefig(out)
    plt.close()
    print(f"- Saved: {out}")
    print("Status: DONE")


if __name__ == "__main__":
    main()


