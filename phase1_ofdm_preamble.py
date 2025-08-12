from __future__ import annotations

import os
import numpy as np

from config import SystemConfig
from utils import get_rng, ensure_dir
from qam import map_bits_to_qam_symbols, demap_qam_symbols_to_bits
from ofdm import ofdm_modulate_one_symbol, ofdm_demodulate_one_symbol, extract_subcarriers
from preamble import generate_stf, generate_ltf
from plots import plot_constellation


def check_ifft_fft_roundtrip(cfg: SystemConfig, rng: np.random.Generator) -> bool:
    # Generate one random OFDM symbol
    M = cfg.qam_order
    k = cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
    data_syms = map_bits_to_qam_symbols(bits, M=M)
    pilot_syms = np.array([1, 1, 1, 1], dtype=np.complex128)  # BPSK pilots

    x_cp = ofdm_modulate_one_symbol(cfg, data_syms, pilot_syms, with_cp=True)
    # Perfect channel, CP removed correctly
    data_hat, pilot_hat = ofdm_demodulate_one_symbol(cfg, x_cp, has_cp=True)

    # Decision: since there is no noise, demap should be error-free
    bits_hat = demap_qam_symbols_to_bits(data_hat, M=M)
    ber = np.mean(bits != bits_hat)
    print(f"- OFDM round-trip BER: {ber:.3e}")
    return ber == 0.0


def check_cp_handling(cfg: SystemConfig, rng: np.random.Generator) -> bool:
    # Create a random symbol and prepend CP
    M = cfg.qam_order
    k = cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=48 * k, dtype=np.uint8)
    data_syms = map_bits_to_qam_symbols(bits, M=M)
    pilot_syms = np.array([1, 1, 1, 1], dtype=np.complex128)

    x_cp = ofdm_modulate_one_symbol(cfg, data_syms, pilot_syms, with_cp=True)

    # Reference window (remove CP at the nominal boundary)
    x_td_ref = x_cp[cfg.cp_len: cfg.cp_len + cfg.fft_size]
    X_ref = np.fft.fft(x_td_ref)
    data_ref, _ = extract_subcarriers(cfg, X_ref)

    # Shift the FFT window start by 'shift' samples earlier (within CP)
    shift = cfg.cp_len // 2
    start = cfg.cp_len - shift
    end = start + cfg.fft_size
    x_td_shift = x_cp[start:end]
    X_shift = np.fft.fft(x_td_shift)
    data_shift, _ = extract_subcarriers(cfg, X_shift)

    # A right-circular shift of s samples yields phase exp(-j 2π k s / N)
    k_log = np.asarray(cfg.data_subcarrier_indices, dtype=float)
    phase = np.exp(-1j * 2 * np.pi * shift * k_log / cfg.fft_size)
    data_shift_expected = data_ref * phase

    raw_err = np.max(np.abs(data_ref - data_shift))
    corr_err = np.max(np.abs(data_shift_expected - data_shift))
    print(f"- CP circular-invariance raw max error: {raw_err:.3e}")
    print(f"- CP invariance after phase correction max error: {corr_err:.3e}")
    return corr_err < 1e-10


def check_preamble_properties(cfg: SystemConfig) -> bool:
    stf = generate_stf(cfg)
    ltf = generate_ltf(cfg)

    # STF: 10 repeats of length 16 -> autocorrelation at lag 16 should be high
    L = 16
    P = np.sum(stf[L:] * np.conj(stf[:-L]))
    R = np.sum(np.abs(stf[:-L]) ** 2)
    M = (np.abs(P) ** 2) / (R ** 2)
    print(f"- STF Schmidl–Cox metric M (ideal high): {M:.3f}")

    # LTF: two identical N-length symbols
    N = cfg.fft_size
    if ltf.size != 2 * N:
        print("- LTF length unexpected")
        return False
    diff = np.max(np.abs(ltf[:N] - ltf[N:]))
    print(f"- LTF two-symbol equality max error: {diff:.3e}")
    return M > 0.9 and diff < 1e-12


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed + 1)
    print("Phase-1 | OFDM framing & preamble sanity checks")
    print(f"- Config: N={cfg.fft_size}, CP={cfg.cp_len}, Δf={cfg.subcarrier_spacing_hz/1e3:.1f} kHz")

    ok_rt = check_ifft_fft_roundtrip(cfg, rng)
    ok_cp = check_cp_handling(cfg, rng)
    ok_pr = check_preamble_properties(cfg)

    all_ok = ok_rt and ok_cp and ok_pr
    if all_ok:
        print("Status: PASS (proceed to Phase-2: S&C timing + fractional CFO)")
    else:
        print("Status: FAIL — investigate OFDM mapping/CP/preamble generation.")


if __name__ == "__main__":
    main()


