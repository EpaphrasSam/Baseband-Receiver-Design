from __future__ import annotations

import os
import numpy as np

from config import SystemConfig
from utils import get_rng, ensure_dir
from qam import map_bits_to_qam_symbols, demap_qam_symbols_to_bits
from plots import plot_constellation


def main() -> None:
    cfg = SystemConfig()
    rng = get_rng(cfg.rng_seed)

    # Generate random bits and map to 64-QAM
    num_symbols = 4096
    k = cfg.bits_per_qam_symbol
    bits = rng.integers(0, 2, size=num_symbols * k, dtype=np.uint8)
    syms = map_bits_to_qam_symbols(bits, M=cfg.qam_order)

    # Demap without noise to verify Gray mapping round-trip
    bits_hat = demap_qam_symbols_to_bits(syms, M=cfg.qam_order)
    bit_errors = int(np.sum(bits != bits_hat))
    ber = bit_errors / bits.size

    # Check average symbol energy (should be ~1)
    Es = float(np.mean(np.abs(syms) ** 2))

    # Print concise diagnostics
    print("Phase-0 | 64-QAM mapping sanity check")
    print(f"- Config: N={cfg.fft_size}, CP={cfg.cp_len}, Fs={cfg.sample_rate_hz/1e6:.1f} MHz, M={cfg.qam_order}")
    print(f"- Symbols: {num_symbols:,}, Bits/symbol: {k}")
    print(f"- Avg symbol energy E_s: {Es:.6f} (target ≈ 1.000000)")
    print(f"- Energy abs error: {abs(Es - 1.0):.6f} (tol=5e-3)")
    print(f"- Gray round-trip BER (noiseless): {ber:.3e} (errors={bit_errors})")

    # Save constellation plot
    out_dir = os.path.join("diagnostic_plots")
    ensure_dir(out_dir)
    out_path = os.path.join(out_dir, "phase0_constellation.png")
    plot_constellation(syms, title="64-QAM Constellation (unit-power)", save_path=out_path)
    print(f"- Saved constellation: {out_path}")

    # Acceptance criteria
    ok_energy = abs(Es - 1.0) < 5e-3
    ok_ber = bit_errors == 0
    if ok_energy and ok_ber:
        print("Status: PASS (proceed to Phase-1: OFDM framing & preamble)")
    else:
        print("Status: FAIL — investigate normalization or mapping/demapping.")


if __name__ == "__main__":
    main()


