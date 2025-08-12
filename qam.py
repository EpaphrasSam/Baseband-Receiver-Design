from __future__ import annotations

from typing import Tuple
import numpy as np


def _qam_normalization_factor(M: int) -> float:
    """Return sqrt(E_s) for an unnormalized square M-QAM with odd levels.

    For standard square M-QAM with constellation points at odd integers
    along each axis (±1, ±3, ..., ±(√M-1)), the average energy is:
        E_s = 2/3 * (M - 1)
    """
    if int(np.sqrt(M)) ** 2 != M:
        raise ValueError("M must be a perfect square for square QAM.")
    return float(np.sqrt(2.0 / 3.0 * (M - 1)))


def _gray_to_binary(gray: np.ndarray) -> np.ndarray:
    """Vectorized Gray-to-binary conversion for non-negative integers."""
    b = gray.astype(np.int64).copy()
    b ^= (b >> 1)
    b ^= (b >> 2)
    b ^= (b >> 4)
    return b


def _binary_to_gray(binary: np.ndarray) -> np.ndarray:
    """Vectorized binary-to-Gray conversion for non-negative integers."""
    b = binary.astype(np.int64)
    return b ^ (b >> 1)


def map_bits_to_qam_symbols(bits: np.ndarray, M: int = 64) -> np.ndarray:
    """Map bits (Gray) to complex M-QAM symbols with unit average energy.

    Parameters
    - bits: shape (N_bits,), dtype uint8/bool, values in {0,1}
    - M: constellation size (square), default 64

    Returns
    - symbols: shape (N_syms,), dtype complex128, avg |s|^2 ≈ 1
    """
    bits = np.asarray(bits, dtype=np.uint8)
    k = int(np.log2(M))
    if bits.size % k != 0:
        raise ValueError(f"Number of bits ({bits.size}) not divisible by {k} for {M}-QAM.")

    sqrt_M = int(np.sqrt(M))
    symbols_count = bits.size // k
    b = bits.reshape(symbols_count, k)

    # Split into I and Q Gray-coded 3-bit indices
    bI = b[:, 0:3]
    bQ = b[:, 3:6]

    weights = np.array([4, 2, 1], dtype=np.int64)
    gI = (bI @ weights).astype(np.int64)
    gQ = (bQ @ weights).astype(np.int64)

    # Convert Gray indices to binary indices 0..(sqrt_M-1)
    iI = _gray_to_binary(gI)
    iQ = _gray_to_binary(gQ)

    # Map indices to odd PAM levels in [-(L-1), ..., +(L-1)] with step 2
    L = sqrt_M
    aI = 2 * iI - (L - 1)
    aQ = 2 * iQ - (L - 1)

    # Normalize to unit average symbol energy
    norm = _qam_normalization_factor(M)
    symbols = (aI.astype(np.float64) + 1j * aQ.astype(np.float64)) / norm
    return symbols


def demap_qam_symbols_to_bits(symbols: np.ndarray, M: int = 64) -> np.ndarray:
    """Demap complex M-QAM symbols (unit-power) back to Gray-coded bits.

    Parameters
    - symbols: shape (N_syms,), dtype complex64/complex128
    - M: constellation size

    Returns
    - bits: shape (N_syms * log2(M),), dtype uint8, values in {0,1}
    """
    syms = np.asarray(symbols)
    if syms.ndim != 1:
        syms = syms.reshape(-1)

    k = int(np.log2(M))
    sqrt_M = int(np.sqrt(M))
    norm = _qam_normalization_factor(M)

    # Scale back to odd PAM grid
    x = syms.real * norm
    y = syms.imag * norm

    # Quantize to nearest indices 0..(sqrt_M-1)
    # index ≈ round((val + (L-1)) / 2)
    L = sqrt_M
    iI = np.clip(np.round((x + (L - 1)) / 2.0), 0, L - 1).astype(np.int64)
    iQ = np.clip(np.round((y + (L - 1)) / 2.0), 0, L - 1).astype(np.int64)

    # Convert binary indices to Gray indices
    gI = _binary_to_gray(iI)
    gQ = _binary_to_gray(iQ)

    # Convert 0..7 into 3 bits each (MSB first)
    bI = np.column_stack(((gI >> 2) & 1, (gI >> 1) & 1, gI & 1)).astype(np.uint8)
    bQ = np.column_stack(((gQ >> 2) & 1, (gQ >> 1) & 1, gQ & 1)).astype(np.uint8)

    bits = np.concatenate([bI, bQ], axis=1).reshape(-1).astype(np.uint8)
    return bits


def qam_theoretical_ber_awgn(EbN0_linear: np.ndarray, M: int = 64) -> np.ndarray:
    """Approximate uncoded BER over AWGN for square M-QAM with Gray coding.

    Uses the well-known approximation for large M:
        P_b ≈ (4/log2(M)) * (1 - 1/√M) * Q( sqrt(3*log2(M)/(M-1) * Eb/N0) )
    """
    from scipy.special import erfc

    k = np.log2(M)
    term = np.sqrt(3 * k / (M - 1) * EbN0_linear)
    Q = 0.5 * erfc(term / np.sqrt(2))
    return (4 / k) * (1 - 1 / np.sqrt(M)) * Q


