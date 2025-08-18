from __future__ import annotations

from typing import Tuple
import numpy as np


def _qam_normalization_factor(M: int) -> float:
    if int(np.sqrt(M)) ** 2 != M:
        raise ValueError("M must be a perfect square for square QAM.")
    return float(np.sqrt(2.0 / 3.0 * (M - 1)))


def _gray_to_binary(gray: np.ndarray) -> np.ndarray:
    b = gray.astype(np.int64).copy()
    b ^= (b >> 1)
    b ^= (b >> 2)
    b ^= (b >> 4)
    return b


def _binary_to_gray(binary: np.ndarray) -> np.ndarray:
    b = binary.astype(np.int64)
    return b ^ (b >> 1)


def map_bits_to_qam_symbols(bits: np.ndarray, M: int = 64) -> np.ndarray:
    bits = np.asarray(bits, dtype=np.uint8)
    k = int(np.log2(M))
    if bits.size % k != 0:
        raise ValueError(f"Number of bits ({bits.size}) not divisible by {k} for {M}-QAM.")

    sqrt_M = int(np.sqrt(M))
    symbols_count = bits.size // k
    b = bits.reshape(symbols_count, k)

    bI = b[:, 0:3]
    bQ = b[:, 3:6]

    weights = np.array([4, 2, 1], dtype=np.int64)
    gI = (bI @ weights).astype(np.int64)
    gQ = (bQ @ weights).astype(np.int64)

    iI = _gray_to_binary(gI)
    iQ = _gray_to_binary(gQ)

    L = sqrt_M
    aI = 2 * iI - (L - 1)
    aQ = 2 * iQ - (L - 1)

    norm = _qam_normalization_factor(M)
    symbols = (aI.astype(np.float64) + 1j * aQ.astype(np.float64)) / norm
    return symbols


def demap_qam_symbols_to_bits(symbols: np.ndarray, M: int = 64) -> np.ndarray:
    syms = np.asarray(symbols)
    if syms.ndim != 1:
        syms = syms.reshape(-1)

    k = int(np.log2(M))
    sqrt_M = int(np.sqrt(M))
    norm = _qam_normalization_factor(M)

    x = syms.real * norm
    y = syms.imag * norm

    L = sqrt_M
    iI = np.clip(np.round((x + (L - 1)) / 2.0), 0, L - 1).astype(np.int64)
    iQ = np.clip(np.round((y + (L - 1)) / 2.0), 0, L - 1).astype(np.int64)

    gI = _binary_to_gray(iI)
    gQ = _binary_to_gray(iQ)

    bI = np.column_stack(((gI >> 2) & 1, (gI >> 1) & 1, gI & 1)).astype(np.uint8)
    bQ = np.column_stack(((gQ >> 2) & 1, (gQ >> 1) & 1, gQ & 1)).astype(np.uint8)

    bits = np.concatenate([bI, bQ], axis=1).reshape(-1).astype(np.uint8)
    return bits


def qam_theoretical_ber_awgn(EbN0_linear: np.ndarray, M: int = 64) -> np.ndarray:
    from scipy.special import erfc

    k = np.log2(M)
    term = np.sqrt(3 * k / (M - 1) * EbN0_linear)
    Q = 0.5 * erfc(term / np.sqrt(2))
    return (4 / k) * (1 - 1 / np.sqrt(M)) * Q


