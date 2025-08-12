from __future__ import annotations

from typing import Iterable, Tuple
import numpy as np

from config import SystemConfig


def logical_indices_to_fft_bins(fft_size: int, logical_indices: Iterable[int]) -> np.ndarray:
    """Map logical subcarrier indices (…, -2, -1, 0, +1, +2, …) to FFT bin indices [0..N-1].

    For NumPy's FFT ordering: negative logical indices map to bins N + k.
    """
    bins = []
    N = int(fft_size)
    for k in logical_indices:
        if k == 0:
            bins.append(0)
        elif k > 0:
            bins.append(int(k))
        else:
            bins.append(N + int(k))
    return np.asarray(bins, dtype=np.int64)


def build_frequency_grid(cfg: SystemConfig,
                         data_symbols: np.ndarray,
                         pilot_symbols: np.ndarray) -> np.ndarray:
    """Create frequency-domain vector X[0..N-1] with data and pilots mapped.

    - data_symbols: shape (48,)
    - pilot_symbols: shape (4,)
    Returns X: shape (N,), complex128
    """
    if data_symbols.shape[0] != 48:
        raise ValueError("Expected 48 data symbols for 802.11a-like mapping.")
    if pilot_symbols.shape[0] != 4:
        raise ValueError("Expected 4 pilot symbols.")

    X = np.zeros(cfg.fft_size, dtype=np.complex128)

    data_bins = logical_indices_to_fft_bins(cfg.fft_size, cfg.data_subcarrier_indices)
    pilot_bins = logical_indices_to_fft_bins(cfg.fft_size, cfg.pilot_subcarrier_indices)

    X[data_bins] = data_symbols.astype(np.complex128)
    X[pilot_bins] = pilot_symbols.astype(np.complex128)
    # DC and unused remain zero
    return X


def extract_subcarriers(cfg: SystemConfig, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Extract data and pilot subcarriers from frequency vector X.

    Returns (data_symbols, pilot_symbols) in the same ordering as config lists.
    """
    X = np.asarray(X)
    data_bins = logical_indices_to_fft_bins(cfg.fft_size, cfg.data_subcarrier_indices)
    pilot_bins = logical_indices_to_fft_bins(cfg.fft_size, cfg.pilot_subcarrier_indices)
    data = X[data_bins]
    pilots = X[pilot_bins]
    return data, pilots


def add_cyclic_prefix(x: np.ndarray, cp_len: int) -> np.ndarray:
    """Append cyclic prefix of length cp_len to time-domain OFDM symbol x (len N)."""
    x = np.asarray(x)
    if x.ndim != 1:
        x = x.reshape(-1)
    if x.size < cp_len:
        raise ValueError("Symbol shorter than CP length.")
    prefix = x[-cp_len:]
    return np.concatenate([prefix, x])


def remove_cyclic_prefix(x_cp: np.ndarray, cp_len: int, fft_size: int) -> np.ndarray:
    """Remove cyclic prefix and return time-domain symbol of length fft_size."""
    x_cp = np.asarray(x_cp)
    if x_cp.ndim != 1:
        x_cp = x_cp.reshape(-1)
    if x_cp.size != cp_len + fft_size:
        raise ValueError("Unexpected length: does not match cp_len + fft_size.")
    return x_cp[cp_len:cp_len + fft_size]


def ofdm_modulate_one_symbol(cfg: SystemConfig,
                             data_symbols: np.ndarray,
                             pilot_symbols: np.ndarray,
                             with_cp: bool = True) -> np.ndarray:
    """Create a time-domain OFDM symbol from 48 data and 4 pilot symbols."""
    X = build_frequency_grid(cfg, data_symbols, pilot_symbols)
    x = np.fft.ifft(X)
    return add_cyclic_prefix(x, cfg.cp_len) if with_cp else x


def ofdm_demodulate_one_symbol(cfg: SystemConfig,
                               x_cp: np.ndarray,
                               has_cp: bool = True) -> Tuple[np.ndarray, np.ndarray]:
    """Demodulate one OFDM symbol (optionally with CP) and extract data/pilots."""
    if has_cp:
        x = remove_cyclic_prefix(x_cp, cfg.cp_len, cfg.fft_size)
    else:
        x = x_cp
    X = np.fft.fft(x)
    return extract_subcarriers(cfg, X)


