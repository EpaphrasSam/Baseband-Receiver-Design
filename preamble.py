from __future__ import annotations

import numpy as np
from config import SystemConfig
from utils import get_rng
from ofdm import ofdm_modulate_one_symbol


def generate_stf(cfg: SystemConfig) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    kset = [4, 8, 12, 16, 20, 24]
    vals = (1.0 + 1.0j) / np.sqrt(2.0)
    for k in kset:
        X[k] = vals
        X[(N - k) % N] = vals
    x = np.fft.ifft(X)
    short = x[:16]
    short = short / np.sqrt(np.mean(np.abs(short) ** 2))
    stf = np.tile(short, 10)
    return stf


def stf_short16(cfg: SystemConfig) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    kset = [4, 8, 12, 16, 20, 24]
    vals = (1.0 + 1.0j) / np.sqrt(2.0)
    for k in kset:
        X[k] = vals
        X[(N - k) % N] = vals
    x = np.fft.ifft(X)
    short = x[:16]
    short = short / np.sqrt(np.mean(np.abs(short) ** 2))
    return short


def generate_ltf(cfg: SystemConfig) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    used = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1 if (i % 2 == 0) else -1 for i in range(len(used))], dtype=np.float64)
    X[np.mod(used, N)] = signs
    x = np.fft.ifft(X)
    return np.concatenate([x, x])


def generate_ltf_tx(cfg: SystemConfig) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    used = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1 if (i % 2 == 0) else -1 for i in range(len(used))], dtype=np.float64)
    X[np.mod(used, N)] = signs
    x = np.fft.ifft(X)
    x_cp = np.concatenate([x[-cfg.cp_len:], x])
    return np.concatenate([x_cp, x_cp])


def generate_ltf_tx_80211a(cfg: SystemConfig, cp_len_ltf: int = 32) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    used = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1 if (i % 2 == 0) else -1 for i in range(len(used))], dtype=np.float64)
    X[np.mod(used, N)] = signs
    x = np.fft.ifft(X)
    x_cp = np.concatenate([x[-cp_len_ltf:], x])
    return np.concatenate([x_cp, x_cp])


def generate_ltf_packet_80211a(cfg: SystemConfig, cp_len_ltf: int = 32) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    used = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1 if (i % 2 == 0) else -1 for i in range(len(used))], dtype=np.float64)
    X[np.mod(used, N)] = signs
    x = np.fft.ifft(X)
    gi = x[-cp_len_ltf:]
    return np.concatenate([gi, x, x])


def ltf_useful_symbol(cfg: SystemConfig) -> np.ndarray:
    N = cfg.fft_size
    X = np.zeros(N, dtype=np.complex128)
    used = list(range(-26, 0)) + list(range(1, 27))
    signs = np.array([1 if (i % 2 == 0) else -1 for i in range(len(used))], dtype=np.float64)
    X[np.mod(used, N)] = signs
    return np.fft.ifft(X)


_PILOT_SEQ_CACHE: np.ndarray | None = None


def _pilot_polarity_sequence_127() -> np.ndarray:
    global _PILOT_SEQ_CACHE
    if _PILOT_SEQ_CACHE is not None:
        return _PILOT_SEQ_CACHE
    state = np.ones(7, dtype=np.uint8)
    seq_bits = np.zeros(127, dtype=np.uint8)
    for i in range(127):
        seq_bits[i] = state[-1]
        new_bit = state[3] ^ state[6]  # taps at 4 and 7 (0-based 3 and 6)
        state[1:] = state[:-1]
        state[0] = new_bit
    seq = 2 * seq_bits.astype(np.int8) - 1  # 1->+1, 0->-1
    _PILOT_SEQ_CACHE = seq.astype(np.int8)
    return _PILOT_SEQ_CACHE


def pilot_polarity_for_symbol(sym_idx: int) -> np.ndarray:
    seq = _pilot_polarity_sequence_127()
    p = int(seq[sym_idx % 127])
    return np.array([p, p, p, -p], dtype=np.int8).astype(np.complex128)


