from dataclasses import dataclass
from typing import Tuple, List
import math


@dataclass(frozen=True)
class SystemConfig:

    sample_rate_hz: float = 20e6
    fft_size: int = 64
    cp_len: int = 16

    qam_order: int = 64  # 64-QAM

    pilot_subcarrier_indices: Tuple[int, int, int, int] = (-21, -7, 7, 21)

    rng_seed: int = 12345

    @property
    def bits_per_qam_symbol(self) -> int:
        return int(math.log2(self.qam_order))

    @property
    def subcarrier_spacing_hz(self) -> float:
        return self.sample_rate_hz / self.fft_size

    @property
    def useful_symbol_time_s(self) -> float:
        return self.fft_size / self.sample_rate_hz

    @property
    def cp_time_s(self) -> float:
        return self.cp_len / self.sample_rate_hz

    @property
    def ofdm_symbol_time_s(self) -> float:
        return (self.fft_size + self.cp_len) / self.sample_rate_hz

    @property
    def data_subcarrier_indices(self) -> List[int]:
        pilots = set(self.pilot_subcarrier_indices)
        data_bins: List[int] = []
        for k in range(-26, 0):
            if k not in pilots:
                data_bins.append(k)
        for k in range(1, 27):
            if k not in pilots:
                data_bins.append(k)
        return data_bins


