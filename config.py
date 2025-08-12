from dataclasses import dataclass
from typing import Tuple, List
import math


@dataclass(frozen=True)
class SystemConfig:
    """Core system parameters for a 64-FFT, CP=16, 20 MHz OFDM link.

    These parameters mirror an 802.11a/g-like setup with 48 data and 4 pilot
    subcarriers (52 used total), DC null, and edge guards.
    """

    # Sampling and OFDM structure
    sample_rate_hz: float = 20e6
    fft_size: int = 64
    cp_len: int = 16

    # Modulation
    qam_order: int = 64  # 64-QAM

    # Pilot layout (802.11a-like logical indices, excluding DC)
    pilot_subcarrier_indices: Tuple[int, int, int, int] = (-21, -7, 7, 21)

    # Random seed for reproducibility (override per run if needed)
    rng_seed: int = 12345

    # ---- Derived quantities (properties) ----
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
        """48 data subcarriers (802.11a mapping by logical index set).

        Logical subcarrier indices range from -32..-1, +1..+31 for a 64-FFT, with
        guard/unused at the edges. 802.11a uses 52 subcarriers: 48 data + 4 pilots.
        Pilots are at {-21, -7, +7, +21}. DC (0) is null.
        """
        pilots = set(self.pilot_subcarrier_indices)
        data_bins: List[int] = []
        # Negative side: -26..-1 (exclude pilots)
        for k in range(-26, 0):
            if k not in pilots:
                data_bins.append(k)
        # Positive side: +1..+26 (exclude pilots)
        for k in range(1, 27):
            if k not in pilots:
                data_bins.append(k)
        return data_bins


