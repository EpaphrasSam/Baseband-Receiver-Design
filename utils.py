from __future__ import annotations

import os
from typing import Optional
import numpy as np


def db_to_linear(db_value: float) -> float:
    return float(10.0 ** (db_value / 10.0))


def linear_to_db(linear_value: float) -> float:
    linear_value = max(float(linear_value), 1e-300)
    return float(10.0 * np.log10(linear_value))


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def get_rng(seed: Optional[int] = None) -> np.random.Generator:
    if seed is None:
        return np.random.default_rng()
    return np.random.default_rng(int(seed))


