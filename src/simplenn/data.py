from __future__ import annotations

from typing import Iterable, Iterator, Tuple

import numpy as np


def make_toy_classification(n: int = 200, dim: int = 2, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Return (X, y) toy dataset.
    Implement a simple separable or spiral dataset for quick tests.
    """
    raise NotImplementedError


def batches(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = True,
) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
    """Yield mini-batches from arrays."""
    raise NotImplementedError
