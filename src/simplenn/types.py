from __future__ import annotations

from typing import Any, Callable, Iterable, Optional, Protocol, Tuple, TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from .tensor import Tensor

NDArray = np.ndarray


class Op(Protocol):
    """Protocol for ops that produce a Tensor from inputs.
    Real implementations will carry a backward closure.
    """

    def __call__(self, *args: Any, **kwargs: Any) -> "Tensor":
        ...
