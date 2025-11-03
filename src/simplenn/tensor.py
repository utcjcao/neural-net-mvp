from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

import numpy as np

# from .autograd import topo_sort  # to be used in backward()
# from .types import NDArray


@dataclass
class Tensor:
    """A node in the computation graph.

    Attributes
    ----------
    data : np.ndarray
        The numeric value of this tensor.
    grad : Optional[np.ndarray]
        Gradient accumulated during backprop (same shape as data).
    requires_grad : bool
        If True, participate in grad computation.
    _parents : Tuple[Tensor, ...]
        Input tensors of the op that produced this tensor.
    _backward : Optional[Callable[[np.ndarray], None]]
        Function to propagate gradient to parents; set by the op.
    _op : Optional[str]
        Name of the op that produced this tensor (for debugging/graphviz).
    """

    data: np.ndarray
    requires_grad: bool = False
    grad: Optional[np.ndarray] = None
    _parents: Tuple["Tensor", ...] = field(default_factory=tuple)
    _backward: Optional[Callable[[np.ndarray], None]] = None
    _op: Optional[str] = None

    # ---- construction helpers -------------------------------------------------
    @staticmethod
    def from_array(x: np.ndarray, requires_grad: bool = False) -> "Tensor":
        """Wrap a numpy array into a Tensor."""
        # TODO: return Tensor(x.astype(np.float32), requires_grad=requires_grad)
        raise NotImplementedError

    @property
    def shape(self) -> Tuple[int, ...]:
        """Shape of the underlying array."""
        raise NotImplementedError

    # ---- autograd core --------------------------------------------------------
    def backward(self, grad: Optional[np.ndarray] = None) -> None:
        """Backpropagate gradients from this Tensor to leaves.
        If this tensor is a scalar and grad is None, use 1.0 as upstream grad.
        """
        raise NotImplementedError

    def zero_grad(self) -> None:
        """Set grad of this tensor (and optionally subgraph) to zeros."""
        raise NotImplementedError

    def detach(self) -> "Tensor":
        """Return a Tensor with the same data but no grad history."""
        raise NotImplementedError

    # ---- basic ops (operator overloads call functional ops in ops.py) --------
    def __add__(self, other: Any) -> "Tensor":
        raise NotImplementedError

    def __mul__(self, other: Any) -> "Tensor":
        raise NotImplementedError

    def __matmul__(self, other: Any) -> "Tensor":
        raise NotImplementedError

    def sum(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        raise NotImplementedError

    def mean(self, axis: Optional[int] = None, keepdims: bool = False) -> "Tensor":
        raise NotImplementedError

    def relu(self) -> "Tensor":
        raise NotImplementedError
