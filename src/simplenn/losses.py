from __future__ import annotations

# from .tensor import Tensor
# from .ops import mean, softmax


def softmax_cross_entropy(logits: "Tensor", targets_onehot: "Tensor") -> "Tensor":
    """Compute mean cross-entropy between logits and one-hot targets.
    Tip: implement via log-softmax or stable softmax.
    """
    raise NotImplementedError


def mse(pred: "Tensor", target: "Tensor") -> "Tensor":
    """Mean squared error."""
    raise NotImplementedError
