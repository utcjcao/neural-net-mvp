import pytest

pytestmark = pytest.mark.skip(reason="skeleton: implement training loop first")


def test_overfit_tiny_subset():
    # Goal: model should overfit ~10 samples quickly to validate gradients.
    pass
