import pytest

pytestmark = pytest.mark.skip(reason="skeleton: implement gradcheck and core ops first")


def test_gradcheck_linear_layer():
    # TODO: after implementing Tensor/ops and utils.gradcheck, write finite-diff checks here.
    pass
