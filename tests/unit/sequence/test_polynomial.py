import pytest
import torch
from torch import nn

from tests.unit.compositions import nvar
from torchdyno.benchmark import lorenz_system
from torchdyno.learners import Ridge
from torchdyno.objectives import NRMSE
from torchdyno.sequence import Monomials


def test_monomials_are_the_distinct_products_of_order_features():
    x = torch.randn(4, 2, 3)
    a, b, c = x.unbind(-1)
    expected = torch.stack([a * a, a * b, a * c, b * b, b * c, c * c], -1)
    torch.testing.assert_close(Monomials(2)(x), expected)
    torch.testing.assert_close(Monomials(1)(x), x)
    assert Monomials(3)(x).shape == (4, 2, 10)
    with pytest.raises(ValueError, match="order"):
        Monomials(0)


def test_nvar_recovers_the_quadratic_euler_step_of_lorenz():
    trajectory = lorenz_system(600).double()[:, None]
    x, y = trajectory[:-1], trajectory[1:]
    model = nn.Sequential(nvar(steps=2, order=2), nn.Linear(27, 3, dtype=x.dtype))
    Ridge(l2=1e-12, washout=1).fit(model, [(x, y)])
    assert NRMSE()(model(x)[1:], y[1:]) < 1e-4
