import pytest
import torch
from torch import nn

from torchdyno.learners import LMS

DTYPE = torch.float64


def _readout():
    return nn.Sequential(nn.Identity(), nn.Linear(4, 2, dtype=DTYPE))


def test_one_pass_steps_down_the_squared_error_sample_by_sample():
    torch.manual_seed(0)
    model = _readout()
    x, y = torch.randn(30, 4, dtype=DTYPE), torch.randn(30, 2, dtype=DTYPE)
    w, b = model[-1].weight.detach().clone(), model[-1].bias.detach().clone()
    for row, target in zip(x, y, strict=True):
        error = row @ w.T + b - target
        w, b = w - 0.05 * torch.outer(error, row), b - 0.05 * error
    LMS(lr=0.05).fit(model, [(x, y)])
    torch.testing.assert_close(model[-1].weight, w)
    torch.testing.assert_close(model[-1].bias, b)


def test_later_fits_continue_toward_the_least_squares_solution():
    torch.manual_seed(0)
    model = _readout()
    x = torch.randn(200, 4, dtype=DTYPE)
    weight = torch.randn(2, 4, dtype=DTYPE)
    learner = LMS(lr=0.02)
    for _ in range(10):
        learner.fit(model, [(x, x @ weight.T + 1.5)])
    torch.testing.assert_close(model[-1].weight, weight, rtol=0, atol=1e-6)
    torch.testing.assert_close(model[-1].bias, torch.full((2,), 1.5, dtype=DTYPE))


def test_needs_a_positive_step_a_linear_readout_and_samples():
    with pytest.raises(ValueError, match="lr"):
        LMS(lr=0.0)
    with pytest.raises(TypeError, match=r"nn\.Linear"):
        LMS().fit(nn.Sequential(nn.Identity(), nn.Identity()), [])
    with pytest.raises(ValueError, match="no samples"):
        LMS().fit(_readout(), [])
