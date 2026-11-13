import pytest
import torch
from torch import nn

from tests.unit.compositions import (
    adadiag,
    reservoir,
)
from torchdyno.learners import SynapticPlasticity
from torchdyno.sequence import Stack

DTYPE = torch.float64
RULES = ["oja", "anti-oja", "hebbian", "anti-hebbian", "bcm"]


def _expected_weights(cell, x, rule, lr, theta):
    """A local rule over one batch, entry by entry from its equations."""
    w_in, b_in = cell.input.weight, cell.input.bias
    w = cell.recurrent.weight.clone()
    connected = w != 0
    state = torch.zeros(x.shape[1], cell.state_size, dtype=x.dtype)
    for u in x:
        pre = state
        state = (1 - cell.leak) * pre + cell.leak * torch.tanh(
            u @ w_in.T + b_in + pre @ w.T
        )
        y, x_ = state[:, :, None], pre[:, None, :]
        delta = {
            "oja": y * (x_ - y * w),
            "anti-oja": -y * (x_ - y * w),
            "hebbian": y * x_,
            "anti-hebbian": -y * x_,
            "bcm": y * (y - theta) * x_,
        }[rule]
        w = w + lr * delta.mean(0) * connected
    return w


@pytest.mark.parametrize("rule", RULES)
def test_one_batch_follows_the_rule_on_existing_connections(rule):
    torch.manual_seed(0)
    model = nn.Sequential(reservoir(2, 16, dtype=DTYPE), nn.Linear(16, 1, dtype=DTYPE))
    cell = model[0].cell
    with torch.no_grad():
        cell.recurrent.weight[torch.rand(16, 16) < 0.5] = 0.0
    x = torch.randn(25, 3, 2, dtype=DTYPE)
    expected = _expected_weights(cell, x, rule, lr=0.1, theta=0.2)
    before = {k: v.clone() for k, v in model.state_dict().items()}
    SynapticPlasticity(rule, lr=0.1, theta=0.2).fit(model, [(x, None)])
    torch.testing.assert_close(cell.recurrent.weight, expected)
    changed = {
        k for k, v in model.state_dict().items() if not torch.equal(before[k], v)
    }
    assert changed == {"0.cell.recurrent.weight"}
    assert not cell._forward_hooks


def test_normalizes_rows_and_adapts_every_frozen_layer():
    torch.manual_seed(0)
    deep = Stack(reservoir(1, 8), reservoir(8, 8)).requires_grad_(False)
    model = nn.Sequential(deep, nn.Linear(16, 1))
    rule = SynapticPlasticity("hebbian", lr=0.05, normalize=True, epochs=2)
    rule.fit(model, [(torch.randn(20, 4, 1), None)])
    for layer in deep:
        norms = layer.cell.recurrent.weight.norm(dim=1)
        torch.testing.assert_close(norms, torch.ones(8))


def test_needs_a_known_rule_and_a_square_recurrent_matrix():
    with pytest.raises(ValueError, match="Unknown rule"):
        SynapticPlasticity("stdp")
    with pytest.raises(ValueError, match="maps the state"):
        SynapticPlasticity().fit(nn.Sequential(adadiag(), nn.Linear(12, 1)), [])
