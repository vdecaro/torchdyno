import math

import pytest
import torch
from torch import nn

from tests.unit.compositions import adadiag
from torchdyno.learners import StructuralPlasticity
from torchdyno.matrices import (
    Dense,
    block_input,
)
from torchdyno.sequence import (
    LeakyCell,
    Recurrent,
)

DTYPE = torch.float64


def _expected_change(w, states, target, homeostasis, max_partners):
    """One change of the rule, unit by unit; every unit has at most one partner."""
    w, flat = w.clone(), states.flatten(0, 1)
    if homeostasis == "mean":
        z = ((flat - target) / 0.1).mean(0)
    else:
        z = (flat.std(0, unbiased=False) - target) / 0.1
    for i in (z >= 1).nonzero().flatten().tolist():
        for j in w[i].nonzero().flatten().tolist():
            w[i, j] = max(w[i, j] - 0.05, 0)
    weak = (z <= -1).nonzero().flatten().tolist()
    corr = torch.corrcoef(states[1:].flatten(0, 1).T)
    for i in weak if len(weak) > 1 else []:
        partners = w[i].nonzero().flatten().tolist()
        pool = partners if len(partners) >= max_partners else weak
        pool = [j for j in pool if j != i or len(partners) >= max_partners]
        scores = corr[i, pool]
        if not scores.isnan().all():
            w[i, pool[int(scores.nan_to_num(-math.inf).argmax())]] += 0.05
    if homeostasis == "variance":
        w[(flat >= 0.9).all(0)] *= 0.9
    return w


def _linear_reservoir():
    """States that copy the input, ``h_t = u_t + W h_(t-1)``, through a small W."""
    cell = LeakyCell(
        Dense(8, 8, init=nn.init.eye_, dtype=DTYPE),
        Dense(8, 8, init=nn.init.zeros_, dtype=DTYPE),
        activation=nn.Identity(),
    )
    with torch.no_grad():
        for i in range(1, 8, 2):
            cell.recurrent.weight[i, (3 * i + 1) % 8] = 0.03 * i
    return nn.Sequential(Recurrent(cell), nn.Linear(8, 1, dtype=DTYPE))


@pytest.mark.parametrize(
    ("homeostasis", "target", "max_partners"),
    [("mean", 0.5, math.inf), ("variance", 0.4, math.inf), ("mean", 0.5, 1)],
)
def test_one_window_follows_the_rule(homeostasis, target, max_partners):
    torch.manual_seed(0)
    model = _linear_reservoir()
    x = torch.rand(20, 2, 8, dtype=DTYPE)
    x[..., :3] += 1.0 if homeostasis == "mean" else torch.randn(20, 2, 3) * 3
    x[..., 3:6] -= 1.0
    x[..., 7] = 0.95
    cell = model[0].cell
    expected = _expected_change(
        cell.recurrent.weight, model[0](x), target, homeostasis, max_partners
    )
    learner = StructuralPlasticity(
        target, 0.1, 0.05, homeostasis=homeostasis, max_partners=max_partners
    )
    learner.fit(model, [(x, None)])
    assert not torch.equal(expected, _linear_reservoir()[0].cell.recurrent.weight)
    torch.testing.assert_close(cell.recurrent.weight, expected)
    assert not cell._forward_hooks


def test_grows_an_empty_reservoir_toward_the_target_activity():
    torch.manual_seed(0)
    cell = LeakyCell(
        Dense(
            4,
            20,
            init=block_input(lambda w: nn.init.uniform_(w, 0.0, 0.2)),
            bias=lambda b: nn.init.normal_(b, 0.1, 0.1).abs_(),
        ),
        Dense(20, 20, init=nn.init.zeros_),
    )
    model = nn.Sequential(Recurrent(cell).requires_grad_(False), nn.Linear(20, 1))
    x = torch.rand(300, 2, 4)
    before = model[0](x)[50:].mean()
    learner = StructuralPlasticity(0.5, 0.05, 0.05, window=(5, 50), washout=20)
    learner.fit(model, [(x, None)] * 4)
    after = model[0](x)[50:].mean((0, 1))
    assert before < 0.3 and (after - 0.5).abs().max() < 0.05
    assert (cell.recurrent.weight >= 0).all() and (cell.recurrent.weight > 0).any()


INVALID = {
    "homeostasis": (lambda: StructuralPlasticity(0.5, 0.1, 0.1, homeostasis="std")),
    "spread": (lambda: StructuralPlasticity(0.5, 0.0, 0.1)),
    "increment": (lambda: StructuralPlasticity(0.5, 0.1, -0.1)),
    "short window": (lambda: StructuralPlasticity(0.5, 0.1, 0.1, window=2)),
    "empty range": (lambda: StructuralPlasticity(0.5, 0.1, 0.1, window=(10, 5))),
    "no recurrent matrix": (
        lambda: StructuralPlasticity(0.5, 0.1, 0.1).fit(
            nn.Sequential(adadiag(), nn.Linear(12, 1)), []
        )
    ),
}


@pytest.mark.parametrize("make", INVALID.values(), ids=INVALID.keys())
def test_rejects_what_it_cannot_adapt(make):
    with pytest.raises(ValueError, match=r"homeostasis|must be > 0|Need 3|maps the"):
        make()
