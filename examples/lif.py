"""A liquid state machine classifying sine waves by their frequency.

A frozen reservoir of leaky integrate-and-fire units, a fifth of them
inhibitory, pooled over time into mean potentials and firing rates and read out
by ridge regression. Run with ``python -m examples.lif``.
"""

import torch
from torch import nn

from examples.data import frequency_task
from torchdyno import seed_all
from torchdyno.learners import Ridge, evaluate
from torchdyno.matrices import Dense, inhibitory, sparse, spectral, uniform
from torchdyno.objectives import Accuracy
from torchdyno.readout import Mean
from torchdyno.sequence import LIFCell, Recurrent

seed_all(0)
train, val, test = frequency_task()

liquid = nn.Sequential(
    Recurrent(
        LIFCell(
            input=Dense(1, 100, init=uniform(1.0), bias=uniform(0.5)),
            recurrent=Dense(
                100,
                100,
                init=spectral(inhibitory(sparse(uniform(1.0), 0.1), 0.2), 1.0),
            ),
            leak=0.3,
        )
    ).requires_grad_(False),
    Mean(),
    nn.Linear(200, 3),
)

l2 = torch.logspace(-3, 1, 5).tolist()
Ridge(l2, standardize=True, score_fn=Accuracy()).fit(liquid, train, val)
rate = torch.cat([liquid[:2](x)[:, 100:] for x, _ in test]).mean()
print(f"firing rate: {rate:.3f} spikes per unit and step")
print(f"liquid state machine test accuracy: {evaluate(liquid, test, Accuracy()):.4f}")
