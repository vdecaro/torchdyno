"""NVAR: next generation reservoir computing generates a chaotic circuit.

There is no reservoir: the features are the input, its previous step and their
cubic products, and a ridge readout maps them to the next increment of the
double-scroll circuit, as in Gauthier et al. (2021). The model then reads its
own predictions. Run with ``python -m examples.nvar``.
"""

import torch
from torch import nn

from torchdyno.benchmark import doublescroll
from torchdyno.learners import Ridge
from torchdyno.sequence import Concat, Delays, Monomials, Sum

series = doublescroll(4000).unsqueeze(1)
cut = 2000
teacher, increments = series[:cut], series[: cut + 1].diff(dim=0)

delays = Delays(2, carry=True)
nvar = nn.Sequential(
    delays,
    Concat(nn.Identity(), Monomials(3)),
    nn.Linear(6 + 56, 3),
)
model = Sum(nn.Identity(), nvar)  # the state plus its predicted increment
Ridge(l2=1e-3, washout=1).fit(nvar, [(teacher, increments)])

delays.reset_state()
prediction = model(teacher)[-1:]
generated = [prediction]
for _ in range(49):
    prediction = model(prediction)
    generated.append(prediction)

errors = (torch.cat(generated) - series[cut : cut + 50]).norm(dim=-1)
print(
    "closed-loop error after 10, 25, 50 steps: "
    + ", ".join(f"{errors[i - 1].item():.4f}" for i in (10, 25, 50))
)
