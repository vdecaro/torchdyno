"""ES2N: an edge of stability echo state network recalling its past inputs.

Two reservoirs of 100 units are read out to recall an input of up to 200 steps
ago. The edge of stability one keeps its state through an orthogonal matrix,
and recalls about three times as many. Run with
``python -m examples.es2n``.
"""

from torch import nn

from torchdyno import seed_all
from torchdyno.benchmark import memory_capacity_benchmark
from torchdyno.learners import Ridge, evaluate
from torchdyno.matrices import Dense, spectral, uniform
from torchdyno.sequence import LeakyCell, Recurrent

seed_all(0)
data = memory_capacity_benchmark(length=6000, delays=200)


def reservoir(**kwargs):
    return nn.Sequential(
        Recurrent(
            LeakyCell(
                input=Dense(1, 100, init=uniform(0.1)),
                recurrent=Dense(100, 100, init=spectral(uniform(1.0), 0.9)),
                **kwargs,
            )
        ).requires_grad_(False),
        nn.Linear(100, 200),
    )


orthogonal = Dense(100, 100, init=nn.init.orthogonal_)
models = {"ESN": reservoir(), "ES2N": reservoir(leak=0.05, retain=orthogonal)}

for name, model in models.items():
    Ridge(l2=1e-8, washout=data.washout).fit(model, data.train_loader)
    capacity = evaluate(
        model, data.eval_loader, data.task.primary, washout=data.washout
    )
    print(f"{name} memory capacity: {capacity:.1f}")
