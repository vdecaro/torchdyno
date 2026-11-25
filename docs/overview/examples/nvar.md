# NVAR

A nonlinear vector autoregression (NVAR), also called next generation reservoir computing, generates the double-scroll circuit, a chaotic system. There is no reservoir and nothing is drawn at random: the features are the input, its previous step and their cubic products, and a ridge readout maps them to the next increment. The model then reads its own predictions.

Use it when you want to understand:

- how [`Delays`][torchdyno.sequence.Delays] and [`Monomials`][torchdyno.sequence.Monomials] build features without a recurrence,
- how [`Sum`][torchdyno.sequence.Sum] adds a predicted increment to the state,
- how `carry=True` keeps the delayed steps while a model is called one step at a time.

Run it from the repository root with:

```bash
uv run python -m examples.nvar
```

It prints the distance between the generated and the true state after 10, 25 and 50 closed-loop steps:

```text
closed-loop error after 10, 25, 50 steps: 0.0141, 0.0169, 0.0410
```

Two states of the circuit taken at random are about 1.9 apart. The last digits can differ across machines and PyTorch versions.

## The data

[`doublescroll()`][torchdyno.benchmark.doublescroll] integrates the circuit, and `unsqueeze(1)` adds a batch dimension of one, giving `(T, 1, 3)`. The first 2000 steps train. The target at each step is the increment to the next one, as in Gauthier et al., "Next generation reservoir computing" (2021).

```python
--8<-- "examples/nvar.py:16:18"
```

## The model

`Delays(2)` puts each step beside the one before it, 6 features. `Concat(nn.Identity(), Monomials(3))` keeps them and adds their 56 cubic products. The readout maps the 62 features to an increment, and `Sum(nn.Identity(), nvar)` adds it to the state that came in.

```python
--8<-- "examples/nvar.py:20:26"
```

## Fitting

[`Ridge`][torchdyno.learners.Ridge] fits `nvar`, the part that predicts the increment. The first step has no step before it, so `washout=1` leaves it out.

```python
--8<-- "examples/nvar.py:27:27"
```

## Closed loop

`carry=True` makes [`Delays`][torchdyno.sequence.Delays] keep its last steps between calls. Fitting already ran it once, so `reset_state()` starts over. One pass over the teacher signal then leaves the last training step in it, and each call after that reads one prediction and returns the next.

```python
--8<-- "examples/nvar.py:29:40"
```

## What to try

- Generate for 200 steps and see at which step the error saturates, as the circuit is chaotic.
- Lower `l2` to `1e-6`. The products are nearly collinear, and the closed loop can diverge.
- Fit the state instead of the increment: `Ridge(l2=1e-3, washout=1).fit(nvar, [(series[:cut], series[1 : cut + 1])])`, and generate with `nvar` alone.

??? example "Full code"

    ```python
    --8<-- "examples/nvar.py"
    ```

## Related concepts

- [Sequence maps](../concepts/sequence.md)
- [Learners](../concepts/learners.md)
