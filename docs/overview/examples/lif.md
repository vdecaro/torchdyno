# Liquid state machine

A liquid state machine classifies noisy sine waves by their frequency. Its reservoir is a frozen [`LIFCell`][torchdyno.sequence.LIFCell] of 100 leaky integrate-and-fire units, a fifth of them inhibitory, run by [`Recurrent`][torchdyno.sequence.Recurrent]. The states are pooled over time and read out by ridge regression.

Use it when you want to understand:

- how spiking units run as a cell like any other,
- how initialisers wrap one another to build a sparse matrix with inhibitory units,
- what the pooled state of a spiking reservoir holds.

Run it from the repository root with:

```bash
uv run python -m examples.lif
```

It prints how often the units spike and the accuracy on the test series:

```text
firing rate: 0.131 spikes per unit and step
liquid state machine test accuracy: 0.9903
```

The last digits can differ across machines and PyTorch versions.

## The data

`frequency_task` in `examples/data.py` builds noisy sine waves of three frequencies, as train, validation and test batches of time-first `(x, y)`, with one label per series.

```python
--8<-- "examples/lif.py:19:20"
```

## The model

The recurrent matrix is built from the inside out: [`uniform()`][torchdyno.matrices.uniform] draws the weights, [`sparse()`][torchdyno.matrices.sparse] keeps a tenth of them, [`inhibitory()`][torchdyno.matrices.inhibitory] makes the outgoing weights of the first 20 units negative and the rest positive, and [`spectral()`][torchdyno.matrices.spectral] rescales the result. A unit loses 30% of its potential at every step (`leak=0.3`) and spikes when it crosses the threshold, 1 by default.

The state holds each unit's potential, then whether it spiked, 200 features in all. [`Mean`][torchdyno.readout.Mean] pools them over time into the mean potential and the firing rate of every unit.

```python
--8<-- "examples/lif.py:22:36"
```

## Fitting and scoring

Spikes carry no gradient, so only the readout is fitted, in closed form. [`Ridge`][torchdyno.learners.Ridge] scales the features to unit variance, as potentials and rates differ in size, and picks its penalty by the accuracy on the validation batches. `liquid[:2]` is the model up to the pooling, whose last 100 outputs are the firing rates.

```python
--8<-- "examples/lif.py:38:42"
```

## What to try

- Read the spikes alone: replace `Mean()` by `nn.Sequential(Mean(), Select())`, with a module of your own that returns `h[:, 100:]`, and a readout of 100 inputs.
- Set the inhibitory fraction to 0, or raise the spectral radius, and watch the firing rate.
- Give every unit the same number of incoming connections with [`fixed_degree()`][torchdyno.matrices.fixed_degree] in place of `sparse`: `fixed_degree(uniform(1.0), 10)`.

??? example "Full code"

    ```python
    --8<-- "examples/lif.py"
    ```

## Related concepts

- [Matrices](../concepts/matrices.md)
- [Sequence maps](../concepts/sequence.md)
- [Readout](../concepts/readout.md)
