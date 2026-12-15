# Edge of stability echo state network

An edge of stability echo state network (ES2N) recalls about three times as many past inputs as a plain echo state network of the same size. Both are a [`LeakyCell`][torchdyno.sequence.LeakyCell] of 100 units run by [`Recurrent`][torchdyno.sequence.Recurrent]; the ES2N keeps its state through an orthogonal matrix, which turns the state without shrinking it.

Use it when you want to understand:

- how the `retain` matrix of [`LeakyCell`][torchdyno.sequence.LeakyCell] changes what a reservoir remembers,
- what memory capacity measures,
- how one function builds two models that differ in one part.

Run it from the repository root with:

```bash
uv run python -m examples.es2n
```

It prints the memory capacity of each reservoir on the evaluation segment:

```text
ESN memory capacity: 32.3
ES2N memory capacity: 98.5
```

The last digits can differ across machines and PyTorch versions.

## The data

[`memory_capacity_benchmark()`][torchdyno.benchmark.memory_capacity_benchmark] draws a random input and asks for it back: output `k` is the input of `k` steps ago, here for `k` from 1 to 200. The score, [`MemoryCapacity`][torchdyno.objectives.MemoryCapacity], adds up how much of each delayed input the readout recovers. A linear readout of 100 units recovers at most 100, so the ES2N is close to the limit.

```python
--8<-- "examples/es2n.py:17:18"
```

## The models

`reservoir` builds a frozen reservoir and its readout, and passes any other argument on to the cell. The plain network keeps the defaults. The ES2N takes a `retain` matrix drawn from `nn.init.orthogonal_`, and a `leak` of 0.05, its proximity to the edge of stability: at every step 95% of the state comes from the orthogonal map and 5% from the `tanh` units.

```python
--8<-- "examples/es2n.py:21:35"
```

## Fitting and scoring

Both readouts are fitted by the same [`Ridge`][torchdyno.learners.Ridge] on the same loader, so any difference comes from the reservoir. The washout leaves out the first 200 steps of each segment, which have no input to recall.

```python
--8<-- "examples/es2n.py:37:42"
```

## What to try

- Raise `leak` to 0.1 and 0.2. The reservoir moves away from the edge of stability, and its memory shortens.
- Replace the orthogonal matrix by a ring, `Dense(100, 100, init=cycle(1.0))`, with [`cycle()`][torchdyno.matrices.cycle]: a ring of weight 1 is orthogonal too.
- Score both, with one output, on [`narma_benchmark()`][torchdyno.benchmark.narma_benchmark], which needs nonlinearity as well as memory. The plain network does better there.

??? example "Full code"

    ```python
    --8<-- "examples/es2n.py"
    ```

## Related concepts

- [Read out a reservoir](../getting-started/first-reservoir.md)
- [Sequence maps](../concepts/sequence.md)
- [Objectives](../concepts/objectives.md)
