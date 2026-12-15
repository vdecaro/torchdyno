"""LMS: fit a linear readout online, by least mean squares."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torchdyno.learners.features import (
    feature_rows,
    find_readout,
)
from torchdyno.learners.protocol import FitResult
from torchdyno.reproducibility import get_rng_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import (
        Tensor,
        nn,
    )

    from torchdyno.matrices import Dense


class LMS:
    """Fit a linear readout on whatever reaches it by a gradient step per sample.

    The least mean squares rule of Widrow and Hoff: for each row ``x`` and
    target ``y`` in order, ``W -= lr (W x + b - y) xᵀ`` and ``b -= lr (W x + b -
    y)``, the gradient of half the squared error. The readout is chosen and the
    rows visited as for [`RLS`][torchdyno.learners.RLS], from the readout's own
    weights, so later fits continue; zero them first, e.g. with
    ``nn.init.zeros_``, to start from scratch. Each update costs ``O(H)``
    against the ``O(H²)`` of RLS, but converges slower and only for a small
    enough ``lr``.
    """

    def __init__(self, lr: float = 1e-3, washout: int = 0, readout: str | None = None):
        """Initializes the learner.

        Args:
            lr: the step size.
            washout: leading timesteps to discard; only for time-aligned
                features.
            readout: the readout's name in the model, as
                ``model.get_submodule`` takes it; ``None`` takes ``model[-1]``.

        Raises:
            ValueError: if ``lr`` is not positive.
        """
        if not lr > 0:
            raise ValueError(f"lr must be > 0, got {lr}.")
        self.lr = lr
        self.washout = washout
        self.readout = readout

    def fit(
        self,
        model: nn.Module,
        train: Iterable[tuple[Tensor, Tensor]],
        val: Iterable[tuple[Tensor, Tensor]] | None = None,  # noqa: ARG002
    ) -> FitResult:
        """Update the readout over every row of ``train``.

        Args:
            model: the model whose readout is set in place.
            train: batches of time-first ``(x, y)``, as for
                [`Ridge`][torchdyno.learners.Ridge].
            val: unused; accepted so every learner fits the same way.

        Returns:
            The RNG state at the start.

        Raises:
            TypeError: if the readout is not a real ``nn.Linear`` or ``Dense``.
            ValueError: if ``train`` has no samples.
        """
        readout = find_readout(model, self.readout)
        rng = get_rng_state()
        seen = 0
        for x, y in train:
            rows, targets = feature_rows(model, readout, x, y, self.washout)
            self.update(readout, rows, targets)
            seen += len(rows)
        if not seen:
            raise ValueError("train has no samples to fit on.")
        return FitResult(rng=rng)

    @torch.no_grad()
    def update(self, readout: nn.Linear | Dense, rows: Tensor, targets: Tensor) -> None:
        """Update ``readout`` in place on rows of features and targets, in order.

        Args:
            readout: the readout to update.
            rows: ``(n, H)`` features.
            targets: ``(n, O)`` targets.
        """
        rows, targets = rows.to(readout.weight.dtype), targets.to(readout.weight.dtype)
        for row, target in zip(rows, targets, strict=True):
            error = readout(row) - target
            readout.weight.sub_(self.lr * torch.outer(error, row))
            if readout.bias is not None:
                readout.bias.sub_(self.lr * error)
