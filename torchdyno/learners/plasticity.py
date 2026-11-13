"""IntrinsicPlasticity: unsupervised adaptation of cells' gains and biases."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
)

import torch
import torch.nn.functional as F

from torchdyno.learners.protocol import FitResult
from torchdyno.reproducibility import get_rng_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import (
        Tensor,
        nn,
    )


class IntrinsicPlasticity:
    """Push every tanh or sigmoid unit of a model toward a target output distribution.

    A cell takes part if it has a per-unit ``gain`` and ``bias`` and a
    ``preactivation(u, h)``, as [`LeakyCell`][torchdyno.sequence.LeakyCell] does.
    Each unit's activation ``h = φ(g x + c)``, with ``x`` the cell's
    preactivation, is moved toward a target distribution by the closed-form
    gradients of the KL divergence. A tanh unit targets ``N(mu, sigma²)``, as
    in Schrauwen et al., "Improving reservoirs using intrinsic plasticity"
    (2008)::

        dc = -mu / sigma² + h / sigma² (2 sigma² + 1 - h² + mu h)

    and a sigmoid unit the exponential distribution of mean ``mu``, as in
    Triesch, "Synergies between intrinsic and synaptic plasticity in
    individual model neurons" (2005)::

        dc = -1 + (2 + 1 / mu) h - h² / mu

    both with ``dg = -1 / g + dc x``, applied online, unit by unit, after every
    timestep and averaged over the batch: ``c -= lr dc`` and ``g -= lr dg``. It
    is unsupervised (targets are ignored) and changes only the gains and
    biases, even if they are frozen to backprop. Fit the readout afterwards,
    e.g. with [`Ridge`][torchdyno.learners.Ridge].
    """

    def __init__(
        self, lr: float = 1e-3, mu: float = 0.0, sigma: float = 0.2, epochs: int = 1
    ):
        """Initializes the learner.

        Args:
            lr: the step size.
            mu: the target mean of the activations; positive for sigmoid units.
            sigma: the target standard deviation of tanh units.
            epochs: passes over ``train``.

        Raises:
            ValueError: if ``sigma`` is not positive.
        """
        if not sigma > 0:
            raise ValueError(f"sigma must be > 0, got {sigma}.")
        self.lr = lr
        self.mu = mu
        self.sigma = sigma
        self.epochs = epochs

    def fit(
        self,
        model: nn.Module,
        train: Iterable[tuple[Tensor, Tensor]],
        val: Iterable[tuple[Tensor, Tensor]] | None = None,  # noqa: ARG002
    ) -> FitResult:
        """Adapt every tanh or sigmoid cell of ``model`` on the inputs of ``train``.

        Args:
            model: the model; every cell with a ``gain``, a ``bias`` and a
                ``preactivation`` in it is adapted.
            train: batches of time-first ``(x, y)``; ``y`` is ignored.
            val: unused; accepted so every learner fits the same way.

        Returns:
            The RNG state at the start.

        Raises:
            ValueError: if the model has no such cell, one is neither tanh nor
                sigmoid, or one is sigmoid and ``mu`` is not positive.
        """
        cells = [m for m in model.modules() if _adaptable(m)]
        if not cells:
            raise ValueError(
                "Intrinsic plasticity needs a cell with a gain, a bias and "
                "preactivation(u, h), such as LeakyCell."
            )
        activations = [getattr(cell, "activation", None) for cell in cells]
        if not all(_is_tanh(f) or _is_sigmoid(f) for f in activations):
            raise ValueError("Intrinsic plasticity needs tanh or sigmoid activations.")
        if any(map(_is_sigmoid, activations)) and not self.mu > 0:
            raise ValueError(
                f"Sigmoid units target an exponential distribution, whose mean mu "
                f"must be > 0, got {self.mu}."
            )
        rng = get_rng_state()
        handles = [cell.register_forward_hook(self._adapt) for cell in cells]
        try:
            with torch.no_grad():
                for _ in range(self.epochs):
                    for x, _ in train:
                        model(x)
        finally:
            for handle in handles:
                handle.remove()
        return FitResult(rng=rng)

    def _adapt(self, cell: Any, args: tuple[Tensor, Tensor], _: Tensor) -> None:
        """One online step on the units of ``cell``, after it ran a timestep."""
        x = cell.preactivation(*args)
        h = cell.activation(cell.gain * x + cell.bias)
        if _is_sigmoid(cell.activation):
            bias = -1 + (2 + 1 / self.mu) * h - h**2 / self.mu
        else:
            var = self.sigma**2
            bias = -self.mu / var + (h / var) * (2 * var + 1 - h**2 + self.mu * h)
        gain = -1 / cell.gain + bias * x
        cell.bias.sub_(self.lr * bias.mean(0))
        cell.gain.sub_(self.lr * gain.mean(0))


def _adaptable(module: nn.Module) -> bool:
    """Whether ``module`` has the per-unit gain, bias and preactivation IP adapts."""
    return all(hasattr(module, name) for name in ("gain", "bias", "preactivation"))


def _is_tanh(activation: object) -> bool:
    """Whether ``activation`` is one of torch's tanh functions or modules."""
    return activation in (torch.tanh, F.tanh) or isinstance(activation, torch.nn.Tanh)


def _is_sigmoid(activation: object) -> bool:
    """Whether ``activation`` is one of torch's sigmoid functions or modules."""
    return activation in (torch.sigmoid, F.sigmoid) or isinstance(
        activation, torch.nn.Sigmoid
    )
