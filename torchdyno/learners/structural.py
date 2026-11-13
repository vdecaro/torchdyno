"""StructuralPlasticity: unsupervised growth and pruning of recurrent connections."""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
)

import torch

from torchdyno.learners.protocol import FitResult
from torchdyno.learners.synaptic import _adaptable
from torchdyno.matrices import (
    to_dense,
    update_,
)
from torchdyno.reproducibility import get_rng_state

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import (
        Tensor,
        nn,
    )

_MIN_WINDOW = 3


class StructuralPlasticity:
    """Grow and prune every recurrent matrix of a model toward a target activity.

    The homeostatic rule (HAG) of Cazalets and Dambre, "Reshaping reservoirs
    with unsupervised Hebbian adaptation" (2026). The model runs over windows
    of timesteps; after each, every unit's activity ``A``, the mean of its
    state or, with ``homeostasis="variance"``, its standard deviation, over
    the window and the batch, is compared to the target: with ``z = (A -
    target) / spread``,

    - a unit with ``z >= 1`` is too active, and one of its incoming
      connections, drawn at random, loses ``increment``, down to zero;
    - a unit with ``z <= -1`` is not active enough, and gains ``increment`` on
      the connection from the unit most correlated with it over the window,
      among the other units not active enough. Once it has ``max_partners``
      incoming connections, only those can grow.

    With ``homeostasis="variance"``, a unit whose state stays at or above
    ``saturation`` over the whole window also has its incoming weights scaled
    by ``shrink``. The weights never turn negative, so start from a
    non-negative ``W``: the paper grows it from zeros, with
    [`block_input()`][torchdyno.matrices.block_input] inputs and a positive
    bias. A cell takes part if its ``recurrent`` matrix maps the state to
    itself, as for [`LeakyCell`][torchdyno.sequence.LeakyCell]; only a dense
    matrix can gain connections anywhere. It is unsupervised (targets are
    ignored) and changes only the recurrent matrices, even if they are frozen
    to backprop. Fit the readout afterwards, e.g. with
    [`Ridge`][torchdyno.learners.Ridge].
    """

    def __init__(
        self,
        target: float,
        spread: float,
        increment: float,
        window: int | tuple[int, int] | None = None,
        homeostasis: Literal["mean", "variance"] = "mean",
        max_partners: float = math.inf,
        saturation: float = 0.9,
        shrink: float = 0.9,
        washout: int = 0,
        epochs: int = 1,
    ):
        """Initializes the learner.

        Args:
            target: the target activity.
            spread: how far from the target the activity may be.
            increment: what a connection gains or loses at each change.
            window: the timesteps between two changes: a number, or a range
                ``(low, high)`` whose lengths, ten log-spaced ones, are drawn at
                random for every window; ``None`` takes each batch as one
                window. A window left over at the end of a batch is dropped.
            homeostasis: the activity, ``"mean"`` or ``"variance"`` (the
                standard deviation) of each unit's state.
            max_partners: the incoming connections beyond which a unit only
                strengthens those it has.
            saturation: the state above which a unit is saturated, for
                ``homeostasis="variance"``.
            shrink: the factor on a saturated unit's incoming weights.
            washout: leading timesteps of every batch run without a change.
            epochs: passes over ``train``.

        Raises:
            ValueError: if ``homeostasis`` is unknown, ``spread`` or
                ``increment`` is not positive, or a window is shorter than 3
                timesteps or empty.
        """
        if homeostasis not in ("mean", "variance"):
            raise ValueError(
                f"Unknown homeostasis {homeostasis!r}. "
                "Choose from ['mean', 'variance']."
            )
        if not spread > 0 or not increment > 0:
            raise ValueError(
                f"spread and increment must be > 0, got {spread} and {increment}."
            )
        if isinstance(window, int):
            window = (window, window)
        low, high = window or (_MIN_WINDOW, _MIN_WINDOW)
        if not _MIN_WINDOW <= low <= high:
            raise ValueError(
                f"Need 3 <= low <= high for the window, got {window}: the "
                "correlations leave out its first timestep."
            )
        self.target = target
        self.spread = spread
        self.increment = increment
        self.window = window
        self.lengths = torch.linspace(math.log(low), math.log(high), 10).exp()
        self.lengths = self.lengths.round().long().unique()
        self.homeostasis = homeostasis
        self.max_partners = max_partners
        self.saturation = saturation
        self.shrink = shrink
        self.washout = washout
        self.epochs = epochs

    def fit(
        self,
        model: nn.Module,
        train: Iterable[tuple[Tensor, Tensor]],
        val: Iterable[tuple[Tensor, Tensor]] | None = None,  # noqa: ARG002
    ) -> FitResult:
        """Grow and prune the recurrent matrix of every such cell of ``model``.

        Args:
            model: the model; every cell with a square ``recurrent`` matrix the
                size of its state is adapted.
            train: batches of time-first ``(x, y)``; ``y`` is ignored.
            val: unused; accepted so every learner fits the same way.

        Returns:
            The RNG state at the start.

        Raises:
            ValueError: if the model has no such cell.
        """
        cells = [m for m in model.modules() if _adaptable(m)]
        if not cells:
            raise ValueError(
                "Structural plasticity needs a cell whose recurrent matrix maps "
                "the state to itself, such as LeakyCell."
            )
        rng = get_rng_state()
        seen: dict[nn.Module, int] = {}
        states: dict[nn.Module, list[Tensor]] = {}
        lengths: dict[nn.Module, int] = {}

        def collect(cell: nn.Module, _args: object, post: Tensor) -> None:
            seen[cell] = seen.get(cell, 0) + 1
            if seen[cell] <= self.washout:
                return
            window = states.setdefault(cell, [])
            window.append(post)
            if self.window is None:
                return
            if cell not in lengths:
                lengths[cell] = self._length()
            if len(window) == lengths[cell]:
                self._change(cell, torch.stack(window))
                window.clear()
                del lengths[cell]

        handles = [cell.register_forward_hook(collect) for cell in cells]
        try:
            with torch.no_grad():
                for _ in range(self.epochs):
                    for x, _ in train:
                        seen.clear()
                        states.clear()
                        lengths.clear()
                        model(x)
                        self._change_on_batch(states)
        finally:
            for handle in handles:
                handle.remove()
        return FitResult(rng=rng)

    def _length(self) -> int:
        """The length of the next window, drawn among the log-spaced ones."""
        return int(self.lengths[torch.randint(len(self.lengths), ())])

    def _change_on_batch(self, states: dict[nn.Module, list[Tensor]]) -> None:
        """Without a window, one change of every cell on its states over the batch."""
        if self.window is not None:
            return
        for cell, window in states.items():
            if len(window) >= _MIN_WINDOW:
                self._change(cell, torch.stack(window))

    def _change(self, cell: Any, states: Tensor) -> None:
        """One change of ``cell.recurrent`` on the ``(T, B, H)`` states of a window."""
        w = to_dense(cell.recurrent)
        new = w.clone()
        flat = states.flatten(0, 1)
        if self.homeostasis == "mean":
            z = ((flat - self.target) / self.spread).mean(0)
        else:
            z = (flat.std(0, unbiased=False) - self.target) / self.spread
        rows = ((z >= 1) & (new != 0).any(1)).nonzero().flatten()
        if len(rows):
            cols = torch.multinomial((new[rows] != 0).double(), 1).flatten()
            new[rows, cols] = (new[rows, cols] - self.increment).clamp(min=0)
        weak = z <= -1
        if weak.sum() > 1:
            corr = torch.corrcoef(states[1:].flatten(0, 1).T)
            connected = new != 0
            full = connected.sum(1) >= self.max_partners
            others = weak & ~torch.eye(len(z), dtype=torch.bool, device=z.device)
            allowed = torch.where(full[:, None], connected, others)[weak]
            scores = corr[weak].where(allowed, torch.nan)
            best = scores.nan_to_num(-math.inf).amax(1, keepdim=True)
            ties = torch.isclose(scores, best)
            rows = weak.nonzero().flatten()[ties.any(1)]
            if len(rows):
                cols = torch.multinomial(ties[ties.any(1)].double(), 1).flatten()
                new[rows, cols] += self.increment
        if self.homeostasis == "variance":
            saturated = (flat >= self.saturation).all(0)
            new[saturated] *= self.shrink
        update_(cell.recurrent, new - w)
