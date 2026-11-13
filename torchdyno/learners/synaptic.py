"""SynapticPlasticity: unsupervised adaptation of recurrent weights by local rules."""

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,
    Literal,
    get_args,
)

import torch

from torchdyno.learners.protocol import FitResult
from torchdyno.matrices import (
    to_dense,
    update_,
)
from torchdyno.reproducibility import get_rng_state
from torchdyno.sequence import Cell

if TYPE_CHECKING:
    from collections.abc import Iterable

    from torch import (
        Tensor,
        nn,
    )

Rule = Literal["oja", "anti-oja", "hebbian", "anti-hebbian", "bcm"]


class SynapticPlasticity:
    """Adapt every recurrent matrix of a model by a local, Hebbian-type rule.

    After every timestep, with ``x`` the state before it (presynaptic) and ``y``
    the state after it (postsynaptic), each connection ``W_ij`` moves by::

        hebbian:       lr y_i x_j
        anti-hebbian: -lr y_i x_j
        oja:           lr y_i (x_j - y_i W_ij)
        anti-oja:     -lr y_i (x_j - y_i W_ij)
        bcm:           lr y_i (y_i - theta) x_j

    averaged over the batch. Only nonzero entries change, so a sparse ``W`` keeps
    its connections, and the update reaches a structured matrix through
    [`update_()`][torchdyno.matrices.update_]. With ``normalize=True`` every row
    of ``W`` is rescaled to unit norm after each step. A cell takes part if its
    ``recurrent`` matrix maps the state to itself, as for
    [`LeakyCell`][torchdyno.sequence.LeakyCell]. It is unsupervised (targets are
    ignored) and changes only the recurrent matrices, even if they are frozen to
    backprop. Fit the readout afterwards, e.g. with
    [`Ridge`][torchdyno.learners.Ridge].
    """

    def __init__(
        self,
        rule: Rule = "oja",
        lr: float = 1e-3,
        theta: float = 0.0,
        normalize: bool = False,
        epochs: int = 1,
    ):
        """Initializes the learner.

        Args:
            rule: the local rule.
            lr: the step size.
            theta: the threshold of the ``"bcm"`` rule.
            normalize: rescale every row of ``W`` to unit norm after each step.
            epochs: passes over ``train``.

        Raises:
            ValueError: if ``rule`` is unknown.
        """
        if rule not in get_args(Rule):
            raise ValueError(
                f"Unknown rule {rule!r}. Choose from {sorted(get_args(Rule))}."
            )
        self.rule = rule
        self.lr = lr
        self.theta = theta
        self.normalize = normalize
        self.epochs = epochs

    def fit(
        self,
        model: nn.Module,
        train: Iterable[tuple[Tensor, Tensor]],
        val: Iterable[tuple[Tensor, Tensor]] | None = None,  # noqa: ARG002
    ) -> FitResult:
        """Adapt the recurrent matrix of every such cell of ``model`` on ``train``.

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
                "Synaptic plasticity needs a cell whose recurrent matrix maps the "
                "state to itself, such as LeakyCell."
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

    def _adapt(self, cell: Any, args: tuple[Tensor, Tensor], post: Tensor) -> None:
        """One step of the rule on ``cell.recurrent``, after the cell ran a timestep."""
        pre, w = args[1], to_dense(cell.recurrent)
        if self.rule == "bcm":
            delta = (post * (post - self.theta)).T @ pre / len(pre)
        else:
            delta = post.T @ pre / len(pre)
        if self.rule in ("oja", "anti-oja"):
            delta = delta - (post**2).mean(0)[:, None] * w
        if self.rule.startswith("anti"):
            delta = -delta
        update_(cell.recurrent, self.lr * delta * (w != 0))
        if self.normalize:
            w = to_dense(cell.recurrent)
            norms = w.norm(dim=1, keepdim=True)
            update_(cell.recurrent, w / norms.where(norms > 0, 1.0) - w)


def _adaptable(module: nn.Module) -> bool:
    """Whether ``module`` is a cell whose recurrent matrix maps its state to itself."""
    recurrent = getattr(module, "recurrent", None)
    return isinstance(module, Cell) and all(
        getattr(recurrent, side, None) == module.state_size
        for side in ("in_features", "out_features")
    )
