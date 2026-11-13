"""Maps along time without a state of their own: reversal, differencing, delays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import nn

from torchdyno.sequence._checks import _absent

if TYPE_CHECKING:
    from torch import Tensor


class Reverse(nn.Module):
    """Run a layer from the last timestep to the first.

    The output is aligned with the input, so ``Concat(layer, Reverse(other))``
    reads a sequence in both directions. Steps padded with NaN at the end of a
    shorter sequence come first in reverse, where a recurrent layer holds its
    initial state over them.
    """

    def __init__(self, layer: nn.Module):
        """Initializes the layer.

        Args:
            layer: the ``(T, B, F)`` to ``(T, B, H)`` layer to run in reverse.
        """
        super().__init__()
        self.layer = layer

    def forward(self, x: Tensor) -> Tensor:
        """Run the layer over ``x`` reversed in time.

        Args:
            x: the input sequence, shape ``(T, B, F)``.

        Returns:
            The layer's output, flipped back to the input's order.
        """
        return self.layer(x.flip(0)).flip(0)


class Diff(nn.Module):
    """The first difference over time: ``x_t - x_(t-1)``.

    The first step has no predecessor and is NaN, so it is absent for the layers
    and the pooling that follow. Concatenated with the input it would be partly
    NaN, which the learners reject; keep both by differencing after a layer.
    """

    def forward(self, x: Tensor) -> Tensor:
        """Difference ``x`` over time.

        Args:
            x: the sequence, shape ``(T, B, F)``.

        Returns:
            The differences, same shape, NaN at the first step.
        """
        return torch.cat([torch.full_like(x[:1], torch.nan), x.diff(dim=0)])


class Lag(nn.Module):
    """The sequence ``d`` steps late: ``x_(t-d)``, zero before the first step.

    A delayed link between two layers, ``nn.Sequential(first, Lag(d),
    second)``, or from the input, ``Concat(nn.Identity(), Lag(d))``. A step a
    sequence does not have stays NaN, and is zero ``d`` steps later.
    """

    def __init__(self, steps: int):
        """Initializes the layer.

        Args:
            steps: the delay ``d``.

        Raises:
            ValueError: if ``steps`` is not positive.
        """
        super().__init__()
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}.")
        self.steps = steps

    def forward(self, x: Tensor) -> Tensor:
        """Delay ``x``.

        Args:
            x: the sequence, shape ``(T, B, F)``.

        Returns:
            The delayed sequence, same shape.
        """
        absent = _absent(x)[..., None]
        late = F.pad(x.masked_fill(absent, 0), (0, 0, 0, 0, self.steps, 0))[: len(x)]
        return late.masked_fill(absent, torch.nan)


class Delays(nn.Module):
    """Each step beside delayed copies: ``[x_t; x_(t-s); ...; x_(t-(k-1)s)]``.

    The linear features of the nonlinear vector autoregression in Gauthier et
    al., "Next generation reservoir computing" (2021), from ``(T, B, F)`` to
    ``(T, B, k F)``; follow it with ``Concat(nn.Identity(), Monomials(2))`` for
    the nonlinear ones. Before the first step the copies are zero, so leave the
    first ``(k - 1) s`` steps out with a washout. A step a sequence does not have
    stays NaN, and is zero in the copies of the steps after it.
    """

    def __init__(self, steps: int, stride: int = 1):
        """Initializes the layer.

        Args:
            steps: how many steps each output holds, ``k``, the current one
                included.
            stride: the steps ``s`` between two copies.

        Raises:
            ValueError: if ``steps`` or ``stride`` is not positive.
        """
        super().__init__()
        if steps < 1 or stride < 1:
            raise ValueError(
                f"steps and stride must be >= 1, got steps={steps}, stride={stride}."
            )
        self.steps = steps
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        """Stack the delayed copies of ``x``.

        Args:
            x: the sequence, shape ``(T, B, F)``.

        Returns:
            The copies, newest first, shape ``(T, B, k F)``.
        """
        absent = _absent(x)[..., None]
        x = x.masked_fill(absent, 0)
        copies = [
            F.pad(x, (0, 0, 0, 0, k * self.stride, 0))[: len(x)]
            for k in range(self.steps)
        ]
        return torch.cat(copies, dim=-1).masked_fill(absent, torch.nan)
