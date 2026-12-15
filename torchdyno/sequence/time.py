"""Maps along time: reversal, differencing, delays."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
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


class _Delay(nn.Module):
    """Base of the layers that read up to ``reach`` steps before the current one."""

    def __init__(self, reach: int, carry: bool):
        super().__init__()
        self.reach = reach
        self.carry = carry
        self.state: Tensor | None = None

    def reset_state(self) -> None:
        """Forget the carried steps: the next call starts after zeros."""
        self.state = None

    def _extend(self, x: Tensor, absent: Tensor) -> Tensor:
        """``x``, zero at its absent steps, after the ``reach`` steps before it."""
        past = self.state if self.carry else None
        if past is None:
            past = x.new_zeros(self.reach, *x.shape[1:])
        if past.shape[1:] != x.shape[1:]:
            raise ValueError(
                f"The carried steps are (B, F) = {tuple(past.shape[1:])}, got an "
                f"input of {tuple(x.shape[1:])}; start over with reset_state()."
            )
        x = torch.cat([past, x.masked_fill(absent, 0)])
        if self.carry:
            self.state = x[len(x) - self.reach :].detach()
        return x


class Lag(_Delay):
    """The sequence ``d`` steps late: ``x_(t-d)``, zero before the first step.

    A delayed link between two layers, ``nn.Sequential(first, Lag(d),
    second)``, or from the input, ``Concat(nn.Identity(), Lag(d))``. A step a
    sequence does not have stays NaN, and is zero ``d`` steps later. With
    ``carry=True`` the layer keeps its last ``d`` steps, detached, and the next
    call continues from them, as [`Recurrent`][torchdyno.sequence.Recurrent]
    does from its last state.
    """

    def __init__(self, steps: int, carry: bool = False):
        """Initializes the layer.

        Args:
            steps: the delay ``d``.
            carry: start every call from the last steps of the previous one.

        Raises:
            ValueError: if ``steps`` is not positive.
        """
        if steps < 1:
            raise ValueError(f"steps must be >= 1, got {steps}.")
        super().__init__(steps, carry)
        self.steps = steps

    def forward(self, x: Tensor) -> Tensor:
        """Delay ``x``.

        Args:
            x: the sequence, shape ``(T, B, F)``.

        Returns:
            The delayed sequence, same shape.

        Raises:
            ValueError: if ``x`` does not match the carried steps.
        """
        absent = _absent(x)[..., None]
        return self._extend(x, absent)[: len(x)].masked_fill(absent, torch.nan)


class Delays(_Delay):
    """Each step beside delayed copies: ``[x_t; x_(t-s); ...; x_(t-(k-1)s)]``.

    The linear features of the nonlinear vector autoregression in Gauthier et
    al., "Next generation reservoir computing" (2021), from ``(T, B, F)`` to
    ``(T, B, k F)``; follow it with ``Concat(nn.Identity(), Monomials(2))`` for
    the nonlinear ones. Before the first step the copies are zero, so leave the
    first ``(k - 1) s`` steps out with a washout. A step a sequence does not have
    stays NaN, and is zero in the copies of the steps after it. With
    ``carry=True`` the layer keeps its last ``(k - 1) s`` steps, detached, and
    the next call continues from them, as
    [`Recurrent`][torchdyno.sequence.Recurrent] does from its last state.
    """

    def __init__(self, steps: int, stride: int = 1, carry: bool = False):
        """Initializes the layer.

        Args:
            steps: how many steps each output holds, ``k``, the current one
                included.
            stride: the steps ``s`` between two copies.
            carry: start every call from the last steps of the previous one.

        Raises:
            ValueError: if ``steps`` or ``stride`` is not positive.
        """
        if steps < 1 or stride < 1:
            raise ValueError(
                f"steps and stride must be >= 1, got steps={steps}, stride={stride}."
            )
        super().__init__((steps - 1) * stride, carry)
        self.steps = steps
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        """Stack the delayed copies of ``x``.

        Args:
            x: the sequence, shape ``(T, B, F)``.

        Returns:
            The copies, newest first, shape ``(T, B, k F)``.

        Raises:
            ValueError: if ``x`` does not match the carried steps.
        """
        absent = _absent(x)[..., None]
        extended = self._extend(x, absent)
        starts = [self.reach - k * self.stride for k in range(self.steps)]
        copies = [extended[start : start + len(x)] for start in starts]
        return torch.cat(copies, dim=-1).masked_fill(absent, torch.nan)
