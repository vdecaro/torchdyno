"""LIFCell: leaky integrate-and-fire spiking units."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torchdyno.sequence.cells.base import (
    Cell,
    _width,
)

if TYPE_CHECKING:
    from torch import Tensor

    from torchdyno.matrices import LinearMap


class LIFCell(Cell):
    """Leaky integrate-and-fire units, a spiking reservoir or liquid state machine.

    The state ``[v; s]`` holds each unit's membrane potential and whether it
    spiked at the last step::

        v̂ = (1 - a) v + B u + W s
        s' = 1 where v̂ > θ, else 0
        v' = 0 where s' = 1, else v̂

    so a unit that crosses the threshold ``θ`` spikes and resets to zero, and
    its spike reaches the others at the next step through ``W``. Draw ``W``
    with [`inhibitory()`][torchdyno.matrices.inhibitory] for inhibitory units.
    Spikes carry no gradient, so fit the readout, e.g. with
    [`Ridge`][torchdyno.learners.Ridge], rather than the cell.
    """

    leak: float | Tensor

    def __init__(
        self,
        input: LinearMap,
        recurrent: LinearMap,
        leak: float | Tensor = 0.0,
        threshold: float = 1.0,
    ):
        """Initializes the cell.

        Args:
            input: the input matrix ``B``, with a bias if the units need one.
            recurrent: the matrix ``W`` the spikes reach the units through.
            leak: the fraction ``a`` of the potential lost at every step: a
                constant, or a per-unit tensor kept as a buffer; ``0``
                integrates without leaking.
            threshold: the potential ``θ`` above which a unit spikes.

        Raises:
            ValueError: if a matrix or the leak does not match the units, the
                leak is outside ``[0, 1]`` or the threshold is not positive.
        """
        super().__init__()
        rate = torch.as_tensor(leak)
        if not torch.all((rate >= 0) & (rate <= 1)):
            raise ValueError(f"leak must be in [0, 1], got {leak}.")
        if not threshold > 0:
            raise ValueError(f"threshold must be > 0, got {threshold}.")
        units = recurrent.out_features
        _width("recurrent.in_features", recurrent.in_features, units)
        _width("input.out_features", input.out_features, units)
        if isinstance(leak, torch.Tensor) and leak.numel() != 1:
            _width("leak", leak.shape[-1], units)
        self.input = input
        self.recurrent = recurrent
        if isinstance(leak, torch.Tensor):
            self.register_buffer("leak", leak)
        else:
            self.leak = leak
        self.threshold = threshold
        self.units = units
        self.state_size = 2 * units

    def forward(self, u: Tensor, h: Tensor) -> Tensor:
        """Advance the state by one timestep.

        Args:
            u: the input, shape ``(B, F)``.
            h: ``[v; s]``, shape ``(B, state_size)``.

        Returns:
            The new state, in the same layout.
        """
        v, s = h[..., : self.units], h[..., self.units :]
        v = (1 - self.leak) * v + self.input(u) + self.recurrent(s)
        spikes = v.detach() > self.threshold
        return torch.cat([v.masked_fill(spikes, 0), spikes.to(v.dtype)], dim=-1)
