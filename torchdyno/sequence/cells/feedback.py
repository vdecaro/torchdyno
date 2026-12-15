"""FeedbackCell: a cell that also reads what a later layer output at the last step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from torchdyno.sequence.cells.base import Cell

if TYPE_CHECKING:
    from torch import (
        Tensor,
        nn,
    )


class FeedbackCell(Cell):
    """Close a loop: ``h' = cell([u; z], h)``, ``z`` the last output of ``readout``.

    ``readout`` is the layer the loop feeds back from, run on the cell's state
    at every step, so the inner cell's input matrix takes ``F + O`` features:

    - a map of the state, ``z = readout(h)``, such as a linear readout. Share
      it with the model's output, ``nn.Sequential(Recurrent(FeedbackCell(cell,
      readout)), readout)``, to feed the model's own prediction back, and train
      it in the loop with [`FORCE`][torchdyno.learners.FORCE].
    - a cell that reads the state, ``s' = readout(h', s)``, whose output ``s``
      is fed back, e.g. a second reservoir above the first. Its state joins
      this cell's, which becomes ``[h; s]``, as a
      [`Stack`][torchdyno.sequence.Stack] of the two would output it.

    Run it on a ``(T, B, 0)`` input to generate with no input at all.
    """

    def __init__(self, cell: Cell, readout: nn.Module):
        """Initializes the cell.

        Args:
            cell: the cell to run, reading ``[u; z]``.
            readout: the map from the state to the fed-back ``z``, or the cell
                whose state ``z`` is.
        """
        super().__init__()
        self.cell = cell
        self.readout = readout
        self.state_size = cell.state_size
        if isinstance(readout, Cell):
            self.state_size += readout.state_size

    def forward(self, u: Tensor, h: Tensor) -> Tensor:
        """Advance the state by one timestep.

        Args:
            u: the input, shape ``(B, F)``.
            h: the state, shape ``(B, state_size)``.

        Returns:
            The inner cell's new state, then the readout cell's if there is one.
        """
        if not isinstance(self.readout, Cell):
            return self.cell(torch.cat([u, self.readout(h)], dim=-1), h)
        h, s = h[..., : self.cell.state_size], h[..., self.cell.state_size :]
        h = self.cell(torch.cat([u, s], dim=-1), h)
        return torch.cat([h, self.readout(h, s)], dim=-1)
