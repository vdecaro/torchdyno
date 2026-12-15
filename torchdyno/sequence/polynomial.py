"""Monomials: polynomial features of every step."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import nn

if TYPE_CHECKING:
    from torch import Tensor


class Monomials(nn.Module):
    """Every distinct product of ``order`` features, e.g. ``x₁², x₁x₂, x₂²`` for two.

    The nonlinear features of the nonlinear vector autoregression in Gauthier et
    al., "Next generation reservoir computing" (2021): after
    [`Delays`][torchdyno.sequence.Delays], ``Concat(nn.Identity(), Monomials(2))``
    holds its linear and quadratic terms, and the readout's bias its constant.
    It maps the last dimension, from ``F`` features to ``C(F + order - 1,
    order)``, so it applies to any shape.
    """

    def __init__(self, order: int):
        """Initializes the layer.

        Args:
            order: the degree of every product.

        Raises:
            ValueError: if ``order`` is not positive.
        """
        super().__init__()
        if order < 1:
            raise ValueError(f"order must be >= 1, got {order}.")
        self.order = order

    def forward(self, x: Tensor) -> Tensor:
        """The monomials of the features of ``x``.

        Args:
            x: the input, features in the last dimension.

        Returns:
            The products, in lexicographic order of their factors.
        """
        features = torch.arange(x.shape[-1], device=x.device)
        index = torch.combinations(features, self.order, with_replacement=True)
        return x[..., index.reshape(-1, self.order)].prod(-1)
