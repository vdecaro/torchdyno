"""Running a rule on a model's cells after every timestep a sequence has."""

from __future__ import annotations

from contextlib import contextmanager
from typing import (
    TYPE_CHECKING,
    Any,
)

from torchdyno.sequence import Recurrent
from torchdyno.sequence._checks import _absent

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Iterator,
    )

    from torch import (
        Tensor,
        nn,
    )


@contextmanager
def _after_each_step(
    model: nn.Module,
    cells: list[nn.Module],
    rule: Callable[[Any, tuple[Tensor, Tensor], Tensor], None],
) -> Iterator[None]:
    """Call ``rule(cell, (u, h), post)`` after every timestep of each of ``cells``.

    The tensors hold only the sequences that have the timestep, none of them if
    it is absent from all. Absence is read off the input of the layer that runs
    the cell, which need not be the model's, e.g. under ``Reverse``.
    """
    steps: dict[nn.Module, Iterator[Tensor]] = {}
    present: dict[nn.Module, Tensor] = {}

    def start(layer: Any, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        steps[layer.cell] = iter(~_absent(args[0] if args else kwargs["x"]))

    def advance(cell: nn.Module, _args: object) -> None:
        here = next(steps[cell])
        present.update(dict.fromkeys(cell.modules(), here))

    def after(cell: nn.Module, args: tuple[Tensor, Tensor], post: Tensor) -> None:
        here = present.get(cell, ...)  # every row of a cell no layer runs
        u, h = args
        rule(cell, (u[here], h[here]), post[here])

    layers = [m for m in model.modules() if isinstance(m, Recurrent)]
    handles = [
        *(m.register_forward_pre_hook(start, with_kwargs=True) for m in layers),
        *(c.register_forward_pre_hook(advance) for c in {m.cell for m in layers}),
        *(cell.register_forward_hook(after) for cell in cells),
    ]
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()
