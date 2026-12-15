"""Initialisers: callables that fill a tensor in place, as ``torch.nn.init``."""

from __future__ import annotations

import math
from typing import (
    TYPE_CHECKING,
    Literal,
)

import torch
from torch import nn

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
    )

    from torch import Tensor

    Init = Callable[[Tensor], Tensor]


def _real(tensor: Tensor) -> Tensor:
    """A real view of ``tensor``: the real and imaginary parts if it is complex."""
    return torch.view_as_real(tensor) if tensor.is_complex() else tensor


def uniform(scale: float | Tensor) -> Init:
    """Initialise from ``U(-scale, scale)``; complex parts are drawn independently.

    Args:
        scale: the half-width of the interval, or a tensor of them that
            broadcasts to the matrix, e.g. one per input column to scale each
            input channel.

    Returns:
        An in-place initialiser.
    """

    def init(tensor: Tensor) -> Tensor:
        if isinstance(scale, torch.Tensor):
            nn.init.uniform_(_real(tensor), -1.0, 1.0)
            return tensor.mul_(scale.to(tensor.device))
        nn.init.uniform_(_real(tensor), -scale, scale)
        return tensor

    return init


def normal(std: float | Tensor) -> Init:
    """Initialise from ``N(0, std²)``; complex parts are drawn independently.

    Args:
        std: the standard deviation of each part, or a tensor of them that
            broadcasts to the matrix, e.g. one per input column.

    Returns:
        An in-place initialiser.
    """

    def init(tensor: Tensor) -> Tensor:
        if isinstance(std, torch.Tensor):
            nn.init.normal_(_real(tensor))
            return tensor.mul_(std.to(tensor.device))
        nn.init.normal_(_real(tensor), 0.0, std)
        return tensor

    return init


def bernoulli(p: float = 0.5) -> Init:
    """Initialise every entry to ``+1`` with probability ``p``, else to ``-1``.

    Complex parts are drawn independently.

    Args:
        p: the probability of ``+1``.

    Returns:
        An in-place initialiser.

    Raises:
        ValueError: if ``p`` is outside ``[0, 1]``.
    """
    if not 0 <= p <= 1:
        raise ValueError(f"p must be in [0, 1], got {p}.")

    def init(tensor: Tensor) -> Tensor:
        with torch.no_grad():
            _real(tensor).bernoulli_(p).mul_(2).sub_(1)
            return tensor

    return init


def polar(
    magnitude: tuple[float, float], phase: tuple[float, float] = (0.0, 2 * math.pi)
) -> Init:
    """Initialise complex entries as ``r e^(iθ)``, ``r`` and ``θ`` uniform in ranges.

    E.g. the eigenvalues of a complex diagonal reservoir, as in Pinna et al.,
    "ParalESN: Enabling parallel information processing in Reservoir Computing"
    (2026): ``magnitude[1] < 1`` keeps every mode stable. The modulus is uniform,
    not the area, so draws are denser near the centre of the disc than on a
    uniform disc.

    Args:
        magnitude: the range ``(low, high)`` of the modulus ``r``.
        phase: the range ``(low, high)`` of the phase ``θ``, in radians.

    Returns:
        An in-place initialiser, which raises ``TypeError`` on a real tensor.

    Raises:
        ValueError: unless ``0 <= magnitude[0] <= magnitude[1]`` and
            ``phase[0] <= phase[1]``.
    """
    if not 0.0 <= magnitude[0] <= magnitude[1]:
        raise ValueError(f"Need 0 <= low <= high for magnitude, got {magnitude}.")
    if not phase[0] <= phase[1]:
        raise ValueError(f"Need low <= high for phase, got {phase}.")

    def init(tensor: Tensor) -> Tensor:
        if not tensor.is_complex():
            raise TypeError(f"polar() draws complex entries, got {tensor.dtype}.")
        with torch.no_grad():
            r = torch.empty_like(tensor.real).uniform_(*magnitude)
            theta = torch.empty_like(r).uniform_(*phase)
            return tensor.copy_(torch.polar(r, theta))

    return init


def cycle(weight: float) -> Init:
    """Initialise a square matrix as a ring: unit ``i`` feeds unit ``i + 1 mod n``.

    The simple cycle reservoir of Rodan and Tino, "Minimum complexity echo state
    network" (2011): every connection has the same ``weight``, which is also
    the spectral radius.

    Args:
        weight: the weight of every connection in the ring.

    Returns:
        An in-place initialiser.
    """

    def init(tensor: Tensor) -> Tensor:
        with torch.no_grad():
            tensor.zero_()
            ring = torch.arange(tensor.shape[0], device=tensor.device)
            return tensor.index_put_((ring.roll(-1), ring), tensor.new_tensor(weight))

    return init


def line(weight: float) -> Init:
    """Initialise a square matrix as a delay line: unit ``i`` feeds unit ``i + 1``.

    The ring of [`cycle()`][torchdyno.matrices.cycle] without the connection
    that closes it, so the last unit feeds no one and every eigenvalue is zero.

    Args:
        weight: the weight of every connection in the line.

    Returns:
        An in-place initialiser.
    """

    def init(tensor: Tensor) -> Tensor:
        with torch.no_grad():
            tensor.zero_()
            units = torch.arange(1, tensor.shape[0], device=tensor.device)
            return tensor.index_put_((units, units - 1), tensor.new_tensor(weight))

    return init


def block_input(init: Init = nn.init.uniform_) -> Init:
    """Apply ``init``, then connect each input to its own block of units only.

    For an ``(n, F)`` input matrix, input ``j`` drives units ``j n / F`` to
    ``(j + 1) n / F - 1``, as the inputs of the reservoir that Cazalets and
    Dambre, "Reshaping reservoirs with unsupervised Hebbian adaptation" (2026),
    grow with [`StructuralPlasticity`][torchdyno.learners.StructuralPlasticity].

    Args:
        init: the initialiser of the entries kept; ``U(0, 1)`` by default.

    Returns:
        An in-place initialiser, which raises ``ValueError`` unless the units
        are a multiple of the inputs.
    """

    def blocks(tensor: Tensor) -> Tensor:
        units, inputs = tensor.shape
        if units % inputs:
            raise ValueError(
                f"The {units} units must be a multiple of the {inputs} inputs."
            )
        init(tensor)
        with torch.no_grad():
            owner = torch.arange(units, device=tensor.device) // (units // inputs)
            return tensor.mul_(
                owner[:, None] == torch.arange(inputs, device=owner.device)
            )

    return blocks


def cluster(
    clusters: int = 3, p_in: float = 0.1, p_out: float = 0.01, init: Init | None = None
) -> Init:
    """Initialise a square matrix as clusters: dense inside, sparse between them.

    The units split into ``clusters`` equal groups, and each connection exists
    with probability ``p_in`` inside a group and ``p_out`` between two.

    Args:
        clusters: the number of groups.
        p_in: the probability of a connection inside a group.
        p_out: the probability of a connection between two groups.
        init: the initialiser of the weights; ``N(0, 1)`` by default.

    Returns:
        An in-place initialiser, which raises ``ValueError`` unless the units
        are a multiple of ``clusters``.

    Raises:
        ValueError: if ``clusters`` is not positive or a probability is outside
            ``[0, 1]``.
    """
    if clusters < 1:
        raise ValueError(f"clusters must be >= 1, got {clusters}.")
    if not (0 <= p_in <= 1 and 0 <= p_out <= 1):
        raise ValueError(f"Need p_in and p_out in [0, 1], got {p_in} and {p_out}.")

    def groups(tensor: Tensor) -> Tensor:
        units = tensor.shape[0]
        if units % clusters:
            raise ValueError(
                f"The {units} units must be a multiple of the {clusters} clusters."
            )
        (init or normal(1.0))(tensor)
        with torch.no_grad():
            group = torch.arange(units, device=tensor.device) // (units // clusters)
            same = group[:, None] == group[None]
            p = torch.where(same, p_in, p_out)
            return tensor.mul_(torch.rand(p.shape, device=p.device) < p)

    return groups


def small_world(
    neighbours: int = 2, rewire: float = 0.1, init: Init | None = None
) -> Init:
    """Initialise a square matrix as a small-world graph.

    From Watts and Strogatz, "Collective dynamics of 'small-world' networks"
    (1998): every unit starts connected both ways to its ``neighbours`` nearest
    units on a ring, half on each side. Then each of these links moves, with
    probability ``rewire``, from one of its two units to another unit chosen at
    random among those that unit is not connected to yet.

    Args:
        neighbours: the even number of ring neighbours of every unit.
        rewire: the probability that a link moves.
        init: the initialiser of the weights; ``N(0, 1)`` by default.

    Returns:
        An in-place initialiser, which raises ``ValueError`` unless there are
        more units than ``neighbours``.

    Raises:
        ValueError: if ``neighbours`` is odd or negative, or ``rewire`` is
            outside ``[0, 1]``.
    """
    if neighbours < 0 or neighbours % 2:
        raise ValueError(f"neighbours must be even and >= 0, got {neighbours}.")
    if not 0 <= rewire <= 1:
        raise ValueError(f"rewire must be in [0, 1], got {rewire}.")

    def graph(tensor: Tensor) -> Tensor:
        units = tensor.shape[0]
        if units <= neighbours:
            raise ValueError(
                f"Need more units than the {neighbours} neighbours, got {units}."
            )
        (init or normal(1.0))(tensor)
        ring = torch.arange(units)
        offsets = torch.arange(1, neighbours // 2 + 1)[:, None]
        heads, tails = ((ring + offsets) % units).flatten(), ring.repeat(len(offsets))
        linked = torch.zeros(units, units, dtype=torch.bool)
        linked[heads, tails] = linked[tails, heads] = True
        for head, tail in zip(heads, tails, strict=True):
            if torch.rand(()) >= rewire:
                continue
            free = (~linked[head]).logical_and_(ring != head).nonzero().flatten()
            if len(free):
                new = free[torch.randint(len(free), ())]
                linked[head, tail] = linked[tail, head] = False
                linked[head, new] = linked[new, head] = True
        with torch.no_grad():
            return tensor.mul_(linked.to(tensor.device))

    return graph


def sparse(init: Init, connectivity: float) -> Init:
    """Apply ``init``, then keep each entry with probability ``connectivity``.

    Args:
        init: the initialiser of the entries kept.
        connectivity: the probability that an entry is kept; the others are
            zero.

    Returns:
        An in-place initialiser.

    Raises:
        ValueError: if ``connectivity`` is outside ``(0, 1]``.
    """
    if not 0 < connectivity <= 1:
        raise ValueError(f"connectivity must be in (0, 1], got {connectivity}.")

    def thinned(tensor: Tensor) -> Tensor:
        init(tensor)
        with torch.no_grad():
            kept = torch.rand(tensor.shape, device=tensor.device) < connectivity
            return tensor.mul_(kept)

    return thinned


def fixed_degree(
    init: Init, degree: int, direction: Literal["in", "out"] = "in"
) -> Init:
    """Apply ``init``, then keep ``degree`` random entries of every row or column.

    Args:
        init: the initialiser of the entries kept.
        degree: the connections of every unit; the other entries are zero.
        direction: ``"in"`` counts the connections a unit receives, its row of
            ``W``, and ``"out"`` those it sends, its column.

    Returns:
        An in-place initialiser, which raises ``ValueError`` on a matrix with
        fewer than ``degree`` entries in that direction.

    Raises:
        ValueError: if ``degree`` is not positive or ``direction`` is unknown.
    """
    if degree < 1:
        raise ValueError(f"degree must be >= 1, got {degree}.")
    if direction not in ("in", "out"):
        raise ValueError(f"Unknown direction {direction!r}. Choose from ['in', 'out'].")
    dim = 1 if direction == "in" else 0

    def wired(tensor: Tensor) -> Tensor:
        if tensor.shape[dim] < degree:
            raise ValueError(
                f"The degree can be at most {tensor.shape[dim]}, got {degree}."
            )
        init(tensor)
        with torch.no_grad():
            order = torch.rand(tensor.shape, device=tensor.device)
            kept = torch.zeros_like(order).scatter_(
                dim, order.topk(degree, dim).indices, 1.0
            )
            return tensor.mul_(kept)

    return wired


def spectral(init: Init, rho: float) -> Init:
    """Apply ``init``, then rescale the square matrix to spectral radius ``rho``.

    Args:
        init: the initialiser to rescale.
        rho: the target spectral radius.

    Returns:
        An in-place initialiser, which raises ``ValueError`` if ``init`` draws a
        matrix whose eigenvalues are all zero, such as a delay line.

    Raises:
        ValueError: if ``rho`` is not positive.
    """
    if not rho > 0:
        raise ValueError(f"rho must be > 0, got {rho}.")

    def rescaled(tensor: Tensor) -> Tensor:
        init(tensor)
        with torch.no_grad():
            radius = torch.linalg.eigvals(tensor).abs().max()
            if radius == 0:
                raise ValueError(
                    "Every eigenvalue of the initial matrix is zero, so no scale "
                    "gives it a spectral radius."
                )
            return tensor.mul_(rho / radius)

    return rescaled


def fast_spectral(rho: float, connectivity: float = 1.0) -> Init:
    """Initialise to a spectral radius of about ``rho`` without computing eigenvalues.

    From Gallicchio, Micheli and Pedrelli, "Fast spectral radius initialization
    for recurrent neural networks" (2020): each entry exists with probability
    ``connectivity`` and is drawn from ``U(-a, a)``, with ``a = rho sqrt(3 /
    (connectivity n))``, so the eigenvalues of a large ``n x n`` matrix fill the
    disc of radius ``rho``. Complex parts are drawn independently, with ``a``
    divided by ``sqrt(2)``. Unlike [`spectral()`][torchdyno.matrices.spectral] it
    computes no eigenvalue, which suits matrices too large for that; the
    smaller the matrix, the rougher the radius.

    Args:
        rho: the target spectral radius.
        connectivity: the probability that an entry is nonzero.

    Returns:
        An in-place initialiser.

    Raises:
        ValueError: if ``rho`` is not positive or ``connectivity`` is outside
            ``(0, 1]``.
    """
    if not rho > 0:
        raise ValueError(f"rho must be > 0, got {rho}.")
    if not 0 < connectivity <= 1:
        raise ValueError(f"connectivity must be in (0, 1], got {connectivity}.")

    def init(tensor: Tensor) -> Tensor:
        parts = 2 if tensor.is_complex() else 1
        bound = rho * math.sqrt(3 / (parts * connectivity * tensor.shape[0]))
        with torch.no_grad():
            nn.init.uniform_(_real(tensor), -bound, bound)
            kept = torch.rand(tensor.shape, device=tensor.device) < connectivity
            return tensor.mul_(kept)

    return init


def inhibitory(init: Init, fraction: float) -> Init:
    """Apply ``init``, then make the first ``fraction`` of the units inhibitory.

    Every entry keeps its magnitude, and the columns of the first ``round(fraction
    n)`` units turn negative, so each unit's outgoing weights share one sign,
    as by Dale's principle, e.g. for the spiking units of
    [`LIFCell`][torchdyno.sequence.LIFCell]. To rescale the result, wrap it:
    ``spectral(inhibitory(init, fraction), rho)``.

    Args:
        init: the initialiser of the magnitudes.
        fraction: the fraction of units with negative outgoing weights.

    Returns:
        An in-place initialiser.

    Raises:
        ValueError: if ``fraction`` is outside ``[0, 1]``.
    """
    if not 0 <= fraction <= 1:
        raise ValueError(f"fraction must be in [0, 1], got {fraction}.")

    def signed(tensor: Tensor) -> Tensor:
        init(tensor)
        with torch.no_grad():
            tensor.abs_()
            tensor[:, : round(fraction * tensor.shape[1])] *= -1
            return tensor

    return signed
