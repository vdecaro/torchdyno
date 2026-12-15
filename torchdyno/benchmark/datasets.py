"""Synthetic benchmarks: chaotic systems, oscillators, NARMA and memory capacity."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from torchdyno.benchmark.dataset import BenchmarkDataset
from torchdyno.objectives import (
    MSE,
    NRMSE,
    MemoryCapacity,
    Regression,
    Task,
)

if TYPE_CHECKING:
    from collections.abc import (
        Callable,
        Sequence,
    )

    from torch import Tensor

_MSO_FREQUENCIES = (0.2, 0.311, 0.42, 0.51, 0.63, 0.74, 0.85, 0.97)


def lorenz_system(
    length: int,
    dt: float = 0.01,
    sigma: float = 10.0,
    beta: float = 8 / 3,
    rho: float = 28.0,
    start: tuple[float, float, float] = (0.1, 0.1, 0.1),
) -> torch.Tensor:
    """Integrate the Lorenz system with forward Euler.

    ``dx/dt = sigma (y - x)``, ``dy/dt = x (rho - z) - y``,
    ``dz/dt = x y - beta z``.

    Args:
        length: number of steps.
        dt: the step size.
        sigma: the sigma parameter.
        beta: the beta parameter.
        rho: the rho parameter.
        start: the initial ``(x, y, z)``.

    Returns:
        The ``(length, 3)`` trajectory, divided by its largest absolute value.
    """
    x, y, z = start
    points = []
    for _ in range(length):
        x, y, z = (
            x + dt * sigma * (y - x),
            y + dt * (x * (rho - z) - y),
            z + dt * (x * y - beta * z),
        )
        points.append((x, y, z))
    trajectory = torch.tensor(points)
    return trajectory / trajectory.abs().max()


def mackey_glass(
    length: int,
    tau: float = 17.0,
    beta: float = 0.2,
    gamma: float = 0.1,
    n: int = 10,
    step: float = 0.1,
    sample: float = 1.0,
    start: float = 1.2,
) -> torch.Tensor:
    """Integrate the Mackey-Glass delay equation with forward Euler.

    ``dx/dt = beta x(t - tau) / (1 + x(t - tau)^n) - gamma x(t)``, from
    ``x = start`` at and before time zero; ``tau = 17`` is mildly chaotic.

    Args:
        length: number of samples.
        tau: the delay.
        beta: the production rate.
        gamma: the decay rate.
        n: the nonlinearity's exponent.
        step: the integration step; ``tau`` and ``sample`` should be multiples.
        sample: the time between samples.
        start: the constant history before time zero.

    Returns:
        The ``(length,)`` series.
    """
    lag, every = round(tau / step), round(sample / step)
    history = [start] * (lag + 1)
    samples = []
    for i in range(length * every):
        x, delayed = history[-1], history[-1 - lag]
        history.append(x + step * (beta * delayed / (1 + delayed**n) - gamma * x))
        if (i + 1) % every == 0:
            samples.append(history[-1])
        del history[0]
    return torch.tensor(samples)


def narma(inputs: torch.Tensor, order: int = 10) -> torch.Tensor:
    """The NARMA system of a given order, driven by ``inputs``.

    ``y(t + 1) = 0.3 y(t) + 0.05 y(t) Σ_{i < order} y(t - i) + 1.5 u(t - order + 1)
    u(t) + 0.1``, from ``y = 0``; with ``u ~ U(0, 0.5)`` and order 10 it is the
    usual NARMA10. Higher orders can diverge.

    Args:
        inputs: the ``(T,)`` input ``u``.
        order: how many past outputs and inputs the next output depends on.

    Returns:
        The ``(T,)`` output: ``y(t + 1)``, the target at step ``t``.
    """
    u = inputs.tolist()
    y = [0.0] * (len(u) + 1)  # y[t] for t = 0, ..., T
    for t in range(order - 1, len(u)):
        recent = sum(y[t - order + 1 : t + 1])
        y[t + 1] = (
            0.3 * y[t] + 0.05 * y[t] * recent + 1.5 * u[t - order + 1] * u[t] + 0.1
        )
    return torch.tensor(y[1:], dtype=inputs.dtype)


def henon_map(
    length: int, a: float = 1.4, b: float = 0.3, start: tuple[float, float] = (0.0, 0.0)
) -> torch.Tensor:
    """Iterate the Hénon map: ``x' = 1 - a x² + y``, ``y' = b x``.

    From Hénon, "A two-dimensional mapping with a strange attractor" (1976).

    Args:
        length: number of steps.
        a: the a parameter.
        b: the b parameter.
        start: the initial ``(x, y)``.

    Returns:
        The ``(length, 2)`` trajectory after each step, not normalised.
    """
    x, y = start
    points = []
    for _ in range(length):
        x, y = 1 - a * x**2 + y, b * x
        points.append((x, y))
    return torch.tensor(points)


def logistic_map(length: int, r: float = 3.9, start: float = 0.1) -> torch.Tensor:
    """Iterate the logistic map ``x' = r x (1 - x)``; ``r = 3.9`` is chaotic.

    From May, "Simple mathematical models with very complicated dynamics" (1976).

    Args:
        length: number of steps.
        r: the growth rate.
        start: the initial ``x``, in ``(0, 1)``; with ``r = 4``, 0.5 falls to
            zero in two steps and stays there.

    Returns:
        The ``(length,)`` series after each step.

    Raises:
        ValueError: unless ``r > 0`` and ``0 < start < 1``.
    """
    if not (r > 0 and 0 < start < 1):
        raise ValueError(f"Need r > 0 and 0 < start < 1, got r={r}, start={start}.")
    x, points = start, []
    for _ in range(length):
        x = r * x * (1 - x)
        points.append(x)
    return torch.tensor(points)


def _rk4(
    field: Callable[[Tensor], Tensor],
    start: Sequence[float],
    length: int,
    dt: float,
    substeps: int = 1,
) -> Tensor:
    """``ds/dt = field(s)`` sampled every ``dt``, in RK4 steps of ``dt / substeps``."""
    # double whatever the default dtype: a chaotic flow amplifies any rounding
    s, h, points = torch.tensor(start, dtype=torch.float64), dt / substeps, []
    for _ in range(length * substeps):
        k1 = field(s)
        k2 = field(s + h / 2 * k1)
        k3 = field(s + h / 2 * k2)
        k4 = field(s + h * k3)
        s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        points.append(s)
    return torch.stack(points[substeps - 1 :: substeps]).to(torch.get_default_dtype())


def rossler(
    length: int,
    a: float = 0.2,
    b: float = 0.2,
    c: float = 5.7,
    dt: float = 0.1,
    start: tuple[float, float, float] = (-0.1, 0.0, 0.02),
) -> torch.Tensor:
    """Integrate the Rössler system with Runge-Kutta 4.

    ``dx/dt = -y - z``, ``dy/dt = x + a y``, ``dz/dt = b + z (x - c)``, from
    Rössler, "An equation for continuous chaos" (1976).

    Args:
        length: number of steps.
        a: the a parameter.
        b: the b parameter.
        c: the c parameter.
        dt: the step size.
        start: the initial ``(x, y, z)``.

    Returns:
        The ``(length, 3)`` trajectory after each step, not normalised.
    """

    def field(s: Tensor) -> Tensor:
        x, y, z = s
        return torch.stack([-y - z, x + a * y, b + z * (x - c)])

    return _rk4(field, start, length, dt)


def multiscroll(
    length: int,
    a: float = 40.0,
    b: float = 3.0,
    c: float = 28.0,
    dt: float = 0.01,
    start: tuple[float, float, float] = (-0.1, 0.5, -0.6),
) -> torch.Tensor:
    """Integrate Chen's double-scroll attractor with Runge-Kutta 4.

    ``dx/dt = a (y - x)``, ``dy/dt = (c - a) x - x z + c y``,
    ``dz/dt = x y - b z``, from Chen and Ueta, "Yet another chaotic attractor"
    (1999).

    Args:
        length: number of steps.
        a: the a parameter.
        b: the b parameter.
        c: the c parameter.
        dt: the step size.
        start: the initial ``(x, y, z)``.

    Returns:
        The ``(length, 3)`` trajectory after each step, not normalised.
    """

    def field(s: Tensor) -> Tensor:
        x, y, z = s
        return torch.stack([a * (y - x), (c - a) * x - x * z + c * y, x * y - b * z])

    return _rk4(field, start, length, dt)


def doublescroll(
    length: int,
    r1: float = 1.2,
    r2: float = 3.44,
    r4: float = 0.193,
    ir: float = 2 * 2.25e-5,
    beta: float = 11.6,
    dt: float = 0.25,
    start: tuple[float, float, float] = (0.37926545, 0.058339, -0.08167691),
) -> torch.Tensor:
    """Integrate the double-scroll electronic circuit with Runge-Kutta 4.

    With ``ΔV = V1 - V2`` and ``g = ΔV / R2 + ir sinh(β ΔV)``:
    ``dV1/dt = V1 / R1 - g``, ``dV2/dt = g - I``, ``dI/dt = V2 - R4 I``, as in
    Gauthier et al., "Next generation reservoir computing" (2021).

    Args:
        length: number of steps.
        r1: the resistance R1.
        r2: the resistance R2.
        r4: the resistance R4.
        ir: the factor of the ``sinh``, ``2 Ir`` in the circuit's equations.
        beta: the β parameter.
        dt: the step size.
        start: the initial ``(V1, V2, I)``.

    Returns:
        The ``(length, 3)`` trajectory after each step, not normalised.
    """

    def field(s: Tensor) -> Tensor:
        v1, v2, i = s
        g = (v1 - v2) / r2 + ir * torch.sinh(beta * (v1 - v2))
        return torch.stack([v1 / r1 - g, g - i, v2 - r4 * i])

    # the sinh is stiff: steps of dt = 0.25 diverge, so take 5 per sample
    return _rk4(field, start, length, dt, substeps=5)


def rabinovich_fabrikant(
    length: int,
    alpha: float = 1.1,
    gamma: float = 0.87,
    dt: float = 0.05,
    start: tuple[float, float, float] = (-1.0, 0.0, 0.5),
) -> torch.Tensor:
    """Integrate the Rabinovich-Fabrikant equations with Runge-Kutta 4.

    ``dx/dt = y (z - 1 + x²) + gamma x``, ``dy/dt = x (3 z + 1 - x²) + gamma y``,
    ``dz/dt = -2 z (alpha + x y)``, from Rabinovich and Fabrikant, "Stochastic
    self-modulation of waves in nonequilibrium media" (1979). From the default
    start, ``gamma = 0.89`` escapes to infinity near ``t = 71``.

    Args:
        length: number of steps.
        alpha: the alpha parameter.
        gamma: the gamma parameter.
        dt: the step size.
        start: the initial ``(x, y, z)``.

    Returns:
        The ``(length, 3)`` trajectory after each step, not normalised.
    """

    def field(s: Tensor) -> Tensor:
        x, y, z = s
        return torch.stack(
            [
                y * (z - 1 + x**2) + gamma * x,
                x * (3 * z + 1 - x**2) + gamma * y,
                -2 * z * (alpha + x * y),
            ]
        )

    return _rk4(field, start, length, dt)


def lorenz96(
    length: int,
    n: int = 36,
    forcing: float = 8.0,
    dt: float = 0.01,
    start: tuple[float, ...] | None = None,
) -> torch.Tensor:
    """Integrate the Lorenz-96 system of ``n`` variables with Runge-Kutta 4.

    ``dx_i/dt = (x_(i+1) - x_(i-2)) x_(i-1) - x_i + F``, indices modulo ``n``,
    from Lorenz, "Predictability: a problem partly solved" (1996).

    Args:
        length: number of steps.
        n: the number of variables, at least 4.
        forcing: the forcing ``F``.
        dt: the step size.
        start: the initial state; ``None`` puts every variable at ``F`` and
            the first at ``F + 0.01``.

    Returns:
        The ``(length, n)`` trajectory after each step, not normalised.

    Raises:
        ValueError: if ``n < 4`` or ``start`` does not have ``n`` values.
    """
    if n < 4:  # noqa: PLR2004 x_(i-2) to x_(i+1) must be distinct
        raise ValueError(f"n must be >= 4, got {n}.")
    if start is None:
        start = (forcing + 0.01, *[forcing] * (n - 1))
    elif len(start) != n:
        raise ValueError(f"start must have n={n} values, got {len(start)}.")

    def field(x: Tensor) -> Tensor:
        return (x.roll(-1) - x.roll(2)) * x.roll(1) - x + forcing

    return _rk4(field, start, length, dt)


def kuramoto_sivashinsky(
    length: int,
    n: int = 128,
    m: float = 16.0,
    dt: float = 0.25,
    start: Tensor | None = None,
) -> torch.Tensor:
    """Integrate the Kuramoto-Sivashinsky equation on a periodic domain.

    ``u_t = -u u_x - u_xx - u_xxxx`` on ``[0, 2π m)``, sampled at ``n`` points
    and integrated with the ETDRK4 scheme of Kassam and Trefethen,
    "Fourth-order time-stepping for stiff PDEs" (2005).

    Args:
        length: number of steps.
        n: the number of grid points, even.
        m: the scale of the domain, ``2π m`` long.
        dt: the step size.
        start: the initial ``(n,)`` field; ``None`` takes ``cos(x / m)
            (1 + sin(x / m))``.

    Returns:
        The ``(length, n)`` field after each step, not normalised.

    Raises:
        ValueError: if ``n`` is odd or ``start`` does not have ``n`` values.
    """
    if n % 2:
        raise ValueError(f"n must be even, got {n}.")
    if start is None:
        x = 2 * math.pi * m * torch.arange(1, n + 1, dtype=torch.float64) / n
        start = torch.cos(x / m) * (1 + torch.sin(x / m))
    elif start.shape != (n,):
        raise ValueError(f"start must have shape ({n},), got {tuple(start.shape)}.")
    k = torch.fft.fftfreq(n, 1 / n, dtype=torch.float64)
    k[n // 2] = 0
    k = k / m
    lin = k**2 - k**4
    e, e2 = torch.exp(dt * lin), torch.exp(dt * lin / 2)
    # contour integral over 16 points for the phi functions, as in the paper
    roots = torch.exp(
        1j * math.pi * (torch.arange(1, 17, dtype=torch.float64) - 0.5) / 16
    )
    lr = dt * lin[:, None] + roots[None, :]
    q = dt * ((torch.exp(lr / 2) - 1) / lr).mean(1).real
    f1 = (-4 - lr + torch.exp(lr) * (4 - 3 * lr + lr**2)) / lr**3
    f2 = (2 + lr + torch.exp(lr) * (-2 + lr)) / lr**3
    f3 = (-4 - 3 * lr - lr**2 + torch.exp(lr) * (4 - lr)) / lr**3
    f1, f2, f3 = (dt * f.mean(1).real for f in (f1, f2, f3))
    g = -0.5j * k

    def nonlinear(v: Tensor) -> Tensor:
        return g * torch.fft.fft(torch.fft.ifft(v).real ** 2)

    v, fields = torch.fft.fft(start.double()), []
    for _ in range(length):
        nv = nonlinear(v)
        a = e2 * v + q * nv
        na = nonlinear(a)
        b = e2 * v + q * na
        nb = nonlinear(b)
        c = e2 * a + q * (2 * nb - nv)
        v = e * v + nv * f1 + 2 * (na + nb) * f2 + nonlinear(c) * f3
        fields.append(torch.fft.ifft(v).real)
    return torch.stack(fields).to(torch.get_default_dtype())


def mso(length: int, k: int = 2) -> torch.Tensor:
    """Multiple superimposed oscillators: ``Σ_i sin(f_i t)`` for ``t = 0, 1, ...``.

    The ``f_i`` are the first ``k`` of ``0.2, 0.311, 0.42, 0.51, 0.63, 0.74, 0.85,
    0.97``, the MSO-k tasks of Jaeger et al., "Optimization and applications of
    echo state networks with leaky-integrator neurons" (2007).

    Args:
        length: number of samples.
        k: how many oscillators to add, from 1 to 8.

    Returns:
        The ``(length,)`` series, not normalised.

    Raises:
        ValueError: unless ``1 <= k <= 8``.
    """
    if not 1 <= k <= len(_MSO_FREQUENCIES):
        raise ValueError(f"k must be in [1, {len(_MSO_FREQUENCIES)}], got {k}.")
    t = torch.arange(length, dtype=torch.float64)[:, None]
    waves = torch.sin(t * torch.tensor(_MSO_FREQUENCIES[:k], dtype=torch.float64))
    return waves.sum(-1).to(torch.get_default_dtype())


def _split_in_time(
    name: str,
    task: Task,
    x: torch.Tensor,
    y: torch.Tensor,
    splits: tuple[float, float],
    washout: int,
) -> BenchmarkDataset:
    """Contiguous train, validation and evaluation segments, each one batch."""
    length = len(x)
    n_train, n_val = int(length * splits[0]), int(length * splits[1])
    cuts = [(0, n_train), (n_train, n_train + n_val), (n_train + n_val, length)]
    train, val, test = ([(x[a:b], y[a:b])] for a, b in cuts)
    return BenchmarkDataset(
        name=name,
        task=task,
        train_loader=train,
        eval_loader=test,
        val_loader=val,
        washout=washout,
    )


def forecasting_benchmark(
    series: torch.Tensor,
    name: str = "forecasting",
    target_delay: int = 1,
    splits: tuple[float, float] = (0.5, 0.25),
    washout: int = 0,
) -> BenchmarkDataset:
    """Forecasting any series: predict it ``target_delay`` steps ahead.

    E.g. ``forecasting_benchmark(rossler(3000), "rossler")``. The series is cut into
    contiguous train, validation and evaluation segments, each a single ``(T, 1, F)``
    batch, scored by [`Regression`][torchdyno.objectives.Regression].

    Args:
        series: the ``(T,)`` or ``(T, F)`` series.
        name: the dataset's name.
        target_delay: how many steps ahead the target is.
        splits: the train and validation fractions; evaluation gets the rest.
        washout: leading timesteps of each segment left unscored.

    Returns:
        The benchmark dataset, ``T - target_delay`` steps long.
    """
    batched = series.reshape(len(series), 1, -1)
    x, y = batched[:-target_delay], batched[target_delay:]
    return _split_in_time(name, Regression(), x, y, splits, washout)


def lorenz_benchmark(
    length: int = 3000,
    target_delay: int = 1,
    splits: tuple[float, float] = (0.5, 0.25),
    washout: int = 0,
) -> BenchmarkDataset:
    """Lorenz forecasting: predict the state ``target_delay`` steps ahead.

    The trajectory is cut into contiguous train, validation and evaluation
    segments, each a single ``(T, 1, 3)`` batch.

    Args:
        length: number of integration steps.
        target_delay: how many steps ahead the target is.
        splits: the train and validation fractions; evaluation gets the rest.
        washout: leading timesteps of each segment left unscored.

    Returns:
        The benchmark dataset.
    """
    trajectory = lorenz_system(length + target_delay)
    return forecasting_benchmark(trajectory, "lorenz", target_delay, splits, washout)


def mackey_glass_benchmark(
    length: int = 3000,
    target_delay: int = 1,
    splits: tuple[float, float] = (0.5, 0.25),
    washout: int = 0,
    tau: float = 17.0,
) -> BenchmarkDataset:
    """Mackey-Glass forecasting: predict the series ``target_delay`` steps ahead.

    Split as [`lorenz_benchmark()`][torchdyno.benchmark.lorenz_benchmark], in ``(T, 1,
    1)`` batches.

    Args:
        length: number of samples.
        target_delay: how many steps ahead the target is.
        splits: the train and validation fractions; evaluation gets the rest.
        washout: leading timesteps of each segment left unscored.
        tau: the delay of the equation.

    Returns:
        The benchmark dataset.
    """
    series = mackey_glass(length + target_delay, tau=tau)
    return forecasting_benchmark(series, "mackey_glass", target_delay, splits, washout)


def narma_benchmark(
    length: int = 3000,
    order: int = 10,
    splits: tuple[float, float] = (0.5, 0.25),
    washout: int = 0,
) -> BenchmarkDataset:
    """NARMA: from inputs ``u ~ U(0, 0.5)``, predict the system's next output.

    The inputs are drawn from torch's generator; split as
    [`lorenz_benchmark()`][torchdyno.benchmark.lorenz_benchmark], in ``(T, 1, 1)``
    batches.

    Args:
        length: number of steps.
        order: the order of the system, see [`narma()`][torchdyno.benchmark.narma].
        splits: the train and validation fractions; evaluation gets the rest.
        washout: leading timesteps of each segment left unscored.

    Returns:
        The benchmark dataset.
    """
    u = torch.rand(length) * 0.5
    x, y = u[:, None, None], narma(u, order)[:, None, None]
    return _split_in_time(f"narma{order}", Regression(), x, y, splits, washout)


def memory_capacity_benchmark(
    length: int = 3000,
    delays: int = 50,
    splits: tuple[float, float] = (0.5, 0.25),
    washout: int | None = None,
) -> BenchmarkDataset:
    """Memory capacity: recall the input of ``1, ..., delays`` steps ago.

    Jaeger's measure of short-term memory. The inputs ``u ~ U(-0.8, 0.8)`` are drawn
    from torch's generator, and output ``k`` is trained on ``u(t - k)``, so the primary
    metric, [`MemoryCapacity`][torchdyno.objectives.MemoryCapacity], is at most
    ``delays``. Split as [`lorenz_benchmark()`][torchdyno.benchmark.lorenz_benchmark],
    in ``(T, 1, ·)`` batches.

    Args:
        length: number of steps.
        delays: the number of delays, one output each.
        splits: the train and validation fractions; evaluation gets the rest.
        washout: leading timesteps of each segment left unscored; ``None``
            takes ``delays``, so every scored target is a real past input.

    Returns:
        The benchmark dataset.
    """
    u = torch.rand(length) * 1.6 - 0.8
    y = torch.stack([F.pad(u, (k, 0))[:length] for k in range(1, delays + 1)], -1)
    task = Task(
        {"memory_capacity": MemoryCapacity(), "nrmse": NRMSE(), "mse": MSE()},
        "memory_capacity",
        loss=F.mse_loss,
    )
    washout = delays if washout is None else washout
    return _split_in_time(
        "memory_capacity", task, u[:, None, None], y[:, None], splits, washout
    )
