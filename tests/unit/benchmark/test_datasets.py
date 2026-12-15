import math

import pytest
import torch

from torchdyno.benchmark import (
    doublescroll,
    forecasting_benchmark,
    henon_map,
    kuramoto_sivashinsky,
    load_ucr,
    logistic_map,
    lorenz96,
    lorenz_benchmark,
    lorenz_system,
    mackey_glass,
    mackey_glass_benchmark,
    memory_capacity_benchmark,
    mso,
    multiscroll,
    narma,
    narma_benchmark,
    rabinovich_fabrikant,
    rossler,
    ucr_benchmark,
)
from torchdyno.objectives import MemoryCapacity


def test_lorenz_system_is_normalized_and_deterministic():
    trajectory = lorenz_system(500)
    assert trajectory.shape == (500, 3)
    assert trajectory.abs().max() == 1.0
    assert torch.equal(trajectory, lorenz_system(500))


def test_lorenz_benchmark_splits_contiguously():
    data = lorenz_benchmark(length=400, target_delay=2, splits=(0.5, 0.25))
    ((x_train, y_train),) = data.train_loader
    ((x_val, _),) = data.val_loader
    ((x_test, _),) = data.eval_loader
    assert [x_train.shape[0], x_val.shape[0], x_test.shape[0]] == [200, 100, 100]
    assert x_train.shape[1:] == (1, 3)
    full = lorenz_system(402)
    assert torch.equal(x_train[:, 0], full[:200])
    assert torch.equal(y_train[:, 0], full[2:202])
    assert torch.equal(x_test[-1, 0], full[399])


def test_mackey_glass_takes_euler_steps_from_a_constant_history():
    first = mackey_glass(2, step=0.1, sample=0.1)[0].item()
    assert first == pytest.approx(1.2 + 0.1 * (0.2 * 1.2 / (1 + 1.2**10) - 0.1 * 1.2))
    series = mackey_glass(1000)
    assert 0.2 < series.min() < series.max() < 1.4
    data = mackey_glass_benchmark(length=400, target_delay=3)
    ((x, y),) = data.train_loader
    assert x.shape == (200, 1, 1) and torch.equal(x[3:], y[:-3])


def test_narma_follows_its_recurrence():
    torch.manual_seed(0)
    u = torch.rand(30, dtype=torch.float64) * 0.5
    y = narma(u, order=4)
    assert (y[:3] == 0).all()
    assert y[3].item() == pytest.approx((1.5 * u[0] * u[3] + 0.1).item())
    expected = 0.3 * y[3] + 0.05 * y[3] * y[3] + 1.5 * u[1] * u[4] + 0.1
    assert y[4].item() == pytest.approx(expected.item())
    ((x, _),) = narma_benchmark(length=200).train_loader
    assert x.shape == (100, 1, 1)
    assert x.min() >= 0 and x.max() <= 0.5


def test_memory_capacity_targets_are_the_delayed_inputs():
    data = memory_capacity_benchmark(length=400, delays=5)
    ((x, y),) = data.train_loader
    assert y.shape == (200, 1, 5) and data.washout == 5
    for k in range(1, 6):
        assert torch.equal(y[k:, 0, k - 1], x[:-k, 0, 0])
    assert isinstance(data.task.primary, MemoryCapacity)


def test_maps_follow_their_equations_and_stay_bounded():
    assert henon_map(2)[:, 0].tolist() == pytest.approx([1.0, 1 - 1.4])
    assert henon_map(2)[1, 1].item() == pytest.approx(0.3)
    assert henon_map(2000).abs().max() < 1.5
    assert logistic_map(1, start=0.5).item() == pytest.approx(3.9 * 0.5 * 0.5)
    for r in (3.9, 4.0):
        series = logistic_map(2000, r=r)
        assert series.shape == (2000,) and 0 < series.min() < series.max() < 1
        assert series[-200:].std() > 0.1  # still moving
    with pytest.raises(ValueError, match="start"):
        logistic_map(10, start=1.5)


def _lorenz96_field(x, forcing=8.0):
    n = len(x)
    return [(x[(i + 1) % n] - x[i - 2]) * x[i - 1] - x[i] + forcing for i in range(n)]


FLOWS = {
    "rossler": (
        rossler,
        (-0.1, 0.0, 0.02),
        lambda x, y, z: [-y - z, x + 0.2 * y, 0.2 + z * (x - 5.7)],
    ),
    "multiscroll": (
        multiscroll,
        (-0.1, 0.5, -0.6),
        lambda x, y, z: [40 * (y - x), -12 * x - x * z + 28 * y, x * y - 3 * z],
    ),
    "doublescroll": (
        doublescroll,
        (0.37926545, 0.058339, -0.08167691),
        lambda v1, v2, i: [
            v1 / 1.2 - (g := (v1 - v2) / 3.44 + 4.5e-5 * math.sinh(11.6 * (v1 - v2))),
            g - i,
            v2 - 0.193 * i,
        ],
    ),
    "rabinovich_fabrikant": (
        rabinovich_fabrikant,
        (-1.0, 0.0, 0.5),
        lambda x, y, z: [
            y * (z - 1 + x**2) + 0.87 * x,
            x * (3 * z + 1 - x**2) + 0.87 * y,
            -2 * z * (1.1 + x * y),
        ],
    ),
    "lorenz96": (
        lambda length, dt=0.01: lorenz96(length, n=6, dt=dt),
        (8.01, 8.0, 8.0, 8.0, 8.0, 8.0),
        lambda *x: _lorenz96_field(x),
    ),
}


@pytest.mark.parametrize("name", FLOWS)
def test_flows_start_along_their_vector_field(name):
    generate, start, field = FLOWS[name]
    dt = 1e-4
    slope = (generate(1, dt=dt)[0].double() - torch.tensor(start)) / dt
    torch.testing.assert_close(
        slope, torch.tensor(field(*start), dtype=torch.float64), rtol=1e-2, atol=1e-2
    )


@pytest.mark.parametrize("name", FLOWS)
def test_flows_stay_on_their_attractors_deterministically(name):
    generate = FLOWS[name][0]
    trajectory = generate(1000)
    assert trajectory.shape == (1000, len(FLOWS[name][1]))
    assert trajectory.isfinite().all() and trajectory.abs().max() < 50
    assert trajectory[-200:].std(0).min() > 0.1  # still moving
    assert torch.equal(trajectory, generate(1000))


@pytest.mark.parametrize("name", FLOWS)
def test_flows_do_not_depend_on_the_default_dtype(name):
    generate = FLOWS[name][0]
    single = generate(1000)
    torch.set_default_dtype(torch.float64)
    try:
        double = generate(1000)
    finally:
        torch.set_default_dtype(torch.float32)
    assert torch.equal(single, double.float())


def test_lorenz96_takes_a_start_of_its_size():
    assert lorenz96(2, n=4, start=(1.0, 2.0, 3.0, 4.0)).shape == (2, 4)
    with pytest.raises(ValueError, match="n must be"):
        lorenz96(10, n=3)
    with pytest.raises(ValueError, match="start"):
        lorenz96(10, n=5, start=(1.0, 2.0))


def test_kuramoto_sivashinsky_conserves_the_mean_and_stays_bounded():
    field = kuramoto_sivashinsky(400, n=64)
    assert field.shape == (400, 64)
    assert field.mean(-1).abs().max() < 1e-5
    assert field.isfinite().all() and field.abs().max() < 5
    assert field[-1].std() > 0.5
    start = torch.sin(torch.arange(64) * 2 * math.pi / 64)
    assert not torch.equal(kuramoto_sivashinsky(1, n=64, start=start), field[:1])
    with pytest.raises(ValueError, match="even"):
        kuramoto_sivashinsky(10, n=63)
    with pytest.raises(ValueError, match="shape"):
        kuramoto_sivashinsky(10, n=64, start=torch.zeros(32))


def test_kuramoto_sivashinsky_follows_the_equation():
    n, m, h = 32, 4.0, 0.005
    k = torch.arange(n // 2 + 1, dtype=torch.float64) / m
    k[-1] = 0

    def field(u):  # -u_xx - u_xxxx - (u²)_x / 2
        linear = (k**2 - k**4) * torch.fft.rfft(u)
        return torch.fft.irfft(linear - 0.5j * k * torch.fft.rfft(u**2), n=n)

    x = 2 * math.pi * torch.arange(1, n + 1, dtype=torch.float64) / n
    u = torch.cos(x) * (1 + torch.sin(x))
    for _ in range(1000):  # plain Runge-Kutta 4, in steps small enough to be stable
        k1 = field(u)
        k2 = field(u + h / 2 * k1)
        k3 = field(u + h / 2 * k2)
        u = u + h / 6 * (k1 + 2 * k2 + 2 * k3 + field(u + h * k3))
    solved = kuramoto_sivashinsky(20, n=n, m=m, dt=0.25)[-1].double()
    torch.testing.assert_close(solved, u, rtol=0, atol=1e-4)


def test_mso_adds_the_first_k_sines():
    t = torch.arange(50, dtype=torch.float64)
    expected = torch.sin(0.2 * t) + torch.sin(0.311 * t)
    torch.testing.assert_close(mso(50).double(), expected, rtol=0, atol=1e-6)
    assert mso(50, k=8).shape == (50,)
    for k in (0, 9):
        with pytest.raises(ValueError, match="k must be"):
            mso(10, k=k)


def test_forecasting_benchmark_targets_the_series_ahead():
    series = rossler(400)
    data = forecasting_benchmark(series, "rossler", target_delay=3, washout=10)
    ((x, y),) = data.train_loader
    assert data.name == "rossler" and data.washout == 10
    assert x.shape == (198, 1, 3) and torch.equal(x[3:], y[:-3])
    assert torch.equal(x[:, 0], series[:198])
    ((x, y),) = forecasting_benchmark(mso(100)).eval_loader
    assert x.shape == (26, 1, 1) and torch.equal(x[1:], y[:-1])


def test_ucr_and_uea_files_load_time_first_and_padded_with_nan(tmp_path):
    folder = tmp_path / "Toy"
    folder.mkdir()
    (folder / "Toy_TRAIN.tsv").write_text(
        "2\t1.0\t2.0\t3.0\n10\t4.0\t5.0\tNaN\n2\t0\t0\t0\n"
    )
    (folder / "Toy_TEST.tsv").write_text("10\t1.0\t2.0\t3.0\n")
    (x, y), (x_test, y_test), classes = load_ucr(tmp_path, "Toy")
    assert classes == ["2", "10"]
    assert x.shape == (3, 3, 1) and y.tolist() == [0, 1, 0] and y_test.tolist() == [1]
    assert x[:, 1, 0].tolist()[:2] == [4.0, 5.0] and x[2, 1, 0].isnan()
    folder = tmp_path / "Multi"
    folder.mkdir()
    header = "# a comment\n@problemName Multi\n@classLabel true a b\n@data\n"
    (folder / "Multi_TRAIN.ts").write_text(header + "1,2,3:4,5,6:a\n7,?:8,9:b\n")
    (folder / "Multi_TEST.ts").write_text(header + "1,2:3,4:b\n")
    (x, y), (x_test, _), classes = load_ucr(tmp_path, "Multi")
    assert classes == ["a", "b"] and y.tolist() == [0, 1]
    assert x.shape == (3, 2, 2) and x_test.shape == (3, 1, 2)
    assert x[:, 0].tolist() == [[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]]
    assert x[1, 1, 0].isnan() and x[2, 1].isnan().all()
    data = ucr_benchmark(tmp_path, "Toy", batch_size=2, val=1 / 3)
    assert [len(b[1]) for b in data.train_loader] == [2]
    assert len(data.val_loader[0][1]) == 1
    with pytest.raises(FileNotFoundError):
        load_ucr(tmp_path, "Missing")
