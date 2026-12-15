import random

import pytest
import torch
from torch import nn

from torchdyno.matrices import (
    BlockDiagonal,
    Dense,
    Diagonal,
    SkewCoupling,
    bernoulli,
    block_input,
    cluster,
    cycle,
    effective_spectral_radius,
    fast_spectral,
    fixed_degree,
    inhibitory,
    line,
    normal,
    polar,
    small_world,
    sparse,
    spectral,
    spectral_radius,
    to_dense,
    uniform,
    update_,
)
from torchdyno.sequence import (
    Gate,
    RandomConv,
    RingDiagonal,
    ZOHDiagonal,
)

MATRICES = {
    "dense": lambda: Dense(6, 6),
    "diagonal": lambda: Diagonal(6, bound=torch.tanh),
    "block_diagonal": lambda: BlockDiagonal([2, 4], bound=torch.tanh),
    "skew_coupling": lambda: SkewCoupling([2, 2, 2], pairs="ring"),
}


@pytest.mark.parametrize("name", MATRICES)
def test_forward_applies_the_dense_matrix(name):
    torch.manual_seed(0)
    matrix = MATRICES[name]()
    x = torch.randn(5, 6)
    torch.testing.assert_close(matrix(x), x @ matrix.dense().T)


def test_dense_defaults_like_nn_linear():
    weight = Dense(16, 4).weight
    assert weight.shape == (4, 16)
    assert weight.abs().max() <= 16**-0.5
    assert Dense(16, 4).bias is None
    biased = Dense(16, 4, bias=nn.init.ones_)
    assert torch.equal(biased.bias, torch.ones(4))
    assert torch.equal(biased(torch.zeros(1, 16)), torch.ones(1, 4))


def test_initialisers():
    torch.manual_seed(0)
    assert Dense(50, 50, init=uniform(0.3)).weight.abs().max() <= 0.3
    assert Dense(200, 200, init=normal(0.5)).weight.std().item() == pytest.approx(
        0.5, rel=0.02
    )
    rescaled = Dense(30, 30, init=spectral(uniform(1.0), 0.9), dtype=torch.float64)
    assert spectral_radius(rescaled) == pytest.approx(0.9)


def test_initialisers_take_a_scale_per_input_channel():
    torch.manual_seed(0)
    scale = torch.tensor([0.1, 1.0, 10.0])
    for init in (uniform(scale), normal(scale)):
        w = Dense(3, 400, init=init).weight
        ratios = w.abs().mean(0) / w.abs().mean(0)[1]
        torch.testing.assert_close(ratios, scale, rtol=0.15, atol=0)
    w = Dense(3, 400, init=uniform(scale), dtype=torch.cfloat).dense()
    assert (w.real.abs().amax(0) <= scale).all() and (
        w.imag.abs().amax(0) <= scale
    ).all()


def test_cycle_is_a_ring_with_its_weight_as_spectral_radius():
    ring = Dense(5, 5, init=cycle(0.7))
    expected = 0.7 * torch.eye(5).roll(1, dims=0)
    torch.testing.assert_close(ring.weight.detach(), expected)
    assert spectral_radius(ring) == pytest.approx(0.7)
    assert spectral_radius(nn.Linear(4, 4)) > 0


def test_line_is_the_ring_without_its_last_connection():
    delay = Dense(5, 5, init=line(0.7)).weight.detach()
    torch.testing.assert_close(delay, 0.7 * torch.diag(torch.ones(4), -1))


def test_bernoulli_draws_signs():
    torch.manual_seed(0)
    signs = Dense(100, 100, init=bernoulli(0.3)).weight.detach()
    assert set(signs.unique().tolist()) == {-1.0, 1.0}
    assert (signs > 0).float().mean().item() == pytest.approx(0.3, abs=0.02)


def test_block_input_gives_every_input_its_own_units():
    torch.manual_seed(0)
    weight = Dense(3, 6, init=block_input()).weight.detach()
    expected = torch.eye(3).repeat_interleave(2, dim=0).bool()
    assert torch.equal(weight != 0, expected)
    assert weight.min() >= 0 and weight.max() < 1


def test_cluster_connects_inside_and_across_groups_by_their_probabilities():
    torch.manual_seed(0)
    blocks = torch.block_diag(*[torch.ones(3, 3)] * 3).bool()
    separate = Dense(9, 9, init=cluster(3, p_in=1.0, p_out=0.0)).weight.detach()
    assert torch.equal(separate != 0, blocks)
    linked = Dense(300, 300, init=cluster(3, p_in=0.5, p_out=0.1)).weight.detach() != 0
    inside = torch.block_diag(*[torch.ones(100, 100)] * 3).bool()
    assert linked[inside].float().mean().item() == pytest.approx(0.5, abs=0.02)
    assert linked[~inside].float().mean().item() == pytest.approx(0.1, abs=0.02)


def test_small_world_rewires_a_ring_lattice_keeping_every_link():
    torch.manual_seed(0)
    lattice = Dense(10, 10, init=small_world(4, rewire=0.0)).weight.detach() != 0
    apart = (torch.arange(10)[:, None] - torch.arange(10)).abs()
    on_ring = torch.minimum(apart, 10 - apart)
    assert torch.equal(lattice, (on_ring >= 1) & (on_ring <= 2))
    rewired = Dense(10, 10, init=small_world(4, rewire=1.0)).weight.detach() != 0
    assert not torch.equal(rewired, lattice)
    assert torch.equal(rewired, rewired.T) and rewired.sum() == lattice.sum()
    assert not rewired.diagonal().any()


@pytest.mark.parametrize("dtype", [torch.float32, torch.cfloat])
def test_sparse_keeps_the_draw_of_a_fraction_of_the_entries(dtype):
    torch.manual_seed(0)
    thin = Dense(300, 200, init=sparse(bernoulli(), 0.1), dtype=dtype).dense().detach()
    kept = thin != 0
    assert kept.float().mean().item() == pytest.approx(0.1, abs=0.01)
    parts = torch.view_as_real(thin[kept]) if dtype.is_complex else thin[kept]
    assert (parts.abs() == 1).all()
    full = Dense(30, 30, init=sparse(uniform(1.0), 1.0)).weight
    assert (full != 0).all()


def test_fixed_degree_connects_every_unit_to_the_same_number():
    torch.manual_seed(0)
    incoming = Dense(40, 30, init=fixed_degree(bernoulli(), 5)).weight.detach()
    assert ((incoming != 0).sum(1) == 5).all() and incoming.abs().max() == 1
    assert (incoming != 0).sum(0).unique().numel() > 1
    outgoing = Dense(40, 30, init=fixed_degree(bernoulli(), 5, "out")).weight.detach()
    assert ((outgoing != 0).sum(0) == 5).all()
    scaled = Dense(
        50, 50, init=spectral(fixed_degree(uniform(1.0), 5), 0.9), dtype=torch.float64
    )
    assert spectral_radius(scaled) == pytest.approx(0.9)


def test_fast_spectral_reaches_about_the_radius_without_rescaling():
    torch.manual_seed(0)
    sparse = Dense(800, 800, init=fast_spectral(0.9, connectivity=0.1))
    assert (sparse.weight != 0).float().mean().item() == pytest.approx(0.1, abs=0.01)
    assert spectral_radius(sparse) == pytest.approx(0.9, rel=0.05)
    dense = Dense(800, 800, init=fast_spectral(0.9), dtype=torch.complex64)
    assert spectral_radius(dense) == pytest.approx(0.9, rel=0.05)


def test_inhibitory_units_send_only_negative_weights():
    torch.manual_seed(0)
    weight = Dense(10, 10, init=inhibitory(uniform(1.0), 0.3)).weight.detach()
    assert (weight[:, :3] <= 0).all() and (weight[:, 3:] >= 0).all()
    most = Dense(90, 90, init=inhibitory(uniform(1.0), 0.7)).weight  # 0.7 * 90 < 63
    assert (most <= 0).all(0).sum() == 63
    scaled = Dense(
        10, 10, init=spectral(inhibitory(uniform(1.0), 0.3), 0.9), dtype=torch.float64
    )
    assert spectral_radius(scaled) == pytest.approx(0.9)


def test_effective_spectral_radius_mixes_the_identity_by_the_leak():
    ring = Dense(5, 5, init=cycle(0.7))
    assert effective_spectral_radius(ring, 0.5) == pytest.approx(1 - 0.5 * 0.3)
    assert effective_spectral_radius(ring, 1.0) == pytest.approx(0.7)
    leak = torch.tensor([0.2, 0.4, 0.6, 0.8, 1.0])
    jacobian = torch.diag(1 - leak) + leak[:, None] * ring.weight.detach()
    expected = torch.linalg.eigvals(jacobian.double()).abs().max().item()
    assert effective_spectral_radius(ring, leak) == pytest.approx(expected)


def test_diagonal_applies_its_bound():
    diagonal = Diagonal(4, init=nn.init.ones_, bound=torch.tanh)
    torch.testing.assert_close(diagonal.diagonal(), torch.tanh(torch.ones(4)))
    assert torch.equal(Diagonal(4, init=nn.init.ones_).dense(), torch.eye(4))


def test_block_diagonal_keeps_its_zeros_through_training():
    torch.manual_seed(0)
    matrix = BlockDiagonal([3, 3], init=lambda w: nn.init.sparse_(w, 0.5))
    zeros = matrix.dense() == 0
    assert zeros[:3, 3:].all() and zeros[3:, :3].all()
    assert zeros[:3, :3].any()  # the sparse blocks have zeros inside too
    opt = torch.optim.SGD(matrix.parameters(), lr=1.0)
    matrix(torch.randn(4, 6)).pow(2).sum().backward()
    opt.step()
    assert (matrix.dense()[zeros] == 0).all()


def test_block_diagonal_blocks_are_orthogonal_by_default():
    blocks = BlockDiagonal([3, 5]).dense()
    torch.testing.assert_close(blocks[:3, :3] @ blocks[:3, :3].T, torch.eye(3))
    torch.testing.assert_close(blocks[3:, 3:] @ blocks[3:, 3:].T, torch.eye(5))


def test_skew_coupling_stays_skew_and_sparse_through_training():
    torch.manual_seed(0)
    coupling = SkewCoupling([2, 2, 2], pairs=[(0, 1)])
    uncoupled = coupling.dense() == 0
    opt = torch.optim.SGD(coupling.parameters(), lr=0.1)
    coupling(torch.randn(4, 6)).pow(2).sum().backward()
    opt.step()
    coupled = coupling.dense()
    torch.testing.assert_close(coupled + coupled.T, torch.zeros(6, 6))
    assert (coupled[uncoupled] == 0).all()


def _coupled_pairs(coupling, sizes):
    offsets = [0, *torch.tensor(sizes).cumsum(0).tolist()]
    dense = coupling.dense()
    return {
        (i, j)
        for i in range(len(sizes))
        for j in range(i + 1, len(sizes))
        if dense[offsets[i] : offsets[i + 1], offsets[j] : offsets[j + 1]].any()
    }


def test_skew_coupling_pair_forms():
    sizes = [2, 2, 2, 2]  # 6 possible pairs
    torch.manual_seed(0)
    assert len(_coupled_pairs(SkewCoupling(sizes, pairs=1), sizes)) == 1
    assert len(_coupled_pairs(SkewCoupling(sizes, pairs=4), sizes)) == 4
    assert len(_coupled_pairs(SkewCoupling(sizes, pairs=0.5), sizes)) == 3
    ring = _coupled_pairs(SkewCoupling(sizes, pairs="ring"), sizes)
    assert ring == {(0, 1), (1, 2), (2, 3), (0, 3)}
    assert _coupled_pairs(SkewCoupling(sizes, pairs=[(2, 0)]), sizes) == {(0, 2)}


def test_skew_coupling_rejects_self_pairs():
    with pytest.raises(ValueError, match="coupled with itself"):
        SkewCoupling([2, 2], pairs=[(1, 1)])


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_matrices_keep_their_dtype(dtype):
    for matrix in (
        Dense(3, 3, bias=nn.init.zeros_, dtype=dtype),
        Diagonal(3, dtype=dtype),
        BlockDiagonal([3], dtype=dtype),
        SkewCoupling([2, 1], pairs="ring", dtype=dtype),
    ):
        assert matrix(torch.randn(2, 3, dtype=dtype)).dtype == dtype


def test_complex_dense_takes_real_input():
    torch.manual_seed(0)
    matrix = Dense(3, 4, init=normal(0.5), bias=normal(0.1), dtype=torch.cdouble)
    x = torch.randn(5, 3, dtype=torch.float64)
    out = matrix(x)
    assert out.dtype == torch.cdouble
    bias = torch.view_as_complex(matrix.bias)
    torch.testing.assert_close(out, x.to(torch.cdouble) @ matrix.dense().T + bias)


@pytest.mark.parametrize(
    "make",
    [
        lambda: Dense(3, 4, bias=normal(0.1), dtype=torch.cfloat),
        lambda: Diagonal(3, dtype=torch.cfloat),
    ],
)
@pytest.mark.parametrize("cast", [lambda m: m.double(), lambda m: m.to(torch.float64)])
def test_complex_matrices_keep_both_parts_under_casts(make, cast):
    torch.manual_seed(0)
    matrix = make()
    x = torch.randn(5, 3)
    expected = matrix(x).to(torch.cdouble)
    cast(matrix)
    out = matrix(x.double())
    assert out.dtype == torch.cdouble
    torch.testing.assert_close(out, expected, rtol=1e-6, atol=1e-6)


def test_spectral_rejects_what_it_cannot_rescale():
    with pytest.raises(ValueError, match="rho"):
        spectral(uniform(1.0), 0.0)
    delay_line = spectral(lambda w: w.copy_(torch.diag(torch.ones(3), -1)), 0.9)
    with pytest.raises(ValueError, match="eigenvalue"):
        delay_line(torch.empty(4, 4))


def test_skew_coupling_draws_its_pairs_from_torch():
    masks = []
    for python_seed in (0, 1):
        random.seed(python_seed)
        torch.manual_seed(0)
        masks.append(SkewCoupling([2] * 8, pairs=5).mask)
    assert torch.equal(*masks)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_matrices_initialise_in_half_precision(dtype):
    for matrix in (
        Dense(3, 3, init=spectral(uniform(1.0), 0.9), dtype=dtype),
        BlockDiagonal([3], dtype=dtype),
        SkewCoupling([2, 1], pairs="ring", dtype=dtype),
    ):
        assert matrix.weight.dtype == dtype
        assert matrix.dense().isfinite().all()


INVALID = {
    "dense width": (lambda: Dense(0, 3), "positive"),
    "diagonal size": (lambda: Diagonal(0), "positive"),
    "block size": (lambda: BlockDiagonal([2, 0]), "positive"),
    "block bound": (lambda: BlockDiagonal([2], bound=torch.sigmoid), "zero to zero"),
    "too many pairs": (lambda: SkewCoupling([2] * 3, pairs=4), "3 pairs"),
    "fraction above one": (lambda: SkewCoupling([2] * 3, pairs=1.5), r"\[0, 1\]"),
    "missing block": (lambda: SkewCoupling([2] * 3, pairs=[(0, 3)]), "No such pair"),
    "negative block": (lambda: SkewCoupling([2] * 3, pairs=[(-1, 0)]), "No such pair"),
    "repeated pair": (
        lambda: SkewCoupling([2] * 3, pairs=[(0, 1), (1, 0)]),
        "listed twice",
    ),
    "unknown form": (lambda: SkewCoupling([2] * 3, pairs="rnig"), "'ring'"),
    "bernoulli p": (lambda: bernoulli(1.5), r"\[0, 1\]"),
    "uneven input blocks": (lambda: Dense(2, 5, init=block_input()), "multiple"),
    "no clusters": (lambda: cluster(0), ">= 1"),
    "cluster p": (lambda: cluster(3, p_in=1.5), r"\[0, 1\]"),
    "uneven clusters": (lambda: Dense(10, 10, init=cluster(3)), "multiple"),
    "odd neighbours": (lambda: small_world(3), "even"),
    "rewire p": (lambda: small_world(2, rewire=-0.1), r"\[0, 1\]"),
    "too few units": (lambda: Dense(4, 4, init=small_world(4)), "more units"),
    "fast spectral rho": (lambda: fast_spectral(0.0), "rho"),
    "no connectivity": (lambda: fast_spectral(0.9, connectivity=0.0), r"\(0, 1\]"),
    "sparse connectivity": (lambda: sparse(uniform(1.0), 0.0), r"\(0, 1\]"),
    "no degree": (lambda: fixed_degree(uniform(1.0), 0), ">= 1"),
    "degree direction": (lambda: fixed_degree(uniform(1.0), 1, "both"), "direction"),
    "degree too large": (
        lambda: Dense(3, 4, init=fixed_degree(uniform(1.0), 4)),
        "at most 3",
    ),
    "inhibitory fraction": (lambda: inhibitory(uniform(1.0), 1.5), r"\[0, 1\]"),
}


@pytest.mark.parametrize(("make", "match"), INVALID.values(), ids=INVALID.keys())
def test_matrices_reject_shapes_they_cannot_build(make, match):
    with pytest.raises(ValueError, match=match):
        make()


def test_complex_initialisers_draw_both_parts():
    torch.manual_seed(0)
    weight = Dense(300, 300, init=normal(0.5), dtype=torch.cfloat).dense()
    for part in (weight.real, weight.imag):
        assert part.std().item() == pytest.approx(0.5, rel=0.02)
    bounded = Dense(50, 50, init=uniform(0.3), dtype=torch.cfloat).dense()
    assert bounded.real.abs().max() <= 0.3 and bounded.imag.abs().max() <= 0.3
    assert bounded.imag.abs().max() > 0.25


def test_polar_draws_moduli_and_phases_uniformly_on_their_ranges():
    torch.manual_seed(0)
    init = polar((0.4, 0.9), (0.5, 1.5))
    lam = Diagonal(4000, init=init, dtype=torch.cfloat).diagonal()
    assert lam.abs().min() >= 0.4 - 1e-6 and lam.abs().max() <= 0.9 + 1e-6
    assert lam.angle().min() >= 0.5 - 1e-6 and lam.angle().max() <= 1.5 + 1e-6
    assert lam.abs().mean().item() == pytest.approx(0.65, abs=0.01)
    assert Dense(3, 5, init=init, dtype=torch.cdouble).weight.dtype == torch.float64


def test_polar_rejects_empty_ranges_and_real_matrices():
    for magnitude, phase in [((-0.1, 0.5), (0.0, 1.0)), ((0.9, 0.4), (0.0, 1.0))]:
        with pytest.raises(ValueError, match="magnitude"):
            polar(magnitude, phase)
    with pytest.raises(ValueError, match="phase"):
        polar((0.4, 0.9), (1.0, 0.0))
    with pytest.raises(TypeError, match="complex"):
        Diagonal(4, init=polar((0.4, 0.9)))


@pytest.mark.parametrize("name", MATRICES)
def test_updates_keep_the_structure_of_the_matrix(name):
    torch.manual_seed(0)
    matrix = MATRICES[name]().requires_grad_(False)
    before = to_dense(matrix).clone()
    symmetric = torch.randn(6, 6)
    update_(matrix, 1e-3 * (symmetric + symmetric.T))
    after = to_dense(matrix)
    if name == "skew_coupling":  # a symmetric update has no skew part
        torch.testing.assert_close(after, before)
    else:
        assert not torch.equal(after, before)
    assert torch.equal(after == 0, before == 0) or name == "dense"
    assert not any(p.requires_grad for p in matrix.parameters())


def test_dense_and_updates_take_an_nn_linear():
    linear = nn.Linear(3, 2)
    before = to_dense(linear).clone()
    update_(linear, torch.ones(2, 3))
    torch.testing.assert_close(to_dense(linear), before + 1)


def test_parts_follow_torchs_default_dtype():
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    try:
        parts = [
            Dense(3, 3),
            Diagonal(3),
            BlockDiagonal([3]),
            SkewCoupling([2, 1], pairs="ring"),
            Gate(2, 3),
            RingDiagonal(3),
            ZOHDiagonal(3),
            RandomConv(1, length=20, kernels=3),
        ]
        for part in parts:
            tensors = [*part.parameters(), *part.buffers()]
            assert all(
                t.dtype == torch.float64 for t in tensors if t.is_floating_point()
            ), type(part).__name__
    finally:
        torch.set_default_dtype(previous)
