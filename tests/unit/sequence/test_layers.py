import pytest
import torch
from torch import nn

from tests.unit.compositions import lru
from tests.unit.test_testing import SumCell
from torchdyno.matrices import Dense
from torchdyno.readout import (
    Last,
    Mean,
)
from torchdyno.sequence import (
    Concat,
    Delays,
    Diff,
    Lag,
    RandomConv,
    Recurrent,
    Reverse,
    Scan,
    Stack,
    Sum,
)


def test_recurrent_starts_from_zeros():
    layer = Recurrent(SumCell())
    x = torch.randn(4, 2, 3)
    torch.testing.assert_close(layer(x), layer.cell.input(x).cumsum(0))


def test_stack_concatenates_layers_run_in_series():
    first, second = Recurrent(SumCell()), Recurrent(SumCell())
    x = torch.randn(4, 2, 3)
    out = Stack(first, second)(x)
    assert out.shape == (4, 2, 6)
    torch.testing.assert_close(out[..., :3], first(x))
    torch.testing.assert_close(out[..., 3:], nn.Sequential(first, second)(x))


def test_stack_can_feed_the_input_to_every_layer():
    first, second = Recurrent(SumCell()), Recurrent(SumCell())
    second.cell.input = Dense(6, 3)
    x = torch.randn(4, 2, 3)
    out = Stack(first, second, feed_input=True)(x)
    torch.testing.assert_close(out[..., 3:], second(torch.cat([first(x), x], -1)))


def test_sum_adds_branches_and_its_slice_is_a_sum():
    layer = Recurrent(SumCell())
    x = torch.randn(4, 2, 3)
    residual = Sum(nn.Identity(), layer)
    torch.testing.assert_close(residual(x), x + layer(x))
    assert isinstance(residual[1:], Sum)


def test_reverse_runs_a_layer_backwards_and_skips_end_padding():
    layer = Recurrent(SumCell())
    x = torch.randn(5, 1, 3)
    expected = layer(x.flip(0)).flip(0)
    torch.testing.assert_close(Reverse(layer)(x), expected)
    padded = torch.cat([x, torch.full((2, 1, 3), torch.nan)])
    out = Reverse(layer)(padded)
    torch.testing.assert_close(out[:5], expected)
    assert out[5:].isnan().all()


def test_diff_is_absent_at_the_first_step():
    x = torch.randn(4, 2, 3)
    out = Diff()(x)
    assert out[0].isnan().all()
    torch.testing.assert_close(out[1:], x[1:] - x[:-1])
    torch.testing.assert_close(Mean()(out), (x[1:] - x[:-1]).mean(0))
    torch.testing.assert_close(Last()(out), x[-1] - x[-2])


def test_delays_stack_strided_copies_newest_first():
    x = torch.randn(6, 2, 3)
    out = Delays(3, stride=2)(x)
    assert out.shape == (6, 2, 9)
    torch.testing.assert_close(out[..., :3], x)
    torch.testing.assert_close(out[4:, :, 3:6], x[2:4])
    torch.testing.assert_close(out[4:, :, 6:], x[:2])
    assert (out[:2, :, 3:] == 0).all() and (out[:4, :, 6:] == 0).all()
    padded = Delays(2)(torch.cat([torch.full((1, 2, 3), torch.nan), x]))
    assert padded[0].isnan().all()
    torch.testing.assert_close(padded[1:], Delays(2)(x))
    with pytest.raises(ValueError, match="steps and stride"):
        Delays(0)


def test_lag_delays_a_link_between_layers():
    torch.manual_seed(0)
    x = torch.randn(6, 2, 3)
    late = Lag(2)(x)
    torch.testing.assert_close(late[2:], x[:4])
    assert (late[:2] == 0).all()
    torch.testing.assert_close(late, Delays(3)(x)[..., 6:])
    first = Recurrent(SumCell())
    link = nn.Sequential(first, Lag(3), Recurrent(SumCell()))
    torch.testing.assert_close(link(x), link[2](Lag(3)(first(x))))
    padded = Lag(1)(torch.cat([x, torch.full((1, 2, 3), torch.nan)]))
    assert padded[-1].isnan().all()
    torch.testing.assert_close(padded[:-1], Lag(1)(x))
    with pytest.raises(ValueError, match="steps"):
        Lag(0)


@pytest.mark.parametrize("make", [Lag, Delays])
@pytest.mark.parametrize("size", [1, 2, 5])
def test_delaying_layers_carry_their_last_steps_until_reset(make, size):
    torch.manual_seed(0)
    x = torch.randn(10, 2, 3, requires_grad=True)
    padded = x.masked_fill(torch.rand(10, 2, 1) < 0.2, torch.nan)
    layer = make(4, carry=True)
    chunks = [layer(chunk) for chunk in padded.split(size)]
    whole = make(4)(padded)
    torch.testing.assert_close(torch.cat(chunks), whole, equal_nan=True)
    assert not layer.state.requires_grad
    with pytest.raises(ValueError, match="reset_state"):
        layer(x[:, :1])
    layer.reset_state()
    torch.testing.assert_close(layer(padded), whole, equal_nan=True)


def test_a_layer_without_delay_carries_nothing():
    layer, x = Delays(1, carry=True), torch.randn(8, 2, 3)
    torch.testing.assert_close(torch.cat([layer(x[:4]), layer(x[4:])]), x)


LAYERS = {
    "recurrent": lambda: Recurrent(SumCell()),
    "scan": lambda: Scan(lru(features=3).cell),
    "random_conv": lambda: RandomConv(3, length=12, kernels=4),
}


@pytest.mark.parametrize("make", LAYERS.values(), ids=LAYERS.keys())
@pytest.mark.parametrize("shape", [(12, 3), (0, 2, 3), (12, 2, 3, 1)])
def test_layers_reject_inputs_that_are_not_time_first_sequences(make, shape):
    with pytest.raises(ValueError, match=r"\(T, B, F\)"):
        make()(torch.randn(shape))


@pytest.mark.parametrize("make", [LAYERS["recurrent"], LAYERS["scan"]])
def test_recurrent_layers_reject_a_state_of_the_wrong_shape(make):
    layer = make()
    with pytest.raises(ValueError, match="h0"):
        layer(torch.randn(5, 2, 3), h0=torch.zeros(1, layer.cell.state_size))


def test_random_conv_rejects_another_channel_count():
    with pytest.raises(ValueError, match="3 channels"):
        RandomConv(3, length=12, kernels=4)(torch.randn(12, 2, 2))


def test_a_slice_of_a_concat_is_a_concat():
    pooled = Concat(Last(), Mean(), Last())
    first_two = pooled[:2]
    assert isinstance(first_two, Concat)
    x = torch.randn(4, 2, 3)
    torch.testing.assert_close(first_two(x), pooled(x)[..., :6])
    assert isinstance(pooled[1], Mean)


def test_stack_continues_from_the_states_it_returned():
    stack = Stack(Recurrent(SumCell()), Recurrent(SumCell()))
    x = torch.randn(6, 2, 3)
    out = stack(x)
    torch.testing.assert_close(stack(x[3:], h0=out[2]), out[3:])


@pytest.mark.parametrize("make", [LAYERS["recurrent"], LAYERS["scan"]])
def test_carrying_layers_continue_from_their_last_state_until_reset(make):
    layer, x = make(), torch.randn(6, 2, 3)
    full = layer(x)
    layer.carry = True
    layer(x[:3])
    torch.testing.assert_close(layer(x[3:]), full[3:])
    assert not layer.state.requires_grad
    layer.reset_state()
    torch.testing.assert_close(layer(x), full)
