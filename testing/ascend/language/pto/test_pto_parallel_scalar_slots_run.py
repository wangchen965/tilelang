"""A5 numerical checks for uniform integer addresses and local slots."""

import pytest
import tilelang
import torch

from testing.ascend.language.pto.test_pto_parallel_scalar_slots import (
    counter_kernel,
    integer_row_kernel,
    local_row_kernel,
    masked_counter_kernel,
    scalar_address_kernel,
    slot_kernel,
)

pytestmark = pytest.mark.pto


@pytest.mark.parametrize("n", [1, 128])
@pytest.mark.parametrize("dtype,array", [("int32", False), ("float32", False), ("int32", True)])
def test_uniform_slot(n, dtype, array):
    kernel = tilelang.compile(slot_kernel(n, dtype, array), target="pto")
    expected = torch.full((128,), -77, dtype=getattr(torch, dtype))
    out = expected.npu()
    expected[:n] = 10
    kernel(out)
    assert torch.equal(out.cpu(), expected)


@pytest.mark.parametrize("captured", [False, True])
def test_counter_between_units(captured):
    kernel = tilelang.compile(counter_kernel(captured, not captured), target="pto", out_idx=-1)
    expected = torch.full((256,), 10, dtype=torch.int32)
    if not captured:
        expected[128:] = 11
    assert torch.equal(kernel().cpu(), expected)


@pytest.mark.parametrize("mode", ["offset", "bind"])
def test_external_scalar_address(mode):
    kernel = tilelang.compile(scalar_address_kernel(mode), target="pto")
    x = torch.arange(256, dtype=torch.int32)
    out = torch.empty(128, dtype=torch.int32, device="npu")
    for row in (0, 1, 3):
        kernel(x.npu(), out, row)
        expected = x[:128] + row + 1 if mode == "bind" else x.reshape(2, 128)[row % 2]
        assert torch.equal(out.cpu(), expected)


def test_integer_row_uses_current_base():
    kernel = tilelang.compile(integer_row_kernel(), target="pto")
    x = torch.arange(4, dtype=torch.int32)[:, None] * 1000 + torch.arange(128, dtype=torch.int32)
    out = torch.empty_like(x, device="npu")
    for step in (2, 1, 4):
        kernel(x.npu(), out, step)
        assert torch.equal(out.cpu(), x[torch.arange(4) // step])


def test_private_row_between_units_preserves_inactive_lanes():
    kernel = tilelang.compile(local_row_kernel(private=True), target="pto", out_idx=1)
    x = torch.arange(256, dtype=torch.int32).reshape(2, 128)
    # Only lane zero changed its row in the preceding T.Parallel(1).
    expected = x[0].clone()
    expected[0] = x[1, 0]
    assert torch.equal(kernel(x.npu()).cpu(), expected)


@pytest.mark.parametrize("n", [1, 128])
def test_masked_private_counter(n):
    kernel = tilelang.compile(masked_counter_kernel(n), target="pto")
    for first, second in ((1, -1), (-1, -1), (1, 1), (-1, 1)):
        x = torch.zeros(128)
        x[0], x[1] = first, second
        expected = torch.full((128,), -77, dtype=torch.int32)
        out = expected.npu()
        kernel(x.npu(), out)
        expected[:127] = 10
        if first > 0:
            expected[: min(n, 127)] += torch.arange(1, min(n, 127) + 1, dtype=torch.int32)
        if second > 0:
            expected[:127] = 7
        assert torch.equal(out.cpu(), expected)
