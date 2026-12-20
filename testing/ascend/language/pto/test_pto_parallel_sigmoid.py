"""A5 sigmoid in a Parallel loop inside SimdVF."""

import pytest
import torch

import tilelang
import tilelang.ascend.language as T
import tilelang.testing

pytestmark = pytest.mark.pto


def _sigmoid_kernel(dtype, lanes, uniform):
    size = 2 * lanes
    extent = lanes + 3

    @T.prim_func
    def main(a: T.Tensor((size,), dtype), out: T.Tensor((size,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((size,), dtype)
            y = T.alloc_shared((size,), dtype)
            T.copy(a, x)
            T.copy(out, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    if uniform:
                        value = T.bind(T.sigmoid(x[0]))
                        y[i] = value
                    else:
                        y[i] = T.sigmoid(x[i])
            T.copy(y, out)

    return main


@tilelang.testing.requires_ascend
@pytest.mark.parametrize(
    "dtype,lanes,rtol,uniform",
    [
        ("float32", 64, 1e-6, False),
        ("float16", 128, 1e-3, False),
        ("bfloat16", 128, 8e-3, False),
        ("float16", 128, 1e-3, True),
        ("bfloat16", 128, 8e-3, True),
    ],
)
def test_sigmoid_tail(dtype, lanes, rtol, uniform):
    kernel = tilelang.compile(_sigmoid_kernel(dtype, lanes, uniform), target="pto")
    td = getattr(torch, dtype)
    extent = lanes + 3
    data = torch.linspace(-12, 12, lanes).repeat(2).to(td)
    data[extent - 3 : extent] = torch.tensor([-torch.inf, torch.inf, torch.nan], dtype=td)
    expected = torch.full_like(data, -1)
    out = expected.npu()
    values = data[0] if uniform else data[:extent]
    expected[:extent] = torch.sigmoid(values.float()).to(td)
    kernel(data.npu(), out)
    actual = out.cpu()
    torch.testing.assert_close(actual[:extent], expected[:extent], rtol=rtol, atol=0, equal_nan=True)
    torch.testing.assert_close(actual[extent:], expected[extent:], rtol=0, atol=0)
