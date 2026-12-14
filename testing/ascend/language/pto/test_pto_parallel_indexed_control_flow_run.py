"""NPU checks for branch and tail masks on indexed PTO accesses."""

import pytest
import torch

import tilelang.ascend.language as T
from test_pto_parallel_gather_scatter_run import _run, npu as _npu

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("dtype,index_dtype", [("float32", "int32"), ("float16", "int16")])
def test_nested_gather_condition_and_scatter_restore_tail_mask(dtype, index_dtype, npu):
    @T.prim_func
    def main(A: T.Tensor((256,), dtype), I: T.Tensor((256,), index_dtype), C: T.Tensor((2, 256), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((256,), dtype)
            idx = T.alloc_shared((256,), index_dtype)
            y = T.alloc_shared((256,), dtype)
            after = T.alloc_shared((256,), dtype)
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C[0, :], y)
            T.copy(C[1, :], after)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(173):
                    if i >= 19:
                        if x[idx[i]] > 0:
                            y[idx[i]] = x[idx[idx[i]]]
                        else:
                            y[idx[i]] = x[i]
                    after[idx[i]] = x[i]
            T.copy(y, C[0, :])
            T.copy(after, C[1, :])

    x = (torch.arange(256) - 117).to(getattr(torch, dtype))
    idx = (torch.arange(256) * 37 + 11) % 256
    output = torch.full((2, 256), -999, dtype=x.dtype)
    expected = output.clone()
    selected = idx[19:173]
    expected[0, selected] = torch.where(x[selected] > 0, x[idx[selected]], x[19:173])
    expected[1, idx[:173]] = x[:173]
    _run(f"nested_indexed_{dtype}", main, [x, idx.to(getattr(torch, index_dtype)), output], expected, npu)


@pytest.mark.pto
def test_select_index_and_serial_scatter(npu):
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((256,), "int32"), C: T.Tensor((2, 256), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((2, 256), "int32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(173):
                    for j in T.serial(2):
                        if i >= 130 + j:
                            k = T.Select(i < 150, idx[idx[i]], idx[i])
                            y[j, idx[i]] = T.Select(j == 0, x[k], x[255 - idx[i]])
            T.copy(y, C)

    x = torch.arange(256, dtype=torch.int32) + 500
    idx = (torch.arange(256) * 37 + 11) % 256
    output = torch.full((2, 256), -999, dtype=x.dtype)
    expected = output.clone()
    for j in range(2):
        for i in range(130 + j, 173):
            k = idx[idx[i]] if i < 150 else idx[i]
            expected[j, idx[i]] = x[k] if j == 0 else x[255 - idx[i]]
    _run("serial_select_index", main, [x, idx.int(), output], expected, npu)
