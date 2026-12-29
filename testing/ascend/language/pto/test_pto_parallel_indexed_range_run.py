"""NPU numerics for direct and rebased element offsets."""

import pytest
import torch

from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_indexed_range import (
    AFFINE_SCATTER_CASES,
    REVERSE_SCATTER_CASES,
    affine_scatter_kernel,
    b16_transposed_index_kernel,
    block_coordinate_b16_scatter,
)

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("force_scatter", [False, True])
def test_b16_transposed_index_numerics(force_scatter, npu):
    source = (torch.arange(256, dtype=torch.float32) % 113 - 56).to(torch.float16)
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 256
    gathered = source[index].expand(128, 128).contiguous()
    if force_scatter:
        expected = torch.stack([gathered, source[:128].expand(128, 128)])
    else:
        expected = gathered
    output = torch.full_like(expected, 211)
    _run(
        f"b16_transposed_index_range_{force_scatter}",
        b16_transposed_index_kernel(force_scatter),
        [source, index.to(torch.uint16), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("dtype,extent,stride,origin,output_size", AFFINE_SCATTER_CASES + REVERSE_SCATTER_CASES)
def test_affine_scatter_numerics(dtype, extent, stride, origin, output_size, npu):
    source = (torch.arange(256) % 113 - 56).to(getattr(torch, dtype))
    output = torch.full((output_size,), 111, dtype=source.dtype)
    expected = output.clone()
    expected[torch.arange(extent) * stride + origin] = source[:extent]
    _run(
        f"affine_{dtype}_{extent}_{stride}_{origin}_{output_size}",
        affine_scatter_kernel(dtype, extent, stride, origin, output_size),
        [source, output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_block_coordinate_b16_scatter_numerics(npu):
    source = (torch.arange(256, dtype=torch.float32) % 113 - 56).to(torch.float16)
    output = torch.full((2, 512), 211, dtype=torch.float16)
    expected = output.clone()
    expected[0, torch.arange(128) * 2] = source[:128]
    expected[1, torch.arange(128) * 2 + 1] = source[:128]
    _run("block_coordinate_b16_scatter", block_coordinate_b16_scatter, [source, output], expected, npu)
