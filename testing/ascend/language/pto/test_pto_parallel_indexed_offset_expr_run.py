"""NPU verification of scalar coordinates inside full indexed offsets."""

import pytest
import torch

from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_indexed_offset_expr import (
    chunk_division_offset,
    chunk_float_offset_kernel,
    chunk_uniform_gather_kernel,
    nested_b16_rebased_gather_kernel,
    scalar_floor_coordinate_kernel,
    scalar_select_coordinate_cast_kernel,
    saved_mask_offset_kernel,
)

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["scatter", "gather"])
def test_chunk_uniform_saved_mask_numerics(kind, npu):
    source = torch.arange(256, dtype=torch.float32) + 10
    index = torch.ones(256, dtype=torch.int32)
    output = torch.full_like(source, -777)
    expected = output.clone()
    if kind == "scatter":
        expected[3:5] = source[[7, 135]]
    else:
        expected[:128] = source[3]
        expected[128:] = source[4]
    _run(f"saved_mask_{kind}", saved_mask_offset_kernel(kind), [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("extent", [256, 150])
def test_scalar_select_cast_keeps_indexed_address_semantics(extent, npu):
    source = torch.arange(512, dtype=torch.float32) - 123
    index = (torch.arange(256, dtype=torch.int64) * 37 + 11) % 128
    index[0] = 0
    output = torch.full((256,), -777.0)
    expected = output.clone()
    offset = index[:extent] + 1
    expected[:extent] = source[offset]
    index[extent:] = -1
    _run(
        f"scalar_select_coordinate_cast_{extent}",
        scalar_select_coordinate_cast_kernel(extent),
        [source, index.to(torch.int32), output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_nested_b16_rebased_gather_numerics(npu):
    source = torch.arange(70000, dtype=torch.int64) % 256
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 256
    expected = index.clone()
    for _ in range(14):
        expected = source[66000 + expected]
    output = torch.full((128,), 211, dtype=torch.uint16)
    _run(
        "nested_b16_rebased_gather",
        nested_b16_rebased_gather_kernel,
        [source.to(torch.uint16), index.to(torch.uint16), output],
        expected.to(torch.uint16),
        npu,
    )


@pytest.mark.pto
def test_scalar_floor_coordinate_gather_numerics(npu):
    # `bx % 2` stays one scalar coordinate per launch block and adds to the
    # loaded offsets; every block must gather with its own broadcast value.
    source = torch.arange(256, dtype=torch.float32) - 123
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 200
    output = torch.full((4, 256), -777.0)
    expected = output.clone()
    for bx in range(4):
        expected[bx, :128] = source[index + bx % 2]
    _run(
        "scalar_floor_coordinate_gather",
        scalar_floor_coordinate_kernel("gather"),
        [source, index.to(torch.int32), output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_chunk_division_offset_numerics(npu):
    source = torch.arange(512, dtype=torch.int32) - 123
    columns = torch.arange(256)
    index = (columns * 37 + 11) % 256
    output = torch.full((4, 256), -777, dtype=torch.int32)
    expected = source[index + columns // 128].expand(4, 256).contiguous()
    _run("chunk_division_offset", chunk_division_offset, [source, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["saved", "compare", "cast"])
def test_chunk_float_offset_numerics(kind, npu):
    source = torch.arange(256, dtype=torch.float32)
    source[0] = {"saved": -0.5, "compare": 0.5, "cast": 3.0}[kind]
    index = torch.full((256,), 3, dtype=torch.int32)
    output = torch.full_like(source, -777)
    expected = output.clone()
    expected[3:5] = source[[135, 7] if kind == "saved" else [7, 135]]
    _run(f"chunk_float_offset_{kind}", chunk_float_offset_kernel(kind), [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["cast", "bound_compare"])
def test_chunk_uniform_gather_numerics(kind, npu):
    source = torch.arange(256, dtype=torch.float32)
    source[0] = 1.25
    index = torch.ones(256, dtype=torch.int32)
    output = torch.full_like(source, -777)
    # The cast rounds 1.25 and 2.25 up. The comparison tests 1.25 against 1 and 2.
    expected = source[[2, 3] if kind == "cast" else [3, 4]].repeat_interleave(128)
    _run(f"chunk_uniform_gather_{kind}", chunk_uniform_gather_kernel(kind), [source, index, output], expected, npu)
