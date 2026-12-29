"""NPU verification of scalar coordinates inside full indexed offsets."""

import pytest
import torch

import tilelang
from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_indexed_offset_expr import (
    chunk_division_offset,
    chunk_float_offset_kernel,
    chunk_uniform_gather_kernel,
    integer_offset_kernel,
    lazy_offset_kernel,
    local_float_offset_kernel,
    nested_b16_rebased_gather_kernel,
    scalar_floor_coordinate_kernel,
    scalar_select_coordinate_cast_kernel,
    saved_mask_offset_kernel,
)

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["clamp", "bound_min", "scatter", "compare", "bound_compare"])
def test_integer_offset_numerics(kind, npu):
    source = torch.arange(128, dtype=torch.int32) + 10
    index = (torch.arange(128, dtype=torch.int32) * 37 + 11) % 128
    output = torch.full_like(source, -777)
    if kind == "clamp":
        index = index * 2 - 64
        expected = source[index.clamp(0, 127).long()]
    elif kind in ("bound_min", "scatter"):
        # Keep scatter positions distinct after clamping.
        index[index == 127] = 200
        positions = index.clamp_max(127).long()
        if kind == "scatter":
            expected = output.clone()
            expected[positions] = source
        else:
            expected = source[positions]
    else:
        index -= 64
        expected = source[(index > 0).long()]
    _run(f"integer_offset_{kind}", integer_offset_kernel(kind), [source, index, output], expected, npu)


@pytest.mark.pto
def test_lazy_gather_division_only_in_positive_branch(npu):
    kernel = tilelang.compile(lazy_offset_kernel(), target="pto", out_idx=None)
    source = torch.arange(256, dtype=torch.int32) - 123
    index = (torch.arange(128, dtype=torch.int32) * 37 + 11) % 128
    for k in (1, 3, 0, -1):
        output = torch.full_like(index, -777, device=npu)
        kernel(source.to(npu), index.to(npu), output, k)
        expected = source[index.long() + (128 // k if k > 0 else 0)]
        assert torch.equal(output.cpu(), expected)


@pytest.mark.pto
@pytest.mark.parametrize(
    "storage,bind_cast,dtype",
    [
        ("var", False, "float32"),
        ("var", True, "float32"),
        ("local", False, "float32"),
        ("local", True, "float32"),
        ("var", False, "float16"),
        ("local", True, "bfloat16"),
        ("local", False, "float8_e4m3fn"),
    ],
)
def test_local_float_offset_numerics(storage, bind_cast, dtype, npu):
    source = torch.arange(128, dtype=torch.int32) + 10
    # Keep every index exactly representable in the input dtype.
    limit = 16 if dtype == "float8_e4m3fn" else 128
    index = (torch.arange(128) * 37 + 11) % limit
    output = torch.full_like(source, -777)
    kernel = local_float_offset_kernel(storage, bind_cast, dtype)
    _run(f"local_float_offset_{storage}_{bind_cast}_{dtype}", kernel, [source, index.to(getattr(torch, dtype)), output], source[index], npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["scatter", "gather", "narrow"])
def test_chunk_uniform_saved_mask_numerics(kind, npu):
    source = torch.arange(256, dtype=torch.float16 if kind == "narrow" else torch.float32) + 10
    index = torch.ones(256, dtype=torch.int32)
    output = torch.full_like(source, -777)
    expected = output.clone()
    if kind == "scatter":
        expected[3:5] = source[[7, 135]]
    else:
        if kind == "narrow":
            index[3], index[4] = -125, 132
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
