"""NPU verification of block-dependent windows in a large B16 owner."""

import pytest
import torch

from test_pto_parallel_gather_scatter_run import _run, npu as npu
from test_pto_parallel_indexed_window import (
    affine_large_window_kernel,
    alternate_axis_window_kernel,
    outer_range_window_kernel,
    saved_index_window_kernel,
    saved_large_window,
    saved_offset_window_kernel,
    scalar_terms_kernel,
    uint32_window_kernel,
)


@pytest.mark.pto
def test_b16_window_with_block_dependent_base_numerics(npu):
    source = (torch.arange(70000, dtype=torch.int64) % 113 - 56).to(torch.float16)
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 256
    output = torch.full((2, 128), 211, dtype=torch.float16)
    expected = torch.stack([source[index], source[35000 + index]])
    _run("outer_range_window", outer_range_window_kernel(flat=True), [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
def test_b16_interleaved_scalar_terms_numerics(npu):
    source = (torch.arange(70000) % 113).to(torch.float16)
    index = (37 * torch.arange(128) + 11) % 255 + 1
    output = torch.full((2, 128), -1, dtype=torch.float16)
    expected = torch.stack([source[66000 + index], source[66256 + index]])
    _run("scalar_terms_interleaved", scalar_terms_kernel("interleaved"), [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_b16_alternate_axis_with_masked_wide_window_numerics(kind, npu):
    # The selected j axis uses 600*j + 2*i. Only rows 0..109 fit in uint16.
    active_rows = 110
    if kind == "gather":
        source = (torch.arange(128 * 600, dtype=torch.int64) % 113 - 56).reshape(128, 600).to(torch.float16)
        output = torch.full((2, 128), 211, dtype=torch.float16)
        expected = output.clone()
        expected[:, :active_rows] = source[:active_rows, :4:2].T
    else:
        source = (torch.arange(256, dtype=torch.int64) % 113 - 56).reshape(2, 128).to(torch.float16)
        output = torch.full((128, 600), 211, dtype=torch.float16)
        expected = output.clone()
        expected[:active_rows, :4:2] = source[:, :active_rows].T
    _run(f"alternate_axis_{kind}", alternate_axis_window_kernel(kind, active_rows), [source, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind,dtype,origin", [("gather", "float16", 66000), ("scatter", "int8", 4464)])
def test_uint32_offset_remaining_capacity_numerics(kind, dtype, origin, npu):
    # Include both ends of the window, including offset 65535 for the scatter.
    index = torch.arange(128) * (69999 - origin) // 127
    positions = origin + index
    size_in, size_out = (70000, 128) if kind == "gather" else (128, 70000)
    source = (torch.arange(size_in) % 113).to(getattr(torch, dtype))
    output = torch.full((size_out,), -1, dtype=source.dtype)
    expected = output.clone()
    if kind == "gather":
        expected[:] = source[positions]
    else:
        expected[positions] = source
    kernel = uint32_window_kernel(kind, dtype, origin)
    _run(f"remaining_{kind}_{origin}", kernel, [source, index.to(torch.uint32), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind,address_form,reverse,origin,stride",
    [
        ("gather", "flat", False, 66000, 2),
        ("scatter", "flat", False, 66000, 2),
        ("gather", "shifted", True, 66000, 2),
        ("scatter", "flat", True, 0, 256),
    ],
)
def test_b16_affine_window_numerics(kind, address_form, reverse, origin, stride, npu):
    positions = origin + stride * torch.arange(270)
    if reverse:
        positions = positions.flip((0,))
    size_in, size_out = (70000, 384) if kind == "gather" else (384, 70000)
    source = (torch.arange(size_in) % 113 - 56).to(torch.float16)
    output = torch.full((size_out,), 211, dtype=torch.float16)
    expected = output.clone()
    if kind == "gather":
        expected[:270] = source[positions]
    else:
        expected[positions] = source[:270]
    kernel = affine_large_window_kernel(kind, address_form, reverse=reverse, origin=origin, stride=stride)
    _run(f"affine_large_window_{kind}_{address_form}_{reverse}", kernel, [source, output], expected, npu)


@pytest.mark.pto
def test_b16_rebased_saved_index_numerics(npu):
    source = torch.arange(256, dtype=torch.float16)
    slots = 66000 + 2 * torch.arange(128)
    index = torch.zeros(70000, dtype=torch.int32)
    index[slots] = ((31 * torch.arange(128) + 1) % 256).to(torch.int32)
    output = torch.full((128,), 211, dtype=torch.float16)
    expected = source[index[slots].to(torch.int64)]
    _run("saved_large_window", saved_large_window, [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["add", "sub", "sum"])
def test_b16_saved_offset_window_numerics(mode, npu):
    source = torch.zeros(70000, dtype=torch.float16)
    source[66000:67000] = torch.arange(1000, dtype=torch.float16)
    index = torch.arange(257, 385)
    offsets = {"add": index + 1, "sub": index - 1, "sum": index + index}[mode]
    index = index.to(torch.uint16)
    output = torch.full((128,), -1, dtype=torch.float16)
    _run(f"saved_offset_window_{mode}", saved_offset_window_kernel(mode), [source, index, output], source[66000 + offsets], npu)


@pytest.mark.pto
def test_b16_rebased_address_preserves_saved_index_arithmetic_numerics(npu):
    source = torch.zeros(70000, dtype=torch.float16)
    source[66000:70000] = torch.arange(4000, dtype=torch.float16)
    index = (37 * torch.arange(128) + 17) % 2000
    output = torch.full((128,), 211, dtype=torch.float16)
    kernel = saved_index_window_kernel("shifted", "uint16", explicit_widen=True)
    _run("saved_index_uint16_window", kernel, [source, index.to(torch.uint16), output], source[66000 + index], npu)
