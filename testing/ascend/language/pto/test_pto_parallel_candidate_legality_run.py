"""NPU numerics for legal alternate vector axes."""

import pytest
import torch

import tilelang

from test_pto_parallel_candidate_legality import (
    auto_version_axis,
    auto_version_scatter,
    b16_row_gather,
    b16_view_gather,
    bound_view_origin_axis,
    byte_mul_axis,
    conditional_lane_axis,
    definite_overwrite_kernel,
    dynamic_serial_b16_load,
    dynamic_serial_lane_axis,
    fp8_cast_axis,
    manual_version_store_axis,
    misaligned_continuous_store_axis,
    padded_version_axis,
    row_stride_store_axis,
    runtime_float_computation_axis,
    saved_mask_axis,
    slot_in_view_axis,
    tail_version_slot_load_axis,
    tail_version_slot_store_axis,
    wrapped_serial_bound,
)
from test_pto_parallel_gather_scatter_run import _run, npu as _npu

npu = _npu


@pytest.mark.pto
def test_b16_row_gather_with_legal_continuous_axis_numerics(npu):
    source = (torch.arange(128 * 128, dtype=torch.int64) % 113 - 56).reshape(128, 128).to(torch.float16)
    index = (torch.arange(128, dtype=torch.int64) * 37 + 11) % 128
    output = torch.full((128, 128), 211, dtype=torch.float16)
    expected = output.clone()
    expected[:, :2] = source[index, :2]
    _run("candidate_b16_row", b16_row_gather, [source, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
def test_b16_view_gather_on_inner_axis_numerics(npu):
    source = (torch.arange(512, dtype=torch.int64) % 113 - 56).to(torch.float16)
    index = (torch.arange(256, dtype=torch.int64) * 37 + 11) % 256
    output = torch.full((4, 256), 211, dtype=torch.float16)
    expected = source[32 + index].expand(4, 256).contiguous()
    _run("candidate_b16_view", b16_view_gather, [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
def test_runtime_float_computation_axis_numerics(npu):
    byte_source = torch.arange(128, dtype=torch.uint8)
    float_source = torch.arange(128, dtype=torch.float32) - 16
    expected_bytes = torch.full((32, 128), 211, dtype=torch.uint8)
    expected_floats = torch.full((32, 128), -211, dtype=torch.float32)
    byte_output = expected_bytes.to(npu)
    float_output = expected_floats.to(npu)
    kernel = tilelang.compile(runtime_float_computation_axis, target="pto", out_idx=None)
    kernel(byte_source.to(npu), float_source.to(npu), byte_output, float_output)
    torch.npu.synchronize()
    expected_bytes[:31, :4] = byte_source[:4]
    expected_floats[:31, :4] = float_source[:4] + 1
    torch.testing.assert_close(byte_output.cpu(), expected_bytes, rtol=0, atol=0)
    torch.testing.assert_close(float_output.cpu(), expected_floats, rtol=0, atol=0)


@pytest.mark.pto
def test_byte_mul_axis_numerics(npu):
    source = ((torch.arange(256) % 79) - 39).to(torch.int8)
    output = torch.full((256, 32), 113, dtype=torch.int8)
    expected = output.clone()
    expected[:, :4] = source[:, None] * 3
    _run("byte_mul_axis", byte_mul_axis, [source, output], expected, npu)


@pytest.mark.pto
def test_fp8_cast_axis_numerics(npu):
    byte_source = torch.arange(128, dtype=torch.uint8)
    fp8_source = (torch.arange(128, dtype=torch.float32) % 16 - 7).to(torch.float8_e4m3fn)
    expected_bytes = torch.full((32, 128), 211, dtype=torch.uint8)
    expected_floats = torch.full((32, 128), -211, dtype=torch.float32)
    byte_output = expected_bytes.to(npu)
    float_output = expected_floats.to(npu)
    kernel = tilelang.compile(fp8_cast_axis, target="pto", out_idx=None)
    kernel(byte_source.to(npu), fp8_source.to(npu), byte_output, float_output)
    torch.npu.synchronize()
    expected_bytes[:, :4] = byte_source[:4]
    expected_floats[:, :4] = fp8_source[:4].to(torch.float32)
    torch.testing.assert_close(byte_output.cpu(), expected_bytes, rtol=0, atol=0)
    torch.testing.assert_close(float_output.cpu(), expected_floats, rtol=0, atol=0)


@pytest.mark.pto
def test_misaligned_continuous_store_uses_scatter_numerics(npu):
    source = (torch.arange(256) - 128).to(torch.int8)
    index = (torch.arange(256) * 37 + 11) % 256
    output = torch.full((4, 264), -211, dtype=torch.int32)
    expected = output.clone()
    expected[:, 1:257] = source[index].to(torch.int32)
    _run(
        "candidate_misaligned_continuous_store",
        misaligned_continuous_store_axis,
        [source, index.to(torch.uint16), output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_mixed_row_alignment_uses_scatter_numerics(npu):
    source = torch.arange(128, dtype=torch.float32)
    output = torch.full((320,), -211, dtype=torch.float32)
    expected = output.clone()
    expected[:128] = source
    expected[129:257] = source
    _run("mixed_row_alignment", row_stride_store_axis(129), [source, output], expected, npu)


@pytest.mark.pto
def test_bound_view_origin_axis_numerics(npu):
    source = (torch.arange(256) - 129).to(torch.float16)
    output = torch.full_like(source, -211)
    _run("bound_view_origin_axis", bound_view_origin_axis, [source, output], source, npu)


@pytest.mark.pto
@pytest.mark.parametrize("stride", [128, 129])
def test_manual_version_store_axis_numerics(stride, npu):
    source = torch.arange(128, dtype=torch.float32) - 37
    output = torch.full((2, 288), -211, dtype=torch.float32)
    expected = output.clone()
    expected[:, :128] = source
    expected[:, stride : stride + 128] = source
    _run("manual_version_store_axis", manual_version_store_axis(stride, 273, 2), [source, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize(
    "case,counts_and_results",
    [
        ("positive_max", [(0, 1), (1, 1), (7, 7)]),
        ("positive_mask", [(0, 1), (1, 2), (7, 4)]),
        ("nested_positive", [(0, 2)]),
    ],
)
def test_dynamic_overwrite_preserves_last_value(case, counts_and_results, npu):
    kernel = tilelang.compile(definite_overwrite_kernel(case), target="pto", out_idx=None)
    for count, result in counts_and_results:
        expected = torch.full((64, 64), -1, dtype=torch.int32)
        output = expected.to(npu)
        kernel(output, count)
        expected[:, :8] = result
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.pto
@pytest.mark.parametrize("bound", [False, True])
def test_saved_chunk_mask_lane_numerics(bound, npu):
    source = torch.arange(128, dtype=torch.float32)
    index = torch.ones(128, dtype=torch.int32)
    output = torch.full((128, 288), -211.0)
    expected = output.clone()
    # The second chunk starts again at lane zero and takes the other arm.
    expected[:, :128] = source
    expected[:, 272:] = source[:16]
    _run(f"saved_mask_axis_{bound}", saved_mask_axis(bound), [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["select", "if", "both"])
def test_conditional_lane_axis_numerics(kind, npu):
    source = torch.arange(1, 129, dtype=torch.float32)
    flags = torch.arange(64 * 128, dtype=torch.int32).reshape(64, 128) % 3
    output = torch.full((1024,), -211.0)
    expected = output.clone()
    values = expected.view(64, 16)[:, ::2]
    active = flags[:, :8] > 0
    if kind == "select":
        values[:] = torch.where(active, source[:8], 0.0)
    elif kind == "if":
        values[:] = source[:8] + active.cumsum(dim=0)
    else:
        values[:] = torch.where(active, source[:64, None], values)
    _run(f"conditional_lane_axis_{kind}", conditional_lane_axis(kind), [source, flags, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("field", ["index", "elem_offset", "strides", "load"])
def test_view_slot_before_overwrite_numerics(field, npu):
    source = torch.arange(128, dtype=torch.float32) - 2
    index = torch.arange(128, dtype=torch.int32) % 2
    output = torch.full((256,), -211.0)
    expected = output.clone()
    # The first row reads the producer's offset. Subsequent rows read zero.
    offsets = torch.zeros((8, 8), dtype=torch.int64)
    offsets[0] = index[:8]
    addresses = 32 * torch.arange(8)[:, None] + 4 * torch.arange(8)
    value = source[:8, None].clamp_min(1)
    if field == "load":
        expected[addresses] = value + source[offsets]
    else:
        expected[addresses + offsets] = value
    _run(f"slot_in_view_{field}", slot_in_view_axis(field), [source, index, output], expected, npu)


@pytest.mark.pto
def test_continuous_tail_load_within_version_slot_numerics(npu):
    source = torch.arange(2 * 144, dtype=torch.float16).reshape(2, 144)
    output = torch.full((2, 128), -211, dtype=torch.float16)
    expected = output.clone()
    expected[:, :8] = source[1, 8:24].reshape(2, 8)
    _run("tail_version_slot_load_axis", tail_version_slot_load_axis, [source, output], expected, npu)


@pytest.mark.pto
def test_continuous_tail_within_version_slot_numerics(npu):
    source = torch.arange(128, dtype=torch.float16)
    output = torch.full((2, 144), -211, dtype=torch.float16)
    expected = output.clone()
    expected[1, 96:98] = source[:2]
    expected[1, 112:114] = source[:2]
    _run("tail_version_slot_store_axis", tail_version_slot_store_axis, [source, output], expected, npu)


@pytest.mark.pto
def test_padded_version_axis_numerics(npu):
    source = torch.arange(2 * 264, dtype=torch.float32).reshape(2, 264)
    index = torch.zeros(128, dtype=torch.int32)
    index[:2] = torch.tensor([37, 256], dtype=torch.int32)
    output = torch.full((2, 128), -19, dtype=torch.float32)
    expected = output.clone()
    expected[:, :2] = source[torch.arange(2), index[:2].to(torch.int64)]
    _run("padded_version_axis", padded_version_axis, [source, index, output], expected, npu)


@pytest.mark.pto
def test_auto_version_axis_numerics(npu):
    source = (torch.arange(4 * 256).reshape(4, 256) % 197 - 98).to(torch.int16)
    index = (torch.arange(256) * 37 + torch.arange(4)[:, None] * 11) % 256
    output = torch.full((4, 4, 256), -211, dtype=torch.int32)
    expected = source.to(torch.int32).gather(1, index)[:, None, :].expand_as(output)
    _run("auto_version_axis", auto_version_axis, [source, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
def test_auto_version_scatter_numerics(npu):
    source = (torch.arange(4 * 128).reshape(4, 128) - 211).to(torch.float16)
    output = torch.full((4, 128, 16), -651, dtype=torch.float16)
    expected = output.clone()
    expected[..., :2] = source[..., None]
    _run("auto_version_scatter", auto_version_scatter, [source, output], expected, npu)


@pytest.mark.pto
def test_dynamic_serial_min_preserves_lane_values(npu):
    source = torch.arange(1, 129, dtype=torch.float32)
    expected = torch.full((256,), -211.0)
    expected.view(8, 8, 4)[:, :, :2] = 2 * source[:8, None]
    kernel = tilelang.compile(dynamic_serial_lane_axis, target="pto", out_idx=None)
    for n in (0, 7, 257):
        output = torch.full_like(expected, -211.0, device=npu)
        kernel(source.to(npu), output, n)
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.pto
def test_dynamic_serial_min_b16_load_numerics(npu):
    source = torch.arange(128, dtype=torch.float16)
    output = torch.full_like(source, -211, device=npu)
    kernel = tilelang.compile(dynamic_serial_b16_load, target="pto", out_idx=None)
    kernel(source.to(npu), output, 7)
    torch.testing.assert_close(output.cpu(), source, rtol=0, atol=0)


@pytest.mark.pto
def test_b16_gather_with_wrapped_serial_bound(npu):
    source = (torch.arange(67072) % 191 - 56).to(torch.float16)
    t = (250 + torch.arange(8)) % 256
    expected = source[(256 - t[:, None]) ** 2 + 2 * torch.arange(128)]
    output = torch.full_like(expected, -999)
    _run("wrapped_serial_bound", wrapped_serial_bound, [source, output], expected, npu, auto_schedule=False)
