"""True NPU acceptance for automatic Parallel gather/scatter.

Inputs and every untouched output element are initialized on CPU. All kernels
are compiled from scalar T.Parallel programs; no hand-written VMI substitution.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch
import torch_npu  # noqa: F401

import tilelang
import tilelang.ascend.language as T

import test_pto_parallel_gather_scatter as gs
from test_pto_parallel_candidate_legality import address_select_scatter_kernel
from test_pto_parallel_indexed_control_flow import conditional_indexed_kernel, masked_index_arithmetic_kernel


@pytest.fixture(scope="module")
def npu():
    if not torch.npu.is_available():
        pytest.skip("NPU runtime unavailable")
    torch_npu.npu.set_compile_mode(jit_compile=False)
    return torch.device("npu")


def _payload(size, dtype=torch.float32):
    values = torch.arange(size, dtype=torch.int64) % 113 - 56
    if dtype == torch.uint32:
        values += 0x80000000
    return values.to(dtype)


def _permutation(size):
    return (torch.arange(size, dtype=torch.int64) * 37 + 11) % size


def _record(name, result):
    root = os.environ.get("TILELANG_GS_EVIDENCE_DIR")
    if root is None:
        return
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    result = {"name": name, **result}
    with (path / "runtime_results.jsonl").open("a") as file:
        file.write(json.dumps(result) + "\n")


def _run(name, func, args, expected, device, *, auto_schedule=True, compare_bits=False):
    captured = {}
    source = None
    try:
        cache_enabled = tilelang.is_cache_enabled()
        tilelang.disable_cache()
        try:
            with gs.capture_passes() as captured:
                kernel = tilelang.compile(
                    func,
                    target="pto",
                    out_idx=None,
                    pass_configs={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto_schedule},
                )
        finally:
            if cache_enabled:
                tilelang.enable_cache()
        source = kernel.get_kernel_source()
        assert "pto.set_flag(" in source and "pto.wait_flag(" in source
        gs.dump_evidence(name, captured, source)
        device_args = [value.to(device) for value in args]
        kernel(*device_args)
        torch.npu.synchronize()
        actual = device_args[-1].cpu()
        assert actual.dtype == expected.dtype
        if compare_bits:
            bits_dtype = {torch.float16: torch.int16, torch.float32: torch.int32}[expected.dtype]
            actual, expected = actual.view(bits_dtype), expected.view(bits_dtype)
        assert torch.equal(actual, expected), (
            f"{name}: wrong output at {torch.nonzero(actual != expected).tolist()[:10]}\n"
            f"actual={actual.flatten().tolist()[:16]}\nexpected={expected.flatten().tolist()[:16]}"
        )
        _record(name, {"pass": True, "auto_schedule": auto_schedule, "device": str(device)})
    except Exception as error:
        gs.dump_evidence(name, captured, source)
        _record(name, {"pass": False, "auto_schedule": auto_schedule, "error": str(error)})
        raise


@pytest.mark.pto
def test_branch_scatter_and_following_store_restore_tail_mask(npu):
    x = _payload(256)
    # Scatter either outside the following store range or to the same lane.
    # Inactive tail indices must leave earlier writes and canaries untouched.
    idx = torch.arange(256)
    idx[:100] += 150
    idx[150:250] -= 150
    out = torch.full((256,), 211.0)
    expected = out.clone()
    expected[150:250] = x[150:250]
    expected[100:150] = x[100:150]
    expected[:150] += x[:150]
    _run("branch_scatter_tail", conditional_indexed_kernel("branch"), [x, idx.int(), out], expected, npu)


@pytest.mark.pto
def test_select_in_nested_gather_address(npu):
    x = _payload(256)
    idx = _permutation(256)
    out = torch.full((256,), 211.0)
    expected = out.clone()
    expected[:150] = x[idx[:150]]
    expected[16:100] = x[idx[idx[16:100]]]
    _run("select_gather_address", conditional_indexed_kernel("address"), [x, idx.int(), out], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter", "select", "address_select", "point", "direct", "direct_select"])
def test_masked_index_arithmetic_and_empty_branch(kind, npu):
    kernel = tilelang.compile(masked_index_arithmetic_kernel(kind), target="pto", out_idx=None)
    x = _payload(128)
    if kind == "point":
        x = x.to(torch.float8_e4m3fn)
    source = x.to(npu)
    # Scalar arithmetic still runs when the branch mask is empty.
    for k, divisor in ((0, 1), (5, 5), (17, 17), (128, 128)):
        offset = 64 // divisor
        # Keep the shifted indices in bounds and active scatter targets unique.
        idx = _permutation(128)
        if k < 128 and kind != "point":
            idx = idx % 64
        expected = torch.full((128,), 211.0)
        output = expected.to(npu)
        if kind == "point":
            if k < 128:
                expected[idx[: 128 - k]] = x.float()[k]
        elif kind == "direct":
            expected[:k] = x[offset]
        elif kind == "direct_select":
            expected.copy_(x)
            expected[:k] += offset
        elif kind == "scatter":
            expected[idx[:k] + offset] = x[:k]
        elif kind == "address_select":
            expected[:k] = x[torch.where(torch.arange(k) < 5, idx[:k], offset)]
        else:
            if kind == "select":
                expected[k:] = x[k:]
            expected[:k] = x[idx[:k] + offset]
        kernel(source, idx.int().to(npu), output, divisor, k)
        torch.npu.synchronize()
        torch.testing.assert_close(output.cpu(), expected, rtol=0, atol=0)


@pytest.mark.pto
@pytest.mark.parametrize("name", gs.DESIGN_CASES)
def test_design_kernel_numerics(name, npu):
    if name in ("G1_gather_f32", "S1_scatter_f32"):
        x = _payload(256)
        idx = _permutation(256)
        out = torch.full((256,), 211.0)
        expected = out.clone()
        if name.startswith("G"):
            expected[:] = x[idx]
        else:
            expected[idx] = x
        args = [x, idx.to(torch.int32), out]
    elif name == "G2_gather_f16_tail":
        x = _payload(256, torch.float16)
        idx = _permutation(256)
        idx[150:] = -1
        out = torch.full((256,), 211, dtype=torch.float16)
        expected = out.clone()
        expected[:150] = x[idx[:150]]
        args = [x, idx.to(torch.int16), out]
    elif name == "S3_stride2":
        x = _payload(256)
        out = torch.full((512,), 211.0)
        expected = out.clone()
        expected[torch.arange(256) * 2 + 1] = x
        args = [x, out]
    elif name == "M1_saved_index":
        x = _payload(256)
        idx = _permutation(256).to(torch.int32)
        out = torch.full((256,), 211.0)
        expected = x[idx.to(torch.int64)].clone()
        args = [x, idx, out]
    elif name in ("U2_dynamic_row", "D2_column_gather", "V2_versioned"):
        x = _payload(1024).reshape(4, 256)
        out = torch.full((4, 256), 211.0)
        if name == "U2_dynamic_row":
            idx = torch.tensor([3, 1, 0, 2], dtype=torch.int32)
            expected = x[idx.to(torch.int64), :].clone()
        elif name == "D2_column_gather":
            idx = _permutation(256).to(torch.int32)
            expected = x[:, idx.to(torch.int64)].clone()
        else:
            idx = torch.stack([(_permutation(256) + row * 17) % 256 for row in range(4)]).to(torch.int32)
            expected = torch.stack([x[row, idx[row].to(torch.int64)] for row in range(4)])
        args = [x, idx, out]
    elif name == "V1_strided_view":
        x = _payload(800)
        idx = _permutation(256).to(torch.int32)
        out = torch.full((256,), 211.0)
        expected = x[544 + idx.to(torch.int64)].clone()
        args = [x, idx, out]
    elif name == "G3_nested_gather":
        x = _payload(256)
        idx0 = _permutation(256).to(torch.int32)
        idx1 = _permutation(256).to(torch.int32)
        out = torch.full((256,), 211.0)
        expected = x[idx1[idx0.to(torch.int64)].to(torch.int64)].clone()
        args = [x, idx0, idx1, out]
    elif name == "O1_alias_dependency":
        x = _payload(256)
        idx = _permutation(256).to(torch.int32)
        out = torch.full((256,), 211.0)
        expected = x[idx.to(torch.int64)].clone()
        args = [x, idx, out]
    else:
        raise AssertionError(name)
    _run(name, gs.DESIGN_CASES[name], args, expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize(
    "dtype,dynamic",
    [("float8_e4m3fn", False), ("float8_e5m2", False), ("float16", True), ("int16", True), ("float32", True), ("int32", True)],
)
def test_single_iteration_store(dtype, dynamic, npu):
    @T.prim_func
    def main(A: T.Tensor((256,), dtype), C: T.Tensor((256,), dtype), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), dtype)
            y = T.alloc_shared((256,), dtype)
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(1):
                    y[k if dynamic else i] = x[i]
            T.copy(y, C)

    kernel = tilelang.compile(main, target="pto")
    element_type = getattr(torch, dtype)
    source = torch.zeros(256)
    source[0] = 3
    expected = torch.ones(256)
    output = expected.to(element_type).to(npu)
    kernel(source.to(element_type).to(npu), output, 7)
    expected[7 if dynamic else 0] = 3
    assert torch.equal(output.cpu().view(torch.uint8), expected.to(element_type).view(torch.uint8))


@pytest.mark.pto
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2", "float16", "int16"])
def test_single_iteration_constant_store(dtype, npu):
    kernel = tilelang.compile(gs.single_iteration_constant_kernel(dtype), target="pto")
    element_type = getattr(torch, dtype)
    expected = torch.ones(256)
    output = expected.to(element_type).to(npu)
    kernel(output, 7)
    expected[7] = 5
    assert torch.equal(output.cpu().view(torch.uint8), expected.to(element_type).view(torch.uint8))


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_padded_version_indexed_numerics(kind, npu):
    gather = kind == "gather"
    x = torch.arange(4 * (264 if gather else 128), dtype=torch.float32).reshape(4, -1)
    idx = (torch.arange(128).unsqueeze(0) * 37 + torch.arange(4).unsqueeze(1) * 17 + 256) % 257
    output = torch.full((4, 128 if gather else 264), -1.0)
    if gather:
        expected = x.gather(1, idx)
    else:
        expected = output.clone()
        expected.scatter_(1, idx, x)
    _run(f"padded_version_{kind}", gs.padded_version_kernel(kind), [x, idx.to(torch.int32), output], expected, npu)


@pytest.mark.pto
def test_padded_version_view_gather_uses_shifted_slot(npu):
    values = torch.arange(264, dtype=torch.float32)
    source = torch.stack((values, values + 1000))
    idx = _permutation(128)
    output = torch.full((128,), -1.0)
    _run("shifted_slot_view", gs.padded_version_view_gather(257), [source, idx.to(torch.int32), output], source[1, idx], npu)


@pytest.mark.pto
def test_transpose_with_continuous_load_and_indexed_store(npu):
    source = _payload(1024).reshape(4, 256)
    output = torch.full((256, 4), 211.0)
    _run("transpose_2d", gs.transpose_2d, [source, output], source.T.contiguous(), npu)


@pytest.mark.pto
def test_2d_candidate_counts_nested_index_loads_numerics(npu):
    source = _payload(16384)
    index = _permutation(16384).reshape(128, 128).to(torch.int32)
    output = torch.full((128, 128), 211.0)
    expected = source[index.T.to(torch.int64)].contiguous()
    _run("candidate_nested_index", gs.nested_index_candidate, [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("bound", [False, True])
def test_scatter_address_select_preserves_cross_unit_lanes(bound, npu):
    x = torch.arange(1, 129, dtype=torch.float32)
    x[1::2] *= -1
    output = torch.full((256,), -211.0)
    expected = output.clone()
    i = torch.arange(8)[:, None]
    j = torch.arange(8)[None, :]
    expected[32 * i + 4 * j + torch.where(x[i] > 0, 1, 2)] = x[j] + x[j].clamp_min(1)
    _run(f"scatter_select_lanes_{bound}", address_select_scatter_kernel(bound, dependent=True), [x, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["load_count", "store_count", "equal_counts", "scatter_count"])
def test_2d_candidate_ranking_numerics(kind, npu):
    source = _payload(128 * 128).reshape(128, 128)
    output = torch.full((2, 128, 128), 211.0)
    expected = output.clone()
    expected[0] = source.T if kind == "scatter_count" else source + source.T
    if kind == "load_count":
        expected[1] = source.T
    elif kind != "scatter_count":
        expected[1] = 1.0
    _run(f"candidate_{kind}", gs.candidate_ranking_kernel(kind), [source, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind,dtype,lanes",
    [
        ("gather", "float32", 64),
        ("gather", "float32", 256),
        ("gather", "float16", 64),
        ("gather", "bfloat16", 256),
        ("scatter", "float32", 64),
        ("scatter", "float16", 64),
        ("scatter", "bfloat16", 256),
        ("gather", "int32", 128),
        ("scatter", "int16", 128),
        ("gather", "uint32", 128),
    ],
)
def test_dtype_width_tail_and_canary(kind, dtype, lanes, npu):
    extent = lanes + 2
    padded = 2 * lanes
    owner = max(256, padded)
    torch_dtype = getattr(torch, dtype)
    index_dtype = torch.int16 if dtype in ("float16", "bfloat16", "int16", "uint16") else torch.int32
    x = _payload(owner, torch_dtype)
    idx = _permutation(padded)
    # Inactive offsets may lie outside the allocation. For scatter, also
    # target one in-bounds canary that no active lane writes.
    canary_index = idx[-1].item()
    idx[extent:] = -1 if index_dtype == torch.int16 else 0x3FFF0000
    if kind == "scatter":
        idx[-1] = canary_index
    out = torch.full((owner,), 211, dtype=torch_dtype)
    expected = out.to(torch.int64)
    if kind == "gather":
        expected[:extent] = x.to(torch.int64)[idx[:extent]]
    else:
        expected[idx[:extent]] = x.to(torch.int64)[:extent]
    _run(
        f"{kind}_{dtype}_{lanes}_tail",
        gs.indexed_kernel(kind, dtype, lanes, extent),
        [x, idx.to(index_dtype), out],
        expected.to(torch_dtype),
        npu,
    )


@pytest.mark.pto
def test_repeated_gather_index_is_not_a_scatter_conflict(npu):
    x = _payload(256)
    idx = (torch.arange(256) % 7).to(torch.int32)
    out = torch.full((256,), 211.0)
    _run("gather_repeat", gs.indexed_kernel(), [x, idx, out], x[idx.to(torch.int64)], npu)


@pytest.mark.pto
def test_manual_outer_pipe_protocol_without_autoschedule(npu):
    x = _payload(256)
    idx = _permutation(256).to(torch.int32)
    out = torch.full((256,), 211.0)
    _run(
        "gather_manual_schedule",
        gs.indexed_kernel(manual_sync=True),
        [x, idx, out],
        x[idx.to(torch.int64)],
        npu,
        auto_schedule=False,
    )


@pytest.mark.pto
def test_sequential_gather_and_elementwise_units_keep_their_own_masks(npu):
    x = _payload(256)
    index = _permutation(256)
    output = torch.full((256,), 211.0)
    expected = output.clone()
    expected[:150] = x[index[:150]] + x[:150]
    expected += x[index]
    expected[:150] += x[index[:150]]
    _run("mixed_indexed_units", gs.mixed_indexed_units_kernel(), [x, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
def test_loaded_offset_plus_coordinate_uses_old_varying_value(npu):
    x = _payload(256)
    idx = _permutation(128).to(torch.int32)
    out = torch.full((128,), 211.0)
    expected = x[idx.to(torch.int64) + torch.arange(128)]
    _run("saved_varying_plus_coordinate", gs.saved_offset_kernel(), [x, idx, out], expected, npu)


@pytest.mark.pto
def test_b16_large_owner_small_window(npu):
    x = _payload(70000, torch.float16)
    idx = _permutation(128)
    output = torch.full((128,), 211, dtype=torch.float16)
    expected = x[66000 + idx]
    _run("b16_rebased_window", gs.b16_rebased_window_kernel(), [x, idx.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("extent", [22, 278])
def test_unified_loop_tail_only_and_multiple_full_chunks(kind, extent, npu):
    lanes = 128
    padded = (extent + lanes - 1) // lanes * lanes
    owner = max(256, padded)
    x = _payload(owner)
    index = _permutation(padded)
    if kind == "gather":
        index[extent:] = -1
    output = torch.full((owner,), 211.0)
    expected = output.clone()
    if kind == "gather":
        expected[:extent] = x[index[:extent]]
    else:
        expected[index[:extent]] = x[:extent]
    _run(f"unified_{kind}_{extent}", gs.indexed_kernel(kind, lanes=lanes, extent=extent), [x, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_unified_2d_rows_keep_independent_tail_addresses(kind, npu):
    x = _payload(3 * 256).reshape(3, 256)
    index = torch.stack([(_permutation(256) + row * 13) % 256 for row in range(3)])
    if kind == "gather":
        index[:, 150:] = -1
    output = torch.full((3, 256), 211.0)
    expected = output.clone()
    for row in range(3):
        if kind == "gather":
            expected[row, :150] = x[row, index[row, :150]]
        else:
            expected[row, index[row, :150]] = x[row, :150]
    _run(f"unified_2d_{kind}", gs.indexed_2d_tail_kernel(kind), [x, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
def test_unified_loop_keeps_original_loaded_index_after_mutation(npu):
    x = _payload(384)
    index = _permutation(384)
    index[278:] = -1
    output = torch.full((384,), 211.0)
    expected = output.clone()
    expected[:278] = x[index[:278]]
    _run("unified_saved_index", gs.saved_index_loop_kernel(), [x, index.to(torch.int32), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize(
    "index_dtype,payload_dtype",
    [("int8", "float32"), ("int16", "bfloat16"), ("int32", "float32"), ("int16", "float16"), ("int8", "float16")],
)
def test_signed_dsl_offsets_preserve_high_bit_indices(kind, index_dtype, payload_dtype, npu):
    dtype = getattr(torch, payload_dtype)
    index = (torch.arange(128, dtype=torch.int64) * 53 + 129) % 256
    x = _payload(256, dtype)
    output = torch.full((256,), 211, dtype=dtype)
    expected = output.clone()
    if kind == "gather":
        expected[:128] = x[index]
    else:
        expected[index] = x[:128]
    _run(
        f"dsl_{kind}_{index_dtype}_{payload_dtype}",
        gs.handwritten_signed_offset_kernel(kind, index_dtype, payload_dtype),
        [x, index.to(getattr(torch, index_dtype)), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_signed_int16_dsl_offsets_preserve_high_bit(npu, kind):
    index = 32768 + (torch.arange(128, dtype=torch.int64) * 53) % 512
    x = _payload(40000, torch.float16)
    output = torch.full((40000,), 211, dtype=torch.float16)
    expected = output.clone()
    if kind == "gather":
        expected[:128] = x[index]
    else:
        expected[index] = x[:128]
    _run(
        f"dsl_{kind}_int16_highbit",
        gs.handwritten_signed_offset_kernel(kind, "int16", "float16", 40000),
        [x, index.to(torch.int16), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("index_dtype", ["int16", "uint16"])
@pytest.mark.parametrize("extent", [256, 150])
def test_b32_native16_offsets_are_widened_by_dsl(kind, index_dtype, extent, npu):
    x = _payload(256)
    index = _permutation(256)
    output = torch.full((256,), 211.0)
    expected = output.clone()
    if kind == "gather":
        expected[:extent] = x[index[:extent]]
    else:
        expected[index[:extent]] = x[:extent]
    index[extent:] = -1 if index_dtype == "int16" else 65535
    _run(
        f"b32_native16_{kind}_{index_dtype}_{extent}",
        gs.indexed_kernel(kind, "float32", 128, extent, index_dtype=index_dtype),
        [x, index.to(getattr(torch, index_dtype)), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("index_dtype", ["int16", "uint16"])
def test_b32_dsl_native16_offsets_preserve_unsigned_high_bit(kind, index_dtype, npu):
    index = 32768 + (torch.arange(128, dtype=torch.int64) * 53) % 512
    x = _payload(40000 if kind == "gather" else 128)
    output = torch.full((128 if kind == "gather" else 40000,), 211.0)
    expected = output.clone()
    if kind == "gather":
        expected[:128] = x[index]
    else:
        expected[index] = x[:128]
    _run(
        f"b32_dsl_{kind}_{index_dtype}_highbit",
        gs.handwritten_signed_offset_kernel(kind, index_dtype, "float32", 40000, compact=True),
        [x, index.to(getattr(torch, index_dtype)), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("index_dtype", ["int16", "uint16"])
@pytest.mark.parametrize("extent", [256, 278])
def test_native_b16_indices_need_no_width_round_trip(kind, index_dtype, extent, npu):
    owner = (extent + 127) // 128 * 128
    x = _payload(owner, torch.float16)
    index = _permutation(owner)
    output = torch.full((owner,), 211, dtype=torch.float16)
    expected = output.clone()
    if kind == "gather":
        expected[:extent] = x[index[:extent]]
    else:
        expected[index[:extent]] = x[:extent]
    index[extent:] = -1 if index_dtype == "int16" else 65535
    _run(
        f"native16_{kind}_{index_dtype}_{extent}",
        gs.indexed_kernel(kind, "float16", 128, extent, index_dtype=index_dtype),
        [x, index.to(getattr(torch, index_dtype)), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_native_uint16_indices_keep_high_bit_positions(kind, npu):
    x = _payload(40000, torch.float16)
    index = 32768 + (torch.arange(384, dtype=torch.int64) * 53) % 1024
    output = torch.full((40000,), 211, dtype=torch.float16)
    expected = output.clone()
    if kind == "gather":
        expected[:278] = x[index[:278]]
    else:
        expected[index[:278]] = x[:278]
    index[278:] = 65535

    @T.prim_func
    def main(A: T.Tensor((40000,), "float16"), I: T.Tensor((384,), "uint16"), C: T.Tensor((40000,), "float16")):
        with T.Kernel(1):
            x_ub = T.alloc_shared((40000,), "float16")
            idx_ub = T.alloc_shared((384,), "uint16")
            y_ub = T.alloc_shared((40000,), "float16")
            T.copy(A, x_ub)
            T.copy(I, idx_ub)
            T.copy(C, y_ub)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(278):
                    if kind == "gather":
                        y_ub[i] = x_ub[idx_ub[i]]
                    else:
                        y_ub[idx_ub[i]] = x_ub[i]
            T.copy(y_ub, C)

    _run(f"native16_{kind}_uint16_highbit", main, [x, index.to(torch.uint16), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_native16_nonzero_origin_preserves_wide_math(kind, npu):
    x = _payload(40400 if kind == "gather" else 384, torch.float32)
    index = _permutation(384)
    output = torch.full((384 if kind == "gather" else 40400,), 211, dtype=torch.float32)
    expected = output.clone()
    if kind == "gather":
        expected[:278] = x[40000 + index[:278]]
    else:
        expected[40000 + index[:278]] = x[:278]
    index[278:] = 65535
    _run(
        f"native16_{kind}_offset_view",
        gs.native16_offset_view_kernel(kind, "float32"),
        [x, index.to(torch.uint16), output],
        expected,
        npu,
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("explicit", [True, False], ids=["explicit", "implicit"])
def test_b16_source_index_narrowing(kind, explicit, npu):
    x = _payload(256, torch.float16)
    index = _permutation(256)
    output = torch.full((256,), 211, dtype=torch.float16)
    expected = output.clone()
    if kind == "gather":
        expected[:150] = x[index[:150]]
    else:
        expected[index[:150]] = x[:150]
    index[150:] = -1
    kernel = gs.explicit_narrow_index_kernel(kind) if explicit else gs.indexed_kernel(kind, "float16", 128, 150, index_dtype="int32")
    _run(f"b16_narrow_{kind}_{explicit}", kernel, [x, index.to(torch.int32), output], expected, npu)


def _check_packed_access(name, kernel, kind, raw, access_type, storage_type, npu):
    # The kernel accesses odd elements among the first 256 full view elements in each row.
    prefix_bytes = 256 * access_type.itemsize
    if kind == "gather":
        expected = raw[..., :prefix_bytes].view(access_type)[..., 1::2].contiguous()
        args = [raw.view(storage_type), torch.zeros_like(expected)]
    else:
        shape = (*raw.shape[:-1], 128 * access_type.itemsize)
        offsets = torch.arange(raw.numel() // raw.shape[-1] * shape[-1]).reshape(shape)
        values = (offsets * 13 + offsets // 256 * 17 + 89).to(torch.uint8).view(access_type)
        expected = raw.clone()
        expected[..., :prefix_bytes].view(access_type)[..., 1::2] = values
        expected = expected.view(storage_type)
        args = [values, raw.view(storage_type)]
    _run(f"{name}_{kind}", kernel, args, expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("owner_dtype,count,dtype", gs.PACKED_VIEWS)
def test_cross_width_numerics(kind, owner_dtype, count, dtype, npu):
    # Use distinct adjacent bytes, including both nibbles of the packed FP4 input.
    access_type = getattr(torch, dtype)
    offsets = torch.arange(256 * access_type.itemsize)
    raw = (offsets * 37 + offsets // 256 * 13 + 11).to(torch.uint8)
    storage_type = torch.int8 if owner_dtype == "float4_e2m1fn" else getattr(torch, owner_dtype)
    kernel = gs.packed_access(kind, owner_dtype, count, dtype, True)
    _check_packed_access(f"packed_{owner_dtype}_{dtype}", kernel, kind, raw, access_type, storage_type, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_cross_width_odd_bytes_numerics(kind, npu):
    indices = torch.arange(513)
    raw = (indices * 37 + indices // 256 * 13 + 11).to(torch.uint8)
    raw[512] = 0xA5
    kernel = gs.packed_access(kind, "uint8", 513, "uint16", False)
    _check_packed_access("odd_bytes", kernel, kind, raw, torch.uint16, torch.uint8, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_cross_width_padded_slot_numerics(kind, npu):
    rows = torch.arange(4)[:, None] * 53
    raw = (rows + torch.arange(544)[None, :] * 37 + 11).to(torch.uint8)
    _check_packed_access("packed_version", gs.packed_version_access(kind), kind, raw, torch.uint16, torch.uint8, npu)
