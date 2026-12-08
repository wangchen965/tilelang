"""NPU regressions for automatic PTO Parallel lowering of packed types."""

import pytest
import torch

import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.layout import Layout

from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_pack import (
    FP4,
    alternating_kernel,
    bounded_byte_index,
    byte_lut_kernel,
    fp4_byte_view_slice_kernel,
    fp4_column_cast_kernel,
    fp4_guarded_source_kernel,
    fp4_packed_owner_copy_kernel,
    fp4_pair_copy_kernel,
    fp4_uniform_view_read_kernel,
    reinterpret_kernel,
    reinterpret_lut_kernel,
    right_shift_kernel,
    row_scale_kernel,
    scale_bits_kernel,
    scale_pack_kernel,
    signed_b16_index_kernel,
    uint32_bitwise_kernel,
    uniform_bits,
    varying_shift_kernel,
)

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("lanes", [128, 256])
@pytest.mark.parametrize("widen", [False, True], ids=["bf16-to-fp4", "fp4-to-f32"])
def test_parallel_fp4_row_cast(lanes, widen, npu):
    source_dtype = FP4 if widen else "bfloat16"
    result_dtype = "float32" if widen else FP4

    @T.prim_func
    def main(A: T.Tensor((2, 2 * lanes), source_dtype), C: T.Tensor((2, 2 * lanes), result_dtype)):
        with T.Kernel(1):
            source = T.alloc_shared((2, 2 * lanes), source_dtype)
            result = T.alloc_shared((2, 2 * lanes), result_dtype)
            T.copy(A, source)
            with T.SimdVF(lanes=lanes):
                for row in T.serial(2):
                    for i in T.Parallel(2 * lanes):
                        if widen:
                            result[row, i] = T.cast(source[row, i], "float32") * T.float32(2)
                        else:
                            result[row, i] = T.cast(source[row, i] * T.bfloat16(2), FP4, round="rn")
            T.copy(result, C)

    values = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6])
    values[8] = -0.0
    pairs = torch.arange(2 * lanes, dtype=torch.int32).reshape(2, lanes)
    low, high = pairs % 16, pairs // 16 % 16
    packed = (low | (high << 4)).to(torch.int8)
    expanded = torch.stack((values[low], values[high]), dim=-1).reshape(2, 2 * lanes)
    source = packed if widen else (expanded / 2).to(torch.bfloat16)
    expected = expanded * 2 if widen else packed
    _run(
        f"fp4_cast_{lanes}_{widen}",
        main,
        [source, torch.empty_like(expected)],
        expected,
        npu,
        compare_bits=widen,
    )


@pytest.mark.pto
def test_fp4_cast_to_singleton_column(npu):
    source = (torch.arange(64) * 53).to(torch.uint8)
    levels = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.bfloat16)
    expected = torch.stack((levels[source.long() & 15], levels[source.long() >> 4]), dim=1).reshape(128, 1)
    _run("fp4_column", fp4_column_cast_kernel(), [source.view(torch.int8), torch.empty_like(expected)], expected, npu, compare_bits=True)


@pytest.mark.pto
@pytest.mark.parametrize("round_mode", ["rn", "rz", "rp", "rm"])
def test_fp4_narrowing_midpoints_and_saturation(round_mode, npu):
    @T.prim_func
    def main(A: T.Tensor((256,), "bfloat16"), C: T.Tensor((256,), FP4)):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "bfloat16")
            y = T.alloc_shared((256,), FP4)
            T.copy(A, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    y[i] = T.cast(x[i], FP4, round=round_mode)
            T.copy(y, C)

    levels = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
    samples = (0.0, 0.125, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0, 7.0, 100.0)
    magnitudes = torch.tensor(samples).repeat(11)[:128].to(torch.bfloat16)
    source = torch.stack((magnitudes, -magnitudes), dim=1).flatten()

    def magnitude_code(value, negative):
        if round_mode == "rn":
            return min(range(8), key=lambda i: (abs(value - levels[i]), i % 2))
        away_from_zero = (round_mode == "rm" and negative) or (round_mode == "rp" and not negative)
        if away_from_zero:
            return next((i for i, level in enumerate(levels) if level >= value), 7)
        return max(i for i, level in enumerate(levels) if level <= value)

    expected = torch.tensor(
        [magnitude_code(value, False) | ((8 | magnitude_code(value, True)) << 4) for value in magnitudes.tolist()],
        dtype=torch.uint8,
    ).view(torch.int8)
    _run(f"fp4_round_{round_mode}", main, [source, torch.empty_like(expected)], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize(
    "dst_dtype,lanes,extent,dst_size,raw_view",
    [
        (FP4, 128, 200, 224, False),
        ("bfloat16", 128, 200, 208, False),
        ("float16", 256, 406, 416, False),
        ("float32", 128, 200, 208, False),
        pytest.param(FP4, 128, 200, 224, True, id="bf16-source-view"),
        pytest.param("bfloat16", 128, 200, 208, True, id="bf16-destination-view"),
    ],
)
def test_fp4_tail_cast_preserves_destination_suffix(dst_dtype, lanes, extent, dst_size, raw_view, npu):
    src_dtype = "bfloat16" if dst_dtype == FP4 else FP4
    src_storage = "int16" if raw_view and src_dtype == "bfloat16" else src_dtype
    dst_storage = "int16" if raw_view and dst_dtype == "bfloat16" else dst_dtype
    src_size = extent

    @T.prim_func
    def main(A: T.Tensor((src_size,), src_storage), Z: T.Tensor((dst_size,), dst_storage), C: T.Tensor((dst_size,), dst_storage)):
        with T.Kernel(1):
            x = T.alloc_shared((src_size,), src_storage)
            y = T.alloc_shared((dst_size,), dst_storage)
            T.copy(A, x)
            T.copy(Z, y)
            if src_storage != src_dtype:
                source_view = tvm.tirx.decl_buffer((src_size,), src_dtype, data=x.data, scope="shared.dyn")
            else:
                source_view = x
            if dst_storage != dst_dtype:
                destination_view = tvm.tirx.decl_buffer((dst_size,), dst_dtype, data=y.data, scope="shared.dyn")
            else:
                destination_view = y
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    destination_view[i] = T.cast(source_view[i], dst_dtype)
            T.copy(y, C)

    table = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    pairs = torch.arange(lanes)
    low, high = pairs % 16, (pairs // 16 + pairs * 3) % 16
    packed = (low | (high << 4)).to(torch.int8)
    values = torch.stack((table[low], table[high]), dim=1).flatten()
    if dst_dtype == FP4:
        source, converted = values[:src_size].to(torch.bfloat16), packed
        active, output_size = extent // 2, dst_size // 2
    else:
        source, converted = packed[: src_size // 2], values.to(getattr(torch, dst_dtype))
        active, output_size = extent, dst_size
    sentinel = torch.full((output_size,), 41, dtype=converted.dtype)
    expected = sentinel.clone()
    expected[:active] = converted[:active]
    if src_storage != src_dtype:
        source = source.view(torch.int16)
    if dst_storage != dst_dtype:
        sentinel, expected = sentinel.view(torch.int16), expected.view(torch.int16)
    _run(
        f"fp4_tail_cast_{dst_dtype}_{raw_view}",
        main,
        [source, sentinel, torch.empty_like(expected)],
        expected,
        npu,
        compare_bits=dst_dtype != FP4 and dst_dtype == dst_storage,
    )


@pytest.mark.pto
@pytest.mark.parametrize("dst_dtype", [FP4, "bfloat16"])
def test_fp4_tail_bind_alias_preserves_suffix(dst_dtype, npu):
    lanes, extent, size = 128, 200, 256

    @T.prim_func
    def main(A: T.Tensor((size,), FP4), Z: T.Tensor((size,), dst_dtype), C: T.Tensor((size,), dst_dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((size,), FP4)
            y = T.alloc_shared((size,), dst_dtype)
            T.copy(A, x)
            T.copy(Z, y)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    value = T.bind(x[i])
                    if dst_dtype == FP4:
                        y[i] = value
                    else:
                        y[i] = T.cast(value, dst_dtype)
            T.copy(y, C)

    table = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    pairs = torch.arange(size // 2)
    low, high = pairs * 7 % 16, (pairs * 3 + 1) % 16
    packed = (low | high << 4).to(torch.int8)
    values = torch.stack((table[low], table[high]), dim=1).flatten()
    converted = packed if dst_dtype == FP4 else values.to(torch.bfloat16)
    active = extent // 2 if dst_dtype == FP4 else extent
    sentinel = torch.full_like(converted, 41)
    expected = sentinel.clone()
    expected[:active] = converted[:active]
    _run(
        f"fp4_tail_bind_alias_{dst_dtype}",
        main,
        [packed, sentinel, torch.empty_like(expected)],
        expected,
        npu,
        compare_bits=dst_dtype != FP4,
    )


@pytest.mark.pto
@pytest.mark.parametrize(
    "src_dtype,dst_dtype,lanes",
    [
        (FP4, FP4, 128),
        ("bfloat16", FP4, 128),
        (FP4, "bfloat16", 128),
        (FP4, "float16", 256),
        (FP4, "float32", 128),
    ],
)
def test_fp4_2d_inner_tail_preserves_each_row(src_dtype, dst_dtype, lanes, npu):
    rows, extent, width = 3, lanes + 72, 2 * lanes

    @T.prim_func
    def main(A: T.Tensor((rows, extent), src_dtype), Z: T.Tensor((rows, width), dst_dtype), C: T.Tensor((rows, width), dst_dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((rows, extent), src_dtype)
            y = T.alloc_shared((rows, width), dst_dtype)
            T.copy(A, x)
            T.copy(Z, y)
            with T.SimdVF(lanes=lanes):
                for row, col in T.Parallel(rows, extent):
                    if src_dtype == dst_dtype:
                        y[row, col] = x[row, col]
                    else:
                        y[row, col] = T.cast(x[row, col], dst_dtype)
            T.copy(y, C)

    table = torch.tensor([0.0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6])
    pairs = torch.arange(lanes)[None, :]
    row = torch.arange(rows)[:, None]
    low, high = (pairs * 7 + row) % 16, (pairs * 3 + row + 1) % 16
    packed = (low | (high << 4)).to(torch.int8)
    values = torch.stack((table[low], table[high]), dim=-1).flatten(1)
    source = packed[:, : extent // 2].contiguous() if src_dtype == FP4 else values[:, :extent].to(torch.bfloat16).contiguous()
    converted = packed if dst_dtype == FP4 else values.to(getattr(torch, dst_dtype))
    active = extent // 2 if dst_dtype == FP4 else extent
    sentinel = torch.full_like(converted, 41)
    expected = sentinel.clone()
    expected[:, :active] = converted[:, :active]
    _run(
        f"fp4_2d_tail_{src_dtype}_{dst_dtype}",
        main,
        [source, sentinel, torch.empty_like(expected)],
        expected,
        npu,
        compare_bits=dst_dtype != FP4,
    )


@pytest.mark.pto
@pytest.mark.parametrize(
    "extent,start,options",
    [
        pytest.param(512, 0, {}, id="full"),
        pytest.param(406, 0, {}, id="even-tail"),
        pytest.param(406, 0, {"src_size": 406}, id="tight-source-tail"),
        pytest.param(254, 0, {"src_size": 254, "init_split": (64, 64)}, id="only-active-pairs-initialized"),
        pytest.param(256, 64, {}, id="nonzero-start"),
        pytest.param(406, 0, {"src_view": 406}, id="short-source-view"),
        pytest.param(406, 0, {"init_split": (256, 256)}, id="two-source-copies"),
    ],
)
def test_fp4_parallel_copy_preserves_packed_bytes_and_canaries(extent, start, options, npu):
    # The typed FP4 kernel accepts int8 carriers, one Torch element per FP4 pair.
    source = torch.arange(256, dtype=torch.uint8).view(torch.int8)
    sentinel = source ^ -1
    source = source[: options.get("src_size", 512) // 2]
    output = torch.empty_like(sentinel)
    expected = sentinel.clone()
    region = slice(start // 2, (start + extent) // 2)
    expected[region] = source[region]
    kernel = fp4_pair_copy_kernel(extent, src_start=start, dst_start=start, **options)
    case = next(iter(options), "direct")
    _run(f"fp4_pair_copy_{extent}_{start}_{case}", kernel, [source, sentinel, output], expected, npu)


@pytest.mark.pto
def test_fp4_parallel_copy_from_unaligned_source_to_short_masked_destination(npu):
    source = torch.arange(416, dtype=torch.int32).to(torch.int8)
    sentinel = source[1:225] ^ -1
    output = torch.empty_like(sentinel)
    expected = sentinel.clone()
    expected[:203] = source[1:204]
    kernel = fp4_pair_copy_kernel(406, src_start=2, src_size=832, dst_size=448)
    _run("fp4_pair_copy_padded_unaligned_source", kernel, [source, sentinel, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("num_pairs", [64, 65])
def test_fp4_parallel_reads_packed_owner(num_pairs, npu):
    source = (torch.arange(64) * 17 + 3).to(torch.int8)
    kernel = fp4_packed_owner_copy_kernel(num_pairs)
    _run(f"fp4_packed_owner_{num_pairs}", kernel, [source, torch.empty_like(source)], source, npu)


@pytest.mark.pto
@pytest.mark.parametrize("src_size,extent,lanes", [(512, 406, 256), (100, 100, 128)])
def test_fp4_parallel_copy_preserves_each_versioned_row(src_size, extent, lanes, npu):
    @T.prim_func
    def versioned(A: T.Tensor((4, src_size), FP4), Z: T.Tensor((4, 512), FP4), C: T.Tensor((4, 512), FP4)):
        with T.Kernel(1):
            x = T.alloc_shared((src_size,), FP4)
            y = T.alloc_shared((512,), FP4)
            T.annotate_buffer_versions({x: 2, y: 2})
            for t in T.Pipelined(4, num_stages=2):
                T.copy(A[t, :], x)
                T.copy(Z[t, :], y)
                with T.SimdVF(lanes=lanes):
                    for i in T.Parallel(extent):
                        y[i] = x[i]
                T.copy(y, C[t, :])

    source = ((torch.arange(4 * 256, dtype=torch.int32) * 11) // 7).reshape(4, 256).to(torch.int8)
    sentinel = source ^ -1
    source = source[:, : src_size // 2].contiguous()
    output = torch.empty_like(sentinel)
    expected = sentinel.clone()
    expected[:, : extent // 2] = source[:, : extent // 2]
    _run("fp4_pair_copy_versioned", versioned, [source, sentinel, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("loop_carried", [False, True], ids=["write-then-read", "loop-carried"])
def test_fp4_parallel_reads_linear_owner_after_remapped_view_write(loop_carried, npu):
    @T.prim_func
    def main(A: T.Tensor((128,), FP4), Z: T.Tensor((256,), FP4), C: T.Tensor((256,), FP4)):
        with T.Kernel(1):
            x = T.alloc_shared((256,), FP4)
            y = T.alloc_shared((256,), FP4)
            view = T.view(x, shape=(2, 128))
            T.annotate_layout({view: Layout((2, 128), lambda r, c: (r ^ 1, c))})
            T.copy(Z, x)
            if not loop_carried:
                # The view maps row 0 to a contiguous, 64-byte-aligned row.
                T.copy(A, view[0, :])
            for step in T.serial(2 if loop_carried else 1):
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(256):
                        y[i] = x[i]
                if loop_carried and step == 0:
                    T.copy(A, view[0, :])
            T.copy(y, C)

    source = (torch.arange(64) - 128).to(torch.int8)
    initial = torch.arange(128, dtype=torch.int8)
    expected = torch.cat((initial[:64], source))
    _run(f"fp4_remapped_view_write_{loop_carried}", main, [source, initial, torch.empty_like(initial)], expected, npu)


@pytest.mark.pto
def test_fp4_uniform_view_read_disjoint_from_destination(npu):
    # view[0, 0] reads y[0], outside the vector stores.
    packed = torch.full((128,), 0x22, dtype=torch.int8)
    initial = (torch.arange(512) % 31).to(torch.bfloat16)
    expected = initial.clone()
    expected[128:384] = initial[0] + 1
    _run("fp4_uniform_view_disjoint", fp4_uniform_view_read_kernel(0), [packed, initial, torch.empty_like(initial)], expected, npu)


@pytest.mark.pto
def test_fp4_guarded_source_initialized_on_both_cores(npu):
    a = (torch.arange(256) * 13).to(torch.int8).reshape(2, 128)
    b = ~a
    expected = torch.stack((a[0, 1:65], b[1, 1:65]))
    _run("fp4_guarded_source", fp4_guarded_source_kernel(256), [a, b, torch.empty_like(expected)], expected, npu)


@pytest.mark.pto
def test_fp4_byte_view_initializes_read_slice(npu):
    source = (torch.arange(128) * 59 + 5).to(torch.int8)
    expected = source[1:65]
    _run("fp4_byte_view_slice", fp4_byte_view_slice_kernel(65), [source, torch.empty_like(expected)], expected, npu)


@pytest.mark.pto
def test_fp4_same_branch_if_guard_initializes_source(npu):
    @T.prim_func
    def main(A: T.Tensor((2, 128), FP4), C: T.Tensor((2, 128), FP4)):
        with T.Kernel(2) as bx:
            x = T.alloc_shared((128,), FP4)
            y = T.alloc_shared((128,), FP4)
            if bx == 0:
                T.copy(A[bx, :], x)
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(128):
                        y[i] = x[i]
                T.copy(y, C[bx, :])

    source = torch.arange(128, dtype=torch.int8).reshape(2, 64)
    output = torch.zeros_like(source)
    expected = output.clone()
    expected[0] = source[0]
    _run("fp4_same_branch_if", main, [source, output], expected, npu)


@pytest.mark.pto
def test_fp4_multi_store_and_inner_serial_accumulate(npu):
    @T.prim_func
    def multi_store(A: T.Tensor((256,), FP4), C1: T.Tensor((256,), "bfloat16"), C2: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), FP4)
            y1 = T.alloc_shared((256,), "bfloat16")
            y2 = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    y1[i] = T.cast(x[i], "bfloat16")
                    y2[i] = T.cast(x[i], "float32")
            T.copy(y1, C1)
            T.copy(y2, C2)

    @T.prim_func
    def inner_serial(A: T.Tensor((2, 128), FP4), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((2, 128), FP4)
            y = T.alloc_shared((128,), "float32")
            T.copy(A, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    acc = T.alloc_local((1,), "float32")
                    acc[0] = T.float32(0.0)
                    for k in T.serial(2):
                        acc[0] = acc[0] + T.cast(x[k, i], "float32")
                    y[i] = acc[0]
            T.copy(y, C)

    packed = torch.full((128,), 0x22, dtype=torch.int8)
    _run(
        "fp4_multi_store",
        multi_store,
        [packed, torch.empty((256,), dtype=torch.bfloat16), torch.empty((256,), dtype=torch.float32)],
        torch.ones((256,), dtype=torch.float32),
        npu,
        compare_bits=True,
    )
    _run(
        "fp4_inner_serial",
        inner_serial,
        [packed.reshape(2, 64), torch.empty((128,), dtype=torch.float32)],
        torch.full((128,), 2.0, dtype=torch.float32),
        npu,
        compare_bits=True,
    )


@pytest.mark.pto
def test_non_fp4_versioned_tight_tail_uses_active_extent(npu):
    @T.prim_func
    def main(A: T.Tensor((4, 100), "bfloat16"), Z: T.Tensor((4, 256), "bfloat16"), C: T.Tensor((4, 256), "bfloat16")):
        with T.Kernel(1):
            x = T.alloc_shared((100,), "bfloat16")
            y = T.alloc_shared((256,), "bfloat16")
            T.annotate_buffer_versions({x: 2, y: 2})
            for t in T.Pipelined(4, num_stages=2):
                T.copy(A[t, :], x)
                T.copy(Z[t, :], y)
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(100):
                        y[i] = x[i]
                T.copy(y, C[t, :])

    source = torch.arange(400, dtype=torch.float32).reshape(4, 100).to(torch.bfloat16)
    sentinel = torch.full((4, 256), 7.0, dtype=torch.bfloat16)
    expected = sentinel.clone()
    expected[:, :100] = source
    _run("bf16_versioned_tight_tail", main, [source, sentinel, torch.empty_like(expected)], expected, npu, compare_bits=True)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_b16_index_bounds_wide_values_before_narrowing(kind, npu):
    source = torch.arange(128, dtype=torch.float16) - 50
    permutation = (torch.arange(128, dtype=torch.int32) * 37) % 128
    indices = torch.where(permutation < 64, permutation - 65536, permutation + 65536)
    expected = source[permutation.long()]
    if kind == "scatter":
        expected = torch.empty_like(source)
        expected[permutation.long()] = source
    output = torch.full_like(source, -123)
    _run(f"pack_b16_bounded_{kind}", signed_b16_index_kernel(kind, "bounded"), [indices, source, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("extent", [256, 150])
def test_unsigned_exponent_decodes_each_fp32_bit_pattern(extent, npu):
    encodings = torch.arange(256, dtype=torch.int32)
    output = torch.full((256,), -23.0, dtype=torch.float32)
    expected = output.clone()
    expected.view(torch.int32)[:extent] = encodings[:extent] << 23
    _run(f"pack_exponent_{extent}", scale_bits_kernel(extent), [encodings.to(torch.uint8), output], expected, npu, compare_bits=True)


@pytest.mark.pto
@pytest.mark.parametrize("bits", [16, 32])
def test_signed_and_unsigned_right_shift_high_bit(bits, npu):
    lanes = 2048 // bits
    values = torch.arange(lanes, dtype=torch.int64) - lanes // 2
    dtype = torch.int16 if bits == 16 else torch.int32
    output = torch.empty((2, lanes), dtype=dtype)
    expected = torch.stack((values >> 3, (values % (1 << bits)) >> 3)).to(dtype)
    _run(f"pack_right_shift_{bits}", right_shift_kernel(bits), [values.to(dtype), output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("uniform", [False, True], ids=["varying", "uniform"])
def test_uint32_bitwise_xor_and_not_preserve_bits_and_tail(uniform, npu):
    values = (torch.arange(128, dtype=torch.int64) * 0x9E3779B9) & 0xFFFFFFFF
    values[:4] = torch.tensor([0x80000000, 0, 0xFFFFFFFF, 0xAAAAAAAA])
    output = torch.full((2, 128), 43, dtype=torch.uint32)
    expected = output.to(torch.int64)
    x = values[:1] if uniform else values[:65]
    expected[0, :65] = (x >> 23) ^ x
    expected[1, :65] = x ^ 0xFFFFFFFF
    _run(f"uint32_bitwise_{uniform}", uint32_bitwise_kernel(uniform), [values.to(output.dtype), output], expected.to(output.dtype), npu)


@pytest.mark.pto
@pytest.mark.parametrize("accumulate_invalid", [True, False], ids=["invalid_bits", "pack_exponents"])
def test_scale_pack_accumulates_two_rows_and_preserves_tail(accumulate_invalid, npu):
    col = torch.arange(128, dtype=torch.int64)
    exponents = torch.stack(((37 + col) % 256, (189 + col * 3) % 256))
    words = exponents << 23
    words[0, 1::2] |= 0x80000000
    words[1] |= col % 17
    output = torch.full((128,), 0x58, dtype=torch.uint32 if accumulate_invalid else torch.uint16)
    expected = output.to(torch.int64)
    if accumulate_invalid:
        expected[:65] |= (words[0, :65] | words[1, :65]) & 0x807FFFFF
    else:
        expected[:65] |= (words[0, :65] >> 23) | ((words[1, :65] >> 23) << 8)
    args = [words.to(torch.uint32), output]
    _run(f"scale_pack_{accumulate_invalid}", scale_pack_kernel(accumulate_invalid), args, expected.to(output.dtype), npu)


@pytest.mark.pto
@pytest.mark.parametrize("dtype,right", [(torch.uint8, False), (torch.int8, True), (torch.uint16, True), (torch.int32, False)])
def test_varying_shift_preserves_tail(dtype, right, npu):
    values = torch.arange(128, dtype=torch.int64) | 0x80
    values = values.to(dtype)
    if dtype == torch.uint16:
        values = (values.to(torch.int64) | 0x8000).to(dtype)
    counts = torch.arange(128, dtype=torch.int64) % 7
    output = torch.full((128,), 43, dtype=dtype)
    expected = output.clone()
    wide = values[:65].to(torch.int64)
    expected[:65] = (wide >> counts[:65] if right else wide << counts[:65]).to(dtype)
    args = [values, counts.to(dtype), output]
    kernel = varying_shift_kernel(str(dtype).removeprefix("torch."), right=right)
    _run(f"pack_varying_shift_{dtype}_{right}", kernel, args, expected, npu)


@pytest.mark.pto
def test_uniform_runtime_shift(npu):
    values = torch.zeros(64, dtype=torch.int32)
    values[:3] = torch.tensor([-40, 3, 0x100], dtype=values.dtype)
    output = torch.empty_like(values)
    expected = torch.full_like(values, ((-40 >> 3) & 15) | 0x100)
    _run("pack_uniform_runtime_shift", uniform_bits, [values, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("src_dtype,dst_dtype,bits", [("uint32", "float32", -0x80000000), ("float32", "uint32", 0x7FC12345)])
def test_uniform_reinterpret_preserves_runtime_bits(src_dtype, dst_dtype, bits, npu):
    lanes = 64
    source = torch.zeros(lanes, dtype=torch.int32)
    source[0] = bits
    source = source.view(getattr(torch, src_dtype))
    output = torch.empty(lanes, dtype=getattr(torch, dst_dtype))
    expected = torch.full((lanes,), bits, dtype=torch.int32).view(output.dtype)
    kernel = reinterpret_kernel(src_dtype, dst_dtype, lanes, uniform=True)
    _run(f"pack_uniform_bitcast_{src_dtype}", kernel, [source, output], expected, npu, compare_bits=dst_dtype == "float32")


@pytest.mark.pto
@pytest.mark.parametrize("saved_value", [False, True], ids=["inline", "bind"])
def test_lut_index_reinterprets_fp32_arithmetic_on_npu(saved_value, npu):
    source = (0x3F800000 + 3 * torch.arange(64, dtype=torch.int32)).view(torch.float32)
    lut = 11 - 3 * torch.arange(16, dtype=torch.float32)
    output = torch.empty_like(source)
    offsets = (source + 1).view(torch.int32) & 15
    expected = lut[offsets.to(torch.int64)]
    _run(f"pack_reinterpret_lut_{saved_value}", reinterpret_lut_kernel(saved_value), [source, lut, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind,extent", [("b32", 256), ("b16", 256), ("b16", 75), ("b16", 62), ("b16_wide", 128)])
def test_nibble_lut_keeps_even_odd_order_and_bit_patterns(kind, extent, npu):
    byte_dtype = torch.uint8 if kind == "b16" else torch.int8
    result_dtype = torch.float32 if kind == "b32" else torch.float16
    lut_start = int(kind == "b16_wide")
    lut_size = 32 if kind == "b16_wide" else 16
    table = (torch.arange(lut_size, dtype=torch.float32) * -3 + 11).to(result_dtype)
    table[lut_start] = -0.0
    packed = (torch.arange(256) * 37 + 201) % 256
    output = torch.full((512,), 703, dtype=result_dtype)
    expected = output.clone()
    expected[: 2 * extent : 2] = table[lut_start + packed[:extent] % 16]
    expected[1 : 2 * extent : 2] = table[lut_start + packed[:extent] // 16]
    _run(
        f"pack_lut_{kind}_{extent}", byte_lut_kernel(kind, extent), [packed.to(byte_dtype), table, output], expected, npu, compare_bits=True
    )


@pytest.mark.pto
@pytest.mark.parametrize("extent,width", [(128, 256), (75, 160)])
def test_stride_two_reads_preserve_lane_order_and_inactive_tail(extent, width, npu):
    source = torch.arange(width, dtype=torch.float16) - 37
    output = torch.full((2, 128), -511, dtype=torch.float16)
    expected = output.clone()
    expected[0, :extent] = source[: 2 * extent : 2]
    expected[1, :extent] = source[1 : 2 * extent : 2]
    _run(f"pack_stride_two_{extent}_{width}", alternating_kernel(extent, width), [source, output], expected, npu)


@pytest.mark.pto
def test_b16_gather_narrows_provably_bounded_int32_indices(npu):
    table = torch.arange(256, dtype=torch.float16) - 37
    indices = (torch.arange(128) * 13 + 255) % 256
    output = torch.empty(128, dtype=torch.float16)
    _run("pack_bounded_byte_index", bounded_byte_index, [table, indices.to(torch.uint8), output], table[indices], npu)


@pytest.mark.pto
@pytest.mark.parametrize("row_record", [True, False])
def test_padded_row_scale_uses_selected_row_and_group(row_record, npu):
    values = (torch.arange(65 * 128, dtype=torch.float32) % 127 - 63).reshape(65, 128)
    scales = (torch.arange(64 * 4, dtype=torch.float32) % 17 - 8).reshape(64, 4)
    index = (63 - 13 * torch.arange(32)) % 64
    packed = torch.cat((values, torch.cat((scales, torch.zeros((1, 4))), dim=0)), dim=1) if row_record else values
    output = torch.empty((32, 128), dtype=torch.float32)
    expected = values[index] * scales[index].repeat_interleave(32, dim=1)
    _run(f"pack_row_scale_{row_record}", row_scale_kernel(row_record), [packed, scales, index.to(torch.int32), output], expected, npu)
