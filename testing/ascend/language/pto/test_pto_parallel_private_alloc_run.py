"""Full backend compilation and NPU numerics for ordinary private locals."""

import pytest
import torch
import torch_npu  # noqa: F401
import tilelang
import tilelang.ascend.language as T
from testing.ascend.language.pto.test_pto_parallel_private_alloc import (
    external_kernel,
    float_initializer_kernel,
    float_join_kernel,
    scalar_control_kernel,
    shared_initializer_kernel,
    scalar_overwrite_kernel,
    slot_reference_kernel,
    private_kernel,
    rejected_kernel,
    cross_kernel,
    init_kernel,
    inter_unit_condition_kernel,
    inter_unit_init_kernel,
    inter_unit_select_kernel,
    lifecycle_kernel,
    private_bits_kernel,
    private_lazy_init_kernel,
    fp8_tail_kernel,
)

pytestmark = pytest.mark.pto


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_private_array_vector_copy_compiles(dtype):
    tilelang.compile(rejected_kernel("local", dtype), target="pto", out_idx=-1)


@pytest.mark.parametrize(
    "n,lanes,rows,column,dtype",
    [
        (1, 64, 1, False, "int32"),
        (63, 64, 1, False, "int32"),
        (64, 64, 1, False, "int32"),
        (65, 64, 1, False, "int32"),
        (8, 64, 64, False, "int32"),
        (131, 64, 3, False, "int32"),
        (131, 64, 3, True, "int32"),
        (259, 128, 1, False, "int32"),
        (515, 256, 1, False, "int32"),
        (131, 64, 1, False, "float32"),
    ],
)
def test_private_state_snapshot_and_tail(n, lanes, rows, column, dtype):
    # This suite is a device gate: an unavailable runtime is a failure, not a skip.
    assert hasattr(torch, "npu"), "NPU runtime is required for this gate"
    p = (n + lanes - 1) // lanes * lanes
    tdtype = getattr(torch, dtype)
    kernel = tilelang.compile(private_kernel(n, lanes, rows, column, dtype), target="pto", out_idx=-1)
    for shift in [0, 11]:
        cpu = ((torch.arange(rows * p, dtype=torch.int32) % 37) - 18 + shift).to(tdtype)
        seed = torch.full((rows * p,), -12345, dtype=tdtype)
        actual = kernel(cpu.npu(), seed.npu()).cpu().reshape(rows, p)
        expected = seed.reshape(rows, p).clone()
        expected[:, :n] = 3 * cpu.reshape(rows, p)[:, :n] + 7
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("mode", [0, 1, 2])
def test_external_scalar_rounding(dtype, mode):
    assert hasattr(torch, "npu")
    tdtype = getattr(torch, dtype)
    kernel = tilelang.compile(external_kernel(dtype, mode), target="pto", out_idx=-1)
    a = torch.arange(192, dtype=torch.float32).to(tdtype).npu()
    actual = kernel(a).cpu()[:131]
    expected = torch.full((131,), 3.1, dtype=tdtype) if mode < 2 else torch.zeros(131, dtype=tdtype)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def sequential_kernel():
    @T.prim_func
    def main(A: T.Tensor((192,), "float32"), Seed: T.Tensor((192,), "float32"), Out: T.Tensor((192,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((192,), "float32")
            x = T.alloc_shared((192,), "float32")
            b = T.alloc_shared((192,), "float32")
            T.copy(A, a)
            T.copy(Seed, b)
            with T.SimdVF(lanes=64):
                scale = T.alloc_var("float32", init=2.0)
                bias = T.alloc_local((1,), "float32")
                bias[0] = 3.0
                for i in T.Parallel(131):
                    acc = T.alloc_var("float32", init=7.0)
                    acc = acc + a[i]
                    x[i] = acc * scale + bias[0]
                scale = 5.0
                bias[0] = -2.0
                for j in T.Parallel(131):
                    tmp = T.alloc_local((1,), "float32")
                    tmp[0] = x[j] * scale + bias[0]
                    b[j] = tmp[0]
            T.copy(b, Out)

    return main


def test_sequential_units_observe_external_updates():
    assert hasattr(torch, "npu")
    kernel = tilelang.compile(sequential_kernel(), target="pto", out_idx=-1)
    for shift in [0, 9]:
        a = (torch.arange(192, dtype=torch.float32) % 31) - 15 + shift
        seed = torch.full((192,), -12345.0)
        expected = seed.clone()
        expected[:131] = 5 * (2 * (a[:131] + 7) + 3) - 2
        actual = kernel(a.npu(), seed.npu()).cpu()
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_fp8_private_array_cast_roundtrip(dtype):
    @T.prim_func
    def main(A: T.Tensor((192,), "float32"), Seed: T.Tensor((192,), "float32"), Out: T.Tensor((192,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((192,), "float32")
            b = T.alloc_shared((192,), "float32")
            T.copy(A, a)
            T.copy(Seed, b)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(131):
                    tmp = T.alloc_local((1,), dtype)
                    tmp[0] = T.Cast(dtype, a[i])
                    b[i] = T.Cast("float32", tmp[0])
            T.copy(b, Out)

    assert hasattr(torch, "npu")
    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    source = ((torch.arange(192, dtype=torch.float32) % 37) - 18) / 8
    seed = torch.full((192,), -12345.0)
    expected = seed.clone()
    expected[:131] = source[:131].to(getattr(torch, dtype)).float()
    actual = kernel(source.npu(), seed.npu()).cpu()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_slot_reference_with_lane_condition():
    kernel = tilelang.compile(slot_reference_kernel("same_vf"), target="pto", out_idx=-1)
    a = torch.arange(-32, 32, dtype=torch.int32)
    torch.testing.assert_close(kernel(a.npu()).cpu(), torch.where(a > 0, a + 2, a), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["int32", "float32"])
def test_scalar_array_overwrite_between_units(dtype):
    kernel = tilelang.compile(scalar_overwrite_kernel(dtype), target="pto", out_idx=-1)
    for count in (0, 1, 3):
        a = torch.full((64,), count, dtype=torch.int32)
        expected = torch.full((128,), 2, dtype=getattr(torch, dtype))
        if count:
            expected[64:] = count + 6 if dtype == "int32" else 4.0
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


def test_next_iteration_reads_last_full_overwrite():
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), Out: T.Tensor((3, 128), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "int32")
            b = T.alloc_shared((3, 128), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("int32", init=2)
                tmp = T.alloc_local((1,), "int32")
                tmp[0] = 3
                count = a[0]
                for row in T.serial(3):
                    # The only consumer of an inner loop's result is at the
                    # start of the next outer iteration.
                    for j in T.Parallel(64):
                        b[row, j] = x
                        b[row, j + 64] = tmp[0]
                    for k in T.serial(count):
                        for i in T.Parallel(128):
                            x = a[i] + row * 10 + k
                            tmp[0] = a[i] - row * 10 - k
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    for count in (0, 1, 3):
        a = torch.arange(128, dtype=torch.int32)
        a[0] = count
        expected = torch.empty((3, 128), dtype=torch.int32)
        expected[:, :64] = 2
        expected[:, 64:] = 3
        if count:
            for row in (1, 2):
                offset = (row - 1) * 10 + count - 1
                expected[row, :64] = a[64:] + offset
                expected[row, 64:] = a[64:] - offset
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("n,branch", [(36, False), (64, False), (80, False), (100, False), (100, True), (128, False)])
def test_cross_unit_values(kind, n, branch):
    func = cross_kernel(kind, n, branch)
    kernel = tilelang.compile(func, target="pto", out_idx=-1)
    a = torch.arange(128, dtype=torch.float32)
    if branch:
        a[1::3] *= -1
    expected = torch.full((64,), 2.0)
    for i in range(n):
        if not branch or a[i] > 0:
            expected[i % 64] = 7.0 if n == 36 else a[i]
    torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("explicit", [False, True])
def test_initialization(explicit):
    kernel = tilelang.compile(init_kernel(explicit), target="pto", out_idx=-1)
    a = torch.ones(128)
    expected = a.clone()
    if not explicit:
        expected[64:] = 2
    torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("dtype", ["int32", "float32", "float16", "bfloat16"])
def test_inter_unit_condition(kind, dtype):
    kernel = tilelang.compile(inter_unit_condition_kernel(kind, dtype), target="pto", out_idx=-1)
    for value in (-3, 0, 3):
        a = torch.full((128,), value, dtype=getattr(torch, dtype))
        expected = torch.full((64,), 2, dtype=a.dtype)
        expected[:36] = value
        if value > 0:
            expected.fill_(7)
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected.repeat(2), rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
def test_inter_unit_same_dtype_load(kind, dtype):
    kernel = tilelang.compile(inter_unit_init_kernel(kind, dtype, dtype), target="pto", out_idx=-1)
    for value in (-3.0, 0.0, 0.5, 3.0):
        a = torch.arange(64, dtype=getattr(torch, dtype))
        a[0] = value
        expected = a.clone()
        expected[36:] = value
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("lazy", [True, False])
def test_inter_unit_float_initialization(lazy):
    kernel = tilelang.compile(inter_unit_select_kernel(lazy), target="pto", out_idx=-1)
    a = torch.arange(64, dtype=torch.float32) + 0.75
    for value in (-3, 0, 3):
        flag = torch.full((64,), value, dtype=torch.int32)
        expected = a.clone()
        expected[36:] = a[0] if value > 0 else 1.0
        torch.testing.assert_close(kernel(a.npu(), flag.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("dtype", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("case", ["constants", "saved", "nested"])
def test_private_lazy_initialization(kind, dtype, case):
    kernel = tilelang.compile(private_lazy_init_kernel(kind, dtype, case), target="pto", out_idx=-1)
    a = torch.arange(64, dtype=getattr(torch, dtype)) - 11
    for value in (-3, 0, 3):
        flag = torch.full((64,), value, dtype=torch.int32)
        expected = a.clone()
        if case == "constants":
            expected[36:] = 2 if value > 0 else 3
        elif case == "saved":
            expected[36:] = a[0] if value > 0 else 1
        else:
            expected[36:] = a[1] if value > 0 else a[2] if value < 0 else a[3]
        torch.testing.assert_close(kernel(a.npu(), flag.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize(
    "dtype,case",
    [("bfloat16", "zero"), ("bfloat16", "sum"), ("float16", "sum"), ("float32", "sum"), ("bfloat16", "chain"), ("float16", "chain")],
)
def test_private_float_initialization_bits(kind, dtype, case):
    kernel = tilelang.compile(private_bits_kernel(kind, dtype, case), target="pto", out_idx=-1)
    bits = torch.int32 if dtype == "float32" else torch.int16
    one = torch.tensor([1.0], dtype=getattr(torch, dtype)).view(bits).item()
    # Use a noncanonical NaN payload to catch numerical conversions.
    payload = {"float32": 0x7FC00013, "float16": 0x7E13, "bfloat16": 0x7FD3}[dtype]
    for flag in (1, -1):
        a = torch.arange(64, dtype=bits)
        a[0], a[1], a[2] = flag, payload - 1, 1
        expected = a.clone()
        if case == "zero":
            expected[36:] = -32768 if flag > 0 else 0
        else:
            expected[36:] = payload if flag > 0 else one
        assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_chained_reinterpret_binding(dtype):
    kernel = tilelang.compile(private_bits_kernel("var", dtype, "chain_bind"), target="pto", out_idx=-1)
    for bits in (-32768, 0x7FD3):
        a = torch.arange(64, dtype=torch.int16)
        a[0], a[1], a[2] = 1, bits + 1, -1
        expected = a.clone()
        expected[36:] = bits
        assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("case", ["default", "slots"])
def test_private_bf16_signed_zero(case):
    kernel = tilelang.compile(private_bits_kernel("var", "bfloat16", case), target="pto", out_idx=-1)
    for flag in (1, -1):
        a = torch.arange(64, dtype=torch.int16)
        a[0] = flag
        expected = a.clone()
        expected[36:] = -32768 if flag > 0 else 0
        assert torch.equal(kernel(a.npu()).cpu(), expected)


def test_private_saved_bits_before_ub_update():
    kernel = tilelang.compile(private_bits_kernel("array", "float32", "saved"), target="pto", out_idx=-1)
    for flag in (1, -2):
        a = torch.arange(64, dtype=torch.int32)
        a[0] = flag
        expected = a + 1
        expected[36:] = 3 if flag > 0 else 5
        assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("case", ["snapshot", "first_write", "serial", "reset"])
def test_local_lifetime_values(case):
    kernel = tilelang.compile(lifecycle_kernel(case), target="pto", out_idx=-1)
    a = torch.arange(128, dtype=torch.float32) % 37 - 18
    expected = a.clone()
    x = a[:100]
    if case == "snapshot":
        expected[:100] = 3 * x + torch.where(x > 0, -93.0, -3.0)
    elif case == "first_write":
        expected[:100] = x + torch.where(x > 0, 7.0, -3.0)
    elif case == "serial":
        expected[:100] = 2 * x
        expected[64:100] += 2 * x[:36]
    torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("use_select", [False, True])
def test_fp8_tail_preserves_payloads(dtype, use_select):
    kernel = tilelang.compile(fp8_tail_kernel(dtype, use_select), target="pto", out_idx=-1)
    # Both sources contain negative zero and NaNs. Compare their exact bits.
    raw = torch.tensor([0, 128, 127, 255, 1, 2, 3, 4], dtype=torch.uint8).repeat(16)
    raw[64:] = raw[64:].roll(3)
    actual = kernel(raw.view(getattr(torch, dtype)).npu()).cpu().view(torch.uint8)
    torch.testing.assert_close(actual, torch.cat([raw[64:100], raw[36:64]]), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
def test_folded_fp8_constant_broadcast(dtype):
    fp8 = getattr(T, dtype)

    @T.prim_func
    def main(Out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            b = T.alloc_shared((64,), dtype)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    b[i] = T.max(fp8(1.0), fp8(2.0))
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    torch.testing.assert_close(kernel().cpu().float(), torch.full((64,), 2.0), rtol=0, atol=0)


@pytest.mark.parametrize("case", ["serial_outer", "branch_var"])
def test_per_lane_accumulation(case):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            T.copy(A, b)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(100):
                    if case == "serial_outer":
                        x = T.alloc_var("float32")
                        for _ in T.serial(2):
                            x = x + a[i]
                        b[i] = x
                    elif a[i] > 0:
                        x = T.alloc_var("float32")
                        x = x + a[i]
                        b[i] = x
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    a = torch.arange(128, dtype=torch.float32) % 37 - 18
    expected = a.clone()
    state = torch.zeros(64)
    for i in range(100):
        if case == "serial_outer" or a[i] > 0:
            state[i % 64] += a[i] * (2 if case == "serial_outer" else 1)
            expected[i] = state[i % 64]
    torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
def test_2d_accumulation_preserves_column_lanes(kind):
    @T.prim_func
    def main(A: T.Tensor((64, 64), "int32"), Out: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((64, 64), "int32")
            y = T.alloc_shared((64,), "int32")
            T.copy(A, x)
            with T.SimdVF(lanes=64):
                if kind == "var":
                    acc = T.alloc_var("int32", init=0)
                    for i, j in T.Parallel(64, 8):
                        acc = acc + x[i, j]
                    for j in T.Parallel(64):
                        y[j] = acc
                else:
                    # The continuous dimension can also be the outer axis.
                    slot = T.alloc_local((1,), "int32")
                    slot[0] = 0
                    for j, i in T.Parallel(8, 64):
                        slot[0] = slot[0] + x[i, j]
                    for j in T.Parallel(64):
                        y[j] = slot[0]
            T.copy(y, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    a = torch.arange(4096, dtype=torch.int32).reshape(64, 64)
    expected = torch.zeros(64, dtype=torch.int32)
    expected[:8] = a[:, :8].sum(0)
    torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("kind", ["var", "array"])
def test_cross_layout_and_zero_trip_serial(kind):
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), Out: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "int32")
            b = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                count = a[0]
                if kind == "var":
                    x = T.alloc_var("int32", init=2)
                    for _ in T.serial(count):
                        for i, j in T.Parallel(64, 2):
                            x = x + a[j * 64 + i]
                    for i, j in T.Parallel(2, 64):
                        b[i * 64 + j] = x
                else:
                    tmp = T.alloc_local((1,), "int32")
                    tmp[0] = 2
                    for _ in T.serial(count):
                        for i, j in T.Parallel(64, 2):
                            tmp[0] = tmp[0] + a[j * 64 + i]
                    for i, j in T.Parallel(2, 64):
                        b[i * 64 + j] = tmp[0]
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    for count in (0, 1, 4):
        a = torch.arange(128, dtype=torch.int32) % 37 - 18
        a[0] = count
        expected = 2 + count * (a[:64] + a[64:])
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected.repeat(2), rtol=0, atol=0)


@pytest.mark.parametrize("case", ["direct", "bind", "comparison", "int_select"])
def test_one_lane_initializer(case):
    kernel = tilelang.compile(float_initializer_kernel(case), target="pto", out_idx=-1)
    for value in (-3.0, 0.0, 3.0):
        a = torch.arange(64, dtype=torch.float32)
        a[0] = value
        expected = a.clone()
        expected[36:] = value + 1 if case in ("direct", "bind") else (value if value > 0 else 1)
        assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("kind", ["var", "array", "bind"])
@pytest.mark.parametrize("other", ["float16", "bfloat16", "int32"])
@pytest.mark.parametrize("from_fp32", [False, True])
def test_one_lane_cast_initializer(kind, other, from_fp32):
    src, dst = ("float32", other) if from_fp32 else (other, "float32")
    kernel = tilelang.compile(inter_unit_init_kernel(kind, src, dst), target="pto", out_idx=-1)
    a = torch.arange(64, dtype=getattr(torch, src)) - 13
    expected = a.to(getattr(torch, dst))
    expected[36:] = a[0]
    assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_scalar_float_parameter_branch(dtype):
    @T.prim_func
    def main(Out: T.Tensor((64,), dtype), n: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), dtype)
            with T.SimdVF(lanes=64):
                x = T.alloc_var(dtype, init=T.Cast(dtype, 2.0))
                if n > 0:
                    x = T.Cast(dtype, 3.0)
                for i in T.Parallel(64):
                    b[i] = x
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=0)
    for n in (-1, 0, 1):
        expected = torch.full((64,), 3.0 if n > 0 else 2.0, dtype=getattr(torch, dtype))
        assert torch.equal(kernel(n).cpu(), expected)


def test_one_lane_lazy_binding():
    kernel = tilelang.compile(float_join_kernel("bind"), target="pto", out_idx=-1)
    for flag in (1, -1):
        a = torch.full((64,), flag, dtype=torch.int32)
        expected = torch.full((64,), 2.0 if flag > 0 else 3.0)
        expected[:36] = 7
        assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("case", ["reassign", "predicate", "bind_predicate"])
def test_one_lane_update(case):
    kernel = tilelang.compile(scalar_control_kernel(case), target="pto", out_idx=-1)
    for flag in (3, -3):
        a = torch.full((64,), float(flag))
        expected = torch.full((64,), 2, dtype=torch.int32)
        expected[:36] = flag
        if case == "reassign":
            expected.fill_(flag)
        elif flag > 0:
            expected.fill_(7)
        assert torch.equal(kernel(a.npu()).cpu(), expected)


@pytest.mark.parametrize("kind", ["var", "array"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32"])
def test_one_lane_masked_tail(kind, dtype):
    @T.prim_func
    def main(A: T.Tensor((256,), dtype), Out: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((256,), dtype)
            b = T.alloc_shared((128,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                m = T.bind(a[0] + T.Cast(dtype, 1))
                if kind == "var":
                    x = T.alloc_var(dtype, init=m)
                    if m > 0:
                        for i in T.Parallel(129):
                            if a[i] > 0:
                                x = a[i]
                    else:
                        x = m + T.Cast(dtype, 2)
                    for j in T.Parallel(128):
                        b[j] = x
                else:
                    tmp = T.alloc_local((1,), dtype)
                    tmp[0] = m
                    if m > 0:
                        for i in T.Parallel(129):
                            if a[i] > 0:
                                tmp[0] = a[i]
                    else:
                        tmp[0] = m + T.Cast(dtype, 2)
                    for j in T.Parallel(128):
                        b[j] = tmp[0]
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    for first, tail in [(3, 7), (3, -2), (3, 0), (0, -2), (-1, 7), (-3, 7)]:
        a = (torch.arange(256) % 23 - 11).to(getattr(torch, dtype))
        a[0], a[128] = first, tail
        expected = torch.full_like(a[:128], first + 3)
        if first + 1 > 0:
            expected = torch.where(a[:128] > 0, a[:128], first + 1)
            # Only lane zero can be updated by the second iteration.
            if tail > 0:
                expected[0] = tail
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("guarded", [False, True])
def test_one_lane_independent_slots(guarded):
    kernel = tilelang.compile(shared_initializer_kernel(guarded), target="pto", out_idx=1)
    a = torch.arange(128, dtype=torch.float32) - 21
    for count in (0, 1, 3):
        x = torch.full_like(a, a[0] + 1)
        tmp = x.clone()
        x[:67] += count * a[:67].clamp_min(0)
        tmp[:67] -= count * (a[:67] <= 0)
        torch.testing.assert_close(kernel(a.npu(), count).cpu(), torch.cat([x, tmp]), rtol=0, atol=0)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16"])
def test_one_lane_mask_mixed_slots(dtype):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), Out: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((256,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                above = T.bind(a[0] > 1.0)
                x = T.alloc_var("float32", init=a[0])
                tmp = T.alloc_local((1,), dtype)
                tmp[0] = T.Cast(dtype, 2)
                if above:
                    for i in T.Parallel(67):
                        x = a[i]
                        tmp[0] = T.Cast(dtype, 7)
                for j in T.Parallel(128):
                    b[j] = x
                    b[j + 128] = T.Cast("float32", tmp[0])
            T.copy(b, Out)

    kernel = tilelang.compile(main, target="pto", out_idx=-1)
    # Both inputs round to 1 in FP16. The comparison and the FP32 slot must
    # retain the original precision even when the predicate has narrow users.
    for value in (1.0001, 0.9999):
        a = torch.arange(128, dtype=torch.float32)
        a[0] = value
        expected = torch.cat([torch.full_like(a, value), torch.full_like(a, 2)])
        if value > 1:
            expected[:67] = a[:67]
            expected[128:195] = 7
        torch.testing.assert_close(kernel(a.npu()).cpu(), expected, rtol=0, atol=0)
