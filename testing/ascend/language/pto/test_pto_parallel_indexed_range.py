"""Offset arithmetic and conversion for direct and rebased accesses."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm
from test_pto_parallel_gather_scatter import assert_vector_axis, binding_values, calls, lower_case
from testing.ascend._ir import nodes


def b16_transposed_index_kernel(force_scatter=False):
    output_shape = (2, 128, 128) if force_scatter else (128, 128)

    @T.prim_func
    def main(A: T.Tensor((256,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor(output_shape, "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float16")
            idx = T.alloc_shared((128,), "uint16")
            y = T.alloc_shared(output_shape, "float16")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(128, 128):
                    if force_scatter:
                        y[0, j, i] = x[idx[i]]
                        y[1, i, j] = x[j]
                    else:
                        y[j, i] = x[idx[i]]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("force_scatter", [False, True])
def test_b16_transposed_index_converts_only_computed_offsets(force_scatter):
    artifact, captured = lower_case(f"b16_transposed_index_{force_scatter}", b16_transposed_index_kernel(force_scatter))
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vcvt")) == int(force_scatter)
    assert ("pto.vmi.vcvt(" in artifact.kernel_source) == force_scatter
    if force_scatter:
        assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
        scatter = calls(converted, "tl.vmi.vscatter")
        assert len(scatter) == 1 and str(scatter[0].args[3].dtype) == "uint16x128"
        coordinates = calls(converted, "tl.vmi.vci")
        assert coordinates and all(str(call.dtype) == "int32x128" for call in coordinates)
        arithmetic = calls(converted, "tl.vmi.vmul") + calls(converted, "tl.vmi.vadd")
        assert arithmetic and all(str(call.dtype) == "int32x128" for call in arithmetic)


def affine_scatter_kernel(dtype, extent, stride, origin, output_size, *, active=None):
    active = extent if active is None else active

    @T.prim_func
    def main(A: T.Tensor((256,), dtype), C: T.Tensor((output_size,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((256,), dtype)
            y = T.alloc_shared((output_size,), dtype)
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    if i < active:
                        y[stride * i + origin] = x[i]
            T.copy(y, C)

    return main


AFFINE_SCATTER_CASES = [
    ("int8", 150, 2, 100, 512),
    ("float32", 150, 2, 100, 512),
    ("float16", 128, 2, 1, 256),
    ("float16", 128, 2, 100, 512),
    ("float16", 128, 2, 66000, 70000),
    ("float16", 150, 2, 1, 512),
    ("float16", 128, 512, 511, 65536),
    ("float16", 128, 512, 512, 65544),
    ("float16", 127, 516, 519, 65536),
    ("float16", 255, 258, 3, 65536),
    ("float16", 128, 2, 0, 70000),
    ("float16", 150, 512, 1, 76800),
]


# Same descending addresses in every case. Only the descriptor capacity
# determines whether a B8/B16 access needs a scalar base.
REVERSE_SCATTER_CASES = [
    ("int8", 150, -2, 300, 65536),
    ("int8", 150, -2, 300, 65537),
    ("float16", 150, -2, 300, 65536),
    ("float16", 150, -2, 300, 65537),
    ("float32", 150, -2, 300, 512),
]


@pytest.mark.pto
@pytest.mark.parametrize("dtype,extent,stride,origin,output_size", REVERSE_SCATTER_CASES)
def test_descending_scatter_base_depends_on_descriptor(dtype, extent, stride, origin, output_size):
    kernel = affine_scatter_kernel(dtype, extent, stride, origin, output_size)
    _, captured = lower_case(f"descending_{dtype}_{output_size}", kernel)
    mod = captured["VectorizeParallelToPTO_after"]
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    base = scatter.args[2]
    if output_size == 65537:
        (chunk,) = nodes(mod, tvm.tirx.For)
        analyzer = tvm.arith.Analyzer()
        # Last active source coordinates are 127 and 149.
        for q, expected in enumerate((46, 2)):
            d = tvm.tirx.stmt_functor.substitute(base, {chunk.loop_var: q})
            assert int(analyzer.simplify(d)) == expected
        assert len(calls(mod, "tl.vmi.vsub")) == 1
    else:
        assert int(base) == 0
    assert str(scatter.args[3].dtype) == ("int32x128" if dtype == "float32" else "uint16x128")


def assert_affine_scatter(converted, *, narrow, has_add=False):
    (scatter,) = calls(converted, "tl.vmi.vscatter")
    assert len(calls(converted, "tl.vmi.vcvt")) == int(narrow)
    bindings = binding_values(converted)
    offset = scatter.args[3]
    ops = ("vadd", "vmul", "vci") if has_add else ("vmul", "vci")
    if narrow:
        ops = ("vcvt", *ops)
    for op in ops:
        call = bindings[offset]
        assert call.op.name == f"tl.vmi.{op}"
        assert str(call.dtype) == ("uint16x128" if op == "vcvt" else "int32x128")
        offset = call.args[0]
    return scatter


@pytest.mark.pto
@pytest.mark.parametrize("dtype,extent,stride,origin,output_size", AFFINE_SCATTER_CASES)
def test_affine_scatter_only_splits_large_narrow_payloads(dtype, extent, stride, origin, output_size, capfd):
    artifact, captured = lower_case(
        f"affine_{dtype}_{extent}_{stride}_{origin}", affine_scatter_kernel(dtype, extent, stride, origin, output_size)
    )
    converted = captured["VectorizeParallelToPTO_after"]
    assert "silent truncation" not in capfd.readouterr().err
    narrow = dtype != "float32"
    split = narrow and output_size > 65536
    scatter = assert_affine_scatter(converted, narrow=narrow, has_add=not split and origin != 0)
    base = scatter.args[2]
    if not split:
        assert int(base) == 0
        if origin:
            (add,) = calls(converted, "tl.vmi.vadd")
            assert int(binding_values(converted)[add.args[1]].args[0]) == origin
    elif extent <= 128:
        assert int(base) == origin
    else:
        (chunk,) = nodes(converted, tvm.tirx.For)
        assert tvm.arith.Analyzer().can_prove_equal(base, chunk.loop_var * (128 * stride) + origin)
    assert ("pto.vmi.vcvt(" in artifact.kernel_source) == narrow
    assert not calls(converted, "tl.vmi.vsel")
    if extent % 128:
        mask = binding_values(converted)[scatter.args[4]]
        assert mask.op.name == "tl.vmi.create_mask" and isinstance(mask.args[0], tvm.tirx.BufferLoad)


@pytest.mark.pto
@pytest.mark.parametrize("dtype,capacity", [("float16", 32784), ("float32", 32784), ("int8", 70000)])
def test_masked_scatter_keeps_full_offset(dtype, capacity, capfd):
    # The caller masks the third lane (offset 65537). For a large B8
    # allocation the compiler cannot establish that bound on its own.
    kernel = affine_scatter_kernel(dtype, 3, 32768, 1, capacity, active=2)
    _, captured = lower_case(f"wide_relative_{dtype}", kernel)
    assert capfd.readouterr().err.count("B8/B16 vscatter on buffer") == int(capacity > 65536)
    narrow = dtype != "float32"
    scatter = assert_affine_scatter(captured["VectorizeParallelToPTO_after"], narrow=narrow, has_add=True)
    assert int(scatter.args[2]) == 0


@T.prim_func
def block_coordinate_b16_scatter(A: T.Tensor((256,), "float16"), C: T.Tensor((2, 512), "float16")):
    with T.Kernel(2) as bx:
        x = T.alloc_shared((256,), "float16")
        y = T.alloc_shared((512,), "float16")
        T.copy(A, x)
        T.copy(C[bx, :], y)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(128):
                y[2 * i + bx] = x[i]
        T.copy(y, C[bx, :])


@pytest.mark.pto
def test_small_b16_scatter_keeps_launch_coordinate_in_offset():
    _, captured = lower_case("block_coordinate_b16_scatter", block_coordinate_b16_scatter)
    converted = captured["VectorizeParallelToPTO_after"]
    scatter = assert_affine_scatter(converted, narrow=True, has_add=True)
    assert int(scatter.args[2]) == 0
    (add,) = calls(converted, "tl.vmi.vadd")
    coordinate = binding_values(converted)[add.args[1]].args[0]
    assert isinstance(coordinate, tvm.tirx.Var) and coordinate.name == "bx"
