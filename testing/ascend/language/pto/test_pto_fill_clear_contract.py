"""Host-only admission checks for direct PTO fill/clear.

These tests invoke the owning native Verify pass before scheduling or device
compilation. The full language pipeline and numerical writes are covered by
test_pto_fill_clear_run.py; nonzero starts and version-prefix boundaries are
covered by test_pto_parallel_vectorize_structure.py.
"""

from __future__ import annotations

import pytest

from tilelang import tvm
from tvm import tirx
from tvm.tirx.script.builder.ir import alloc_buffer
import tilelang.ascend.language as T
from tilelang.ascend import transform
from tilelang.ascend.target import normalize_pto_target


def _verify(func):
    module = tvm.IRModule.from_expr(func.with_attr("target", normalize_pto_target("pto")))
    return transform.VerifyParallelToPTO()(module)


def _region_kernel(shape, extent, strides=None, dtype="float32", scope="shared.dyn", clear=False):
    @T.prim_func
    def main():
        owner = T.alloc_shared((1024,), dtype, scope=scope)
        b = T.StridedTensor(shape, strides, dtype, data=owner.data, scope=scope)
        with T.SimdVF(lanes=128):
            if len(shape) == 1:
                if clear:
                    T.clear(b[0:extent])
                else:
                    T.fill(b[0:extent], 3)
            else:
                if clear:
                    T.clear(b[0 : shape[0], 0:extent])
                else:
                    T.fill(b[0 : shape[0], 0:extent], 3)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("clear", [False, True], ids=["fill", "clear"])
@pytest.mark.parametrize(
    "shape, extent, strides, scope, reason",
    [
        ((256,), 0, (1,), "shared.dyn", "positive compile-time integers"),
        ((3, 256), 128, (258, 1), "shared.dyn", "32-byte aligned"),
        ((3, 4), 4, (4, 1), "shared.dyn", "32-byte aligned"),
        ((3, 128), 128, (256, 2), "shared.dyn", "unit-stride axis"),
        ((128,), 128, (1,), "local.fragment", "only UB"),
    ],
    ids=["empty", "unaligned-row", "unaligned-short-row", "no-contiguous-axis", "fragment"],
)
def test_fill_clear_verify_rejects_unsupported_regions(shape, extent, strides, scope, reason, clear):
    func = _region_kernel(shape, extent, strides, scope=scope, clear=clear)
    with pytest.raises(tvm.error.InternalError) as caught:
        _verify(func)
    message = str(caught.value)
    assert "[VerifyParallelToPTO]" in message
    assert reason in message


@pytest.mark.pto
@pytest.mark.parametrize("clear", [False, True], ids=["fill", "clear"])
@pytest.mark.parametrize("scope", ["shared", "shared.dyn"])
def test_fill_clear_verify_accepts_aligned_origin_zero_neighbor(clear, scope):
    func = _region_kernel((3, 256), 128, (256, 1), scope=scope, clear=clear)
    result = _verify(func)
    expected = tvm.IRModule.from_expr(func.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(result, expected)


@pytest.mark.pto
@pytest.mark.parametrize("clear", [False, True], ids=["fill", "clear"])
@pytest.mark.parametrize(
    "shape, extent, strides",
    [
        ((256,), 1, (1,)),
        ((256,), 64, (1,)),
        ((256,), 130, (1,)),
        ((3, 64), 64, (64, 1)),
        ((3, 256), 130, (256, 1)),
        ((100, 3), 3, (1, 104)),
    ],
    ids=["single-element", "short-vector", "1d-tail", "2d-short-rows", "2d-tail", "transposed-short-columns"],
)
def test_fill_clear_verify_accepts_tail_regions(shape, extent, strides, clear):
    # A run that is not a multiple of the SimdVF lanes leaves a tail. Verify
    # keeps the source IR untouched; Vectorize stores that tail with a mask.
    func = _region_kernel(shape, extent, strides, clear=clear)
    result = _verify(func)
    expected = tvm.IRModule.from_expr(func.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(result, expected)


@pytest.mark.pto
def test_fill_verify_rejects_runtime_region_extent():
    @T.prim_func
    def main(length: T.int32):
        b = T.alloc_shared((256,), "float32")
        with T.SimdVF(lanes=128):
            T.fill(b[0:length], T.float32(1))

    with pytest.raises(tvm.error.InternalError, match="positive compile-time integers"):
        _verify(main)


@pytest.mark.pto
def test_fill_verify_accepts_runtime_float_expression():
    @T.prim_func
    def main(value: T.float32):
        b = T.alloc_shared((128,), "float32")
        with T.SimdVF(lanes=128):
            T.fill(b, value + T.float32(1))

    expected = tvm.IRModule.from_expr(main.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(_verify(main), expected)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["local", "var", "int64"])
def test_fill_verify_scalar_view_metadata(kind):
    @T.prim_func
    def main(k: T.int32):
        x = T.alloc_shared((256,), "float32")
        y = T.alloc_shared((256,), "float32")
        if kind == "local":
            slot = T.alloc_local((1,), "int32")
            slot[0] = k
            view = tirx.decl_buffer((128,), x.dtype, data=x.data, elem_offset=slot[0], scope=x.scope())
        elif kind == "var":
            offset = T.alloc_var("int32", init=k)
            view = tirx.decl_buffer((128,), y.dtype, data=y.data, elem_offset=offset, scope=y.scope())
        else:
            stride = T.alloc_shared((1,), "int64")
            stride[0] = T.Cast("int64", k)
            view = tirx.decl_buffer((2, 128), x.dtype, data=x.data, strides=(T.Cast("int32", stride[0]), 1), scope=x.scope())
        with T.SimdVF(lanes=128):
            T.fill(y, T.float32(1))
            if kind == "var":
                view[0] = x[0]
            elif kind == "local":
                y[0] = view[0]
            else:
                y[0] = view[1, 0]

    expected = tvm.IRModule.from_expr(main.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(_verify(main), expected)


@pytest.mark.pto
def test_fill_verify_metadata_does_not_relax_ordinary_access():
    @T.prim_func
    def main():
        y = T.alloc_shared((256,), "float32")
        slot = T.alloc_local((1,), "int32")
        slot[0] = 1
        index = T.alloc_var("int32", init=2)
        with T.SimdVF(lanes=128):
            T.fill(y, T.float32(1))
            # Both loads belong to the address, but the next statement uses an ordinary index.
            view = tirx.decl_buffer((128,), y.dtype, data=y.data, elem_offset=index + slot[0], scope=y.scope())
            view[0] = T.float32(2)
            y[index] = T.float32(3)

    with pytest.raises(tvm.error.InternalError, match="buffer `index`.*only UB"):
        _verify(main)


@pytest.mark.pto
@pytest.mark.parametrize("store", [False, True])
def test_fill_verify_volatile_view_metadata_outside_parallel(store):
    @T.prim_func
    def main():
        y = T.alloc_shared((256,), "float32")
        offset = alloc_buffer((1,), "int32", scope="shared.dyn", annotations={"tirx.volatile": 1})
        with T.SimdVF(lanes=128):
            T.fill(y, T.float32(1))
            view = tirx.decl_buffer((128,), y.dtype, data=y.data, elem_offset=offset[0], scope=y.scope())
            if store:
                view[0] = T.float32(2)
            else:
                y[0] = view[0]

    with pytest.raises(tvm.error.InternalError, match=r"buffer `offset`.*tirx\.volatile"):
        _verify(main)


@pytest.mark.pto
@pytest.mark.parametrize("intermediate", ["float16", "bfloat16"])
def test_fill_verify_accepts_bound_ub_cast(intermediate):
    @T.prim_func
    def main():
        source = T.alloc_shared((1,), "float32")
        b = T.alloc_shared((128,), "float32")
        with T.SimdVF(lanes=128):
            snapshot = T.bind(T.Cast("float32", T.Cast(intermediate, source[0])))
            T.clear(b)
            T.fill(b, snapshot)

    expected = tvm.IRModule.from_expr(main.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(_verify(main), expected)


@pytest.mark.pto
def test_fill_verify_accepts_bound_scalar_parameter_cast():
    @T.prim_func
    def main(value: T.float32):
        b = T.alloc_shared((128,), "float16")
        with T.SimdVF(lanes=128):
            snapshot = T.bind(T.Cast("float16", value))
            T.fill(b, snapshot)

    expected = tvm.IRModule.from_expr(main.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(_verify(main), expected)


@pytest.mark.pto
@pytest.mark.parametrize("launch_form", ["thread-binding", "thread-extent"])
@pytest.mark.parametrize("reverse", [False, True], ids=["block-index", "reversed-block-index"])
@pytest.mark.parametrize("offset", [0, -1, 2], ids=["in-bounds", "below-bound", "above-bound"])
def test_fill_verify_uses_launch_extent_for_scalar_indices(reverse, offset, launch_form):
    @T.prim_func
    def main(A: T.Tensor((2,), "float32"), B: T.Tensor((2, 128), "float32")):
        with T.Kernel(2) as bx:
            values = T.alloc_shared((2,), "float32")
            b = T.alloc_shared((128,), "float32")
            T.copy(A, values)
            with T.SimdVF(lanes=128):
                if reverse:
                    T.fill(b, values[1 - bx + offset])
                else:
                    T.fill(b, values[bx + offset])
            T.copy(b, B[bx, :])

    func = main
    if launch_form == "thread-extent":

        def rewrite(stmt):
            if isinstance(stmt, tirx.For) and stmt.kind == tirx.ForKind.THREAD_BINDING:
                binding = tirx.IterVar(
                    tvm.ir.Range.from_min_extent(stmt.min, stmt.extent),
                    stmt.loop_var,
                    tirx.IterVar.ThreadIndex,
                    stmt.thread_binding.thread_tag,
                )
                return tirx.AttrStmt(binding, "thread_extent", stmt.extent, stmt.body)
            return None

        func = main.with_body(tirx.stmt_functor.ir_transform(main.body, None, rewrite, ["tirx.For"]))
    if offset == 0:
        expected = tvm.IRModule.from_expr(func.with_attr("target", normalize_pto_target("pto")))
        tvm.ir.assert_structural_equal(_verify(func), expected)
    else:
        with pytest.raises(tvm.error.InternalError, match="scalar fill-value indices must be pure and provably in bounds"):
            _verify(func)


@pytest.mark.pto
@pytest.mark.parametrize("first_extent", [1, 4])
def test_fill_verify_restores_sibling_launch_bounds(first_extent):
    bx = tirx.Var("bx", "int32")
    values = tirx.decl_buffer((2,), "float32", "values", scope="shared.dyn")
    destination = tirx.decl_buffer((128,), "float32", "b", scope="shared.dyn")
    from testing.ascend._ir import region

    call = tirx.Call("handle", tvm.ir.Op.get("tl.tileop.fill"), [region(destination, 2), tirx.BufferLoad(values, [bx])])
    block = tirx.SBlock([], [], [], "SIMD_VF", tirx.Evaluate(call), annotations={"tl.simdvf_lanes": tirx.IntImm("int64", 128)})
    # Both launch attrs reuse the same binding identity. Their actual extents
    # control the proof; a stale first range must not constrain the sibling.
    binding = tirx.IterVar(tvm.ir.Range.from_min_extent(0, 1), bx, tirx.IterVar.ThreadIndex, "blockIdx.x")
    body = tirx.SeqStmt(
        [
            tirx.DeclBuffer(values),
            tirx.DeclBuffer(destination),
            tirx.AttrStmt(binding, "thread_extent", first_extent, tirx.Evaluate(0)),
            tirx.AttrStmt(binding, "thread_extent", 2, block),
        ]
    )
    func = tirx.PrimFunc([values.data, destination.data], body)
    expected = tvm.IRModule.from_expr(func.with_attr("target", normalize_pto_target("pto")))
    tvm.ir.assert_structural_equal(_verify(func), expected)


@pytest.mark.pto
@pytest.mark.parametrize("operation", ["T.Parallel", "direct reduce"])
def test_fill_with_handwritten_vmi_still_rejects_automatic_conversion(operation):
    @T.prim_func
    def main():
        a = T.alloc_shared((64,), "float32")
        b = T.alloc_shared((64,), "float32")
        result = T.alloc_shared((1,), "float32")
        with T.SimdVF(lanes=64):
            T.clear(a)
            mask = T.vmi.create_mask(64, size=64)
            value = T.vmi.vload(a[0], size=64)
            T.vmi.vstore(value, b[0], mask)
            if operation == "T.Parallel":
                for i in T.Parallel(64):
                    a[i] = b[i]
            else:
                T.reduce_sum(b, result, dim=0)

    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*hand-written.*{operation}"):
        _verify(main)


@pytest.mark.pto
@pytest.mark.parametrize("wrapper", ["if", "parallel"])
def test_fill_verify_rejects_nonuniform_statement_position(wrapper):
    @T.prim_func
    def main(condition: T.int32):
        b = T.alloc_shared((128,), "float32")
        with T.SimdVF(lanes=128):
            if wrapper == "if":
                if condition != 0:
                    T.fill(b, T.float32(1))
            else:
                for _i in T.Parallel(1):
                    T.fill(b, T.float32(1))

    with pytest.raises(tvm.error.InternalError, match="require a region-level statement"):
        _verify(main)


@pytest.mark.pto
@pytest.mark.parametrize("dtype", ["float64", "int64"])
def test_fill_verify_rejects_unsupported_storage_dtype(dtype):
    func = _region_kernel((128,), 128, (1,), dtype=dtype)
    with pytest.raises(tvm.error.InternalError, match="element dtype"):
        _verify(func)
