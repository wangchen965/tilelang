"""Verify complete indexed offsets using the expression lowering contract."""

import pytest

from test_pto_parallel_gather_scatter import (
    ascend_transform,
    assert_vector_axis,
    binding_values,
    calls,
    indexed_kernel,
    lower_case,
    tvm,
)
from test_pto_parallel_indexed_control_flow import replace_unit_body, vectorize_body, verify_body
from tilelang.ascend.target import normalize_pto_target
import tilelang.ascend.language as T


def integer_offset_kernel(kind, dtype="int32"):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((128,), dtype)
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128,), dtype)
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if kind == "clamp":
                        y[i] = a[T.min(T.max(idx[i], 0), 127)]
                    elif kind == "bound_min":
                        j = T.bind(T.min(idx[i], 127))
                        y[i] = a[j]
                    elif kind == "scatter":
                        y[T.min(idx[i], 127)] = a[i]
                    elif kind == "bound_compare":
                        p = T.bind(idx[i] > 0)
                        y[i] = a[T.cast(p, "int32")]
                    else:
                        y[i] = a[T.cast(idx[i] > 0, "int32")]
            T.copy(y, C)

    return main


@pytest.mark.pto
def test_clamped_gather_offset_converts_after_clamping():
    _, captured = lower_case("clamped_gather", integer_offset_kernel("clamp", "float16"))
    mod = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(mod, "tl.vmi.vgather")
    bindings = binding_values(mod)
    cast = bindings[gather.args[2]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "uint16x128"
    minimum = bindings[cast.args[0]]
    assert minimum.op.name == "tl.vmi.vmins" and bindings[minimum.args[0]].op.name == "tl.vmi.vmaxs"


def lazy_offset_kernel(mode="division"):
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32"), k: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if mode == "division":
                        y[i] = a[T.if_then_else(k > 0, 128 // k, 0) + idx[i]]
                    elif mode == "constant":
                        y[i] = a[T.if_then_else(k > 0, 128, 0) + idx[i]]
                    elif mode == "saved":
                        j = T.bind(T.if_then_else(k > 0, idx[i], 0))
                        y[i] = a[j]
                    else:
                        y[i] = a[T.if_then_else(k > 0, i, 0) + idx[i]]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["division", "constant"])
def test_lazy_gather_offset_preserves_scalar_branch(mode):
    _, captured = lower_case(f"lazy_gather_{mode}", lazy_offset_kernel(mode))
    mod = captured["VectorizeParallelToPTO_after"]
    (choice,) = calls(mod, "tirx.if_then_else")
    assert str(choice.dtype) == "int32" and int(choice.args[2]) == 0
    if mode == "division":
        assert isinstance(choice.args[1], tvm.tirx.FloorDiv)
    assert len(calls(mod, "tl.vmi.vgather")) == 1


@pytest.mark.pto
def test_lazy_gather_offset_still_requires_scalar_arms():
    with pytest.raises(tvm.error.InternalError, match="lane-uniform scalar if_then_else offset"):
        lower_case("lazy_gather_varying", lazy_offset_kernel("varying"))


@pytest.mark.pto
def test_saved_lazy_gather_offset_requires_scalar_arms():
    with pytest.raises(tvm.error.InternalError, match="indexed if_then_else requires a scalar condition and arms"):
        lower_case("lazy_gather_saved", lazy_offset_kernel("saved"))


def local_float_offset_kernel(storage, bind_cast, dtype="float32", *, direct=False):
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), I: T.Tensor((128,), dtype), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "int32")
            idx = T.alloc_shared((128,), dtype)
            y = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if storage == "var":
                        p = T.alloc_var(dtype)
                        p = idx[i]
                        value = T.meta_var(p)
                    else:
                        slot = T.alloc_local((1,), dtype)
                        slot[0] = idx[i]
                        value = T.meta_var(slot[0])
                    if direct or dtype == "float32":
                        offset = T.meta_var(T.cast(value, "int32"))
                    else:
                        offset = T.meta_var(T.cast(T.cast(value, "float32"), "int32"))
                    if bind_cast:
                        j = T.bind(offset)
                        y[i] = a[j]
                    else:
                        y[i] = a[offset]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("storage,dtype", [("var", "float32"), ("var", "float16"), ("local", "bfloat16"), ("local", "float8_e4m3fn")])
def test_local_float_offset_cast_consumes_lane_private_value(storage, dtype):
    _, captured = lower_case(f"local_float_offset_{storage}_{dtype}", local_float_offset_kernel(storage, False, dtype))
    mod = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(mod, "tl.vmi.vgather")
    bindings = binding_values(mod)
    cast = bindings[gather.args[2]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "int32x128"
    if dtype != "float32":
        cast = bindings[cast.args[0]]
        assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "float32x128"
    assert isinstance(cast.args[0], tvm.tirx.BufferLoad) and str(cast.args[0].dtype) == f"{dtype}x128"


@pytest.mark.pto
def test_local_float_offset_rejects_unsupported_direct_cast():
    with pytest.raises(tvm.error.InternalError, match="float16 -> int32.*unsupported"):
        lower_case("local_float_offset_direct", local_float_offset_kernel("var", False, "float16", direct=True))


def saved_mask_offset_kernel(kind):
    dtype = "float16" if kind == "narrow" else "float32"

    @T.prim_func
    def main(A: T.Tensor((256,), dtype), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((256,), dtype)
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((256,), dtype)
            T.copy(A, a)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    p = T.bind(idx[0] > i // 128)
                    if kind == "gather":
                        y[i] = a[T.Select(p, 3, 4)]
                    elif kind == "narrow":
                        y[i] = a[T.cast(idx[T.Select(p, 3, 4)], "int16", sat=False) & T.int16(127)]
                    else:
                        if i % 128 == 7:
                            y[T.Select(p, 3, 4)] = a[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["scatter", "gather"])
def test_chunk_uniform_saved_mask_keeps_its_register(kind):
    _, captured = lower_case(f"saved_mask_{kind}", saved_mask_offset_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    (select,) = calls(mod, "tl.vmi.vsel")
    assert str(select.args[0].dtype) == "boolx128"
    (access,) = calls(mod, "tl.vmi.vgather" if kind == "gather" else "tl.vmi.vscatter")
    assert binding_values(mod)[access.args[-2]].same_as(select)


@pytest.mark.pto
def test_chunk_uniform_mask_gather_keeps_explicit_vector_cast():
    _, captured = lower_case("saved_mask_narrow", saved_mask_offset_kernel("narrow"))
    mod = captured["VectorizeParallelToPTO_after"]
    inner, outer = calls(mod, "tl.vmi.vgather")
    bindings = binding_values(mod)
    mask = bindings[outer.args[2]]
    assert mask.op.name == "tl.vmi.vand"
    cast = bindings[mask.args[0]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "int16x128"
    assert bindings[cast.args[0]].same_as(inner)


def scalar_select_coordinate_cast_kernel(extent=256):
    @T.prim_func
    def main(A: T.Tensor((512,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((512,), "float32")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    y[i] = x[T.Cast("uint32", idx[i] + T.Select(idx[0] > 0, 0, 1))]
            T.copy(y, C)

    return main


@pytest.fixture(scope="module")
def source_module():
    _, captured = lower_case("indexed_offset_expression_base", indexed_kernel())
    return captured["VerifyParallelToPTO_before"]


@pytest.mark.pto
def test_saved_offset_using_chunk_uniform_mask(source_module):
    def make_body(i, payload, index, output):
        predicate = tvm.tirx.Var("p", "bool")
        offset = tvm.tirx.Var("offset", "int32")
        return tvm.tirx.SeqStmt(
            [
                tvm.tirx.Bind(predicate, index[0] > i // 128),
                tvm.tirx.Bind(offset, tvm.tirx.Select(predicate, 3, 4)),
                tvm.tirx.IfThenElse(i % 128 == 7, tvm.tirx.BufferStore(output, payload[i], [offset]), None),
            ]
        )

    mod = vectorize_body(source_module, make_body)
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    values = binding_values(mod)
    assert values[values[scatter.args[-2]]].op.name == "tl.vmi.vsel"


@pytest.mark.pto
def test_cast_input_may_include_a_scalar_select_coordinate(source_module):
    def make_body(i, payload, index, output):
        scalar = tvm.tirx.Select(index[0] > 0, 0, 1)
        offset = tvm.tirx.Cast("uint32", index[i] + scalar)
        return tvm.tirx.BufferStore(output, payload[offset], [i])

    mod = replace_unit_body(source_module, make_body)
    with normalize_pto_target("pto"):
        verified = ascend_transform.VerifyParallelToPTO()(mod)
        assert tvm.ir.structural_equal(mod, verified), "verification must not rewrite scalar coordinates or source casts"
        converted = ascend_transform.VectorizeParallelToPTO()(verified)
    assert len(calls(converted, "tl.vmi.vgather")) == 1
    assert len(calls(converted, "tl.vmi.vload")) >= 1
    assert len(calls(converted, "tl.vmi.vinterpret_cast")) == 1, "the explicit same-width source Cast must survive"


@pytest.mark.pto
def test_complete_offset_checks_references_introduced_by_view_metadata(source_module):
    def make_body(i, payload, index, output):
        ghost = tvm.tirx.Var("undefined_view_origin", "int32")
        view = tvm.tirx.decl_buffer(payload.shape, payload.dtype, data=payload.data, elem_offset=ghost, scope=payload.scope())
        return tvm.tirx.BufferStore(output, view[index[i]], [i])

    mod = replace_unit_body(source_module, make_body)
    with normalize_pto_target("pto"), pytest.raises(Exception, match="undefined_view_origin.*never defined"):
        ascend_transform.VerifyParallelToPTO()(mod)


@pytest.mark.pto
def test_uniform_store_checks_operations_introduced_by_view_metadata(source_module):
    def make_body(i, payload, index, output):
        origin = tvm.tirx.call_extern("int32", "opaque_origin")
        view = tvm.tirx.decl_buffer(output.shape, output.dtype, data=output.data, elem_offset=origin, scope=output.scope())
        return tvm.tirx.BufferStore(view, payload[i], [0])

    mod = replace_unit_body(source_module, make_body)
    with normalize_pto_target("pto"), pytest.raises(Exception, match="complete indexed offset.*unsupported call"):
        ascend_transform.VerifyParallelToPTO()(mod)


@pytest.mark.pto
def test_predicated_metadata_index_read_is_rejected(source_module):
    def make_body(i, payload, index, output):
        origin = tvm.tirx.BufferLoad(index, [i], predicate=i < 150)
        view = tvm.tirx.decl_buffer(payload.shape, payload.dtype, data=payload.data, elem_offset=origin, scope=payload.scope())
        return tvm.tirx.BufferStore(output, view[index[i]], [i])

    mod = replace_unit_body(source_module, make_body)
    with normalize_pto_target("pto"), pytest.raises(Exception, match="non-trivial access predicate"):
        ascend_transform.VerifyParallelToPTO()(mod)


@pytest.mark.pto
def test_view_origin_select_masks_only_the_gather_arm(source_module):
    def make_body(i, payload, index, output):
        origin = tvm.tirx.Select(index[0] > 0, index[index[i]], index[i])
        view = tvm.tirx.decl_buffer(payload.shape, payload.dtype, data=payload.data, elem_offset=origin, scope=payload.scope())
        return tvm.tirx.Evaluate(view[index[i]])

    mod = vectorize_body(source_module, make_body)
    inner, outer = calls(mod, "tl.vmi.vgather")
    (select,) = calls(mod, "tl.vmi.vsel")
    values = binding_values(mod)
    branch = values[inner.args[-1]]
    assert branch.op.name == "tl.vmi.vand" and branch.args[0].same_as(outer.args[-1])
    assert branch.args[1].same_as(select.args[0]) and values[select.args[1]].same_as(inner)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["continuous", "gather", "scatter", "stride", "unused_stride"])
def test_volatile_load_in_view_metadata(source_module, kind):
    offset = tvm.tirx.decl_buffer((1,), "int32", name="offset", scope="shared.dyn")

    def make_body(i, payload, index, output):
        if kind in ("stride", "unused_stride"):
            view = tvm.tirx.decl_buffer((2, 256), payload.dtype, data=payload.data, strides=(offset[0], 1), scope=payload.scope())
            row = 0 if kind == "unused_stride" else 1
            return tvm.tirx.BufferStore(output, view[row, i], [i])
        base = output if kind == "scatter" else payload
        view = tvm.tirx.decl_buffer(base.shape, base.dtype, data=base.data, elem_offset=offset[0], scope=base.scope())
        if kind == "scatter":
            return tvm.tirx.BufferStore(view, payload[i], [index[i]])
        return tvm.tirx.BufferStore(output, view[index[i] if kind == "gather" else i], [i])

    func = replace_unit_body(source_module, make_body)["main"]
    alloc = tvm.tirx.AllocBuffer(offset, annotations={"tirx.volatile": 1})
    mod = tvm.IRModule({"main": func.with_body(tvm.tirx.SeqStmt([alloc, func.body]))})
    with normalize_pto_target("pto"):
        if kind == "unused_stride":
            ascend_transform.VerifyParallelToPTO()(mod)
        else:
            with pytest.raises(tvm.error.InternalError, match=r"buffer `offset`.*tirx\.volatile"):
                ascend_transform.VerifyParallelToPTO()(mod)


@T.prim_func
def nested_gather_kernel(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                y[i] = x[idx[idx[idx[idx[idx[idx[idx[idx[idx[idx[idx[idx[idx[idx[i]]]]]]]]]]]]]]]
        T.copy(y, C)


@pytest.mark.pto
def test_nested_gather_offsets_preserve_each_read_once():
    _, captured = lower_case("nested_gather_full_pipeline", nested_gather_kernel)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vload")) == 1
    assert len(calls(converted, "tl.vmi.vgather")) == 14


@pytest.mark.pto
def test_bound_external_view_origin_survives_output_reference_check(source_module):
    base = tvm.tirx.Var("external_view_origin", "int32")

    def make_body(i, payload, index, output):
        view = tvm.tirx.decl_buffer(payload.shape, payload.dtype, data=payload.data, elem_offset=base, scope=payload.scope())
        return tvm.tirx.BufferStore(output, view[index[i]], [i])

    mod = replace_unit_body(source_module, make_body)
    functions = {}
    for name, func in mod.functions.items():
        functions[name] = tvm.tirx.PrimFunc([*func.params, base], func.body, func.ret_type, func.buffer_map, func.attrs)
    mod = tvm.IRModule(functions)
    with normalize_pto_target("pto"):
        verified = ascend_transform.VerifyParallelToPTO()(mod)
        converted = ascend_transform.VectorizeParallelToPTO()(verified)
    assert len(calls(converted, "tl.vmi.vgather")) == 1


@T.prim_func
def nested_b16_rebased_gather_kernel(A: T.Tensor((70000,), "uint16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((128,), "uint16")):
    with T.Kernel(1):
        raw = T.alloc_shared((70000,), "uint16")
        view = tvm.tirx.decl_buffer((256,), "uint16", data=raw.data, elem_offset=66000, scope="shared.dyn")
        idx = T.alloc_shared((128,), "uint16")
        y = T.alloc_shared((128,), "uint16")
        T.copy(A, raw)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(128):
                y[i] = view[view[view[view[view[view[view[view[view[view[view[view[view[view[idx[i]]]]]]]]]]]]]]]
        T.copy(y, C)


@pytest.mark.pto
def test_nested_b16_gathers_verify_metadata_without_rewalking_source_indices():
    _, captured = lower_case("nested_b16_rebased_gather", nested_b16_rebased_gather_kernel)
    converted = captured["VectorizeParallelToPTO_after"]
    gathered = calls(converted, "tl.vmi.vgather")
    assert len(gathered) == 14
    assert all(int(call.args[1]) == 66000 for call in gathered)
    assert len(calls(converted, "tl.vmi.vload")) == 1


def varying_floor_offset_kernel(kind, divisor):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    if kind == "gather_floordiv":
                        y[i] = x[i // divisor]
                    elif kind == "gather_floormod":
                        y[i] = x[idx[i] + i % divisor]
                    elif kind == "gather_chunk_floordiv":
                        view = T.view(x, shape=(2, 128), strides=(128, 1))
                        y[i] = view[i // divisor, idx[i]]
                    elif kind == "scatter_floordiv":
                        y[idx[i] // divisor] = x[i]
                    else:
                        assert kind == "stride_floormod"
                        view = T.view(x, shape=(2, 128), strides=(i % divisor, 1))
                        y[i] = view[1, 0]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind,divisor,access",
    [
        ("gather_floordiv", 2, "gather"),
        ("gather_floordiv", 3, "gather"),
        ("gather_floormod", 3, "gather"),
        ("gather_chunk_floordiv", 128, "gather"),
        ("scatter_floordiv", 3, "scatter"),
        ("stride_floormod", 3, "gather"),
    ],
)
def test_varying_floor_offsets_are_vectorized(kind, divisor, access):
    _, captured = lower_case(f"varying_floor_{kind}_{divisor}", varying_floor_offset_kernel(kind, divisor))
    assert len(calls(captured["VectorizeParallelToPTO_after"], f"tl.vmi.v{access}")) == 1


def scalar_floor_coordinate_kernel(kind):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((4, 256), "float32")):
        with T.Kernel(4) as bx:
            x = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C[bx, :], y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if kind == "gather":
                        y[i] = x[idx[i] + bx % 2]
                    else:
                        y[idx[i] + bx // 2] = x[i]
            T.copy(y, C[bx, :])

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_scalar_floor_coordinates_stay_scalar_in_indexed_offsets(kind):
    # `bx % 2` / `bx // 2` do not depend on the lane, so they are preserved as
    # scalar coordinates and enter the instruction once as a broadcast —
    # the same treatment compiler-generated buffer-version coordinates
    # receive. Simplification may rewrite the operator (e.g. to a bitwise
    # form), so the contract checked here is the scalar dtype of the single
    # broadcast, not the surviving node type.
    _, captured = lower_case(f"scalar_floor_{kind}", scalar_floor_coordinate_kernel(kind))
    converted = captured["VectorizeParallelToPTO_after"]
    operation = "tl.vmi.vgather" if kind == "gather" else "tl.vmi.vscatter"
    assert len(calls(converted, operation)) == 1
    assert not calls(converted, "tl.vmi.vcvt")
    broadcasts = calls(converted, "tl.vmi.vbrc")
    assert len(broadcasts) == 1, "the scalar floor coordinate is broadcast once"
    assert str(broadcasts[0].args[0].dtype) == "int32", "the floor coordinate stays a scalar"


@T.prim_func
def chunk_division_offset(A: T.Tensor((512,), "int32"), I: T.Tensor((256,), "int32"), C: T.Tensor((4, 256), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((512,), "int32")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((4, 256), "int32")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = x[idx[j] + T.truncdiv(j, 128)]
        T.copy(y, C)


@pytest.mark.pto
def test_candidate_rejects_integer_division_with_a_vector_operand():
    _, captured = lower_case("chunk_division_offset", chunk_division_offset)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vscatter")) == 1
    assert not calls(converted, "tl.vmi.vgather")
    assert not calls(converted, "tl.vmi.vdiv")


def chunk_float_offset_kernel(kind):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, a)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    if kind == "saved":
                        f = T.bind(a[0] + T.cast(i // 128, "float32"))
                        offset = T.bind(T.Select(f > 0.0, idx[1], 4))
                    elif kind == "compare":
                        offset = T.bind(T.Select(a[0] > T.cast(i // 128, "float32"), 3, 4))
                    else:
                        offset = T.bind(T.cast(a[0] + T.cast(i // 128, "float32"), "int32"))
                    if i % 128 == 7:
                        y[offset] = a[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["saved", "compare", "cast"])
def test_chunk_float_offset_preserves_vmi_operands(kind):
    _, captured = lower_case(f"chunk_float_offset_{kind}", chunk_float_offset_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    values = binding_values(mod)
    offset = values[scatter.args[-2]]
    if isinstance(offset, tvm.tirx.Var):
        offset = values[offset]
    assert offset.op.name == ("tl.vmi.vcvt" if kind == "cast" else "tl.vmi.vsel")
    assert offset.dtype.lanes == 128


def chunk_uniform_gather_kernel(kind):
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    if kind == "cast":
                        k = T.bind(T.cast(a[0] + T.cast(i // 128, "float32"), "int16", round="rp"))
                        y[i] = a[T.Select(idx[0] > 0, k, T.int16(4))]
                    elif kind == "compare":
                        k = T.bind(T.Select(a[0] > T.cast(i // 128, "float32"), 3, 4))
                        y[i] = a[k]
                    elif kind == "bound_compare":
                        q = T.bind(idx[0] + i // 128)
                        k = T.bind(T.Select(a[0] > T.cast(q, "float32"), 3, 4))
                        y[i] = a[k]
                    elif kind == "mixed_compare":
                        q = T.bind(idx[0] + i // 128)
                        threshold = T.bind(T.cast(q, "float32") + a[1])
                        k = T.bind(T.Select(a[0] > threshold, q, 4))
                        y[i] = a[k]
                    elif kind == "inline":
                        y[i] = a[T.Select(a[0] > T.cast(i // 128, "float32"), 3, 4)]
                    elif kind == "integer_chain":
                        q = T.bind(idx[0] + i // 128)
                        k = T.bind(q + idx[1])
                        y[i] = a[k]
                    else:
                        k = T.bind(idx[0] + i // 128)
                        y[i] = a[k]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["cast", "compare", "bound_compare", "mixed_compare", "inline", "integer", "integer_chain"])
def test_chunk_uniform_gather_uses_offset_width(kind):
    _, captured = lower_case(f"chunk_uniform_gather_{kind}", chunk_uniform_gather_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    # Pure integer Bind chains can use lane zero. An integer feeding a
    # floating comparison must preserve the width of the original expression.
    if kind in ("integer", "integer_chain"):
        assert not calls(mod, "tl.vmi.vgather")
        (broadcast,) = calls(mod, "tl.vmi.vbrc")
        assert isinstance(binding_values(mod)[broadcast.args[0]], tvm.tirx.BufferLoad)
        return
    (gather,) = calls(mod, "tl.vmi.vgather")
    bindings = binding_values(mod)
    offset = bindings[gather.args[-2]]
    if isinstance(offset, tvm.tirx.Var):
        offset = bindings[offset]
    assert offset.op.name == "tl.vmi.vsel" and offset.dtype.lanes == 128
    if kind == "cast":
        (cast,) = [op for op in calls(mod, "tl.vmi.vcvt") if str(op.dtype) == "int16x128"]
        assert cast.annotations["rounding"].value == "C"
    elif kind in ("bound_compare", "mixed_compare"):
        (cast,) = calls(mod, "tl.vmi.vcvt")
        assert str(cast.args[0].dtype) == "int32x128"
        if kind == "mixed_compare":
            assert offset.args[1].same_as(cast.args[0])


@pytest.mark.pto
def test_scalar_truncmod_as_complete_scatter_offset(source_module):
    def make_body(i, payload, index, output):
        offset = tvm.tirx.Mod(index[0], 8)
        return tvm.tirx.IfThenElse(i == 7, tvm.tirx.BufferStore(output, payload[i], [offset]), None)

    mod = vectorize_body(source_module, make_body)
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    broadcast = binding_values(mod)[scatter.args[-2]]
    assert broadcast.op.name == "tl.vmi.vbrc"
    assert isinstance(broadcast.args[0], tvm.tirx.Mod)
    assert broadcast.args[0].dtype == "int32"


@pytest.mark.pto
@pytest.mark.parametrize("use", ["value", "bind", "offset", "mixed", "varying"])
def test_truncmod_is_rejected_in_parallel_computation(source_module, use):
    def make_body(i, payload, index, output):
        if use == "varying":
            return tvm.tirx.BufferStore(output, payload[tvm.tirx.Mod(index[i], 8)], [i])
        remainder = tvm.tirx.Mod(index[0], 8)
        if use == "value":
            return tvm.tirx.Evaluate(remainder)
        if use == "mixed":
            return tvm.tirx.BufferStore(output, payload[index[i] + remainder], [i])
        offset = tvm.tirx.Select(i < 8, remainder, 4)
        if use == "bind":
            saved = tvm.tirx.Var("saved", "int32")
            return tvm.tirx.SeqStmt([tvm.tirx.Bind(saved, offset), tvm.tirx.BufferStore(output, payload[saved], [i])])
        return tvm.tirx.BufferStore(output, payload[offset], [i])

    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*unsupported .*Mod"):
        verify_body(source_module, make_body)
