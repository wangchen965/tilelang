"""Consumers of scalar and one-lane values across Parallel units."""

import pytest
from tilelang import tvm
from tilelang.ascend import language as T

from testing.ascend._ir import nodes
from testing.ascend.language.pto.test_pto_parallel_gather_scatter import binding_values, lower_case
from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _collect, _lower_capture, _verify_boundary_capture, _vmi_calls

pytestmark = pytest.mark.pto


@pytest.mark.parametrize(
    "use,diagnostic",
    [
        ("bound", "region-level buffer address"),
        ("store_mod", "region-level buffer address"),
        ("offset", "region-level buffer address"),
        ("shape", "region-level buffer address"),
        ("stride", "region-level buffer address"),
        ("unused", None),
        ("min", "serial loop min"),
        ("extent", "serial loop extent"),
        ("inner_min", "T.serial shell lower bound"),
        ("inner_extent", "T.serial shell extent"),
        ("inner_mod", "T.serial shell extent"),
        ("option", "integer conversions do not accept a rounding mode"),
        ("bool_option", "bool-to-numeric Cast.*does not accept conversion options"),
        ("integer", None),
        ("nested_integer", None),
    ],
)
def test_inline_scalar_consumers(use, diagnostic):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32, n: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                if use == "option":
                    for i in T.Parallel(128):
                        y[i] = x[i + T.cast(T.cast(n, T.uint8, round="rp"), T.int32)]
                if use == "bool_option":
                    for i in T.Parallel(128):
                        y[i] = T.cast(T.cast(alpha > 0, T.int32, round="rp"), T.float32)
                if use == "bound":
                    idx = T.bind(T.cast(x[1] * alpha, T.int32))
                    value = T.bind(x[idx])
                    for i in T.Parallel(128):
                        y[i] = x[i] + value
                if use in ("offset", "shape", "stride", "unused", "store_mod", "min", "extent", "integer"):
                    for i in T.Parallel(128):
                        y[i] = x[i]
                if use in ("stride", "unused"):
                    src = T.view(x, shape=(2, 128), strides=(T.cast(alpha, T.int32, round="rp"), 1))
                    if use == "stride":
                        y[0] = src[1, 0]
                    else:
                        y[0] = src[0, 1]
                if use == "offset":
                    src = tvm.tirx.decl_buffer((128,), "float32", data=x.data, elem_offset=T.cast(alpha, T.int32, round="rp"))
                    y[0] = src[0]
                if use == "shape":
                    src = tvm.tirx.decl_buffer((2, T.cast(alpha, T.int32, round="rp")), "float32", data=x.data)
                    y[0] = src[1, 0]
                if use == "store_mod":
                    y[T.cast(x[1] * alpha, T.int32, round="rm") % 4] = x[0]
                if use == "min":
                    for j in T.serial(T.cast(alpha, T.int32, round="rp"), 128):
                        y[j] = x[j]
                if use == "extent":
                    for j in T.serial(T.cast(x[1] * alpha, T.int32, round="rp")):
                        y[j] = x[j]
                if use == "inner_min":
                    for i in T.Parallel(128):
                        for j in T.serial(T.cast(alpha, T.int32, round="rp"), 2):
                            y[i] = x[128 * j + i]
                if use == "inner_extent":
                    for i in T.Parallel(128):
                        for j in T.serial(T.cast(alpha, T.int32, round="rp")):
                            y[i] = x[128 * j + i]
                if use == "inner_mod":
                    for i in T.Parallel(128):
                        for j in T.serial((T.cast(alpha, T.int32, round="rp") % 2) + 1):
                            y[i] = x[128 * j + i]
                if use == "integer":
                    for j in T.serial(n):
                        y[j % 4] = x[j]
                if use == "nested_integer":
                    for i in T.Parallel(128):
                        for k in T.serial(n):
                            for j in T.serial(k + 1):
                                y[i] = x[128 * j + i]
            T.copy(y, Y)

    if diagnostic is None:
        _lower_capture(main)
    else:
        hint = "" if use in ("option", "bool_option") else ".*reload it as a scalar of the same type"
        with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{diagnostic}{hint}"):
            _lower_capture(main)


@pytest.mark.parametrize("use", ["load", "store", "bind", "mod", "lane", "integer"])
def test_parallel_view_stride(use):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), alpha: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if use == "integer":
                        dst = T.view(y, shape=(2, 128), strides=(k * 8, 1))
                        dst[1, i] = x[i]
                    elif use == "load":
                        src = T.view(x, shape=(2, 128), strides=(T.cast(alpha, T.int32, round="rp"), 1))
                        y[i] = src[1, i]
                    else:
                        if use == "bind":
                            stride = T.bind(T.cast(x[0] * alpha, T.int32, round="rp"))
                        elif use == "mod":
                            stride = T.bind(T.cast(x[0] * alpha, T.int32, round="rp") % 2)
                        elif use == "lane":
                            stride = i
                        else:
                            stride = T.cast(alpha, T.int32, round="rp")
                        dst = T.view(y, shape=(2, 128), strides=(stride, 1))
                        dst[1, i] = x[i]
            T.copy(y, Y)

    if use == "integer":
        _lower_capture(main)
    elif use == "lane":
        mod, _ = _lower_capture(main)
        ops = _vmi_calls(mod)
        (scatter,) = ops["tl.vmi.vscatter"]
        (offset,) = _collect(mod, lambda node: isinstance(node, tvm.tirx.Bind) and node.var.same_as(scatter.args[3]))
        (multiply,) = ops["tl.vmi.vmul"]
        assert offset.value.same_as(multiply)
        operands = _collect(mod, lambda node: isinstance(node, tvm.tirx.Bind) and any(node.var.same_as(arg) for arg in multiply.args[:2]))
        assert sorted(bind.value.op.name for bind in operands) == ["tl.vmi.vbrc", "tl.vmi.vci"]
        (doubled,) = [bind.value for bind in operands if bind.value.op.name == "tl.vmi.vbrc"]
        assert int(doubled.args[0]) == 2
    else:
        with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*address.*reload it as a scalar of the same type"):
            _lower_capture(main)


def point_view_store(payload, index_dtype, as_unsigned, origin):
    @T.prim_func
    def main(X: T.Tensor((512,), payload), I: T.Tensor((256,), index_dtype), Y: T.Tensor((512,), payload)):
        with T.Kernel(1):
            x = T.alloc_shared((512,), payload)
            idx = T.alloc_shared((256,), index_dtype)
            y = T.alloc_shared((512,), payload)
            dst = tvm.tirx.decl_buffer((256,), payload, data=y.data, strides=(1,), elem_offset=origin, scope="shared.dyn")
            T.copy(X, x)
            T.copy(I, idx)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(1):
                    offset = T.bind(idx[0])
                    if as_unsigned:
                        offset = T.cast(offset, T.uint8)
                    dst[offset] = x[i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("index_dtype", ["uint8", "int8"])
def test_point_store_uses_saved_byte_index(index_dtype):
    mod, _ = _lower_capture(point_view_store("float16", index_dtype, index_dtype == "int8", 32))
    ops = _vmi_calls(mod)
    (store,) = ops["tl.vmi.vstore"]
    value, ptr, offset = store.args
    start, extent, _ = ptr.args
    assert str(value.dtype) == "float16" and int(extent) == 1
    assert int(start.buffer.elem_offset) == 32 and int(offset) == 0
    assert isinstance(start.indices[0], tvm.tirx.Var) and str(start.indices[0].dtype) == "uint8"
    assert "tl.vmi.vscatter" not in ops


def bound_cast_kernel(rounding):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "int32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.int32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    idx = T.bind(T.cast(x[0] * alpha, T.int32, round=rounding))
                    y[i] = i + idx
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("rounding,mode", [("rp", "C"), ("", "Z"), ("rm", "F")])
def test_point_cast_bound_inside_parallel(rounding, mode):
    tir = tvm.tirx
    with _verify_boundary_capture() as before:
        mod, _ = _lower_capture(bound_cast_kernel(rounding))
    (loop,) = _collect(before["module"], lambda n: isinstance(n, tir.For) and n.kind == tir.ForKind.PARALLEL)
    binds = []
    tir.stmt_functor.post_order_visit(loop.body, lambda n: binds.append(n) if isinstance(n, tir.Bind) else None)
    assert any(isinstance(b.value, tir.Cast) and str(b.value.dtype) == "int32" for b in binds)

    defs = {b.var: b.value for b in _collect(mod, lambda n: isinstance(n, tir.Bind))}
    (add,) = _vmi_calls(mod)["tl.vmi.vadd"]
    broadcast = defs[add.args[1]]
    assert broadcast.op.name == "tl.vmi.vbrc" and str(broadcast.dtype) == "int32x128"
    assert int(broadcast.annotations["group"]) == 1
    cast = defs[defs[broadcast.args[0]]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "int32"
    assert cast.annotations["rounding"].value == mode
    assert defs[cast.args[0]].op.name == "tl.vmi.vmul"


def bound_gather_kernel(rounding):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    # A UB load keeps this Bind from being inlined before Verify.
                    idx = T.bind(T.cast(x[0] * alpha, T.int32, round=rounding))
                    y[i] = x[(i + idx) % 128]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("rounding,mode", [("rp", "C"), ("", "Z"), ("rm", "F")])
def test_bound_gather_rounding(rounding, mode):
    _, stages = lower_case("bound_gather_" + mode, bound_gather_kernel(rounding))
    tir = tvm.tirx
    before = stages["VerifyParallelToPTO_before"]
    (loop,) = [loop for loop in nodes(before, tir.For) if loop.kind == tir.ForKind.PARALLEL]
    assert any(isinstance(b.value, tir.Cast) and str(b.value.dtype) == "int32" for b in nodes(loop.body, tir.Bind))
    mod = stages["VectorizeParallelToPTO_after"]
    bindings = binding_values(mod)
    (gather,) = _vmi_calls(mod)["tl.vmi.vgather"]
    offsets = bindings[gather.args[2]]
    add = bindings[offsets.args[0]]
    broadcast = bindings[add.args[1]]
    assert broadcast.op.name == "tl.vmi.vbrc" and str(broadcast.dtype) == "int32x128"
    cast = bindings[bindings[broadcast.args[0]]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "int32"
    assert cast.annotations["rounding"].value == mode
    assert bindings[cast.args[0]].op.name == "tl.vmi.vmul"


def _opaque_index(k):
    return tvm.tirx.call_extern("int32", "opaque_test", k)


@pytest.mark.parametrize("site,nested", [("load", False), ("store", True), ("extent", False), ("bind", True), ("lazy", True)])
def test_mask_cannot_guard_scalar_effects(site, nested):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), a: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    y[i] = x[i]
                if a > 0.0:  # noqa: SIM102 - test scalar control inside a mask
                    if (k > 0) if nested else True:
                        if site == "load":
                            y[0] = x[_opaque_index(k)]
                        elif site == "store":
                            y[_opaque_index(k)] = a
                        elif site == "extent":
                            for j in T.serial(_opaque_index(k)):
                                y[j] = a
                        elif site == "bind":
                            idx = T.bind(_opaque_index(k))
                            y[idx] = a
                        else:
                            y[T.if_then_else(k > 0, _opaque_index(k), 0)] = a
            T.copy(y, Y)

    position = {"extent": "serial loop extent", "bind": "region expression"}.get(site, "buffer address")
    with pytest.raises(tvm.error.InternalError, match=f"VerifyParallelToPTO.*{position}.*call_extern"):
        _lower_capture(main)


@pytest.mark.parametrize(
    "mode,reason",
    [
        ("bind", None),
        ("div", None),
        ("write", None),
        ("varying", "lane-uniform scalar"),
        ("load", None),
        ("bad_write", "alignment"),
    ],
)
def test_lazy_scalar_offset(mode, reason):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32"), k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                if mode == "bind":
                    offset = T.bind(T.if_then_else(k > 0, 1, 0))
                    for i in T.Parallel(64):
                        y[i] = x[i + offset]
                else:
                    for i in T.Parallel(64):
                        if mode == "write":
                            y[i + T.if_then_else(k > 0, (8 // k) * 8, 0)] = x[i]
                        elif mode == "bad_write":
                            y[i + T.if_then_else(k > 0, 8, 1)] = x[i]
                        elif mode == "div":
                            y[i] = x[i + T.if_then_else(k > 0, 64 // k, 0)]
                        elif mode == "varying":
                            y[i] = x[i + T.if_then_else(i > k, 1, 0)]
                        elif mode == "load":
                            y[i] = x[i + T.if_then_else(k > 0, x[k - 1], 0)]
            T.copy(y, Y)

    if reason:
        stage = "VerifyPTOCodegenLegality" if mode == "bad_write" else "VerifyParallelToPTO"
        with pytest.raises(tvm.error.InternalError, match=f"{stage}.*{reason}"):
            _lower_capture(main)
        return
    mod, _ = _lower_capture(main)
    if mode == "write":
        (store,) = _vmi_calls(mod)["tl.vmi.vstore"]
        assert "if_then_else" in str(store)
        return
    (load,) = _vmi_calls(mod)["tl.vmi.vload"]
    index = load.args[0].args[0].indices[0]
    choice = index.value if isinstance(index, tvm.tirx.Cast) else index
    assert isinstance(choice, tvm.tirx.Call) and choice.op.name == "tirx.if_then_else"
    assert choice.args[0].dtype == "bool" and int(choice.args[2]) == 0
    if mode == "div":
        division = choice.args[1]
        assert isinstance(division, tvm.tirx.FloorDiv) and division.dtype == "int32"
    elif mode == "load":
        scalar_load = choice.args[1]
        assert isinstance(scalar_load, tvm.tirx.BufferLoad)
        assert scalar_load.buffer.same_as(load.args[0].args[0].buffer)
        condition = choice.args[0]
        assert isinstance(condition, tvm.tirx.LT) and int(condition.a) == 0
        assert tvm.arith.Analyzer().can_prove_equal(scalar_load.indices[0] + 1, condition.b)
    else:
        assert int(choice.args[1]) == 1
