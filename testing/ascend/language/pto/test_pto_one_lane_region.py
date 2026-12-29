"""One-element register values and control flow across automatic Parallel loops."""

import pytest
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target

from testing.ascend.language.pto.test_pto_one_lane_masks import lower_ops
from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _collect, _lower_capture, _verify_boundary_capture, _vmi_calls

pytestmark = pytest.mark.pto


def narrow_address(mode, dtype="int16", split=False):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), a: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            slot = T.alloc_shared((1,), dtype)
            T.copy(X, x)
            T.copy(Y, y)
            if split:
                with T.SimdVF(lanes=64):
                    slot[0] = T.cast(a, dtype, round="rp")
            with T.SimdVF(lanes=64):
                if mode == "reload":
                    if not split:
                        slot[0] = T.cast(a, dtype, round="rp")
                    offset = T.bind(slot[0])
                    for i in T.Parallel(64):
                        y[i] = x[i + offset]
                elif mode == "store":
                    for i in T.Parallel(64):
                        y[i] = x[i]
                    y[T.cast(a, dtype, round="rp")] = x[0]
                elif mode == "bind":
                    idx = T.bind(T.cast(a, dtype, round="rp"))
                    for i in T.Parallel(64):
                        y[i] = x[i + idx]
                else:
                    for i in T.Parallel(64):
                        y[i] = x[i + T.cast(a, dtype, round="rp")]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["load", "store", "bind"])
@pytest.mark.parametrize("dtype", ["int8", "int16", "int32"])
def test_address_requires_scalar(mode, dtype):
    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*address requires a scalar.*reload"):
        _lower_capture(narrow_address(mode, dtype))


def test_reload_preserves_rounding():
    ops, _ = lower_ops(narrow_address("reload"))
    (cvt,) = ops["tl.vmi.vcvt"]
    assert cvt.dtype == "int16" and cvt.annotations["rounding"].value == "C"


def test_conversion_scope_is_per_vf():
    def regions(mod):
        return _collect(mod, lambda n: isinstance(n, tvm.tirx.SBlock) and n.name_hint == "SIMD_VF")

    with _verify_boundary_capture() as before:
        after, _ = _lower_capture(narrow_address("reload", split=True))
    scalar, parallel = regions(before["module"])
    first, second = regions(after)
    tvm.ir.assert_structural_equal(first, scalar)
    assert not tvm.ir.structural_equal(second, parallel)
    assert "tl.vmi.vload" in _vmi_calls(after)


@pytest.mark.parametrize("extra", [False, True])
@pytest.mark.parametrize("kind", ["var", "local", "branch", "min", "max", "select", "lazy", "index"])
def test_scalar_vf_keeps_its_original_operations(kind, extra):
    dtype = "int32" if kind in ("var", "local", "branch", "index") else "float32"

    @T.prim_func
    def main(Y: T.Tensor((128,), dtype), a: T.float32, b: T.float32, k: T.int32):
        with T.Kernel(1):
            y = T.alloc_shared((128,), dtype)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                if kind == "var":
                    v = T.alloc_var(T.int32, init=5)
                    v += k
                    y[0] = v
                elif kind == "local":
                    slot = T.alloc_local((1,), T.int32)
                    slot[0] = 5
                    y[0] = slot[0] + k
                elif kind == "branch":
                    if a > 0.5:
                        y[0] = k
                elif kind == "min":
                    y[0] = T.min(a, b)
                elif kind == "max":
                    y[0] = T.max(a, b)
                elif kind == "select":
                    y[0] = T.Select(k > 0, a, b)
                elif kind == "lazy":
                    y[0] = T.if_then_else(k > 0, a, b)
                else:
                    y[0] = y[T.cast(a, T.int32)]
                if extra:
                    y[1] = T.cast(a, T.int32) if dtype == "int32" else a * b
            T.copy(y, Y)

    with _verify_boundary_capture() as before:
        after, _ = _lower_capture(main)
    tvm.ir.assert_structural_equal(after, before["module"])


def test_parallel_only_inside_while_is_still_rejected():
    @T.prim_func
    def main(Y: T.Tensor((64,), "float32"), k: T.int32):
        with T.Kernel(1):
            y = T.alloc_shared((64,), T.float32)
            with T.SimdVF(lanes=64):
                while k > 0:
                    for i in T.Parallel(64):
                        y[i] = 1.0
            T.copy(y, Y)

    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*under a while"):
        _lower_capture(main)


def wrapped_units(integer=False, only_tail=False):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "float32"), a: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                scale = T.bind(a * 2.0)
                if (k > 0) if integer else (scale > 0.0):
                    for i in T.Parallel(100):
                        y[i] = x[i] * scale
                    if not only_tail:
                        for j in T.Parallel(128):
                            y[j + 128] = x[j]
                if not only_tail:
                    for t in T.Parallel(64):
                        y[t] = x[t]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("integer,only_tail", [(True, False), (False, False), (False, True)])
def test_branch_masks_do_not_escape(integer, only_tail):
    mod, _ = _lower_capture(wrapped_units(integer, only_tail))
    assert bool(_collect(mod, lambda n: isinstance(n, tvm.tirx.IfThenElse))) == integer
    if not integer:
        ops, values = lower_ops(wrapped_units(integer, only_tail))
        (cond,) = [c for c in ops.get("tl.vmi.vcmp", []) + ops["tl.vmi.vcmps"] if c.dtype.lanes == 1]
        assert cond.args[0].dtype.lanes == 1
        masks = [values[c.args[-1]].op.name for c in ops["tl.vmi.vstore"]]
        assert masks == (["tl.vmi.vcmps"] if only_tail else ["tl.vmi.vcmps", "tl.vmi.vcmps", "tl.vmi.create_mask"])


def test_source_bind_identity_in_both_passes():
    with _verify_boundary_capture() as before:
        expected, _ = _lower_capture(wrapped_units(only_tail=True))
    mod = before["module"].clone()
    with normalize_pto_target("pto"):
        direct = ascend_transform.VectorizeParallelToPTO()(mod.clone())
        tvm.ir.assert_structural_equal(direct, expected)

    # Keep the definition, but replace its use in the store by a different
    # Var with exactly the same spelling and dtype.
    (scale,) = _collect(mod, lambda n: isinstance(n, tvm.tirx.Bind) and isinstance(n.value, tvm.tirx.Mul))
    other = tvm.tirx.Var(scale.var.name, scale.var.dtype)

    def replace_use(store):
        value = tvm.tirx.stmt_functor.substitute(store.value, {scale.var: other})
        return tvm.tirx.BufferStore(store.buffer, value, store.indices)

    ((gv, func),) = mod.functions_items()
    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, replace_use, ["tirx.BufferStore"])
    mod.update_func(gv, func.with_body(body))
    for transform in (ascend_transform.VerifyParallelToPTO, ascend_transform.VectorizeParallelToPTO):
        with normalize_pto_target("pto"), pytest.raises(tvm.error.InternalError, match="not defined in this unit"):
            transform()(mod.clone())


def conditional_point(kind):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32"), a: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                p = T.bind(k if kind == "dynamic" else (128 if kind == "aligned" else 129))
                old = T.bind(y[p])
                if a > 0.0:  # noqa: SIM102 - keep a real scalar branch under Mask1
                    if k > 0:
                        y[p] = T.cast(a, T.int32) + 1
                idx = T.bind(y[p] & 63)
                hit = T.bind(x[idx])
                for i in T.Parallel(64):
                    y[i] = i + hit + old
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("kind", ["aligned", "unaligned", "dynamic"])
def test_point_write_mask_and_integer_width(kind):
    ops, _ = lower_ops(conditional_point(kind))
    op = "tl.vmi.vstore" if kind == "aligned" else "tl.vmi.vscatter"
    (write,) = [c for c in ops[op] if c.args[0].dtype.lanes == 1]
    assert len(write.args) == (4 if kind == "aligned" else 5)
    assert write.args[-1].dtype.lanes == 1
    assert any(c.dtype.lanes == 1 for c in ops["tl.vmi.vadd"])


def guarded_while(mode):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((256,), "int32"), k: T.int32, a: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.int32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(128):
                    y[i] = x[i]
                if (a > 0.0) if mode == "masked" else (k > 0):  # noqa: SIM102 - nested scalar control must preserve the outer mask
                    if k > 0:
                        while (a > 0.0) if mode == "condition" else (y[0] > 0):
                            y[0] = y[0] - 1
                for j in T.Parallel(64):
                    y[j + 128] = x[j] + y[0]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["integer", "masked", "condition"])
def test_while_requires_real_scalar_control(mode):
    if mode == "integer":
        mod, _ = _lower_capture(guarded_while(mode))
        (loop,) = _collect(mod, lambda n: isinstance(n, tvm.tirx.While))
        assert _collect(mod, lambda n: isinstance(n, tvm.tirx.BufferLoad) and n.buffer.name == "y")
        assert "y[0]" in str(loop.condition)
    else:
        with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*[Ww]hile.*Mask1"):
            _lower_capture(guarded_while(mode))


def lazy_result(mode):
    @T.prim_func
    def main(X: T.Tensor((256,), "float32"), Y: T.Tensor((256,), "int32"), k: T.int32, a: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), T.float32)
            y = T.alloc_shared((256,), T.int32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                if mode == "mask":
                    v = T.bind(T.if_then_else(a > 0.0, T.cast(x[k - 1], T.int32), 0))
                else:
                    v = T.bind(T.if_then_else(k > 0, T.cast(x[k - 1], T.int32), 0))
                for i in T.Parallel(100):
                    if mode == "address":
                        y[i] = T.cast(x[i + v], T.int32)
                    else:
                        y[i] = v + T.if_then_else(k > 0, i // k, 0)
            T.copy(y, Y)

    return main


def test_lazy_register_choice():
    mod, _ = _lower_capture(lazy_result("scalar"))
    choices = _collect(mod, lambda n: isinstance(n, tvm.tirx.Call) and n.op.name == "tirx.if_then_else")
    assert len(choices) == 2
    assert "vload" in str(choices[0].args[1]) and "vcvt" in str(choices[0].args[1])
    assert "vbrc" in str(choices[0].args[2])
    assert "vfloordiv" in str(choices[1].args[1])


@pytest.mark.parametrize("mode,diagnostic", [("mask", "Mask1.*T.Select"), ("address", "address requires a scalar")])
def test_lazy_choice_rejects_mask_or_register_index(mode, diagnostic):
    with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*" + diagnostic):
        _lower_capture(lazy_result(mode))


@pytest.mark.parametrize("mode", ["scalar", "point", "vector", "read", "write", "masked", "nonzero"])
def test_boolean_storage_and_numeric_conversion(mode):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "int32"), a: T.float32, k: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.int32)
            flags = T.alloc_shared((128,), T.bool)
            T.copy(X, x)
            with T.SimdVF(lanes=64):
                flags[0] = k > 0
                if mode == "masked":  # noqa: SIM102 - static specialization around a dynamic branch
                    if a > 0.0:
                        flags[k] = k > 0
                for i in T.Parallel(128):
                    if mode == "write":
                        flags[i] = x[i] > 0.0
                    elif mode == "read":
                        y[i] = T.cast(flags[i], T.int32)
                    elif mode == "nonzero":
                        y[i] = T.Select(T.cast(k, T.bool), 1, 0)
                    elif mode == "point":
                        y[i] = T.cast(a > 0.0, T.int32)
                    elif mode == "vector":
                        y[i] = T.cast(x[i] > 0.0, T.int32)
                    else:
                        y[i] = T.cast(flags[0], T.int32)
            T.copy(y, Y)

    if mode in ("read", "write", "masked", "nonzero"):
        reason = "explicit nonzero" if mode == "nonzero" else "bool UB.*int32"
        with pytest.raises(tvm.error.InternalError, match="VerifyParallelToPTO.*" + reason):
            _lower_capture(main)
    else:
        ops, _ = lower_ops(main)
        if mode == "scalar":
            assert "tl.vmi.vsel" not in ops
        else:
            assert ops["tl.vmi.vsel"][0].dtype.lanes == (1 if mode == "point" else 64)


@pytest.mark.parametrize("extent", [1, 64])
def test_scalar_bit_view_and_parameter_index(extent):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "uint32"), a: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.uint32)
            T.copy(X, x)
            with T.SimdVF(lanes=64):
                bits = T.bind(T.reinterpret(a, T.uint32))
                for i in T.Parallel(extent):
                    y[i] = T.reinterpret(x[0], T.uint32)
                for j in T.Parallel(64):
                    y[j + 64] = T.reinterpret(x[j + T.cast(bits & T.uint32(7), T.int32)], T.uint32)
            T.copy(y, Y)

    ops, _ = lower_ops(main)
    (view,) = ops["tl.vmi.vinterpret_cast"]
    assert view.dtype.lanes == 64


@pytest.mark.parametrize("uniform", [True, False])
def test_narrow_to_byte_uses_same_width_throughout(uniform):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "int8"), a: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.int8)
            T.copy(X, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(100):
                    y[i] = T.cast(a if uniform else x[i], T.int8)
            T.copy(y, Y)

    ops, values = lower_ops(main)
    first, last = ops["tl.vmi.vcvt"]
    high = values[last.args[0]]
    low = values[high.args[0]]
    assert high.op.name == "tl.vmi.vmins" and low.op.name == "tl.vmi.vmaxs"
    assert values[low.args[0]].same_as(first)
    assert first.annotations["rounding"].value == "Z"
    assert last.annotations["saturate"].value == "NOSAT"
    assert low.args[-1].same_as(high.args[-1])
    assert all(v.dtype.lanes == (1 if uniform else 64) for v in (first, low, high, last, low.args[-1]))


@pytest.mark.parametrize("bind_index", [False, True])
def test_single_store_uses_saved_scalar_bits(bind_index):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "float32"), a: T.float32):
        with T.Kernel(1):
            x = T.alloc_shared((128,), T.float32)
            y = T.alloc_shared((128,), T.float32)
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=64):
                for _i in T.Parallel(1):
                    bits = T.bind(T.reinterpret(x[0], T.uint32))
                    if bind_index:
                        idx = T.bind(bits & T.uint32(7))
                        y[idx] = a
                    else:
                        y[bits & T.uint32(7)] = a
            T.copy(y, Y)

    ops, values = lower_ops(main)
    assert "tl.vmi.vinterpret_cast" not in ops
    (scatter,) = ops["tl.vmi.vscatter"]
    assert int(scatter.args[2]) == 0
    broadcast = values[scatter.args[3]]
    assert broadcast.op.name == "tl.vmi.vbrc"
    offset = broadcast.args[0]
    if bind_index:
        offset = values[offset]
    assert offset.op.name == "tirx.bitwise_and"
    assert values[offset.args[0]].op.name == "tirx.reinterpret"
