"""Storage inference, allocation lifetime and cross-unit consumers in a SimdVF."""

from unittest.mock import patch

import pytest
import tilelang.ascend.language as T
from tilelang.ascend.language import simd as S
from tilelang import tvm
from tilelang.ascend import transform as ascend
from testing.ascend._ir import nodes
from pto_parallel_test_utils import lower_capture

pytestmark = pytest.mark.pto
tx = tvm.tirx


def _slots(mod):
    return [a.buffer for a in nodes(mod, tx.AllocBuffer) if a.annotations.get("tl.vmi.alloc_kind") == "data"]


def _ops(mod, name):
    return [c for c in nodes(mod, tx.Call) if c.op.name == "tl.vmi." + name]


def _reject(kernel, reason):
    stages, error = lower_capture(kernel, expect_error=True)
    assert "verify_input" in stages and "verify_output" not in stages, error
    assert reason in str(error), error


def lifetime_kernel(reset):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), B: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("int32")
                for r in T.serial(2):
                    if reset:
                        x = 0
                    for i in T.Parallel(64):
                        x = x + a[i]
                        b[r * 64 + i] = x
            T.copy(b, B)

    return main


def standalone_slot():
    # DSL allocations are normally owned by the VF. Move this one immediately
    # before Verify so both passes see the independent AllocBuffer form.
    verify = ascend.VerifyParallelToPTO

    def make_pass():
        def run(mod):
            def move(block):
                if block.name_hint != "SIMD_VF":
                    return None
                (x,) = [b for b in block.alloc_buffers if b.scope() == "local.var"]

                def insert(loop):
                    if loop.kind == tx.ForKind.SERIAL:
                        body = tx.SeqStmt([tx.AllocBuffer(x), loop.body])
                        return tx.For(loop.loop_var, loop.min, loop.extent, loop.kind, body)
                    return None

                body = tx.stmt_functor.ir_transform(block.body, None, insert, ["tirx.For"])
                return tx.SBlock(
                    block.iter_vars,
                    block.reads,
                    block.writes,
                    block.name_hint,
                    body,
                    alloc_buffers=[b for b in block.alloc_buffers if not b.same_as(x)],
                    annotations=block.annotations,
                )

            updated = {}
            for gv, f in mod.functions.items():
                body = tx.stmt_functor.ir_transform(f.body, None, move, ["tirx.SBlock"])
                updated[gv] = f.with_body(body)
            return verify()(tvm.IRModule(updated, attrs=mod.attrs))

        return run

    return patch.object(ascend, "VerifyParallelToPTO", make_pass)


@pytest.mark.parametrize("reset", [False, True])
def test_standalone_slot_lifetime(reset):
    with standalone_slot():
        stages, _ = lower_capture(lifetime_kernel(reset))
    mod = stages["vectorize"]
    (slot,) = _slots(mod)
    outer = next(loop for loop in nodes(mod, tx.For) if _slots(loop))
    assert int(outer.extent) == 2 and _slots(outer)[0].same_as(slot)
    stores = [s for s in nodes(mod, tx.BufferStore) if s.buffer.same_as(slot)]
    assert len(stores) == 2 + int(reset)
    assert all(any(s.same_as(t) for t in nodes(outer, tx.BufferStore)) for s in stores)


def row_kernel(array, dims, site, promotion=None):
    size = dims * 64

    @T.prim_func
    def main(A: T.Tensor((2 * size,), "int32"), B: T.Tensor((size,), "int32"), start: T.int32, alpha: T.float32):
        with T.Kernel(1):
            a = T.alloc_shared((2 * size,), "int32")
            b = T.alloc_shared((size,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if array:
                    row = T.alloc_local((1,), "int32")
                    row[0] = start
                else:
                    row = T.alloc_var("int32", init=start)
                if site == "before":
                    saved = T.bind(row[0] if array else row)
                    if array:
                        row[0] = 1 - start
                    else:
                        row = 1 - start
                if dims == 1:
                    for i in T.Parallel(64):
                        if site == "inside":
                            inner = T.bind(row[0] if array else row)
                            b[i] = a[inner * size + i]
                        elif site == "before":
                            b[i] = a[saved * size + i]
                        else:
                            b[i] = a[(row[0] if array else row) * size + i]
                else:
                    for j, i in T.Parallel(dims, 64):
                        if site == "inside":
                            inner = T.bind(row[0] if array else row)
                            b[j * 64 + i] = a[inner * size + j * 64 + i]
                        elif site == "before":
                            b[j * 64 + i] = a[saved * size + j * 64 + i]
                        else:
                            b[j * 64 + i] = a[(row[0] if array else row) * size + j * 64 + i]
                if promotion == "point":
                    if alpha > 0:
                        row[0] = 1
                elif promotion == "vector":
                    for _i in T.Parallel(1):
                        row[0] = 1
            T.copy(b, B)

    return main


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("dims", [1, 4])
@pytest.mark.parametrize("site", ["before", "inside", "direct"])
def test_scalar_address(array, dims, site):
    stages, _ = lower_capture(row_kernel(array, dims, site))
    mod = stages["vectorize"]
    assert len(_ops(mod, "vload")) == 1 and not _ops(mod, "vgather")
    assert not _slots(mod)


@pytest.mark.parametrize("site", ["before", "inside", "direct"])
@pytest.mark.parametrize("kind", ["point", "vector"])
def test_later_promotion_in_address(site, kind):
    kernel = row_kernel(True, 1, site, kind)
    # A full-width local can supply gather offsets when read inside the unit.
    # A Bind captured before the unit still requires a scalar base here.
    if kind == "point" or site == "before":
        _reject(kernel, "requires a scalar")
        return
    stages, _ = lower_capture(kernel)
    mod = stages["vectorize"]
    assert len(_ops(mod, "vgather")) == 1 and not _ops(mod, "vload")


OFFSET_CASES = ["add", "constant", "runtime", "compound", "nested", "before", "inner", "outer"]


def offset_kernel(array, case):
    size = 128 if case in ("inner", "outer") else 64

    @T.prim_func
    def main(A: T.Tensor((3 * size,), "int32"), B: T.Tensor((size,), "int32"), start: T.int32, stride: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((3 * size,), "int32")
            b = T.alloc_shared((size,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if array:
                    row = T.alloc_local((1,), "int32")
                    row[0] = start
                else:
                    row = T.alloc_var("int32", init=start)
                if case == "before":
                    saved = T.bind((row[0] if array else row) * stride)
                    if array:
                        row[0] = 1 - start
                    else:
                        row = 1 - start
                if case == "inner":
                    for j, i in T.Parallel(2, 64):
                        offset = T.bind(((row[0] if array else row) * 2 + j) * stride)
                        b[j * 64 + i] = a[offset + i]
                elif case == "outer":
                    for i, j in T.Parallel(64, 2):
                        offset = T.bind(((row[0] if array else row) * 2 + j) * stride)
                        b[j * 64 + i] = a[offset + i]
                else:
                    for i in T.Parallel(64):
                        if case == "before":
                            b[i] = a[saved + i]
                        elif case == "add":
                            next_row = T.bind((row[0] if array else row) + 1)
                            b[i] = a[next_row * 64 + i]
                        elif case == "nested":
                            next_row = T.bind((row[0] if array else row) + 1)
                            offset = T.bind(next_row * stride)
                            b[i] = a[offset + i]
                        elif case == "compound":
                            offset = T.bind(((row[0] if array else row) + 1) * stride)
                            b[i] = a[offset + i]
                        else:
                            offset = T.bind((row[0] if array else row) * (64 if case == "constant" else stride))
                            b[i] = a[offset + i]
            T.copy(b, B)

    return main


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("case", OFFSET_CASES)
def test_bound_scalar_offset(array, case):
    stages, _ = lower_capture(offset_kernel(array, case))
    mod = stages["vectorize"]
    assert len(_ops(mod, "vload")) == 1 and not _ops(mod, "vgather")
    assert not _slots(mod)


@pytest.mark.parametrize(
    "case, reason",
    [
        ("varying", None),
        ("indirect", None),
        ("stride", None),
        ("point", "requires a scalar"),
        ("vector", None),
    ],
)
def test_bound_offset_legality(case, reason):
    @T.prim_func
    def main(A: T.Tensor((192,), "int32"), B: T.Tensor((64,), "int32"), start: T.int32, alpha: T.float32):
        with T.Kernel(1):
            a = T.alloc_shared((192,), "int32")
            b = T.alloc_shared((64,), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                row = T.alloc_var("int32", init=start)
                for i in T.Parallel(64):
                    if case == "varying":
                        offset = T.bind(row * i)
                    elif case == "indirect":
                        z = T.bind(a[0])
                        offset = T.bind(row + z)
                    else:
                        offset = T.bind(row * 64)
                    b[i] = a[offset + (2 * i if case == "stride" else i)]
                if case == "point":
                    if alpha > 0:
                        row = 1
                elif case == "vector":
                    for _i in T.Parallel(1):
                        row = 1
            T.copy(b, B)

    if reason:
        _reject(main, reason)
    else:
        stages, _ = lower_capture(main)
        mod = stages["vectorize"]
        if case == "indirect":
            assert len(_ops(mod, "vload")) == 1
            assert not _ops(mod, "vgather")
        else:
            assert len(_ops(mod, "vgather")) == 1


def vector_writeback_kernel(array, dtype, bind):
    @T.prim_func
    def main(A: T.Tensor((128,), dtype), B: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((128,), dtype)
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            T.copy(A[:64], b)
            with T.SimdVF(lanes=64):
                if array:
                    x = T.alloc_local((1,), dtype)
                else:
                    x = T.alloc_var(dtype, init=T.Cast(dtype, 2))
                for i in T.Parallel(64):
                    if array:
                        x[0] = a[64 + i]
                    else:
                        x = a[64 + i]
                for j in T.Parallel(1):
                    if bind:
                        saved = T.bind(x[0] if array else x)
                        b[j] = saved
                    else:
                        b[j] = x[0] if array else x
            T.copy(b, B)

    return main


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("bind", [False, True])
def test_single_iteration_vector_writeback(array, bind):
    stages, _ = lower_capture(vector_writeback_kernel(array, "bfloat16", bind))
    mod = stages["vectorize"]
    (store,) = _ops(mod, "vstore")
    assert store.args[0].dtype.lanes == 64
    definitions = {b.var: b.value for b in nodes(mod, tx.Bind)}
    value = store.args[0]
    if bind:
        value = definitions[value]
    assert value.buffer.same_as(_slots(mod)[0])
    mask = definitions[store.args[3]]
    assert mask.op.name == "tl.vmi.create_mask" and mask.dtype.lanes == 64
    (init,) = [s for s in nodes(mod, tx.BufferStore) if s.buffer.same_as(mask.args[0].buffer) and isinstance(s.value, tx.IntImm)]
    assert int(init.value) == 1


def point_kernel(array, single):
    @T.prim_func
    def main(A: T.Tensor((64,), "float32"), B: T.Tensor((64,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                if array:
                    x = T.alloc_local((1,), "float32")
                    x[0] = 2.0
                    if single:
                        for i in T.Parallel(1):
                            x[0] = a[i] * alpha
                    else:
                        x[0] = a[0] * alpha
                    for i in T.Parallel(64):
                        b[i] = x[0]
                else:
                    x = T.alloc_var("float32", init=2.0)
                    if single:
                        for i in T.Parallel(1):
                            x = a[i] * alpha
                    else:
                        x = a[0] * alpha
                    for i in T.Parallel(64):
                        b[i] = x
            T.copy(b, B)

    return main


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("single", [False, True])
def test_point_versus_single_iteration(array, single):
    stages, _ = lower_capture(point_kernel(array, single))
    mod = stages["vectorize"]
    (slot,) = _slots(mod)
    assert slot.dtype.lanes == (64 if single else 1)
    assert _ops(mod, "vmul")[0].dtype.lanes == 1
    assert len(_ops(mod, "vsel")) == int(single)


def cycle_kernel():
    @T.prim_func
    def main(B: T.Tensor((64,), "int32"), n: T.int32, scale: T.float32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            with T.SimdVF(lanes=64):
                x = T.alloc_var("int32", init=0)
                y = T.alloc_var("int32", init=0)
                for _ in T.serial(n):
                    y = x
                    if scale > 0.0:
                        x = y + 1
                for i in T.Parallel(64):
                    b[i] = y
            T.copy(b, B)

    return main


def test_point_loop_fixed_point():
    stages, _ = lower_capture(cycle_kernel())
    mod = stages["vectorize"]
    assert [slot.dtype.lanes for slot in _slots(mod)] == [1, 1]
    assert _ops(mod, "vsel")[0].dtype.lanes == 1
    assert any("group" in c.annotations for c in _ops(mod, "vbrc"))


def vector_kernel(mode):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), B: T.Tensor((64,), "float32"), alpha: T.float32, beta: T.float32):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            b = T.alloc_shared((64,), "float32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("float32", init=2.0)
                for i in T.Parallel(100):
                    x = a[i]
                if mode == "snapshot":
                    saved = T.bind(x)
                    x = 0.0
                    for j in T.Parallel(64):
                        b[j] = saved + x
                elif mode == "copy":
                    y = T.alloc_local((1,), "float32")
                    y[0] = x
                    x = 0.0
                    for j in T.Parallel(64):
                        b[j] = y[0]
                else:
                    if mode == "mul":
                        x = x * (alpha * beta)
                    elif mode == "mask":
                        if alpha > 0.0:
                            x = x + 1.0
                    elif mode == "cast":
                        half = T.bind(T.Cast("float16", x))
                        x = T.Cast("float32", half)
                    elif mode == "ub":
                        b[0] = x
                    elif mode == "if":  # noqa: SIM102 - specialize before testing the runtime condition
                        if x > 0.0:
                            x = 1.0
                    for j in T.Parallel(64):
                        b[j] = x
            T.copy(b, B)

    return main


def test_inter_unit_widths():
    stages, _ = lower_capture(vector_kernel("mul"))
    mod = stages["vectorize"]
    narrow, wide = _ops(mod, "vmul")
    assert narrow.dtype.lanes == 1 and wide.dtype.lanes == 64
    assert any("group" in c.annotations and c.dtype.lanes == 64 for c in _ops(mod, "vbrc"))
    stages, _ = lower_capture(vector_kernel("copy"))
    assert [slot.dtype.lanes for slot in _slots(stages["vectorize"])] == [64, 64]


@pytest.mark.parametrize("mode,reason", [("ub", "cannot consume VectorVmi"), ("if", "got MaskVL")])
def test_vector_scalar_consumer(mode, reason):
    _reject(vector_kernel(mode), reason)


@pytest.mark.parametrize("case", ["dynamic", "false", "true"])
@pytest.mark.parametrize("site", ["bind", "condition", "address"])
def test_region_predicate(site, case):
    @T.prim_func
    def main(B: T.Tensor((64,), "int32"), n: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            with T.SimdVF(lanes=64):
                x = T.alloc_local((1,), "int32")
                x[0] = n
                if site == "bind":
                    saved = T.bind(x.vload([0], predicate=n > 0 if case == "dynamic" else T.bool(case == "true")))
                elif site == "condition":
                    if x.vload([0], predicate=n > 0 if case == "dynamic" else T.bool(case == "true")) > 0:
                        x[0] = 1
                else:
                    b[x.vload([0], predicate=n > 0 if case == "dynamic" else T.bool(case == "true"))] = n
                for i in T.Parallel(64):
                    b[i] = saved if site == "bind" else x[0]
            T.copy(b, B)

    if case == "true":
        lower_capture(main)
    else:
        _reject(main, "non-trivial access predicate")


@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("count", [1, 64])
def test_mixed_simd_order(first, count):
    @T.prim_func
    def main(B: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            b = T.alloc_shared((128,), "float32")
            with T.SimdVF(lanes=64):
                if first:
                    S.vsts(b[64], S.vdup(1.0, "float32"))
                for i in T.Parallel(count):
                    b[i] = 2.0
                if not first:
                    for block in T.Parallel(2):
                        S.vsts(b[block * 64], S.vdup(1.0, "float32"))
            T.copy(b, B)

    _reject(main, "hand-written tl.simd.")


def fp8_zero_kernel(dtype, point):
    @T.prim_func
    def main(A: T.Tensor((64,), dtype), B: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((64,), dtype)
            b = T.alloc_shared((64,), dtype)
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var(dtype)
                for i in T.Parallel(64):
                    b[i] = x
                    if not point:
                        x = a[i]
                if point:
                    x = a[0]
            T.copy(b, B)

    return main


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("point", [True, False])
def test_fp8_default_zero(dtype, point):
    stages, _ = lower_capture(fp8_zero_kernel(dtype, point))
    mod = stages["vectorize"]
    (slot,) = _slots(mod)
    assert slot.dtype.lanes == (1 if point else 64)
    zeros = [c for c in _ops(mod, "vbrc") if "group" not in c.annotations]
    assert len(zeros) == 1 and zeros[0].dtype == slot.dtype
    assert not _ops(mod, "vcvt") and not _ops(mod, "vsel")


def fp8_scalar_kernel(dtype, array):
    fp8 = getattr(T, dtype)

    @T.prim_func
    def main(B: T.Tensor((64,), dtype), k: T.int32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), dtype)
            with T.SimdVF(lanes=64):
                if array:
                    x = T.alloc_local((1,), dtype)
                    x[0] = fp8(0.0)
                    if k > 0:
                        x[0] = fp8(1.5)
                else:
                    x = T.alloc_var(dtype, init=fp8(0.0))
                    if k > 0:
                        x = fp8(1.5)
                for i in T.Parallel(64):
                    b[i] = x[0] if array else x
            T.copy(b, B)

    return main


@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float8_e5m2"])
@pytest.mark.parametrize("array", [True, False])
def test_fp8_scalar_branch(dtype, array):
    stages, _ = lower_capture(fp8_scalar_kernel(dtype, array))
    mod = stages["vectorize"]
    assert not _slots(mod) and nodes(mod, tx.IfThenElse)
    (broadcast,) = _ops(mod, "vbrc")
    assert str(broadcast.args[0].dtype) == dtype


def bool_kernel(array, kind):
    @T.prim_func
    def main(B: T.Tensor((64,), "int32"), n: T.int32, scale: T.float32):
        with T.Kernel(1):
            b = T.alloc_shared((64,), "int32")
            with T.SimdVF(lanes=64):
                if array:
                    cond = T.alloc_local((1,), "bool")
                    cond[0] = n > 0
                else:
                    cond = T.alloc_var("bool", init=n > 0)
                if kind == "point":
                    if array:
                        cond[0] = scale > 0
                    else:
                        cond = scale > 0
                elif kind == "vector":
                    for j in T.Parallel(64):
                        if array:
                            cond[0] = j > 0
                        else:
                            cond = j > 0
                x = T.alloc_var("int32", init=0)
                flag = T.bind(cond[0] if array else cond)
                if flag:
                    x = 2
                for i in T.Parallel(64):
                    b[i] = x
            T.copy(b, B)

    return main


@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("kind", ["scalar", "point", "vector"])
def test_mutable_bool(array, kind):
    main = bool_kernel(array, kind)
    if kind == "scalar":
        stages, _ = lower_capture(main)
        assert not _slots(stages["vectorize"])
    else:
        _reject(main, "mutable local cannot store Mask1 or MaskVL")


def test_floor_between_units_is_independent():
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), B: T.Tensor((4, 64), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((64,), "int32")
            b = T.alloc_shared((4, 64), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=64):
                x = T.alloc_var("int32")
                for i in T.Parallel(64):
                    x = a[i]
                q = T.bind(x // 3)
                r = T.bind(x % 3)
                for j in T.Parallel(64):
                    b[0, j] = q
                    b[1, j] = r
                    b[2, j] = a[j] // 3
                    b[3, j] = a[j] % 3
            T.copy(b, B)

    stages, _ = lower_capture(main)
    mod = stages["vectorize"]
    for op in ["vfloordiv", "vfloormod", "vfloordivmod"]:
        assert len(_ops(mod, op)) == 1


def tile_ops_kernel(vector_fill=False):
    @T.prim_func
    def main(B: T.Tensor((64,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            a = T.alloc_shared((2, 64), "float32")
            b = T.alloc_shared((64,), "float32")
            with T.SimdVF(lanes=64):
                x = T.alloc_var("float32")
                s = T.alloc_var("float32", init=alpha * 2)
                uniform = T.bind(s)
                T.fill(a, uniform)
                for i in T.Parallel(64):
                    x = a[0, i] + 1
                if vector_fill:
                    saved = T.bind(x)
                    T.fill(b, saved)
                else:
                    T.reduce_sum(a, b, dim=0)
                T.clear(a)
                for j in T.Parallel(64):
                    b[j] = b[j] + x + a[0, j]
            T.copy(b, B)

    return main


def test_fill_requires_uniform_bind():
    _reject(tile_ops_kernel(vector_fill=True), "fill value must be uniform")
    stages, _ = lower_capture(tile_ops_kernel())
    assert sorted(slot.dtype.lanes for slot in _slots(stages["vectorize"])) == [1, 64]
