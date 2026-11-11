"""Parallel indices respect scalar and lane-private storage ownership."""

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tvm import tirx
from test_pto_parallel_gather_scatter import binding_values, capture_passes
from testing.ascend._ir import calls, nodes


@pytest.mark.pto
def test_private_index_keeps_scalar_read_and_masks_gather():
    @T.prim_func
    def main(A: T.Tensor((512,), "int32"), I: T.Tensor((128,), "int16"), C: T.Tensor((128,), "int32"), k: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((512,), "int32")
            idx = T.alloc_shared((128,), "int16")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            T.copy(I, idx)
            T.copy(C, out)
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    p = T.alloc_var("int32", init=0)
                    if j + k < 128:
                        p = T.cast(idx[k % 256], "int32")
                        out[j] = a[p + j]
            T.copy(out, C)

    with capture_passes() as stages:
        tilelang.lower(main, target="pto")
    mod = stages["VectorizeParallelToPTO_after"]
    assert not calls(mod, "tirx.if_then_else")
    (read,) = [v for v in binding_values(mod).values() if isinstance(v, tirx.BufferLoad) and v.buffer.name == "idx"]
    k = mod["main"].params[-1]
    assert tvm.arith.Analyzer().can_prove_equal(read.indices[0], k % 256)
    (gather,) = calls(mod, "tl.vmi.vgather")
    assert binding_values(mod)[gather.args[-1]].op.name == "tl.vmi.vand"


@pytest.mark.pto
def test_private_index_observes_source_before_overwrite(monkeypatch):
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "int32")
            idx = T.alloc_shared((128,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    saved = T.alloc_var("int32")
                    saved = idx[j]
                    idx[j] = j
                    out[j] = a[saved]
            T.copy(out, C)

    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with capture_passes() as stages:
        tilelang.compile(main, target="pto")
    ir = stages["VectorizeParallelToPTO_after"]
    (chunk,) = [loop for loop in nodes(ir, tirx.For) if loop.loop_var.name == "q"]
    seq = list(chunk.body.seq)
    bindings = binding_values(ir)
    (load,) = calls(ir, "tl.vmi.vload")
    (gather,) = calls(ir, "tl.vmi.vgather")
    assert load.args[0].args[0].buffer.name == "idx" and gather.args[0].args[0].buffer.name == "a"
    offset = gather.args[2]
    reload = bindings[offset] if isinstance(offset, tirx.Var) else offset
    assert isinstance(reload, tirx.BufferLoad) and reload.buffer.scope() == "local.var"
    (overwrite,) = [
        s for s in seq if isinstance(s, tirx.Evaluate) and calls(s, "tl.vmi.vstore") and s.value.args[1].args[0].buffer.name == "idx"
    ]
    (read,) = [s for s in seq if any(node.same_as(reload) for node in nodes(s, tirx.BufferLoad))]
    saves = [s for s in seq[: seq.index(read)] if isinstance(s, tirx.BufferStore) and s.buffer.data.same_as(reload.buffer.data)]
    assert bindings[saves[-1].value].same_as(load)
    assert seq.index(saves[-1]) < seq.index(overwrite) < seq.index(read)
    assert tvm.arith.Analyzer().can_prove_equal(load.args[0].args[0].indices[0], overwrite.value.args[1].args[0].indices[0])


@pytest.mark.pto
@pytest.mark.parametrize("x_slots,y_slots", [(1, 1), (2, 2), (3, 3), (7, 7), (2, 3)])
def test_persistent_expand_compiles(x_slots, y_slots, monkeypatch):
    stages = max(x_slots, y_slots)
    n = T.dynamic("n")

    @T.prim_func
    def expand(X: T.Tensor((n, 1280), "bfloat16"), Y: T.Tensor((n, 4, 1280), "bfloat16")):
        with T.Kernel(4) as core:
            x = T.alloc_shared((256,), "bfloat16")
            y = T.alloc_shared((4, 256), "bfloat16")
            T.annotate_buffer_versions({x: x_slots, y: y_slots})
            for row, col in T.Persistent([n, 5], 4, core, group_size=1, num_stages=stages):
                T.copy(X[row, col * 256], x)
                with T.SimdVF(lanes=128):
                    for m, j in T.Parallel(4, 256):
                        y[m, j] = x[j]
                T.copy(y, Y[row, 0, col * 256])

    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with capture_passes() as captured:
        tilelang.compile(expand, target="pto")
    ir = captured["VectorizeParallelToPTO_after"]["expand"]
    (load,) = calls(ir, "tl.vmi.vload")
    (store,) = calls(ir, "tl.vmi.vstore")
    assert not calls(ir, "tl.vmi.vgather") and not calls(ir, "tl.vmi.vscatter")
    chunk, row = [loop.loop_var for loop in nodes(ir, tirx.For) if loop.loop_var.name in ("q", "m")]
    analyzer = tvm.arith.Analyzer()
    x_address, y_address = load.args[0].args[0], store.args[1].args[0]
    assert len(x_address.indices) == 1 + (stages > 1)
    assert len(y_address.indices) == 2 + (stages > 1)
    assert analyzer.can_prove_equal(x_address.indices[-1], chunk * 128)
    assert analyzer.can_prove_equal(y_address.indices[-2], row)
    assert analyzer.can_prove_equal(y_address.indices[-1], chunk * 128)
    if stages > 1:
        counters = []
        for ptr, slots in ((load.args[0], x_slots), (store.args[1], y_slots)):
            slot = ptr.args[0].indices[0]
            (counter,) = nodes(slot, tirx.BufferLoad)
            assert counter.buffer.scope() == "local.var"
            assert analyzer.can_prove_equal(slot, counter % slots)
            counters.append(counter.buffer.data)
        assert counters[0].same_as(counters[1])


@pytest.mark.pto
def test_vf_cannot_write_captured_local():
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((2,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((2,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            T.copy(I, idx)
            p = T.alloc_local((1,), "int32")
            p[0] = idx[0]
            with T.SimdVF(lanes=128):
                p[0] = idx[1]
                for j in T.Parallel(128):
                    out[j] = a[p[0] + j]
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    out[j] = out[j] + a[p[0] + j]
            T.copy(out, C)

    with pytest.raises(tvm.error.InternalError, match=r"\[VerifyParallelToPTO\].*external ordinary storage write: p"):
        tilelang.lower(main, target="pto")


@T.prim_func
def carry(x: T.Tensor((4, 128), "bfloat16"), y: T.Tensor((4, 128), "bfloat16")):
    with T.Kernel(1) as core:
        tmp = T.alloc_shared((128,), "bfloat16")
        ub = T.alloc_shared((128,), "bfloat16")
        out = T.alloc_shared((128,), "bfloat16")
        T.annotate_buffer_versions({tmp: 2, ub: (2, "write_counter"), out: 2})
        for pid in T.Persistent([4], 1, core, group_size=1, num_stages=2):
            T.copy(x[pid, 0], tmp)
            if pid % 2 == 0:
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(128):
                        ub[i] = tmp[i]
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    out[i] = ub[i]
            T.copy(out, y[pid, 0])


@pytest.mark.pto
def test_conditional_write_counter(monkeypatch):
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with capture_passes() as stages:
        tilelang.compile(carry, target="pto")
    ir = stages["VectorizeParallelToPTO_after"]["carry"]
    (write,) = [c.args[1].args[0] for c in calls(ir, "tl.vmi.vstore") if c.args[1].args[0].buffer.name == "ub"]
    (read,) = [c.args[0].args[0] for c in calls(ir, "tl.vmi.vload") if c.args[0].args[0].buffer.name == "ub"]
    assert write.buffer.same_as(read.buffer) and list(read.buffer.shape) == [2, 128] and read.dtype == "bfloat16"
    assert tvm.ir.structural_equal(write.indices[0], read.indices[0])
    (counter,) = nodes(read.indices[0], tirx.BufferLoad)
    assert counter.buffer.scope() == "local.var" and counter.dtype == "int64"
    analyzer = tvm.arith.Analyzer()
    assert analyzer.can_prove_equal(read.indices[0], tirx.Cast("int32", counter % 2))
    (loop,) = [loop for loop in nodes(ir, tirx.For) if loop.extent == 4]
    update, writer = [s for s in loop.body.seq if isinstance(s, tirx.IfThenElse)]
    (increment,) = nodes(update.then_case, tirx.BufferStore)
    assert increment.buffer.same_as(counter.buffer) and analyzer.can_prove_equal(increment.value, counter + 1)
    assert tvm.ir.structural_equal(update.condition, writer.condition)
    assert calls(writer.then_case, "tl.vmi.vstore")[0].args[1].args[0].same_as(write)


def three_slot_lookup(dtype):
    @T.prim_func
    def lookup(A: T.Tensor((3, 128), "bfloat16"), Counts: T.Tensor((4,), dtype), C: T.Tensor((128,), "bfloat16")):
        with T.Kernel(1):
            a = T.alloc_shared((3, 128), "bfloat16")
            counts = T.alloc_shared((4,), dtype)
            out = T.alloc_shared((128,), "bfloat16")
            p = T.alloc_local((1,), dtype)
            T.copy(A, a)
            T.copy(Counts, counts)
            p[0] = counts[0]
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    out[j] = a[T.cast(p[0] % 3, "int32"), j]
            T.copy(out, C)

    return lookup


@pytest.mark.pto
@pytest.mark.parametrize("dtype", ["int64", "uint64"])
def test_three_slot_scalar_index(dtype, monkeypatch):
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with capture_passes() as stages:
        tilelang.compile(three_slot_lookup(dtype), target="pto")
    (load,) = calls(stages["VectorizeParallelToPTO_after"]["lookup"], "tl.vmi.vload")
    slot = load.args[0].args[0].indices[0]
    (counter,) = nodes(slot, tirx.BufferLoad)
    assert counter.dtype == dtype
    assert tvm.arith.Analyzer().can_prove_equal(slot, tirx.Cast("int32", counter % 3))


@pytest.mark.pto
@pytest.mark.parametrize("scatter", [False, True])
def test_wide_lane_offsets_rejected(scatter):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), I: T.Tensor((128,), "uint32"), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            idx = T.alloc_shared((128,), "uint32")
            out = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    if scatter:
                        out[T.cast(idx[j], "int64") * T.int64(2)] = a[j]
                    else:
                        out[j] = a[T.cast(idx[j], "int64") * T.int64(2)]
            T.copy(out, C)

    with pytest.raises(
        tvm.error.InternalError, match=r"\[VerifyParallelToPTO\].*(indexed element offsets|int64|unsupported element dtype)"
    ):
        tilelang.lower(main, target="pto")


@T.prim_func
def consecutive(A: T.Tensor((256,), "int32"), I: T.Tensor((8,), "int32"), C: T.Tensor((128,), "int32")):
    with T.Kernel(1):
        a = T.alloc_shared((256,), "int32")
        idx = T.alloc_shared((8,), "int32")
        out = T.alloc_shared((128,), "int32")
        T.copy(A, a)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            p = T.alloc_local((1,), "int32")
            p[0] = idx[0]
            for j in T.Parallel(128):
                out[j] = a[p[0] + j]
            p[0] = idx[1]
            for j in T.Parallel(128):
                out[j] = out[j] + a[p[0] + j]
        T.copy(out, C)


@pytest.mark.pto
def test_vf_local_can_change_between_parallel_units(monkeypatch):
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    with capture_passes() as stages:
        tilelang.compile(consecutive, target="pto")
    ir = stages["VectorizeParallelToPTO_after"]["consecutive"]
    loads = [c for c in calls(ir, "tl.vmi.vload") if c.args[0].args[0].buffer.name == "a"]
    assert len(loads) == 2 and not calls(ir, "tl.vmi.vgather")


@pytest.mark.pto
def test_private_index_with_uniform_assignment_uses_gather():
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), I: T.Tensor((8,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((256,), "int32")
            idx = T.alloc_shared((8,), "int32")
            out = T.alloc_shared((128,), "int32")
            T.copy(A, a)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    p = T.alloc_var("int32")
                    p = idx[0]
                    out[j] = a[p + j]
            T.copy(out, C)

    with capture_passes() as stages:
        tilelang.lower(main, target="pto")
    (gather,) = calls(stages["VectorizeParallelToPTO_after"], "tl.vmi.vgather")
    assert gather.args[0].args[0].buffer.name == "a"


@pytest.mark.pto
@pytest.mark.parametrize("uniform", [True, False])
def test_parallel_write_to_vf_local(uniform):
    @T.prim_func
    def main(C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            out = T.alloc_shared((128,), "int32")
            with T.SimdVF(lanes=128):
                p = T.alloc_local((1,), "int32")
                for j in T.Parallel(128):
                    p[0] = 0 if uniform else j
                    out[j] = p[0]
            T.copy(out, C)

    with capture_passes() as stages:
        tilelang.lower(main, target="pto")
    ir = stages["VectorizeParallelToPTO_after"]
    (store,) = calls(ir, "tl.vmi.vstore")
    value = store.args[0]
    assert isinstance(value, tirx.BufferLoad)
    assert value.buffer.scope() == "local.var" and value.dtype == "int32x128"


@pytest.mark.pto
def test_local_index_between_parallel_layers():
    @T.prim_func
    def main(A: T.Tensor((2, 256), "int32"), C: T.Tensor((2, 128), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((2, 256), "int32")
            out = T.alloc_shared((2, 128), "int32")
            T.copy(A, a)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(2):
                    p = T.alloc_var("int32")
                    for j in T.Parallel(128):
                        out[i, j] = a[i, p + j]
            T.copy(out, C)

    with capture_passes() as stages:
        tilelang.lower(main, target="pto")
    ir = stages["VectorizeParallelToPTO_after"]
    (load,) = calls(ir, "tl.vmi.vload")
    assert load.args[0].args[0].buffer.name == "a" and not calls(ir, "tl.vmi.vgather")
