"""Automatic Parallel gather/scatter kernels, IR contracts, and diagnostics."""

from contextlib import contextmanager
import os
from pathlib import Path

import pytest

import tilelang
import tilelang.ascend.language as T
from tilelang import tvm
from tilelang.ascend import transform as ascend_transform
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower


@T.prim_func
def gather_f32(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
    with T.Kernel(1):
        a = T.alloc_shared((256,), "float32")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.copy(A, a)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                y[i] = a[idx[i]]
        T.copy(y, C)


@T.prim_func
def gather_f16_tail(A: T.Tensor((256,), "float16"), I: T.Tensor((256,), "int16"), C: T.Tensor((256,), "float16")):
    with T.Kernel(1):
        table = T.alloc_shared((256,), "float16")
        idx = T.alloc_shared((256,), "int16")
        y = T.alloc_shared((256,), "float16")
        T.copy(A, table)
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(150):
                y[i] = table[idx[i]]
        T.copy(y, C)


@T.prim_func
def scatter_f32(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        idx = T.alloc_shared((256,), "int32")
        dst = T.alloc_shared((256,), "float32")
        T.copy(A, x)
        T.copy(I, idx)
        T.copy(C, dst)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                dst[idx[i]] = x[i]
        T.copy(dst, C)


@T.prim_func
def stride2(A: T.Tensor((256,), "float32"), C: T.Tensor((512,), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        dst = T.alloc_shared((512,), "float32")
        T.copy(A, x)
        T.copy(C, dst)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                dst[2 * i + 1] = x[i]
        T.copy(dst, C)


@T.prim_func
def saved_index(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
    with T.Kernel(1):
        table = T.alloc_shared((256,), "float32")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.copy(A, table)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                old = idx[i]
                idx[i] = i + 1
                y[i] = table[old]
        T.copy(y, C)


@T.prim_func
def dynamic_row(A: T.Tensor((4, 256), "float32"), I: T.Tensor((4,), "int32"), C: T.Tensor((4, 256), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((4, 256), "float32")
        row = T.alloc_shared((4,), "int32")
        y = T.alloc_shared((4, 256), "float32")
        T.copy(A, x)
        T.copy(I, row)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = x[row[i], j]
        T.copy(y, C)


@T.prim_func
def column_gather(A: T.Tensor((4, 256), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((4, 256), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((4, 256), "float32")
        col = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((4, 256), "float32")
        T.copy(A, x)
        T.copy(I, col)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = x[i, col[j]]
        T.copy(y, C)


@T.prim_func
def strided_view(A: T.Tensor((800,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
    with T.Kernel(1):
        raw = T.alloc_shared((800,), "float32")
        view = tvm.tirx.decl_buffer((2, 256), "float32", data=raw.data, strides=(512, 1), elem_offset=32, scope="shared.dyn")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.copy(A, raw)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                y[i] = view[1, idx[i]]
        T.copy(y, C)


@T.prim_func
def versioned(A: T.Tensor((4, 256), "float32"), I: T.Tensor((4, 256), "int32"), C: T.Tensor((4, 256), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.annotate_buffer_versions({x: 2, idx: 2, y: 2})
        for t in T.Pipelined(4, num_stages=2):
            T.copy(A[t, :], x)
            T.copy(I[t, :], idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(256):
                    y[i] = x[idx[i]]
            T.copy(y, C[t, :])


def padded_version_kernel(kind):
    gather = kind == "gather"
    input_width = 264 if gather else 128
    output_width = 128 if gather else 264
    input_extent = 257 if gather else 128
    output_extent = 128 if gather else 257

    @T.prim_func
    def main(A: T.Tensor((4, input_width), "float32"), I: T.Tensor((4, 128), "int32"), C: T.Tensor((4, output_width), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((input_extent,), "float32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((output_extent,), "float32")
            T.annotate_buffer_versions({x: 2, idx: 2, y: 2})
            for t in T.Pipelined(4, num_stages=2):
                T.copy(A[t, :input_extent], x)
                T.copy(I[t, :], idx)
                if not gather:
                    T.copy(C[t, :output_extent], y)
                with T.SimdVF(lanes=128):
                    for i in T.Parallel(128):
                        if gather:
                            y[i] = x[idx[i]]
                        else:
                            y[idx[i]] = x[i]
                T.copy(y, C[t, :output_extent])

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_padded_version_uses_one_slot_for_indexed_access(kind):
    _, captured = lower_case(f"padded_version_{kind}", padded_version_kernel(kind))
    (call,) = calls(captured["VectorizeParallelToPTO_after"], f"tl.vmi.v{kind}")
    pointer = call.args[0 if kind == "gather" else 1]
    origin, extent, _ = pointer.args
    assert [int(dim) for dim in origin.buffer.shape] == [2, 257]
    assert not isinstance(origin.indices[0], tvm.tirx.IntImm)
    assert int(origin.indices[1]) == 0
    assert int(extent) == 257


def padded_version_view_gather(origin):
    @T.prim_func
    def main(A: T.Tensor((2, 264), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((2, 257), "float32")
            T.annotate_manual_multi_buffer(x)
            idx = T.alloc_shared((128,), "int32")
            out = T.alloc_shared((128,), "float32")
            view = tvm.tirx.decl_buffer((2, 128), "float32", strides=(257, 1), elem_offset=origin, data=x.data, scope="shared.dyn")
            T.copy(A[0, :257], x[0, :])
            T.copy(A[1, :257], x[1, :])
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    out[i] = view[0, idx[i]]
            T.copy(out, C)

    return main


@pytest.mark.pto
def test_indexed_view_cannot_span_padded_version_slots():
    with pytest.raises(tvm.error.InternalError, match="single version slot"):
        lower_case("cross_slot_view", padded_version_view_gather(256))


@T.prim_func
def nested_gather(
    A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), J: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")
):
    with T.Kernel(1):
        table = T.alloc_shared((256,), "float32")
        idx0 = T.alloc_shared((256,), "int32")
        idx1 = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.copy(A, table)
        T.copy(I, idx0)
        T.copy(J, idx1)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                y[i] = table[idx1[idx0[i]]]
        T.copy(y, C)


@T.prim_func
def store_then_gather(A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        work = T.alloc_shared((256,), "float32")
        alias = tvm.tirx.decl_buffer((256,), "float32", data=work.data, strides=(1,), scope="shared.dyn")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((256,), "float32")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(256):
                work[i] = x[i]
            for i in T.Parallel(256):
                y[i] = alias[idx[i]]
        T.copy(y, C)


@T.prim_func
def rejected_fragment(A: T.Tensor((128,), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "float32")):
    with T.Kernel(1):
        a = T.alloc_shared((128,), "float32")
        idx = T.alloc_shared((128,), "int32")
        frag = T.alloc_fragment((128,), "float32")
        T.copy(A, a)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(128):
                frag[i] = a[idx[i]]
        T.copy(frag, C)


@T.prim_func
def wide_window(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "float16")):
    with T.Kernel(1):
        table = T.alloc_shared((70000,), "float16")
        idx = T.alloc_shared((128,), "int32")
        y = T.alloc_shared((128,), "float16")
        T.copy(A, table)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(128):
                y[i] = table[idx[i]]
        T.copy(y, C)


# Parameterized kernels exercise native dtype widths and tail masks.


def indexed_kernel(kind="gather", dtype="float32", lanes=128, extent=256, *, manual_sync=False, index_dtype=None):
    padded = (extent + lanes - 1) // lanes * lanes
    owner_size = max(256, padded)
    index_dtype = index_dtype or ("int16" if dtype in ("float16", "bfloat16", "int16", "uint16") else "int32")

    @T.prim_func
    def main(A: T.Tensor((owner_size,), dtype), I: T.Tensor((padded,), index_dtype), C: T.Tensor((owner_size,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((owner_size,), dtype)
            idx = T.alloc_shared((padded,), index_dtype)
            y = T.alloc_shared((owner_size,), dtype)
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            if manual_sync:
                T.ascend_set_flag("MTE2_V", 0)
                T.ascend_wait_flag("MTE2_V", 0)
            with T.SimdVF(lanes=lanes):
                for i in T.Parallel(extent):
                    if kind == "gather":
                        y[i] = x[idx[i]]
                    else:
                        y[idx[i]] = x[i]
            if manual_sync:
                T.ascend_set_flag("V_MTE3", 0)
                T.ascend_wait_flag("V_MTE3", 0)
            T.copy(y, C)

    return main


DESIGN_CASES = {
    "G1_gather_f32": gather_f32,
    "G2_gather_f16_tail": gather_f16_tail,
    "S1_scatter_f32": scatter_f32,
    "S3_stride2": stride2,
    "M1_saved_index": saved_index,
    "U2_dynamic_row": dynamic_row,
    "D2_column_gather": column_gather,
    "V1_strided_view": strided_view,
    "V2_versioned": versioned,
    "G3_nested_gather": nested_gather,
    "O1_alias_dependency": store_then_gather,
}


@contextmanager
def capture_passes():
    captured = {}
    originals = {}
    for name in ("VerifyParallelToPTO", "VectorizeParallelToPTO"):
        original = getattr(ascend_transform, name)
        originals[name] = original

        def factory(original=original, name=name):
            transform = original()

            def run(mod):
                captured[name + "_before"] = mod
                result = transform(mod)
                captured[name + "_after"] = result
                return result

            return run

        setattr(ascend_transform, name, factory)
    try:
        yield captured
    finally:
        for name, original in originals.items():
            setattr(ascend_transform, name, original)


def dump_evidence(name, captured, source=None):
    root = os.environ.get("TILELANG_GS_EVIDENCE_DIR")
    if root is None:
        return
    path = Path(root)
    path.mkdir(parents=True, exist_ok=True)
    for stage, mod in captured.items():
        (path / f"{name}.{stage}.tir").write_text(mod.script())
    if source is not None:
        (path / f"{name}.ptodsl.py").write_text(source)


def lower_case(name, func, *, auto_schedule=True):
    target = normalize_pto_target("pto")
    with capture_passes() as captured:
        try:
            with target, tvm.transform.PassContext(config={tilelang.PassConfigKey.TL_ENABLE_AUTO_SCHEDULE: auto_schedule}):
                artifact = lower(func, target=target)
        finally:
            dump_evidence(name, captured)
    dump_evidence(name, captured, artifact.kernel_source)
    return artifact, captured


def calls(mod, op_name):
    result = []
    for func in mod.functions.values():
        tvm.tirx.stmt_functor.post_order_visit(
            func.body,
            lambda node: result.append(node) if isinstance(node, tvm.tirx.Call) and getattr(node.op, "name", "") == op_name else None,
        )
    return result


def binding_values(mod):
    bindings = {}
    for func in mod.functions.values():
        tvm.tirx.stmt_functor.post_order_visit(
            func.body, lambda node: bindings.update({node.var: node.value}) if isinstance(node, tvm.tirx.Bind) else None
        )
    return bindings


def assert_uint16_offset_cast(mod, kind, source_dtype="int32"):
    (indexed,) = calls(mod, f"tl.vmi.v{kind}")
    cast = binding_values(mod)[indexed.args[-2]]
    assert cast.op.name == "tl.vmi.vcvt" and str(cast.dtype) == "uint16x128"
    assert str(cast.args[0].dtype) == f"{source_dtype}x128"


@T.prim_func
def transpose_2d(A: T.Tensor((4, 256), "float32"), C: T.Tensor((256, 4), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((4, 256), "float32")
        # Keep UB-to-GM copy row starts 32-byte aligned.
        y = T.alloc_shared((256, 8), "float32")
        T.copy(A, x)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(256, 4):
                y[i, j] = x[j, i]
        T.copy(y[:, :4], C)


@T.prim_func
def nested_index_candidate(A: T.Tensor((16384,), "float32"), I: T.Tensor((128, 128), "int32"), C: T.Tensor((128, 128), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((16384,), "float32")
        idx = T.alloc_shared((128, 128), "int32")
        y = T.alloc_shared((128, 128), "float32")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=64):
            for i, j in T.Parallel(128, 128):
                y[i, j] = x[idx[j, i]]
        T.copy(y, C)


def candidate_ranking_kernel(kind):
    @T.prim_func
    def main(A: T.Tensor((128, 128), "float32"), C: T.Tensor((2, 128, 128), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128, 128), "float32")
            y = T.alloc_shared((2, 128, 128), "float32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                for i, j in T.Parallel(128, 128):
                    if kind == "load_count":
                        y[0, i, j] = x[j, i] + x[i, j]
                        y[1, i, j] = x[j, i]
                    elif kind == "store_count":
                        y[0, j, i] = x[j, i] + x[i, j]
                        y[1, j, i] = 1.0
                    elif kind == "equal_counts":
                        y[0, i, j] = x[j, i] + x[i, j]
                        y[1, j, i] = 1.0
                    elif kind == "scatter_count":
                        y[0, j, i] = x[i, j]
                    elif kind == "ordinary_inner":
                        y[0, i, j] = x[i, j]
                    else:
                        y[0, j, i] = x[j, i]
            T.copy(y, C)

    return main


def degenerate_candidate_kernel(outer, stride):
    rows, columns = (128, 1) if outer else (1, 128)

    @T.prim_func
    def main(C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            y = T.alloc_shared((256,), "float32")
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                for i, j in T.Parallel(rows, columns):
                    y[stride * (i + j)] = 1.0
            T.copy(y, C)

    return main


def assert_vector_axis(mod, axis):
    layouts = []
    for func in mod.functions.values():
        tvm.tirx.stmt_functor.post_order_visit(
            func.body,
            lambda node: (
                layouts.append(node.annotations["pto_parallel_loop_layout"])
                if isinstance(node, tvm.tirx.For) and "pto_parallel_loop_layout" in node.annotations
                else None
            ),
        )
    assert len(layouts) == 1
    analyzer = tvm.arith.Analyzer()
    assert int(analyzer.simplify(layouts[0].map_forward_thread([1, 0])[0])) == int(axis == 0)
    assert int(analyzer.simplify(layouts[0].map_forward_thread([0, 1])[0])) == int(axis == 1)


@pytest.mark.pto
def test_transpose_prefers_fewer_iterations():
    _, captured = lower_case("transpose_2d", transpose_2d)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    after = captured["VectorizeParallelToPTO_after"]
    assert not calls(after, "tl.vmi.vgather")
    assert len(calls(after, "tl.vmi.vload")) == 1
    assert len(calls(after, "tl.vmi.vscatter")) == 1
    loops = {}
    for func in after.functions.values():
        tvm.tirx.stmt_functor.post_order_visit(
            func.body,
            lambda node: loops.update({node.loop_var.name: int(node.extent)}) if isinstance(node, tvm.tirx.For) else None,
        )
    assert loops == {"j": 4, "q": 2}, "i-axis vectorization must execute 8 vector iterations instead of 256"


@pytest.mark.pto
def test_2d_candidate_counts_nested_index_loads():
    _, captured = lower_case("candidate_nested_index", nested_index_candidate)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    after = captured["VectorizeParallelToPTO_after"]
    assert len(calls(after, "tl.vmi.vgather")) == 2
    assert not calls(after, "tl.vmi.vscatter")
    assert not calls(after, "tl.vmi.vload")


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind,axis,gathers,scatters",
    [
        ("load_count", 1, 2, 0),
        ("store_count", 0, 1, 0),
        ("equal_counts", 1, 1, 1),
        ("scatter_count", 0, 1, 0),
        ("ordinary_inner", 1, 0, 0),
        ("ordinary_outer", 0, 0, 0),
    ],
)
def test_2d_candidate_ranking(kind, axis, gathers, scatters):
    _, captured = lower_case(f"candidate_{kind}", candidate_ranking_kernel(kind))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    after = captured["VectorizeParallelToPTO_after"]
    assert len(calls(after, "tl.vmi.vgather")) == gathers
    assert len(calls(after, "tl.vmi.vscatter")) == scatters


@pytest.mark.pto
@pytest.mark.parametrize("outer", [True, False])
@pytest.mark.parametrize("stride", [1, 2])
def test_equal_indexed_counts_preserve_degenerate_axis_rule(outer, stride):
    _, captured = lower_case(f"candidate_degenerate_{outer}_{stride}", degenerate_candidate_kernel(outer, stride))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0 if outer else 1)


@pytest.mark.pto
@pytest.mark.parametrize("name", DESIGN_CASES)
def test_design_case_uses_real_parallel_lowering(name):
    artifact, captured = lower_case(name, DESIGN_CASES[name])
    assert "VectorizeParallelToPTO_after" in captured
    after = captured["VectorizeParallelToPTO_after"]
    for func in after.functions.values():
        assert tvm.tirx.analysis.verify_ssa(func), "generated VMI binds must preserve SSA"
        definitions = list(func.params) + [buffer.data for buffer in func.buffer_map.values()]
        assert not tvm.tirx.analysis.undefined_vars(func.body, definitions), "conversion must consume source loop and proof variables"
    gather = calls(after, "tl.vmi.vgather")
    scatter = calls(after, "tl.vmi.vscatter")
    if name == "U2_dynamic_row":
        assert not gather and not scatter
    elif name in ("S1_scatter_f32", "S3_stride2"):
        assert scatter
    else:
        assert gather
    if name == "V2_versioned":
        start, extent, _ = gather[0].args[0].args
        assert not isinstance(start.indices[0], tvm.tirx.IntImm)
        assert int(extent) == 256 and int(gather[0].args[1]) == 0
    assert artifact.kernel_source
    assert not calls(after, "tl.vmi.vinterpret_cast"), "the PTOAS DSL normalizes same-width offset signedness"
    for call in gather:
        assert len(call.args) == 4
        assert str(call.args[2].dtype) in ("int16x128", "uint16x128", "int32x128", "uint32x128")
        assert str(call.args[3].dtype) == "boolx128"
    for call in scatter:
        assert len(call.args) == 5
        assert str(call.args[3].dtype) in ("int16x128", "uint16x128", "int32x128", "uint32x128")
        assert str(call.args[4].dtype) == "boolx128"


def single_iteration_constant_kernel(dtype):
    @T.prim_func
    def main(C: T.Tensor((256,), dtype), k: T.int32):
        with T.Kernel(1):
            y = T.alloc_shared((256,), dtype)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for _ in T.Parallel(1):
                    y[k] = T.cast(5, dtype)
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("dtype", ["float8_e4m3fn", "float16", "int16"])
def test_single_iteration_constant_uses_point_store(dtype):
    _, captured = lower_case(f"single_iteration_constant_{dtype}", single_iteration_constant_kernel(dtype))
    after = captured["VectorizeParallelToPTO_after"]
    assert not calls(after, "tl.vmi.vscatter")
    (store,) = calls(after, "tl.vmi.vstore")
    value, pointer, offset = store.args
    assert str(value.dtype) == dtype and int(pointer.args[1]) == 1 and int(offset) == 0


@pytest.mark.pto
@pytest.mark.parametrize("lanes,dtype", [(64, "float32"), (128, "float16"), (256, "bfloat16")])
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_indexed_dtype_width_and_tail(lanes, dtype, kind):
    _, captured = lower_case(f"{kind}_{dtype}_{lanes}_tail", indexed_kernel(kind, dtype, lanes, lanes + 2))
    after = captured["VectorizeParallelToPTO_after"]
    (operation,) = calls(after, f"tl.vmi.v{kind}")
    offsets, mask = operation.args[-2:]
    assert str(offsets.dtype) == f"{'int16' if dtype != 'float32' else 'int32'}x{lanes}"
    bindings = binding_values(after)
    load = bindings[offsets]
    assert load.op.name == "tl.vmi.vload" and load.args[0].args[0].buffer.name == "idx"
    assert bindings[mask].op.name == "tl.vmi.create_mask"


@pytest.mark.pto
def test_loaded_index_keeps_its_definition_value():
    _, captured = lower_case("saved_index_identity", saved_index)
    after = captured["VectorizeParallelToPTO_after"]
    index_loads = []
    for call in calls(after, "tl.vmi.vload"):
        ptr = call.args[0]
        if (
            getattr(ptr.op, "name", "") == "tl.access_ptr"
            and isinstance(ptr.args[0], tvm.tirx.BufferLoad)
            and ptr.args[0].buffer.name == "idx"
        ):
            index_loads.append(call)
    assert len(index_loads) == 1, "the old Bind must not reload idx after its store"


@pytest.mark.pto
@pytest.mark.parametrize("auto_schedule", [True, False])
def test_indexed_path_respects_schedule_switch(auto_schedule):
    func = indexed_kernel(manual_sync=not auto_schedule)
    artifact, captured = lower_case(f"gather_schedule_{auto_schedule}", func, auto_schedule=auto_schedule)
    assert calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vgather")
    assert "pto.set_flag(" in artifact.kernel_source and "pto.wait_flag(" in artifact.kernel_source


@pytest.mark.pto
def test_fragment_is_rejected():
    with pytest.raises(Exception, match=r"local.fragment|Fragment|only UB"):
        lower_case("rejected_fragment", rejected_fragment)


@pytest.mark.pto
def test_b16_wide_window_warns_before_converting_loaded_offsets(capfd):
    _, captured = lower_case("wide_window", wide_window)
    assert_uint16_offset_cast(captured["VectorizeParallelToPTO_after"], "gather")
    warning = capfd.readouterr().err
    assert warning.count("B8/B16 vgather on buffer `table`") == 1
    assert "uint16 with vcvt" in warning and "silent truncation" in warning
    assert "safe scalar base" in warning and "[0, 65535]" in warning


@pytest.mark.pto
@pytest.mark.parametrize("access_kind", ["load", "store"])
def test_explicit_access_predicate_remains_outside_gather_scatter_scope(access_kind):
    func = indexed_kernel()

    def rewrite(node):
        if access_kind == "store" and isinstance(node, tvm.tirx.BufferStore) and node.buffer.name == "y":
            return tvm.tirx.BufferStore(node.buffer, node.value, node.indices, predicate=node.indices[0] < 64)
        if access_kind == "load" and isinstance(node, tvm.tirx.BufferLoad) and node.buffer.name == "idx":
            return tvm.tirx.BufferLoad(node.buffer, node.indices, predicate=node.indices[0] < 64)
        return None

    body = tvm.tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.BufferLoad", "tirx.BufferStore"])
    buffer = "y" if access_kind == "store" else "idx"
    diagnostic = rf"buffer `{buffer}` has a non-trivial access predicate"
    with pytest.raises(Exception, match=diagnostic):
        lower_case(f"rejected_{access_kind}_predicate", func.with_body(body))


def saved_offset_kernel():
    @T.prim_func
    def main(A: T.Tensor((256,), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "float32")):
        with T.Kernel(1):
            table = T.alloc_shared((256,), "float32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128,), "float32")
            T.copy(A, table)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    old = idx[i]
                    idx[i] = 0
                    y[i] = table[old + i]
            T.copy(y, C)

    return main


@pytest.mark.pto
def test_saved_varying_index_is_not_a_scalar_contiguous_base():
    _, captured = lower_case("saved_varying_plus_coordinate", saved_offset_kernel())
    after = captured["VectorizeParallelToPTO_after"]
    assert calls(after, "tl.vmi.vgather"), "the loaded Bind varies by lane even when added to a contiguous coordinate"


def b16_rebased_window_kernel():
    @T.prim_func
    def main(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((128,), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((70000,), "float16")
            view = tvm.tirx.decl_buffer((256,), "float16", data=raw.data, elem_offset=66000, scope="shared.dyn")
            idx = T.alloc_shared((128,), "uint16")
            y = T.alloc_shared((128,), "float16")
            T.copy(A, raw)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    y[i] = view[idx[i]]
            T.copy(y, C)

    return main


@pytest.mark.pto
def test_b16_window_keeps_native_relative_index():
    _, captured = lower_case("b16_rebased_window", b16_rebased_window_kernel())
    gathered = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vgather")
    assert len(gathered) == 1
    assert int(gathered[0].args[1]) == 66000
    assert str(gathered[0].args[2].dtype) == "uint16x128"
    assert not calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vcvt")


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("extent", [22, 128, 150, 256, 278])
def test_indexed_chunks_use_direct_offsets_and_active_mask(kind, extent):
    artifact, captured = lower_case(f"unified_{kind}_{extent}", indexed_kernel(kind, lanes=128, extent=extent))
    mod = captured["VectorizeParallelToPTO_after"]
    loops = []
    for func in mod.functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, lambda node: loops.append(node) if isinstance(node, tvm.tirx.For) else None)
    has_tail = extent % 128 != 0
    assert [int(loop.extent) for loop in loops] == [(extent + 127) // 128]
    masks = calls(mod, "tl.vmi.create_mask")
    assert len(masks) == 1
    if has_tail:
        assert isinstance(masks[0].args[0], tvm.tirx.BufferLoad), "the loop mask uses remaining for full and tail chunks"
        assert masks[0].args[0].buffer.name.startswith("remaining")
    else:
        assert int(masks[0].args[0]) == 128
    assert not calls(mod, "tl.vmi.vsel")
    assert not calls(mod, "tl.vmi.vbrc")
    (operation,) = calls(mod, f"tl.vmi.v{kind}")
    bindings = binding_values(mod)
    assert bindings[operation.args[-1]].same_as(masks[0])
    assert artifact.kernel_source


def mixed_indexed_units_kernel():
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
                for i in T.Parallel(150):
                    y[i] = x[idx[i]] + x[i]
                for j in T.Parallel(256):
                    y[j] = x[idx[j]] + y[j]
                for k in T.Parallel(150):
                    y[k] = y[k] + x[idx[k]]
            T.copy(y, C)

    return main


@pytest.mark.pto
def test_sequential_indexed_units_choose_masks_independently():
    _, captured = lower_case("mixed_indexed_units", mixed_indexed_units_kernel())
    mod = captured["VectorizeParallelToPTO_after"]
    loops = []
    for func in mod.functions.values():
        tvm.tirx.stmt_functor.post_order_visit(func.body, lambda node: loops.append(node) if isinstance(node, tvm.tirx.For) else None)
    assert len(loops) == 3 and all(int(loop.extent) == 2 for loop in loops)
    bindings = binding_values(mod)
    for loop, has_tail in zip(loops, (True, False, True)):
        operations = []
        tvm.tirx.stmt_functor.post_order_visit(
            loop.body, lambda node, operations=operations: operations.append(node) if isinstance(node, tvm.tirx.Call) else None
        )
        names = [node.op.name for node in operations]
        assert "tl.vmi.vsel" not in names and "tl.vmi.vbrc" not in names
        assert names.count("tl.vmi.create_mask") == int(has_tail)
        gather = next(node for node in operations if node.op.name == "tl.vmi.vgather")
        add = next(node for node in operations if node.op.name == "tl.vmi.vadd")
        store = next(node for node in operations if node.op.name == "tl.vmi.vstore")
        assert gather.args[3].same_as(add.args[2]) and gather.args[3].same_as(store.args[3])
        mask = bindings[gather.args[3]]
        assert mask.op.name == "tl.vmi.create_mask"
        if has_tail:
            assert isinstance(mask.args[0], tvm.tirx.BufferLoad) and mask.args[0].buffer.name.startswith("remaining")
        else:
            assert int(mask.args[0]) == 128


def indexed_2d_tail_kernel(kind="gather"):
    @T.prim_func
    def main(A: T.Tensor((3, 256), "float32"), I: T.Tensor((3, 256), "int32"), C: T.Tensor((3, 256), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((3, 256), "float32")
            idx = T.alloc_shared((3, 256), "int32")
            y = T.alloc_shared((3, 256), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(3, 150):
                    if kind == "gather":
                        y[i, j] = x[i, idx[i, j]]
                    else:
                        y[i, idx[i, j]] = x[i, j]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_2d_indexed_tail_uses_direct_offsets_and_active_mask(kind):
    _, captured = lower_case(f"unified_2d_{kind}", indexed_2d_tail_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    assert not calls(mod, "tl.vmi.vsel")
    masks = calls(mod, "tl.vmi.create_mask")
    assert len(masks) == 1 and isinstance(masks[0].args[0], tvm.tirx.BufferLoad)
    assert masks[0].args[0].buffer.name.startswith("remaining")
    (operation,) = calls(mod, f"tl.vmi.v{kind}")
    assert binding_values(mod)[operation.args[-1]].same_as(masks[0])


def saved_index_loop_kernel():
    @T.prim_func
    def main(A: T.Tensor((384,), "float32"), I: T.Tensor((384,), "int32"), C: T.Tensor((384,), "float32")):
        with T.Kernel(1):
            table = T.alloc_shared((384,), "float32")
            idx = T.alloc_shared((384,), "int32")
            y = T.alloc_shared((384,), "float32")
            T.copy(A, table)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(278):
                    old = idx[i]
                    idx[i] = 0
                    y[i] = table[old]
            T.copy(y, C)

    return main


@pytest.mark.pto
def test_unified_loop_keeps_the_saved_index_definition():
    _, captured = lower_case("unified_saved_index", saved_index_loop_kernel())
    mod = captured["VectorizeParallelToPTO_after"]
    index_loads = [call for call in calls(mod, "tl.vmi.vload") if call.args[0].args[0].buffer.name == "idx"]
    assert len(index_loads) == 1, "every loop iteration reads the old index only at its definition"
    (gather,) = calls(mod, "tl.vmi.vgather")
    assert isinstance(gather.args[2], tvm.tirx.Var) and gather.args[2].name == "old"


def handwritten_signed_offset_kernel(kind="gather", index_dtype="int32", payload_dtype="float32", owner_size=256, *, compact=False):
    source_size = 128 if compact and kind == "scatter" else owner_size
    output_size = 128 if compact and kind == "gather" else owner_size

    @T.prim_func
    def main(A: T.Tensor((source_size,), payload_dtype), I: T.Tensor((128,), index_dtype), C: T.Tensor((output_size,), payload_dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((source_size,), payload_dtype)
            idx = T.alloc_shared((128,), index_dtype)
            y = T.alloc_shared((output_size,), payload_dtype)
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                mask = T.vmi.create_mask(128, size=128)
                offsets = T.vmi.vload(idx[0], size=128)
                if kind == "gather":
                    value = T.vmi.vgather(x[0], offsets, mask, pmode="zero")
                    T.vmi.vstore(value, y[0], mask)
                else:
                    value = T.vmi.vload(x[0], size=128)
                    T.vmi.vscatter(value, y[0], offsets, mask)
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize(
    "index_dtype,payload_dtype", [("int32", "float32"), ("int16", "float16"), ("int8", "float32"), ("int8", "float16")]
)
def test_handwritten_signed_offsets_reach_ptoas_without_tilelang_reinterpret(kind, index_dtype, payload_dtype):
    artifact = lower(handwritten_signed_offset_kernel(kind, index_dtype, payload_dtype), target="pto")
    assert "pto.vmi.vinterpret_cast(" not in artifact.kernel_source
    assert "pto.vmi.vgather(" in artifact.kernel_source or "pto.vmi.vscatter(" in artifact.kernel_source


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("index_dtype", ["int8", "uint8", "int16", "uint16"])
@pytest.mark.parametrize("extent", [256, 278])
def test_native_narrow_index_does_not_round_trip_through_int32(kind, index_dtype, extent):
    artifact, captured = lower_case(
        f"native16_{kind}_{index_dtype}_{extent}",
        indexed_kernel(kind, "float16", 128, extent, index_dtype=index_dtype),
    )
    mod = captured["VectorizeParallelToPTO_after"]
    assert not calls(mod, "tl.vmi.vcvt"), "native B16 offsets must not widen then narrow"
    assert not calls(mod, "tl.vmi.vinterpret_cast"), "signedness belongs to the PTOAS DSL"
    op = "tl.vmi.vgather" if kind == "gather" else "tl.vmi.vscatter"
    offset_arg = 2 if kind == "gather" else 3
    operations = calls(mod, op)
    assert operations
    assert all(str(call.args[offset_arg].dtype) == f"{index_dtype}x128" for call in operations)
    assert "pto.vmi.vcvt(" not in artifact.kernel_source


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("index_dtype", ["int8", "uint8", "int16", "uint16"])
@pytest.mark.parametrize("extent", [256, 150])
def test_b32_memory_delegates_native_index_widening_to_dsl(kind, index_dtype, extent):
    artifact, captured = lower_case(
        f"b32_native16_{kind}_{index_dtype}_{extent}", indexed_kernel(kind, "float32", 128, extent, index_dtype=index_dtype)
    )
    mod = captured["VectorizeParallelToPTO_after"]
    assert not calls(mod, "tl.vmi.vcvt"), "PTOAS normalizes native 16-bit offsets before widening to ui32"
    assert not calls(mod, "tl.vmi.vinterpret_cast")
    operations = calls(mod, "tl.vmi.vgather" if kind == "gather" else "tl.vmi.vscatter")
    offset_arg = 2 if kind == "gather" else 3
    assert all(str(call.args[offset_arg].dtype) == f"{index_dtype}x128" for call in operations)
    assert "pto.vmi.vcvt(" not in artifact.kernel_source


def explicit_wide_index_kernel(kind="gather", payload_dtype="float32"):
    @T.prim_func
    def main(A: T.Tensor((256,), payload_dtype), I: T.Tensor((256,), "int16"), C: T.Tensor((256,), payload_dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((256,), payload_dtype)
            idx = T.alloc_shared((256,), "int16")
            y = T.alloc_shared((256,), payload_dtype)
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(150):
                    if kind == "gather":
                        y[i] = x[T.Cast("int32", idx[i])]
                    else:
                        y[T.Cast("int32", idx[i])] = x[i]
            T.copy(y, C)

    return main


def explicit_narrow_index_kernel(kind="gather", extent=150):
    @T.prim_func
    def main(A: T.Tensor((256,), "float16"), I: T.Tensor((256,), "int32"), C: T.Tensor((256,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float16")
            idx = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((256,), "float16")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    if kind == "gather":
                        y[i] = x[T.Cast("uint16", idx[i])]
                    else:
                        y[T.Cast("uint16", idx[i])] = x[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("index_dtype", ["int32", "uint32"])
@pytest.mark.parametrize("extent", [256, 150])
def test_b16_access_silently_narrows_loaded_offsets(kind, index_dtype, extent, capfd):
    _, captured = lower_case(
        f"implicit_narrow_{kind}_{index_dtype}_{extent}",
        indexed_kernel(kind, "float16", 128, extent, index_dtype=index_dtype),
    )
    assert_uint16_offset_cast(captured["VectorizeParallelToPTO_after"], kind, index_dtype)
    assert "[VectorizeParallelToPTO]" not in capfd.readouterr().err


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_b16_access_preserves_explicit_source_narrowing(kind):
    _, captured = lower_case(f"explicit_narrow_{kind}", explicit_narrow_index_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    assert_uint16_offset_cast(mod, kind)
    assert len(calls(mod, "tl.vmi.vcvt")) == 1


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_b16_access_does_not_erase_explicit_source_widening(kind):
    _, captured = lower_case(f"explicit_wide_{kind}", explicit_wide_index_kernel(kind, "float16"))
    mod = captured["VectorizeParallelToPTO_after"]
    assert [str(call.dtype) for call in calls(mod, "tl.vmi.vcvt")] == ["int32x128", "uint16x128"]
    assert_uint16_offset_cast(mod, kind)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_explicit_source_index_widening_is_preserved(kind):
    _, captured = lower_case(f"b32_explicit_widen_{kind}", explicit_wide_index_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    conversions = calls(mod, "tl.vmi.vcvt")
    assert len(conversions) == 1 and str(conversions[0].dtype) == "int32x128"


def native16_offset_view_kernel(kind="gather", payload_dtype="float16", owner_size=40400):
    source_size = owner_size if kind == "gather" else 384
    output_size = 384 if kind == "gather" else owner_size

    @T.prim_func
    def main(A: T.Tensor((source_size,), payload_dtype), I: T.Tensor((384,), "uint16"), C: T.Tensor((output_size,), payload_dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((source_size,), payload_dtype)
            idx = T.alloc_shared((384,), "uint16")
            y = T.alloc_shared((output_size,), payload_dtype)
            x_view = tvm.tirx.decl_buffer((384,), payload_dtype, data=x.data, elem_offset=40000, scope="shared.dyn")
            y_view = tvm.tirx.decl_buffer((384,), payload_dtype, data=y.data, elem_offset=40000, scope="shared.dyn")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(278):
                    if kind == "gather":
                        y[i] = x_view[idx[i]]
                    else:
                        y_view[idx[i]] = x[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize(
    "payload_dtype,owner_size,expected_base",
    [("int8", 65536, 0), ("int8", 65537, 40000), ("float16", 65536, 0), ("float16", 65537, 40000), ("float32", 40400, 0)],
)
def test_native16_view_origin_depends_on_allocation_capacity(kind, payload_dtype, owner_size, expected_base):
    # Every view contains 384 elements. The backing allocation determines
    # whether a uint16 instruction offset can cover the entire buffer.
    kernel = native16_offset_view_kernel(kind, payload_dtype, owner_size)
    _, captured = lower_case(f"native16_{kind}_{payload_dtype}_{owner_size}_offset_view", kernel)
    mod = captured["VectorizeParallelToPTO_after"]
    (indexed,) = calls(mod, f"tl.vmi.v{kind}")
    assert int(indexed.args[-3]) == expected_base
    bindings = binding_values(mod)
    offset = bindings[indexed.args[-2]]
    if expected_base:
        assert offset.op.name == "tl.vmi.vload" and str(offset.dtype) == "uint16x128"
        assert not calls(mod, "tl.vmi.vadd")
        return
    if payload_dtype != "float32":
        assert_uint16_offset_cast(mod, kind)
        offset = bindings[offset.args[0]]
    assert offset.op.name == "tl.vmi.vadd" and str(offset.dtype) == "int32x128"
    assert int(bindings[offset.args[1]].args[0]) == 40000


PACKED_VIEWS = [("float4_e2m1fn", 512, "uint8"), ("uint8", 512, "uint16"), ("uint16", 512, "uint32"), ("uint16", 128, "uint8")]


def packed_access(kind, owner_dtype, count, dtype, use_view, view_size=256):
    gather = kind == "gather"
    raw_arg = ((count,), owner_dtype)
    values_arg = ((128,), dtype)
    src, dst = (raw_arg, values_arg) if gather else (values_arg, raw_arg)

    @T.prim_func
    def kernel(A: T.Tensor(src[0], src[1]), B: T.Tensor(dst[0], dst[1])):
        with T.Kernel(1):
            raw = T.alloc_shared((count,), owner_dtype)
            values = T.alloc_shared((128,), dtype)
            if use_view:
                words = T.view(raw, (view_size,), dtype)
            else:
                words = T.Tensor((view_size,), dtype, raw.data)
            if gather:
                T.copy(A, raw)
            else:
                T.copy(B, raw)
                T.copy(A, values)
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    if gather:
                        values[j] = words[2 * j + 1]
                    else:
                        words[2 * j + 1] = values[j]
            if gather:
                T.copy(values, B)
            else:
                T.copy(raw, B)

    return kernel


def indexed_descriptor(captured, kind):
    (op,) = calls(captured["VectorizeParallelToPTO_after"], f"tl.vmi.v{kind}")
    return op.args[0 if kind == "gather" else 1].args


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("owner_dtype,count,dtype", PACKED_VIEWS)
@pytest.mark.parametrize("use_view", [True, False], ids=["view", "tensor"])
def test_cross_width_descriptor(kind, owner_dtype, count, dtype, use_view):
    _, captured = lower_case(f"packed_{kind}", packed_access(kind, owner_dtype, count, dtype, use_view))
    origin, length, mask = indexed_descriptor(captured, kind)
    assert str(origin.dtype) == dtype and int(length) == 256
    assert int(mask) == (1 if kind == "gather" else 2)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_cross_width_partial_last_element(kind):
    _, captured = lower_case(f"odd_bytes_{kind}", packed_access(kind, "uint8", 513, "uint16", False))
    assert int(indexed_descriptor(captured, kind)[1]) == 256
    with pytest.raises(tvm.error.InternalError, match="view range"):
        lower_case(f"oversized_words_{kind}", packed_access(kind, "uint8", 513, "uint16", False, view_size=257))


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_cross_width_requires_exact_slot_origin(kind):
    @T.prim_func
    def kernel(A: T.Tensor((2, 513), "uint8"), B: T.Tensor((64,), "uint32")):
        with T.Kernel(1):
            raw = T.alloc_shared((2, 513), "uint8")
            T.annotate_manual_multi_buffer(raw)
            words = T.Tensor((2, 128), "uint32", raw.data)
            out = T.alloc_shared((64,), "uint32")
            T.copy(A, raw)
            T.copy(B, out)
            with T.SimdVF(lanes=64):
                for j in T.Parallel(64):
                    if kind == "gather":
                        out[j] = words[1, 2 * j]
                    else:
                        words[1, 2 * j] = out[j]
            if kind == "gather":
                T.copy(out, B)
            else:
                T.copy(raw, A)

    # 1026 bytes hold 256 whole words, but slot 1 starts at byte 513.
    with pytest.raises(tvm.error.InternalError, match="version slot boundary"):
        lower_case(f"partial_slot_origin_{kind}", kernel)


@pytest.mark.pto
@pytest.mark.parametrize("count,pitch,origin,valid", [(512, 2, 1, True), (512, 2, 2, False), (511, 1, 0, True)])
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_cross_width_range(kind, count, pitch, origin, valid):
    @T.prim_func
    def kernel(A: T.Tensor((count,), "uint8"), B: T.Tensor((128,), "uint16")):
        with T.Kernel(1):
            raw = T.alloc_shared((count,), "uint8")
            out = T.alloc_shared((128,), "uint16")
            words = tvm.tirx.decl_buffer((128,), "uint16", data=raw.data, strides=(pitch,), elem_offset=origin)
            T.copy(A, raw)
            T.copy(B, out)
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    if kind == "gather":
                        out[j] = words[(j + 1) % 128]
                    else:
                        words[127 - j] = out[j]
            if kind == "gather":
                T.copy(out, B)
            else:
                T.copy(raw, A)

    if valid:
        lower_case(f"packed_{kind}_range", kernel)
    else:
        with pytest.raises(tvm.error.InternalError, match="view range"):
            lower_case(f"packed_{kind}_invalid", kernel)


def packed_version_access(kind):
    gather = kind == "gather"
    raw_arg = ((4, 544), "uint8")
    values_arg = ((4, 128), "uint16")
    src, dst = (raw_arg, values_arg) if gather else (values_arg, raw_arg)

    @T.prim_func
    def kernel(A: T.Tensor(src[0], src[1]), B: T.Tensor(dst[0], dst[1])):
        with T.Kernel(1):
            raw = T.alloc_shared((514,), "uint8")
            words = T.view(raw, (257,), "uint16")
            values = T.alloc_shared((128,), "uint16")
            T.annotate_buffer_versions({raw: 2, values: 2})
            for t in T.Pipelined(4, num_stages=2):
                if gather:
                    T.copy(A[t, :514], raw)
                else:
                    T.copy(B[t, :514], raw)
                    T.copy(A[t, :], values)
                with T.SimdVF(lanes=128):
                    for j in T.Parallel(128):
                        if gather:
                            values[j] = words[2 * j + 1]
                        else:
                            words[2 * j + 1] = values[j]
                if gather:
                    T.copy(values, B[t, :])
                else:
                    T.copy(raw, B[t, :514])

    return kernel


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_cross_width_padded_slots(kind):
    _, captured = lower_case(f"packed_version_{kind}", packed_version_access(kind))
    origin, length, _ = indexed_descriptor(captured, kind)
    assert str(origin.dtype) == "uint16" and int(length) == 257
    assert not isinstance(origin.indices[0], tvm.tirx.IntImm)


@pytest.mark.pto
@pytest.mark.parametrize("owner_dtype,access_dtype", [("float32", "uint32"), ("bfloat16", "uint16"), ("float32", "uint16")])
def test_indexed_view_element_width(owner_dtype, access_dtype):
    view_size = 512 if (owner_dtype, access_dtype) == ("float32", "uint16") else 256

    @T.prim_func
    def kernel(A: T.Tensor((256,), owner_dtype), B: T.Tensor((256,), owner_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((256,), owner_dtype)
            b = T.alloc_shared((256,), owner_dtype)
            src = T.view(a, (view_size,), access_dtype)
            dst = T.view(b, (view_size,), access_dtype)
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    dst[4 * i + 2] = src[4 * i + 1]
            T.copy(b, B)

    artifact, captured = lower_case("indexed_view_" + access_dtype, kernel)
    after = captured["VectorizeParallelToPTO_after"]
    for name, pointer_index in (("vgather", 0), ("vscatter", 1)):
        (operation,) = calls(after, "tl.vmi." + name)
        descriptor = operation.args[pointer_index]
        assert str(descriptor.args[0].dtype) == access_dtype
        assert int(descriptor.args[1]) == view_size
        assert int(descriptor.args[2]) == (1 if name == "vgather" else 2)
        instruction = next(line for line in artifact.kernel_source.splitlines() if "pto.vmi." + name + "(" in line)
        assert f'pto.ptr(pto.{access_dtype.replace("uint", "ui")}, "ub")' in instruction


@pytest.mark.pto
@pytest.mark.parametrize(
    "owner_dtype,access_dtype,pitch,origin,valid",
    [
        ("float32", "uint32", 4, 0, True),
        ("bfloat16", "uint16", 4, 0, True),
        ("float32", "uint32", 5, 0, False),
        ("float32", "uint32", 4, 4, True),
        ("float32", "uint32", 4, 5, False),
    ],
)
def test_indexed_strided_view_range(owner_dtype, access_dtype, pitch, origin, valid):
    capacity = 260 if origin else 256

    @T.prim_func
    def kernel(A: T.Tensor((capacity,), owner_dtype), B: T.Tensor((capacity,), owner_dtype)):
        with T.Kernel(1):
            a = T.alloc_shared((capacity,), owner_dtype)
            b = T.alloc_shared((capacity,), owner_dtype)
            if origin:
                src = tvm.tirx.decl_buffer((4, 64), access_dtype, data=a.data, strides=(1, pitch), elem_offset=origin)
                dst = tvm.tirx.decl_buffer((4, 64), access_dtype, data=b.data, strides=(1, pitch), elem_offset=origin)
            else:
                src = T.view(a, (4, 64), access_dtype, strides=(1, pitch))
                dst = T.view(b, (4, 64), access_dtype, strides=(1, pitch))
            T.copy(A, a)
            T.copy(B, b)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    dst[2, i] = src[1, i]
            T.copy(b, B)

    if not valid:
        with pytest.raises(Exception, match="view range is not provably contained"):
            lower_case("indexed_strided_view_oob", kernel)
        return
    _, captured = lower_case("indexed_strided_view", kernel)
    after = captured["VectorizeParallelToPTO_after"]
    for name, pointer_index in (("vgather", 0), ("vscatter", 1)):
        (operation,) = calls(after, "tl.vmi." + name)
        descriptor = operation.args[pointer_index]
        assert str(descriptor.args[0].dtype) == access_dtype
        assert int(descriptor.args[1]) == capacity
