"""B8/B16 windows within allocations larger than uint16 offsets."""

import pytest

from test_pto_parallel_gather_scatter import T, assert_uint16_offset_cast, assert_vector_axis, calls, lower_case, tvm
from testing.ascend._ir import nodes


def outer_range_window_kernel(flat=False):
    @T.prim_func
    def main(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((2, 128), "float16")):
        with T.Kernel(2) as bx:
            x = T.alloc_shared((70000,), "float16")
            idx = T.alloc_shared((128,), "uint16")
            y = T.alloc_shared((128,), "float16")
            view = T.view(x, shape=(2, 35000))
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if flat:
                        k = idx[i]
                        idx[i] = 0
                        y[i] = x[35000 * bx + k]
                    else:
                        y[i] = view[bx, idx[i]]
            T.copy(y, C[bx, :])

    return main


@pytest.mark.pto
@pytest.mark.parametrize("flat", [False, True], ids=["view", "flat_saved"])
def test_b16_window_with_block_dependent_base(flat):
    _, captured = lower_case("outer_range_window", outer_range_window_kernel(flat))
    converted = captured["VectorizeParallelToPTO_after"]
    gather = calls(converted, "tl.vmi.vgather")[0]
    assert str(gather.args[2].dtype) == "uint16x128"
    assert "35000" in str(gather.args[1])


def scalar_terms_kernel(mode):
    @T.prim_func
    def main(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((2, 128), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((70000,), "float16")
            idx = T.alloc_shared((128,), "uint16")
            y = T.alloc_shared((2, 128), "float16")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for group in T.serial(2):
                    for i in T.Parallel(128):
                        offset = idx[i]
                        if mode == "interleaved":
                            y[group, i] = x[group * 256 + T.cast(offset, "int32") + 66000]
                        else:
                            y[group, i] = x[66256 + T.cast(offset, "int32") - group * 256]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["interleaved", "subtract"])
def test_b16_collects_scalar_terms_around_saved_offset(mode):
    _, captured = lower_case(f"scalar_terms_{mode}", scalar_terms_kernel(mode))
    mod = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(mod, "tl.vmi.vgather")
    base, offsets = gather.args[1:3]
    (group,) = nodes(base, tvm.tirx.Var)
    for value in (0, 1):
        d = tvm.tirx.stmt_functor.substitute(base, {group: value})
        expected = 66256 - 256 * value if mode == "subtract" else 66000 + 256 * value
        assert int(tvm.arith.Analyzer().simplify(d)) == expected
    assert str(offsets.dtype) == "uint16x128"
    assert not any(calls(mod, "tl.vmi." + op) for op in ("vadd", "vsub", "vcvt"))


def alternate_axis_window_kernel(kind="gather", active_rows=128):
    source_shape = (128, 600) if kind == "gather" else (2, 128)
    output_shape = (2, 128) if kind == "gather" else (128, 600)

    @T.prim_func
    def main(A: T.Tensor(source_shape, "float16"), C: T.Tensor(output_shape, "float16")):
        with T.Kernel(1):
            x = T.alloc_shared(source_shape, "float16")
            y = T.alloc_shared(output_shape, "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(2, 128):
                    if j < active_rows:
                        if kind == "gather":
                            y[i, j] = x[j, 2 * i]
                        else:
                            y[j, 2 * i] = x[i, j]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_b16_affine_offsets_keep_cheaper_axis_despite_wide_window(kind, capfd):
    # Along j the full physical window exceeds uint16. A proven offset
    # along i must not change the cost ranking.
    _, captured = lower_case(f"alternate_axis_{kind}", alternate_axis_window_kernel(kind))
    # Layout probes both axes and Verify repeats the analysis. Only the
    # selected access in Vectorize should warn.
    assert capfd.readouterr().err.count(f"B8/B16 v{kind} on buffer") == 1
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert_uint16_offset_cast(captured["VectorizeParallelToPTO_after"], kind)


def base_outside_owner_kernel():
    @T.prim_func
    def main(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((128,), "float16")):
        with T.Kernel(1):
            raw = T.alloc_shared((70000,), "float16")
            # The view's uniform origin sits exactly at the owner's end: its
            # relative window is representable, but the rebased scalar base
            # is provably outside the owner, and the diagnostic must name the
            # base contract instead of blaming the ui16 window.
            view = tvm.tirx.decl_buffer((256,), "float16", data=raw.data, elem_offset=70000, scope="shared.dyn")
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
def test_rebased_base_outside_owner_reports_the_base_contract():
    with pytest.raises(Exception, match="scalar instruction base D.*inside the owner.*70000"):
        lower_case("rejected_base_outside_owner", base_outside_owner_kernel())


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("origin", [0, 32])
def test_native_index_can_address_a_larger_owner(kind, origin):
    size_in = 70000 if kind == "gather" else 128
    size_out = 70000 if kind == "scatter" else 128

    @T.prim_func
    def main(A: T.Tensor((size_in,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((size_out,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((size_in,), "float16")
            idx = T.alloc_shared((128,), "uint16")
            y = T.alloc_shared((size_out,), "float16")
            raw = x if kind == "gather" else y
            view = tvm.tirx.decl_buffer((70000 - origin,), "float16", data=raw.data, elem_offset=origin, scope="shared.dyn")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if kind == "gather":
                        y[i] = view[idx[i]]
                    else:
                        view[idx[i]] = x[i]
            T.copy(y, C)

    _, captured = lower_case("large_owner_" + kind, main)
    (indexed,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.v" + kind)
    base, offsets = indexed.args[1:3] if kind == "gather" else indexed.args[2:4]
    assert int(base) == origin and str(offsets.dtype) == "uint16x128"


def uint32_window_kernel(kind, dtype, origin, *, subtract=False):
    size_in, size_out = (70000, 128) if kind == "gather" else (128, 70000)

    @T.prim_func
    def main(A: T.Tensor((size_in,), dtype), I: T.Tensor((128,), "uint32"), C: T.Tensor((size_out,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((size_in,), dtype)
            idx = T.alloc_shared((128,), "uint32")
            y = T.alloc_shared((size_out,), dtype)
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    pos = T.meta_var(origin - idx[i] if subtract else origin + idx[i])
                    if kind == "gather":
                        y[i] = x[pos]
                    else:
                        y[pos] = x[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind,dtype,origin,subtract,expected_base",
    [
        ("gather", "float16", 66000, False, 66000),
        ("scatter", "int8", 4464, False, 4464),  # Exactly 65536 elements remain.
        ("scatter", "int8", 4463, False, 0),  # One too many.
        ("gather", "float16", 66000, True, 0),  # The residual can be negative.
    ],
)
def test_uint32_offset_uses_remaining_capacity(kind, dtype, origin, subtract, expected_base, capfd):
    kernel = uint32_window_kernel(kind, dtype, origin, subtract=subtract)
    _, captured = lower_case(f"remaining_{kind}_{origin}_{subtract}", kernel)
    mod = captured["VectorizeParallelToPTO_after"]
    (indexed,) = calls(mod, f"tl.vmi.v{kind}")
    assert int(indexed.args[-3]) == expected_base
    assert_uint16_offset_cast(mod, kind, "uint32")
    assert capfd.readouterr().err.count("silent truncation") == int(expected_base == 0)
    if expected_base:
        assert not calls(mod, "tl.vmi.vadd")
    else:
        assert calls(mod, "tl.vmi.vsub" if subtract else "tl.vmi.vadd")


def affine_large_window_kernel(kind, address_form, *, reverse=False, origin=66000, stride=2):
    size_in, size_out = (70000, 384) if kind == "gather" else (384, 70000)
    extent = 270
    view_size = stride * (extent - 1) + 1

    @T.prim_func
    def main(A: T.Tensor((size_in,), "float16"), C: T.Tensor((size_out,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((size_in,), "float16")
            y = T.alloc_shared((size_out,), "float16")
            raw = x if kind == "gather" else y
            if address_form == "strided":
                view = tvm.tirx.decl_buffer((2, view_size), "float16", data=raw.data, strides=(origin, 1), scope="shared.dyn")
            elif address_form == "shifted":
                view = tvm.tirx.decl_buffer((view_size,), "float16", data=raw.data, elem_offset=origin, scope="shared.dyn")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    index = stride * (extent - 1 - i) if reverse else stride * i
                    if kind == "gather":
                        if address_form == "strided":
                            y[i] = view[1, index]
                        elif address_form == "shifted":
                            y[i] = view[index]
                        else:
                            y[i] = raw[origin + index]
                    else:
                        if address_form == "strided":
                            view[1, index] = x[i]
                        elif address_form == "shifted":
                            view[index] = x[i]
                        else:
                            raw[origin + index] = x[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("address_form", ["flat", "strided", "shifted"])
def test_b16_equivalent_affine_addresses_use_narrow_offsets(address_form):
    kernel = affine_large_window_kernel("gather", address_form)
    _, captured = lower_case(f"affine_large_window_{address_form}", kernel)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert str(gather.args[1].dtype) == "int32"
    assert str(gather.args[2].dtype) == "uint16x128"
    assert calls(converted, "tl.vmi.vcvt")


@pytest.mark.pto
@pytest.mark.parametrize("address_form", ["flat", "strided", "shifted"])
def test_b16_descending_affine_addresses_use_narrow_offsets(address_form):
    kernel = affine_large_window_kernel("gather", address_form, reverse=True)
    _, captured = lower_case(f"descending_large_window_{address_form}", kernel)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert str(gather.args[2].dtype) == "uint16x128"
    assert len(calls(converted, "tl.vmi.vcvt")) == 1
    (chunk,) = nodes(converted, tvm.tirx.For)
    analyzer = tvm.arith.Analyzer()
    for q, expected in enumerate((66284, 66028, 66000)):
        base = tvm.tirx.stmt_functor.substitute(gather.args[1], {chunk.loop_var: q})
        assert int(analyzer.simplify(base)) == expected


@T.prim_func
def uniform_row_window(A: T.Tensor((76800,), "float16"), I: T.Tensor((32,), "uint8"), C: T.Tensor((128,), "float16")):
    with T.Kernel(1):
        raw = T.alloc_shared((76800,), "float16")
        idx = T.alloc_shared((32,), "uint8")
        y = T.alloc_shared((128,), "float16")
        view = tvm.tirx.decl_buffer((256, 300), "float16", data=raw.data, strides=(300, 1), scope="shared.dyn")
        T.copy(A, raw)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(128):
                y[i] = view[idx[0], 2 * i]
        T.copy(y, C)


@pytest.mark.pto
def test_b16_rebased_address_keeps_uniform_loaded_row_scalar():
    _, captured = lower_case("uniform_row_window", uniform_row_window)
    (gather,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vgather")
    base, offsets = gather.args[1:3]
    assert str(base.dtype) == "int32"
    assert str(offsets.dtype) == "uint16x128"
    (row,) = nodes(base, tvm.tirx.BufferLoad)
    assert str(row.dtype) == "uint8" and int(row.indices[0]) == 0


@T.prim_func
def saved_large_window(A: T.Tensor((256,), "float16"), I: T.Tensor((70000,), "uint16"), C: T.Tensor((128,), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float16")
        idx = T.alloc_shared((70000,), "uint16")
        y = T.alloc_shared((128,), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i in T.Parallel(128):
                slot = 66000 + 2 * i
                old = idx[slot]
                idx[slot] = 0
                y[i] = x[old]
        T.copy(y, C)


@pytest.mark.pto
def test_b16_rebased_address_uses_the_saved_index_value():
    _, captured = lower_case("saved_large_window", saved_large_window)
    converted = captured["VectorizeParallelToPTO_after"]
    gather_index, gather_value = calls(converted, "tl.vmi.vgather")
    assert int(gather_index.args[1]) == 66000
    assert str(gather_index.args[2].dtype) == str(gather_value.args[2].dtype) == "uint16x128"
    assert len(calls(converted, "tl.vmi.vscatter")) == 1


def saved_offset_window_kernel(mode):
    @T.prim_func
    def main(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), "uint16"), C: T.Tensor((128,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((70000,), "float16")
            idx = T.alloc_shared((128,), "uint16")
            y = T.alloc_shared((128,), "float16")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if mode == "add":
                        j = T.bind(idx[i] + T.uint16(1))
                    elif mode == "sub":
                        j = T.bind(idx[i] - T.uint16(1))
                    else:
                        j = T.bind(idx[i] + idx[i])
                    idx[i] = 0
                    y[i] = x[66000 + T.cast(j, "int32")]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("mode", ["add", "sub", "sum"])
def test_b16_saved_offset_uses_type_and_expression_bounds(mode):
    _, captured = lower_case(f"saved_offset_window_{mode}", saved_offset_window_kernel(mode))
    mod = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(mod, "tl.vmi.vgather")
    assert int(gather.args[1]) == 66000
    assert str(gather.args[2].dtype) == "uint16x128"
    assert not calls(mod, "tl.vmi.vcvt")


def saved_index_window_kernel(address_form, index_dtype, *, explicit_widen=False):
    @T.prim_func
    def main(A: T.Tensor((70000,), "float16"), I: T.Tensor((128,), index_dtype), C: T.Tensor((128,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((70000,), "float16")
            idx = T.alloc_shared((128,), index_dtype)
            y = T.alloc_shared((128,), "float16")
            if address_form == "strided":
                view = tvm.tirx.decl_buffer((2, 4000), "float16", data=x.data, strides=(66000, 1), scope="shared.dyn")
            elif address_form == "shifted":
                view = tvm.tirx.decl_buffer((4000,), "float16", data=x.data, elem_offset=66000, scope="shared.dyn")
            T.copy(A, x)
            T.copy(I, idx)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    old = idx[i]
                    idx[i] = 0
                    offset = T.meta_var(T.cast(old, "int32") if explicit_widen else old)
                    if address_form == "strided":
                        y[i] = view[1, offset]
                    elif address_form == "shifted":
                        y[i] = view[offset]
                    else:
                        y[i] = x[66000 + offset]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("address_form", ["flat", "strided", "shifted"])
def test_b16_rebased_address_accepts_explicit_widening_of_saved_uint16(address_form):
    kernel = saved_index_window_kernel(address_form, "uint16", explicit_widen=True)
    _, captured = lower_case(f"widened_saved_window_{address_form}", kernel)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert int(gather.args[1]) == 66000
    assert str(gather.args[2].dtype) == "uint16x128"
    assert not calls(converted, "tl.vmi.vcvt")


@pytest.mark.pto
@pytest.mark.parametrize("index_dtype,explicit_widen", [("int32", False), ("int16", False), ("int16", True)])
@pytest.mark.parametrize("address_form", ["flat", "shifted"])
def test_b16_unproven_saved_index_is_narrowed_after_adding_origin(address_form, index_dtype, explicit_widen, capfd):
    kernel = saved_index_window_kernel(address_form, index_dtype, explicit_widen=explicit_widen)
    _, captured = lower_case(f"wide_saved_window_{address_form}", kernel)
    assert capfd.readouterr().err.count("B8/B16 vgather on buffer") == 1
    mod = captured["VectorizeParallelToPTO_after"]
    assert_uint16_offset_cast(mod, "gather")
    (add,) = calls(mod, "tl.vmi.vadd")
    assert str(add.dtype) == "int32x128"
