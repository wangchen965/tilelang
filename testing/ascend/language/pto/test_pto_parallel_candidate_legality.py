"""Choose a lowerable vector axis before comparing costs."""

import pytest

from test_pto_parallel_gather_scatter import (
    T,
    ascend_transform,
    assert_vector_axis,
    binding_values,
    calls,
    lower_case,
    normalize_pto_target,
    tvm,
)
from testing.ascend._ir import nodes


@T.prim_func
def b16_row_gather(A: T.Tensor((128, 128), "float16"), I: T.Tensor((128,), "int32"), C: T.Tensor((128, 128), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((128, 128), "float16")
        idx = T.alloc_shared((128,), "int32")
        y = T.alloc_shared((128, 128), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(128, 2):
                y[i, j] = x[idx[i], j]
        T.copy(y, C)


@T.prim_func
def b16_view_gather(A: T.Tensor((512,), "float16"), I: T.Tensor((256,), "uint16"), C: T.Tensor((4, 256), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((512,), "float16")
        view = tvm.tirx.decl_buffer((256,), "float16", data=x.data, elem_offset=32, scope="shared.dyn")
        idx = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 256), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = view[idx[j]]
        T.copy(y, C)


@T.prim_func
def padded_version_axis(A: T.Tensor((2, 264), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((2, 128), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((2, 257), "float32")
        T.annotate_manual_multi_buffer(x)
        idx = T.alloc_shared((128,), "int32")
        y = T.alloc_shared((2, 128), "float32")
        T.copy(A[0, :257], x[0, :])
        T.copy(A[1, :257], x[1, :])
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 2):
                y[i, j] = x[j, idx[j]]
        T.copy(y, C)


@pytest.mark.pto
@pytest.mark.parametrize("auto_schedule", [False, True])
def test_candidate_keeps_padded_version_selector_uniform(auto_schedule):
    _, captured = lower_case("padded_version_axis", padded_version_axis, auto_schedule=auto_schedule)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vgather")
    assert len(calls(converted, "tl.vmi.vscatter")) == 1


@T.prim_func
def byte_offset_mul(A: T.Tensor((256,), "int32"), I: T.Tensor((256,), "uint8"), C: T.Tensor((4, 256), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int32")
        idx = T.alloc_shared((256,), "uint8")
        y = T.alloc_shared((4, 256), "int32")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = x[idx[j] * T.uint8(3)]
        T.copy(y, C)


@T.prim_func
def fp8_uniform_store(A: T.Tensor((128,), "float8_e4m3fn"), C: T.Tensor((128,), "float8_e4m3fn")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float8_e4m3fn")
        y = T.alloc_shared((128,), "float8_e4m3fn")
        T.copy(A, x)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, _j in T.Parallel(4, 128):
                y[i] = x[i]
        T.copy(y, C)


@T.prim_func
def mixed_width_view_gather(A: T.Tensor((256,), "int32"), I: T.Tensor((256,), "int32"), C: T.Tensor((4, 256), "float16")):
    with T.Kernel(1):
        raw = T.alloc_shared((256,), "int32")
        view = T.view(raw, shape=(512,), dtype="float16")
        idx = T.alloc_shared((256,), "int32")
        y = T.alloc_shared((4, 256), "float16")
        T.copy(A, raw)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j] = view[idx[j]]
        T.copy(y, C)


@T.prim_func
def nested_gather_in_view_origin(
    A: T.Tensor((256,), "float32"), I: T.Tensor((256,), "int32"), J: T.Tensor((256,), "uint16"), C: T.Tensor((4, 256), "float32")
):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float32")
        idx32 = T.alloc_shared((256,), "int32")
        idx16 = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 256), "float32")
        T.copy(A, x)
        T.copy(I, idx32)
        T.copy(J, idx16)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                view = tvm.tirx.decl_buffer((1,), "float32", data=x.data, elem_offset=idx16[idx32[j]], scope="shared.dyn")
                y[i, j] = view[0]
        T.copy(y, C)


@pytest.mark.pto
@pytest.mark.parametrize(
    "kernel,axis,scatters",
    [
        (b16_row_gather, 1, 0),
        (byte_offset_mul, 0, 1),
        (fp8_uniform_store, 0, 0),
        (nested_gather_in_view_origin, 0, 1),
        (mixed_width_view_gather, 0, 1),
    ],
)
def test_candidate_rejects_unsupported_indexed_operation_before_ranking(kernel, axis, scatters):
    _, captured = lower_case(kernel.attrs["global_symbol"], kernel)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vgather")
    assert len(calls(converted, "tl.vmi.vscatter")) == scatters
    assert not calls(converted, "tl.vmi.vcvt"), "choosing another axis must not truncate loaded offsets"


@pytest.mark.pto
def test_candidate_prefers_inner_axis_with_b16_view_gather():
    _, captured = lower_case("candidate_b16_view", b16_view_gather)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert int(gather.args[1]) == 32
    assert str(gather.args[2].dtype) == "uint16x128"
    assert not calls(converted, "tl.vmi.vscatter")
    assert not calls(converted, "tl.vmi.vcvt")


@T.prim_func
def runtime_float_computation_axis(
    A: T.Tensor((128,), "uint8"),
    B: T.Tensor((128,), "float32"),
    C: T.Tensor((32, 128), "uint8"),
    D: T.Tensor((32, 128), "float32"),
):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "uint8")
        b = T.alloc_shared((128,), "float32")
        y = T.alloc_shared((32, 128), "uint8")
        z = T.alloc_shared((32, 128), "float32")
        T.copy(A, x)
        T.copy(B, b)
        T.copy(C, y)
        T.copy(D, z)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(31, 4):
                y[i, j] = x[j]
                z[i, j] = b[j] + T.float32(1)
        T.copy(y, C)
        T.copy(z, D)


@pytest.mark.pto
def test_candidate_can_broadcast_runtime_float_computation():
    _, captured = lower_case("runtime_float_computation_axis", runtime_float_computation_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    adds = [add for add in calls(converted, "tl.vmi.vadd") if add.dtype.type_code == tvm.DataType("float32").type_code]
    assert len(adds) == 1 and adds[0].dtype.lanes == 1
    assert len(calls(converted, "tl.vmi.vscatter")) == 2


@T.prim_func
def byte_mul_axis(A: T.Tensor((256,), "int8"), C: T.Tensor((256, 32), "int8")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int8")
        y = T.alloc_shared((256, 32), "int8")
        T.copy(A, x)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[j, i] = x[j] * T.int8(3)
        T.copy(y, C)


@T.prim_func
def fp8_cast_axis(
    A: T.Tensor((128,), "uint8"),
    B: T.Tensor((128,), "float8_e4m3fn"),
    C: T.Tensor((32, 128), "uint8"),
    D: T.Tensor((32, 128), "float32"),
):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "uint8")
        b = T.alloc_shared((128,), "float8_e4m3fn")
        y = T.alloc_shared((32, 128), "uint8")
        z = T.alloc_shared((32, 128), "float32")
        T.copy(A, x)
        T.copy(B, b)
        T.copy(C, y)
        T.copy(D, z)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(32, 4):
                value = T.cast(b[j], "float32")
                y[i, j] = x[j]
                z[i, j] = value
        T.copy(y, C)
        T.copy(z, D)


@pytest.mark.pto
@pytest.mark.parametrize("kernel,axis", [(byte_mul_axis, 0), (fp8_cast_axis, 0)])
def test_candidate_checks_value_operations_before_ranking(kernel, axis):
    _, captured = lower_case(kernel.attrs["global_symbol"], kernel)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)


@T.prim_func
def misaligned_continuous_store_axis(A: T.Tensor((256,), "int8"), I: T.Tensor((256,), "uint16"), C: T.Tensor((4, 264), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int8")
        idx = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 264), "int32")
        T.copy(A, x)
        T.copy(I, idx)
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 256):
                y[i, j + 1] = T.cast(x[idx[j]], "int32")
        T.copy(y, C)


@pytest.mark.pto
def test_candidate_rejects_misaligned_continuous_store():
    _, captured = lower_case("misaligned_continuous_store_axis", misaligned_continuous_store_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vgather")
    assert len(calls(converted, "tl.vmi.vscatter")) == 1


def row_stride_store_axis(stride):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((320,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((320,), "float32")
            view = tvm.tirx.decl_buffer((2, 128), "float32", data=y.data, strides=(stride, 1), scope="shared.dyn")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(2, 128):
                    view[i, j] = x[j]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("stride,axis,scatters", [(129, 0, 1), (136, 1, 0)])
def test_candidate_checks_continuous_store_alignment_for_each_row(stride, axis, scatters):
    _, captured = lower_case("row_stride_store_axis", row_stride_store_axis(stride))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vscatter")) == scatters


@T.prim_func
def bound_view_origin_axis(A: T.Tensor((256,), "float16"), C: T.Tensor((256,), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float16")
        y = T.alloc_shared((256,), "float16")
        T.copy(A, x)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 128):
                start = i * 128
                view = tvm.tirx.decl_buffer((128,), "float16", data=y.data, elem_offset=start, scope="shared.dyn")
                view[j] = x[start + j]
        T.copy(y, C)


@pytest.mark.pto
def test_candidate_proves_alignment_through_view_origin_bind():
    _, captured = lower_case("bound_view_origin_axis", bound_view_origin_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vstore")) == 1


@pytest.mark.pto
@pytest.mark.parametrize("field", ["elem_offset", "strides"])
def test_candidate_sees_parameter_used_only_in_view_metadata(field):
    @T.prim_func
    def main(A: T.Tensor((512,), "float32"), C: T.Tensor((4, 128), "float32"), alpha: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((512,), "float32")
            y = T.alloc_shared((4, 128), "float32")
            T.copy(A, x)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 128):
                    if field == "elem_offset":
                        view = tvm.tirx.decl_buffer(
                            (256,), "float32", data=x.data, elem_offset=T.Select(alpha > 0, 0, 1), scope="shared.dyn"
                        )
                        y[i, j] = view[2 * j]
                    else:
                        view = tvm.tirx.decl_buffer(
                            (2, 256), "float32", data=x.data, strides=(T.Select(alpha > 0, 0, 1), 1), scope="shared.dyn"
                        )
                        y[i, j] = view[1, 2 * j]
            T.copy(y, C)

    _, captured = lower_case(f"view_parameter_{field}", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vgather")) == 1


def manual_version_store_axis(stride, slot_size, versions):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((2, 288), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((2, slot_size), "float32")
            T.annotate_manual_multi_buffer({y: versions})
            T.copy(A, x)
            for v in T.serial(2):
                T.copy(C[v, :slot_size], y[v, :])
                with T.SimdVF(lanes=128):
                    for i, j in T.Parallel(2, 128):
                        y[v, i * stride + j] = x[j]
                T.copy(y[v, :], C[v, :slot_size])

    return main


@pytest.mark.pto
@pytest.mark.parametrize("stride,slot_size,versions,axis", [(129, 273, 2, 0), (129, 288, 1, 0), (129, 288, 3, 0), (128, 273, 2, 1)])
def test_candidate_checks_alignment_inside_manual_slots(stride, slot_size, versions, axis):
    _, captured = lower_case("manual_version_store_axis", manual_version_store_axis(stride, slot_size, versions))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vscatter")) == (axis == 0)


@pytest.mark.pto
@pytest.mark.parametrize("array", [False, True])
@pytest.mark.parametrize("inside", [False, True])
def test_temporary_keeps_cheaper_axis(array, inside):
    @T.prim_func
    def main(A: T.Tensor((64, 64), "int32"), C: T.Tensor((64, 64), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((64, 64), "int32")
            y = T.alloc_shared((64, 64), "int32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                if not inside:
                    if array:
                        buf = T.alloc_local((1,), "int32")
                    else:
                        tmp = T.alloc_var("int32")
                for i, j in T.Parallel(64, 8):
                    if inside:
                        if array:
                            buf = T.alloc_local((1,), "int32")
                        else:
                            tmp = T.alloc_var("int32")
                    if array:
                        buf[0] = x[i, j]
                        y[i, j] = buf[0] + 1
                    else:
                        tmp = x[i, j]
                        y[i, j] = tmp + 1
            T.copy(y, C)

    _, captured = lower_case("temporary_axis", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)


def definite_overwrite_kernel(case):
    @T.prim_func
    def main(C: T.Tensor((64, 64), "int32"), count: T.int32):
        with T.Kernel(1):
            y = T.alloc_shared((64, 64), "int32")
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                acc = T.alloc_var("int32", init=0)
                for i, j in T.Parallel(64, 8):
                    if case == "update":
                        acc = acc + 1
                    elif case == "positive_max":
                        for k in T.serial(T.max(count, 1)):
                            acc = k + 1
                    elif case == "positive_mask":
                        for k in T.serial((count & 3) + 1):
                            acc = k + 1
                    elif case == "nested_positive":
                        for t in T.serial(2):
                            for k in T.serial(t + 1):
                                acc = k + 1
                    elif case in ("serial", "zero_trip"):
                        for k in T.serial(2 if case == "serial" else count):
                            acc = k + 1
                    else:
                        if count > 0:
                            acc = 1
                        elif case == "both_arms":
                            acc = 2
                    y[i, j] = acc
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize(
    "case,axis",
    [
        ("both_arms", 0),
        ("one_arm", 1),
        ("serial", 0),
        ("positive_max", 0),
        ("positive_mask", 0),
        ("nested_positive", 0),
        ("zero_trip", 1),
        ("update", 1),
    ],
)
def test_axis_depends_on_definite_overwrite(case, axis):
    _, captured = lower_case(f"overwrite_axis_{case}", definite_overwrite_kernel(case))
    assert_vector_axis(captured["VerifyParallelToPTO_before"], axis)


@pytest.mark.pto
@pytest.mark.parametrize(
    "overwrite,read_width,live",
    [("none", 64, True), ("reset", 64, False), ("full", 64, False), ("tail", 4, False), ("tail", 64, True)],
)
def test_axis_depends_on_local_value_reaching_next_unit(overwrite, read_width, live):
    @T.prim_func
    def main(A: T.Tensor((64, 64), "int32"), C: T.Tensor((64,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((64, 64), "int32")
            y = T.alloc_shared((64,), "int32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                tmp = T.alloc_local((1,), "int32")
                for i, j in T.Parallel(64, 8):
                    tmp[0] = x[i, j]
                if overwrite == "reset":
                    tmp[0] = 0
                elif overwrite in ("full", "tail"):
                    for k in T.Parallel(64 if overwrite == "full" else 4):
                        tmp[0] = k
                for k in T.Parallel(read_width):
                    y[k] = tmp[0]
            T.copy(y, C)

    _, captured = lower_case("live_out_axis", main)
    converted = captured["VectorizeParallelToPTO_after"]
    # A four-lane overwrite hides the old value only from lanes 0..3.
    assert len(calls(converted, "tl.vmi.vgather")) == int(not live)
    assert len(calls(converted, "tl.vmi.vload")) == int(live)


@pytest.mark.pto
@pytest.mark.parametrize("trips", [1, 2])
def test_axis_tracks_values_carried_by_enclosing_loop(trips):
    @T.prim_func
    def main(A: T.Tensor((64, 64), "int32"), C: T.Tensor((trips, 64), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((64, 64), "int32")
            y = T.alloc_shared((trips, 64), "int32")
            T.copy(A, x)
            with T.SimdVF(lanes=64):
                slot = T.alloc_var("int32", init=0)
                for t in T.serial(trips):
                    for k in T.Parallel(64):
                        y[t, k] = slot
                    for i, j in T.Parallel(64, 8):
                        slot = x[i, j]
            T.copy(y, C)

    _, captured = lower_case("loop_carried_axis", main)
    converted = captured["VectorizeParallelToPTO_after"]
    # Only the next serial iteration can observe the producer's lane mapping.
    assert len(calls(converted, "tl.vmi.vgather")) == int(trips == 1)
    assert len(calls(converted, "tl.vmi.vload")) == int(trips == 2)


@pytest.mark.pto
@pytest.mark.parametrize("per_lane", [False, True])
def test_candidate_preserves_lane_ownership_for_captured_values(per_lane):
    @T.prim_func
    def main(A: T.Tensor((64,), "int32"), C: T.Tensor((64, 64), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((64,), "int32")
            y = T.alloc_shared((64, 64), "int32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=64):
                slot = T.alloc_var("int32")
                for k in T.Parallel(64):
                    slot = x[k]
                saved = T.bind(slot if per_lane else x[0])
                slot = 0
                for i, j in T.Parallel(64, 8):
                    y[i, j] = saved
            T.copy(y, C)

    _, captured = lower_case("captured_value_axis", main)
    converted = captured["VectorizeParallelToPTO_after"]
    # Only the saved vector ties lane j to column j. A scalar can use the
    # cheaper outer axis even though a per-lane slot exists in the same VF.
    assert len(calls(converted, "tl.vmi.vstore")) == int(per_lane)
    assert len(calls(converted, "tl.vmi.vscatter")) == int(not per_lane)


@T.prim_func
def tail_version_slot_load_axis(A: T.Tensor((2, 144), "float16"), C: T.Tensor((2, 128), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((2, 129), "float16")
        y = T.alloc_shared((2, 128), "float16")
        T.annotate_manual_multi_buffer(x)
        T.copy(A[1, :129], x[1, :])
        T.copy(C, y)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 8):
                y[i, j] = x[1, 8 + i * 8 + j]
        T.copy(y, C)


@pytest.mark.pto
@pytest.mark.parametrize("auto_schedule", [False, True])
def test_continuous_tail_load_within_version_slot(auto_schedule):
    _, captured = lower_case("tail_version_slot_load_axis", tail_version_slot_load_axis, auto_schedule=auto_schedule)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    (load,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vload")
    assert load.dtype.lanes == 128


@T.prim_func
def tail_version_slot_store_axis(A: T.Tensor((128,), "float16"), C: T.Tensor((2, 144), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float16")
        y = T.alloc_shared((2, 129), "float16")
        T.annotate_manual_multi_buffer(y)
        T.copy(A, x)
        T.copy(C[1, :129], y[1, :])
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(2, 2):
                y[1, 96 + i * 16 + j] = x[j]
        T.copy(y[1, :], C[1, :129])


@pytest.mark.pto
@pytest.mark.parametrize("auto_schedule", [False, True])
def test_candidate_keeps_continuous_tail_within_version_slot(auto_schedule):
    # Only two lanes write, at [96,98) or [112,114) in the 129-element slot.
    _, captured = lower_case("tail_version_slot_store_axis", tail_version_slot_store_axis, auto_schedule=auto_schedule)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    assert len(calls(converted, "tl.vmi.vstore")) == 1
    assert not calls(converted, "tl.vmi.vscatter")


@T.prim_func
def inner_serial_b16_gather(A: T.Tensor((1024,), "float16"), C: T.Tensor((16,), "float32"), Out: T.Tensor((512,), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((1024,), "float16")
        coeff = T.alloc_shared((16,), "float32")
        y = T.alloc_shared((512,), "float32")
        T.copy(A, x)
        T.copy(C, coeff)
        with T.SimdVF(lanes=128):
            for g, j in T.Parallel(8, 32):
                for row in T.serial(2):
                    i = 32 * g + j
                    y[256 * row + i] = T.Cast("float32", x[512 * row + 2 * i]) * coeff[8 * row + g]
        T.copy(y, Out)


@pytest.mark.pto
def test_candidate_uses_inner_serial_bounds_for_b16_gather():
    _, captured = lower_case("inner_serial_b16_gather", inner_serial_b16_gather)
    (gather,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vgather")
    assert str(gather.args[2].dtype) == "uint16x128"


@pytest.mark.pto
@pytest.mark.parametrize("dependent", [False, True])
def test_masked_b16_scatter_uses_inner_serial_bounds(dependent):
    stride = 4 if dependent else 2

    @T.prim_func
    def main(A: T.Tensor((4, 128), "float16"), C: T.Tensor((4, 512), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((4, 128), "float16")
            y = T.alloc_shared((4, 512), "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 128):
                    for t in T.serial(i + 1 if dependent else 2):
                        if j < 64:
                            y[i, stride * j + t] = x[i, j]
            T.copy(y, C)

    _, captured = lower_case("inner_serial_b16_scatter", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    mod = captured["VectorizeParallelToPTO_after"]
    (loop,) = [loop for loop in nodes(mod, tvm.tirx.For) if loop.loop_var.name == "t"]
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    assert any(scatter.same_as(call) for call in nodes(loop.body, tvm.tirx.Call))
    offset, mask = scatter.args[-2:]
    assert str(offset.dtype) == "uint16x128"
    assert binding_values(mod)[mask].op.name == "tl.vmi.vand"
    assert any(loop.loop_var.same_as(var) for op in calls(mod, "tl.vmi.vbrc") for var in nodes(op, tvm.tirx.Var))
    assert all(op.args[-1].same_as(mask) for op in calls(mod, "tl.vmi.vadd") + calls(mod, "tl.vmi.vmul"))


@pytest.mark.pto
@pytest.mark.parametrize("guarded", [False, True])
def test_transpose_axis_counts_if_condition_access(guarded):
    @T.prim_func
    def main(A: T.Tensor((8, 128), "int32"), F: T.Tensor((16,), "int32"), C: T.Tensor((8, 8), "int32")):
        with T.Kernel(1):
            a = T.alloc_shared((8, 128), "int32")
            flags = T.alloc_shared((16,), "int32")
            c = T.alloc_shared((8, 8), "int32")
            T.copy(A, a)
            T.copy(F, flags)
            T.copy(C, c)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(8, 8):
                    if guarded:
                        if flags[2 * j] > 0:
                            c[i, j] = a[j, i]
                    else:
                        c[i, j] = a[j, i]
            T.copy(c, C)

    _, captured = lower_case(f"transpose_guarded_{guarded}", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0 if guarded else 1)
    mod = captured["VectorizeParallelToPTO_after"]
    assert len(calls(mod, "tl.vmi.vgather")) == int(not guarded)
    if guarded:
        (scatter,) = calls(mod, "tl.vmi.vscatter")
        (branch,) = nodes(mod, tvm.tirx.IfThenElse)
        assert any(scatter.same_as(call) for call in nodes(branch.then_case, tvm.tirx.Call))
        assert binding_values(mod)[scatter.args[-1]].op.name == "tl.vmi.create_mask"


@pytest.mark.pto
def test_float_condition_preserves_scatter_cost_tie():
    @T.prim_func
    def main(F: T.Tensor((128,), "float32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            flags = T.alloc_shared((128,), "float32")
            c = T.alloc_shared((128,), "int32")
            T.copy(F, flags)
            T.copy(C, c)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(8, 8):
                    if T.max(flags[i], T.float32(1)) > T.float32(2):
                        c[16 * i + 2 * j] = 1
            T.copy(c, C)

    # Both axes scatter. Arithmetic in the condition does not change the tie.
    _, captured = lower_case("float_condition_scatter", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    mod = captured["VectorizeParallelToPTO_after"]
    (maximum,) = calls(mod, "tl.vmi.vmax") + calls(mod, "tl.vmi.vmaxs")
    assert maximum.dtype.lanes == 1


def address_select_scatter_kernel(bound, dependent):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                if dependent:
                    slot = T.alloc_var("float32")
                    for k in T.Parallel(128):
                        slot = x[k]
                for i, j in T.Parallel(8, 8):
                    maximum = T.max(x[j], T.float32(1))
                    value = slot + maximum if dependent else maximum
                    if bound:
                        offset = T.Select(x[i] > 0.0, 1, 2)
                        y[32 * i + 4 * j + offset] = value
                    else:
                        y[32 * i + 4 * j + T.Select(x[i] > 0.0, 1, 2)] = value
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("bound", [False, True])
@pytest.mark.parametrize("dependent", [False, True])
def test_address_select_preserves_scatter_cost_tie(bound, dependent):
    kernel = address_select_scatter_kernel(bound, dependent)
    _, captured = lower_case(f"address_select_{bound}_{dependent}", kernel)
    # Equal memory costs retain j for both independent and dependent units.
    (select,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vsel")
    assert select.dtype.lanes == 1


def _assert_kept_axis(name, kernel, axis):
    _, captured = lower_case(name, kernel)
    # The first unit fills the slot. Only the second unit has two axes.
    mod = captured["VectorizeParallelToPTO_after"]
    (func,) = mod.functions.values()
    loops = nodes(func, tvm.tirx.For)
    assert {loop.loop_var.name for loop in loops} & {"i", "j"} == {axis}
    return mod


def saved_mask_axis(bound):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128, 288), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128, 288), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                slot = T.alloc_var("float32")
                for k in T.Parallel(128):
                    slot = x[k]
                for i, j in T.Parallel(128, 144):
                    if bound:
                        p = T.bind(idx[0] > j // 128)
                        y[i, j + T.Select(p, 0, 144)] = slot
                    else:
                        y[i, j + T.Select(idx[0] > j // 128, 0, 144)] = slot
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("bound", [False, True])
def test_saved_chunk_mask_preserves_logical_lane_axis(bound):
    # j is logically contiguous. A saved predicate can require a scatter,
    # but selecting i to save iterations would change the slot's meaning.
    mod = _assert_kept_axis(f"saved_mask_axis_{bound}", saved_mask_axis(bound), "i")
    assert len(calls(mod, "tl.vmi.vscatter")) == int(bound)
    assert len(calls(mod, "tl.vmi.vstore")) == int(not bound)


def conditional_lane_axis(kind):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), I: T.Tensor((64, 128), "int32"), C: T.Tensor((1024,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            idx = T.alloc_shared((64, 128), "int32")
            y = T.alloc_shared((1024,), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                slot = T.alloc_var("float32")
                for k in T.Parallel(128):
                    slot = x[k]
                for i, j in T.Parallel(64, 8):
                    if kind == "select":
                        y[16 * i + 2 * j] = T.Select(idx[i, j] > 0, slot, 0.0)
                    elif kind == "if":
                        if idx[i, j] > 0:
                            slot = slot + 1.0
                        y[16 * i + 2 * j] = slot
                    else:
                        if idx[i, j] > 0:
                            y[16 * i + 2 * j] = slot
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("kind,kept", [("select", "i"), ("if", "i"), ("both", "j")])
def test_conditional_indexed_access_respects_previous_lane_axis(kind, kept):
    # Only i requires a gather in the condition. If both axes also need a
    # conditional scatter, neither had a prior mapping and fewer chunks win.
    _assert_kept_axis(f"conditional_lane_axis_{kind}", conditional_lane_axis(kind), kept)


def slot_in_view_axis(field):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                slot = T.alloc_var("int32")
                for k in T.Parallel(128):
                    slot = idx[k]
                for i, j in T.Parallel(8, 8):
                    value = T.max(x[i], T.float32(1))
                    if field == "load":
                        view = tvm.tirx.decl_buffer((1,), "float32", data=x.data, elem_offset=slot, scope="shared.dyn")
                        y[32 * i + 4 * j] = value + view[0]
                    elif field == "elem_offset":
                        view = tvm.tirx.decl_buffer((255,), "float32", data=y.data, elem_offset=slot, scope="shared.dyn")
                        view[32 * i + 4 * j] = value
                    elif field == "strides":
                        view = tvm.tirx.decl_buffer((2, 255), "float32", data=y.data, strides=(slot, 1), scope="shared.dyn")
                        view[1, 32 * i + 4 * j] = value
                    else:
                        y[32 * i + 4 * j + slot] = value
                    slot = 0
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("field", ["index", "elem_offset", "strides", "load"])
def test_view_metadata_reads_slot_before_overwrite(field):
    _assert_kept_axis(f"slot_in_view_{field}", slot_in_view_axis(field), "i")


@T.prim_func
def no_b16_candidate(A: T.Tensor((256,), "float16"), I: T.Tensor((128, 128), "int32"), C: T.Tensor((128, 128), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "float16")
        idx = T.alloc_shared((128, 128), "int32")
        y = T.alloc_shared((128, 128), "float16")
        T.copy(A, x)
        T.copy(I, idx)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(128, 128):
                y[i, j] = x[idx[i, j]]
        T.copy(y, C)


@pytest.mark.pto
def test_rejected_candidates_report_each_axis_failure():
    with pytest.raises(Exception, match=r"inner \(j\).*implicit narrowing.*outer \(i\).*implicit narrowing"):
        lower_case("no_b16_candidate", no_b16_candidate)


@T.prim_func
def auto_version_axis(A: T.Tensor((4, 256), "int16"), I: T.Tensor((4, 256), "uint16"), C: T.Tensor((4, 4, 256), "int32")):
    with T.Kernel(1):
        x = T.alloc_shared((256,), "int16")
        idx = T.alloc_shared((256,), "uint16")
        y = T.alloc_shared((4, 256), "int32")
        T.annotate_buffer_versions({x: 2, idx: 2, y: 2})
        for t in T.Pipelined(4, num_stages=2):
            T.copy(A[t, :], x)
            T.copy(I[t, :], idx)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 256):
                    y[i, j] = T.cast(x[idx[j]], "int32")
            T.copy(y, C[t, :, :])


@pytest.mark.pto
def test_auto_versioning_preserves_inferred_axis_and_native_offset():
    _, captured = lower_case("auto_version_axis", auto_version_axis)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
    assert_vector_axis(captured["VerifyParallelToPTO_after"], 1)
    converted = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(converted, "tl.vmi.vgather")
    assert str(gather.args[2].dtype) == "uint16x128"
    origin, extent, _ = gather.args[0].args
    assert [int(dim) for dim in origin.buffer.shape] == [2, 256]
    assert not isinstance(origin.indices[0], tvm.tirx.IntImm)
    assert int(origin.indices[1]) == 0
    assert int(extent) == 256


@T.prim_func
def auto_version_scatter(A: T.Tensor((4, 128), "float16"), C: T.Tensor((4, 128, 16), "float16")):
    with T.Kernel(1):
        x = T.alloc_shared((128,), "float16")
        y = T.alloc_shared((128, 16), "float16")
        T.annotate_buffer_versions({x: 2, y: 2})
        for t in T.Pipelined(4, num_stages=2):
            T.copy(A[t, :], x)
            T.copy(C[t, :, :], y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(128, 2):
                    y[i, j] = x[i]
            T.copy(y, C[t, :, :])


@pytest.mark.pto
def test_auto_versioning_keeps_coordinate_b16_scatter():
    _, captured = lower_case("auto_version_scatter", auto_version_scatter)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 0)
    (scatter,) = calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vscatter")
    assert str(scatter.args[3].dtype) == "uint16x128"
    origin, extent, _ = scatter.args[1].args
    assert [int(dim) for dim in origin.buffer.shape] == [2, 128, 16]
    assert not isinstance(origin.indices[0], tvm.tirx.IntImm)
    assert int(extent) == 128 * 16


@pytest.mark.pto
def test_empty_axis_reports_loop_extent_before_padding():
    @T.prim_func
    def main():
        with T.Kernel(1):
            y = T.alloc_shared((4, 128), "int32")
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 0):
                    y[i, j] = 1

    target = normalize_pto_target("pto")
    with target, pytest.raises(Exception, match="positive compile-time constant loop extents, got 0 for loop j"):
        ascend_transform.AscendLayoutInference()(tvm.IRModule.from_expr(main.with_attr("target", target)))


@pytest.mark.pto
@pytest.mark.parametrize("serial_bound", [False, True])
def test_flat_candidate_preserves_legal_inner_axis(serial_bound):
    @T.prim_func
    def main(A: T.Tensor((128,), "int32"), C: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128,), "int32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for g, j in T.Parallel(8, 16):
                    if serial_bound:
                        for k in T.serial(g + 1):
                            y[16 * g + j] = x[j] + k
                    else:
                        if x[16 * g + j] > 0:
                            y[16 * g + j] = x[j]
            T.copy(y, C)

    _, captured = lower_case("conditional_or_serial_inner", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)


@pytest.mark.pto
@pytest.mark.parametrize("conditional", [False, True])
def test_single_point_candidate_sees_bare_scalar_parameters(conditional):
    @T.prim_func
    def main(C: T.Tensor((128,), "float32"), alpha: T.float32, flag: T.bool):
        with T.Kernel(1):
            y = T.alloc_shared((128,), "float32")
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(1, 1):
                    if conditional:
                        if flag:
                            y[8 * i + j] = 1.0
                    else:
                        y[8 * i + j] = alpha
            T.copy(y, C)

    _, captured = lower_case(f"point_parameter_{conditional}", main)
    assert len(calls(captured["VectorizeParallelToPTO_after"], "tl.vmi.vstore")) == 1


@pytest.mark.pto
@pytest.mark.parametrize("bound", [False, True])
def test_address_select_with_integer_arithmetic_has_stable_cost(bound):
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((256,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((256,), "float32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(8, 8):
                    value = T.max(x[j], T.float32(1)) + T.float32(2)
                    if bound:
                        k = T.bind(T.Select(x[i] > 0.0, 1, 2) + 1)
                        y[32 * i + 4 * j + k] = value
                    else:
                        y[32 * i + 4 * j + (T.Select(x[i] > 0.0, 1, 2) + 1)] = value
            T.copy(y, C)

    _, captured = lower_case(f"address_coordinate_cost_{bound}", main)
    assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)


@T.prim_func
def dynamic_serial_lane_axis(A: T.Tensor((128,), "float32"), C: T.Tensor((256,), "float32"), n: T.int32):
    with T.Kernel(1):
        a = T.alloc_shared((128,), "float32")
        c = T.alloc_shared((256,), "float32")
        T.copy(A, a)
        T.copy(C, c)
        with T.SimdVF(lanes=128):
            slot = T.alloc_var("float32")
            for k in T.Parallel(128):
                slot = a[k]
            for i, j in T.Parallel(8, 8):
                for t in T.serial(n + 1, n + 3):
                    c[32 * i + 4 * j + (t - n - 1)] = slot + a[j * (1 + (t - n - 1) // 2)]
        T.copy(c, C)


@pytest.mark.pto
def test_dynamic_serial_min_preserves_lane_axis():
    # Both iterations read a[j]. Vectorizing i would change which slot is read.
    _assert_kept_axis("dynamic_serial_lane_axis", dynamic_serial_lane_axis, "i")


@T.prim_func
def dynamic_serial_b16_load(A: T.Tensor((128,), "float16"), C: T.Tensor((128,), "float16"), n: T.int32):
    with T.Kernel(1):
        a = T.alloc_shared((128,), "float16")
        c = T.alloc_shared((128,), "float16")
        T.copy(A, a)
        with T.SimdVF(lanes=128):
            for j in T.Parallel(128):
                for t in T.serial(n + 1, n + 3):
                    c[j] = a[j * (1 + (t - n - 1) // 2)]
        T.copy(c, C)


@pytest.mark.pto
def test_dynamic_serial_min_keeps_b16_load_continuous():
    _, captured = lower_case("dynamic_serial_b16_load", dynamic_serial_b16_load)
    mod = captured["VectorizeParallelToPTO_after"]
    assert len(calls(mod, "tl.vmi.vload")) == 1
    assert not calls(mod, "tl.vmi.vgather")


@T.prim_func
def wrapped_serial_bound(A: T.Tensor((67072,), "float16"), C: T.Tensor((8, 128), "float16")):
    with T.Kernel(1):
        a = T.alloc_shared((67072,), "float16")
        c = T.alloc_shared((8, 128), "float16")
        T.copy(A, a)
        T.ascend_set_flag("MTE2_V", 0)
        T.ascend_wait_flag("MTE2_V", 0)
        with T.SimdVF(lanes=128):
            for i, j in T.Parallel(4, 128):
                for t in T.serial(T.cast(T.cast(2 * i + 250, "uint8"), "int32"), T.cast(T.cast(2 * i + 250, "uint8"), "int32") + 2):
                    c[2 * i + t % 2, j] = a[(256 - t) * (256 - t) + 2 * j]
        T.ascend_set_flag("V_MTE3", 0)
        T.ascend_wait_flag("V_MTE3", 0)
        T.copy(c, C)


@pytest.mark.pto
def test_serial_bound_narrowing_preserves_wide_b16_base():
    # i=3 wraps the lower bound to zero, making the first address 65536.
    _, captured = lower_case("wrapped_serial_bound", wrapped_serial_bound, auto_schedule=False)
    mod = captured["VectorizeParallelToPTO_after"]
    (gather,) = calls(mod, "tl.vmi.vgather")
    (t,) = [loop.loop_var for loop in nodes(mod["wrapped_serial_bound"], tvm.tirx.For) if loop.loop_var.name == "t"]
    assert tvm.arith.Analyzer().can_prove_equal(gather.args[1], (256 - t) * (256 - t))
