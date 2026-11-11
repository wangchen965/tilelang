"""B16 offset arithmetic and conversion with and without a range proof."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm
from test_pto_parallel_gather_scatter import UINT16_RANGE_WARNING, assert_vector_axis, binding_values, calls, lower_case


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
def test_b16_transposed_index_uses_proven_offsets_without_vector_conversion(force_scatter):
    artifact, captured = lower_case(f"b16_transposed_index_{force_scatter}", b16_transposed_index_kernel(force_scatter))
    converted = captured["VectorizeParallelToPTO_after"]
    assert not calls(converted, "tl.vmi.vcvt")
    assert "pto.vmi.vcvt(" not in artifact.kernel_source
    if force_scatter:
        assert_vector_axis(captured["VerifyParallelToPTO_before"], 1)
        scatter = calls(converted, "tl.vmi.vscatter")
        assert len(scatter) == 1 and str(scatter[0].args[3].dtype) == "uint16x128"
        coordinates = calls(converted, "tl.vmi.vci")
        assert coordinates and all(str(call.dtype) == "uint16x128" for call in coordinates)
        arithmetic = calls(converted, "tl.vmi.vmul") + calls(converted, "tl.vmi.vadd")
        assert arithmetic and all(str(call.dtype) == "uint16x128" for call in arithmetic)


def affine_b16_scatter_kernel(extent=150, stride=2, origin=1, output_size=512):
    @T.prim_func
    def main(A: T.Tensor((256,), "float16"), C: T.Tensor((output_size,), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "float16")
            y = T.alloc_shared((output_size,), "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    y[stride * i + origin] = x[i]
            T.copy(y, C)

    return main


AFFINE_B16_SCATTER_CASES = [
    (150, 2, 1, 512),
    (128, 512, 511, 65536),
    (128, 512, 512, 65544),
    (127, 516, 519, 65536),
    (255, 258, 3, 65536),
    (128, 2, 0, 70000),
    (150, 512, 1, 76800),
]


@pytest.mark.pto
@pytest.mark.parametrize("extent,stride,origin,output_size", AFFINE_B16_SCATTER_CASES)
def test_affine_b16_offsets_use_uint16_from_the_coordinate_seed(extent, stride, origin, output_size, capfd):
    artifact, captured = lower_case("affine_b16_range", affine_b16_scatter_kernel(extent, stride, origin, output_size))
    converted = captured["VectorizeParallelToPTO_after"]
    scatter = calls(converted, "tl.vmi.vscatter")
    assert len(scatter) == 1 and str(scatter[0].args[3].dtype) == "uint16x128"
    (seed,) = calls(converted, "tl.vmi.vci")
    assert str(seed.dtype) == "uint16x128"
    arithmetic = calls(converted, "tl.vmi.vmul") + calls(converted, "tl.vmi.vadd")
    assert arithmetic and all(str(call.dtype) == "uint16x128" for call in arithmetic)
    assert not calls(converted, "tl.vmi.vcvt")
    assert "pto.vmi.vcvt(" not in artifact.kernel_source
    assert UINT16_RANGE_WARNING not in capfd.readouterr().err
    assert not calls(converted, "tl.vmi.vsel")
    if extent % 128:
        mask = binding_values(converted)[scatter[0].args[4]]
        assert mask.op.name == "tl.vmi.create_mask" and isinstance(mask.args[0], tvm.tirx.BufferLoad)


@pytest.mark.pto
def test_affine_b16_unproven_range_casts_only_the_final_offset(capfd):
    # Compile only. The first and last active lanes are 65536 elements apart.
    _, captured = lower_case("affine_b16_out_of_range", affine_b16_scatter_kernel(3, 32768, 1, 65544))
    assert UINT16_RANGE_WARNING in capfd.readouterr().err
    converted = captured["VectorizeParallelToPTO_after"]
    bindings = binding_values(converted)
    (scatter,) = calls(converted, "tl.vmi.vscatter")
    offset = scatter.args[3]
    for op in ("vcvt", "vadd", "vmul", "vci"):
        call = bindings[offset]
        assert call.op.name == f"tl.vmi.{op}"
        assert str(call.dtype) == ("uint16x128" if op == "vcvt" else "int32x128")
        offset = call.args[0]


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
def test_b16_offsets_use_proven_launch_coordinate_range():
    _, captured = lower_case("block_coordinate_b16_scatter", block_coordinate_b16_scatter)
    converted = captured["VectorizeParallelToPTO_after"]
    scatter = calls(converted, "tl.vmi.vscatter")
    assert len(scatter) == 1 and str(scatter[0].args[3].dtype) == "uint16x128"
    assert not calls(converted, "tl.vmi.vcvt")
