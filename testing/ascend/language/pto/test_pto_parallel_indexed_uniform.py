"""Uniform scatter targets preserve scalar addressing and SSA."""

import pytest

import tilelang.ascend.language as T
from tilelang import tvm

import test_pto_parallel_gather_scatter as gs
from testing.ascend._ir import nodes


def uniform_store_kernel(value_kind="vector", extent=256, *, select_target=False):
    @T.prim_func
    def main(A: T.Tensor((256,), "int32"), C: T.Tensor((512,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((512,), "int32")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(extent):
                    if select_target:
                        y[T.Select(x[0] > 0, 131, 135)] = x[i]
                    elif value_kind == "scalar":
                        y[131] = 7
                    else:
                        y[131] = x[i]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize("value_kind", ["scalar", "vector"])
@pytest.mark.parametrize("extent", [256, 150])
def test_uniform_store_broadcasts_actual_nonzero_offset(value_kind, extent):
    _, captured = gs.lower_case(f"uniform_store_{value_kind}_{extent}", uniform_store_kernel(value_kind, extent))
    mod = captured["VectorizeParallelToPTO_after"]
    scatter = gs.calls(mod, "tl.vmi.vscatter")
    assert len(scatter) == 1, "duplicate active targets are admitted as scatter"
    scatter = scatter[0]
    pointer = scatter.args[1]
    assert pointer.args[0].buffer.name == "y"
    assert int(pointer.args[0].indices[0]) == 0
    assert int(pointer.args[1]) == 512, "the descriptor covers the actual owner"
    assert int(pointer.args[2]) == 2
    assert int(scatter.args[2]) == 0
    assert str(scatter.args[0].dtype) == str(scatter.args[3].dtype) == "int32x128"
    assert str(scatter.args[4].dtype) == "boolx128"
    bindings = gs.binding_values(mod)
    offsets = bindings[scatter.args[3]]
    assert offsets.op.name == "tl.vmi.vbrc"
    assert int(offsets.args[0]) == 131, "scatter consumes the real nonzero uniform offset"
    mask = bindings[scatter.args[4]]
    assert mask.op.name == "tl.vmi.create_mask"
    if extent == 150:
        assert isinstance(mask.args[0], tvm.tirx.BufferLoad) and mask.args[0].buffer.name.startswith("remaining")
    else:
        assert int(mask.args[0]) == 128
    if value_kind == "scalar":
        value = bindings[scatter.args[0]]
        assert value.op.name == "tl.vmi.vbrc" and int(value.args[0]) == 7
    loads = gs.calls(mod, "tl.vmi.vload")
    assert len(loads) == int(value_kind == "vector")
    assert not gs.calls(mod, "tl.vmi.vsel")
    assert not gs.calls(mod, "tl.vmi.vgather")
    assert not gs.calls(mod, "tl.vmi.vstore")


@pytest.mark.pto
def test_unconditional_uniform_store_keeps_scalar_select_target():
    _, captured = gs.lower_case("uniform_store_scalar_select_target", uniform_store_kernel(select_target=True))
    mod = captured["VectorizeParallelToPTO_after"]
    (scatter,) = gs.calls(mod, "tl.vmi.vscatter")
    bindings = gs.binding_values(mod)
    offsets = bindings[scatter.args[3]]
    assert offsets.op.name == "tl.vmi.vbrc"
    target = offsets.args[0]
    assert isinstance(target, tvm.tirx.Select)
    assert int(target.true_value) == 131 and int(target.false_value) == 135
    # The scalar load can be inline or bound before the broadcast.
    condition = tvm.tirx.stmt_functor.substitute(target.condition, bindings)
    (read,) = nodes(condition, tvm.tirx.BufferLoad)
    assert read.buffer.name == "x" and int(read.indices[0]) == 0
    assert not gs.calls(mod, "tl.vmi.vgather")
    assert not gs.calls(mod, "tl.vmi.vsel"), "the scalar address Select does not create a conditional scatter mask"
