"""Masked indexed access lowering and source-level verification contracts."""

import pytest

import tilelang.ascend.language as T
from test_pto_parallel_gather_scatter import ascend_transform, binding_values, calls, indexed_kernel, lower_case, tvm
from testing.ascend._ir import nodes
from tilelang.ascend.target import normalize_pto_target


@pytest.fixture(scope="module")
def source_module():
    _, captured = lower_case("conditional_indexed_base", indexed_kernel())
    return captured["VerifyParallelToPTO_before"]


def replace_unit_body(mod, make_body):
    def rewrite(node):
        if not isinstance(node, tvm.tirx.For) or "pto_parallel_loop_layout" not in node.annotations:
            return None
        store = node.body
        assert isinstance(store, tvm.tirx.BufferStore)
        payload = store.value.buffer
        index = store.value.indices[0].buffer
        return tvm.tirx.For(
            node.loop_var,
            node.min,
            node.extent,
            node.kind,
            make_body(node.loop_var, payload, index, store.buffer),
            annotations=node.annotations,
        )

    return tvm.IRModule(
        {
            name: func.with_body(tvm.tirx.stmt_functor.ir_transform(func.body, None, rewrite, ["tirx.For"]))
            for name, func in mod.functions.items()
        }
    )


def verify_body(mod, make_body):
    mod = replace_unit_body(mod, make_body)
    with normalize_pto_target("pto"):
        result = ascend_transform.VerifyParallelToPTO()(mod)
    assert tvm.ir.structural_equal(mod, result), "Verify must preserve source evaluation and access positions"
    return result


def vectorize_body(mod, make_body):
    verified = verify_body(mod, make_body)
    with normalize_pto_target("pto"):
        return ascend_transform.VectorizeParallelToPTO()(verified)


@pytest.mark.pto
@pytest.mark.parametrize("serial", [False, True])
def test_guarded_bitwise_gather(serial):
    _, captured = lower_case("bitwise_gather", indexed_kernel(dtype="uint32"))

    def make_body(i, payload, index, output):
        j = tvm.tirx.Var("j", "int32")
        offset = index[i] + j if serial else index[i]
        value = payload[0] | (payload[offset] & tvm.tirx.IntImm("uint32", 255))
        store = tvm.tirx.BufferStore(output, value, [i])
        branch = tvm.tirx.IfThenElse(i < 150, store, None)
        return tvm.tirx.For(j, 0, 2, tvm.tirx.ForKind.SERIAL, branch) if serial else branch

    verify_body(captured["VerifyParallelToPTO_before"], make_body)


@pytest.mark.pto
@pytest.mark.parametrize("op", ["tirx.bitwise_and", "tirx.bitwise_or"])
def test_gather_in_bitwise_mask_uses_parent_mask(source_module, op):
    def make_body(i, payload, index, output):
        condition = tvm.tirx.call_intrin("bool", tvm.ir.Op.get(op), payload[index[i]] > 0, i < 150)
        return tvm.tirx.BufferStore(output, tvm.tirx.Select(condition, payload[i], tvm.tirx.FloatImm("float32", 0)), [i])

    mod = vectorize_body(source_module, make_body)
    (gather,) = calls(mod, "tl.vmi.vgather")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert gather.args[-1].same_as(store.args[-1])
    assert binding_values(mod)[gather.args[-1]].op.name == "tl.vmi.create_mask"


@pytest.mark.pto
def test_uniform_integer_complement_in_metadata(source_module):
    def make_body(i, payload, index, output):
        store = tvm.tirx.BufferStore(output, payload[i], [i])
        return tvm.tirx.AttrStmt(tvm.tirx.IntImm("int32", 0), "flags", ~index[0], store)

    verify_body(source_module, make_body)


def conditional_indexed_kernel(kind):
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
                    if kind == "branch":
                        if i < 100:
                            saved = x[idx[i]]
                            y[idx[i]] = saved
                        else:
                            y[idx[i]] = x[i]
                        y[i] = y[i] + x[i]
                    elif kind == "both":
                        y[i] = T.Select(i < 100, x[idx[i]], x[255 - idx[i]])
                    elif kind == "true":
                        y[i] = T.Select(i < 100, x[idx[i]], x[i])
                    elif kind == "false":
                        y[i] = T.Select(i < 100, x[i], x[idx[i]])
                    elif kind == "address":
                        k = T.Select((i >= 16) & (i < 100), idx[idx[i]], idx[i])
                        y[i] = x[k]
                    elif kind == "scatter_address":
                        use_nested = idx[i] > 0
                        y[T.Select(use_nested, idx[idx[i]], idx[i])] = x[i]
                    else:
                        if x[idx[i]] > 0:
                            y[i] = x[i]
                        else:
                            y[i] = x[idx[idx[i]]]
            T.copy(y, C)

    return main


def _tail_case(kind):
    _, captured = lower_case(f"conditional_indexed_{kind}", conditional_indexed_kernel(kind))
    mod = captured["VectorizeParallelToPTO_after"]
    bindings = binding_values(mod)
    (root,) = [var for var, value in bindings.items() if isinstance(value, tvm.tirx.Call) and value.op.name == "tl.vmi.create_mask"]
    assert isinstance(bindings[root].args[0], tvm.tirx.BufferLoad)
    (chunk,) = [loop.loop_var for loop in nodes(mod, tvm.tirx.For) if loop.loop_var.name == "q"]
    analyzer = tvm.arith.Analyzer()
    extent = tvm.tirx.min(150 - chunk * 128, 128)
    for load in calls(mod, "tl.vmi.vload"):
        assert int(load.annotations["size"]) == 128
        assert analyzer.can_prove_equal(load.args[0].args[1], extent)
    for store in calls(mod, "tl.vmi.vstore"):
        assert analyzer.can_prove_equal(store.args[1].args[1], extent)
    return mod, bindings, root


def _mask_condition(bindings, mask, parent):
    op = bindings[mask]
    assert op.op.name == "tl.vmi.vand" and op.args[0].same_as(parent)
    return op.args[1]


def _complemented_mask(bindings, mask, parent):
    inverse = bindings[_mask_condition(bindings, mask, parent)]
    assert inverse.op.name == "tl.vmi.vnot"
    return inverse.args[0]


@pytest.mark.pto
def test_branch_gather_scatter_restore_tail_mask():
    mod, bindings, root = _tail_case("branch")
    (gather,) = calls(mod, "tl.vmi.vgather")
    then_store, else_store = calls(mod, "tl.vmi.vscatter")
    then_mask = then_store.args[-1]
    assert gather.args[-1].same_as(then_mask)
    assert _complemented_mask(bindings, else_store.args[-1], root).same_as(then_mask)
    compare = bindings[_mask_condition(bindings, then_mask, root)]
    assert compare.op.name == "tl.vmi.vcmps" and int(compare.args[1]) == 100
    (add,) = calls(mod, "tl.vmi.vadd")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert add.args[-1].same_as(root) and store.args[-1].same_as(root)


def _masked_scalar_read(kind):
    @T.prim_func
    def main(A: T.Tensor((2, 128), "float32"), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "float32"), k: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((2, 128), "float32")
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if kind == "scalar_if":
                        if k > 0:
                            y[i] = a[0, 64 // k]
                    elif i < k:
                        if kind == "div":
                            y[idx[i]] = a[0, 64 // k]
                        elif kind == "mod":
                            y[idx[i]] = a[0, 64 % k]
                        elif kind == "continuous":
                            y[i] = a[0, k]
                        elif kind == "view":
                            view = T.view(a, shape=(2, 128), strides=(64 // k, 1))
                            y[i] = view[1, 0]
                        elif kind == "serial":
                            for j in T.serial(64 // k):
                                y[i] = a[0, j]
                        elif kind == "nested":
                            y[i] = a[0, idx[64 // k]]
                        else:
                            y[idx[i]] = a[1, 2]
            T.copy(y, C)

    _, captured = lower_case(f"masked_scalar_read_{kind}", main)
    return captured["VectorizeParallelToPTO_after"]


def masked_index_arithmetic_kernel(kind):
    dtype = "float8_e4m3fn" if kind == "point" else "float32"

    @T.prim_func
    def main(A: T.Tensor((128,), dtype), I: T.Tensor((128,), "int32"), C: T.Tensor((128,), "float32"), divisor: T.int32, k: T.int32):
        with T.Kernel(1):
            a = T.alloc_shared((128,), dtype)
            idx = T.alloc_shared((128,), "int32")
            y = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            T.copy(I, idx)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    if kind == "point":
                        if i + k < 128:
                            y[idx[i]] = T.cast(a[k], "float32")
                    elif kind == "select":
                        y[i] = T.Select(i < k, a[idx[i] + 64 // divisor], a[i])
                    elif kind == "direct_select":
                        y[i] = T.Select(i < k, a[i] + T.cast(64 // divisor, "float32"), a[i])
                    elif i < k:
                        if kind == "gather":
                            y[i] = a[idx[i] + 64 // divisor]
                        elif kind == "scatter":
                            y[idx[i] + 64 // divisor] = a[i]
                        elif kind == "address_select":
                            y[i] = a[T.Select(i < 5, idx[i], 64 // divisor)]
                        elif kind == "value":
                            y[idx[i]] = a[i] + T.cast(64 // divisor, "float32")
                        elif kind == "direct":
                            y[i] = a[64 // divisor]
            T.copy(y, C)

    return main


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind", ["div", "mod", "view", "serial", "nested", "direct", "direct_select", "gather", "scatter", "address_select", "select", "value"]
)
def test_masked_scalar_arithmetic_preserves_divisor(kind):
    if kind in ("div", "mod", "view", "serial", "nested"):
        mod = _masked_scalar_read(kind)
        divisor = mod["main"].params[-1]
    else:
        _, captured = lower_case(f"masked_arithmetic_{kind}", masked_index_arithmetic_kernel(kind))
        mod = captured["VectorizeParallelToPTO_after"]
        divisor = mod["main"].params[-2]
        if kind in ("direct", "direct_select"):
            assert not calls(mod, "tl.vmi.vgather") and not calls(mod, "tl.vmi.vscatter")
        else:
            (access,) = calls(mod, "tl.vmi.vscatter" if kind in ("scatter", "value") else "tl.vmi.vgather")
            assert binding_values(mod)[access.args[-1]].op.name == "tl.vmi.vand"
    # A view can retain address arithmetic in its stride metadata.
    if kind == "view":
        (read,) = [value for value in binding_values(mod).values() if isinstance(value, tvm.tirx.BufferLoad)]
        ops = nodes(read.buffer.strides[0], tvm.tirx.FloorDiv)
    else:
        ops = nodes(mod, tvm.tirx.FloorMod if kind == "mod" else tvm.tirx.FloorDiv)
    assert ops and all(op.b.same_as(divisor) for op in ops)
    if kind == "nested":
        assert not calls(mod, "tirx.if_then_else")
        (read,) = [value for value in binding_values(mod).values() if isinstance(value, tvm.tirx.BufferLoad)]
        assert read.buffer.name == "a" and read.indices[1].buffer.name == "idx"


@pytest.mark.pto
def test_scalar_if_keeps_division_inside_branch():
    mod = _masked_scalar_read("scalar_if")
    (branch,) = nodes(mod, tvm.tirx.IfThenElse)
    (division,) = nodes(mod, tvm.tirx.FloorDiv)
    assert division.b.same_as(mod["main"].params[-1])
    assert nodes(branch.then_case, tvm.tirx.FloorDiv)[0].same_as(division)
    assert not calls(mod, "tirx.if_then_else")


@pytest.mark.pto
def test_masked_fp8_point_load_keeps_original_index():
    _, captured = lower_case("masked_fp8_point", masked_index_arithmetic_kernel("point"))
    mod = captured["VectorizeParallelToPTO_after"]
    k = mod["main"].params[-1]
    (point,) = [load for load in calls(mod, "tl.vmi.vload") if int(load.annotations["size"]) == 1]
    ptr = point.args[0]
    assert int(ptr.args[1]) == 1
    (index,) = ptr.args[0].indices
    assert index.same_as(k)
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    assert binding_values(mod)[scatter.args[-1]].op.name == "tl.vmi.vand"


@pytest.mark.pto
def test_nonindexed_branch_keeps_dynamic_scalar_read():
    mod = _masked_scalar_read("continuous")
    assert not calls(mod, "tirx.if_then_else")
    (read,) = [value for value in binding_values(mod).values() if isinstance(value, tvm.tirx.BufferLoad)]
    row, col = read.indices
    assert read.buffer.name == "a" and int(row) == 0 and col.same_as(mod["main"].params[-1])


@pytest.mark.pto
def test_masked_in_bounds_scalar_read_keeps_coordinates():
    mod = _masked_scalar_read("constant")
    assert not calls(mod, "tirx.if_then_else")
    (read,) = [value for value in binding_values(mod).values() if isinstance(value, tvm.tirx.BufferLoad)]
    assert [int(index) for index in read.indices] == [1, 2]


@pytest.mark.pto
def test_gather_condition_and_nested_else_use_distinct_masks():
    mod, bindings, root = _tail_case("condition")
    condition, index, value = calls(mod, "tl.vmi.vgather")
    then_store, else_store = calls(mod, "tl.vmi.vstore")
    assert condition.args[-1].same_as(root)
    assert index.args[-1].same_as(else_store.args[-1]) and value.args[-1].same_as(else_store.args[-1])
    assert _complemented_mask(bindings, else_store.args[-1], root).same_as(then_store.args[-1])


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["both", "true", "false"])
def test_select_masks_only_gather_arms(kind):
    mod, bindings, root = _tail_case(kind)
    (select,) = calls(mod, "tl.vmi.vsel")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert store.args[-1].same_as(root) and bindings[store.args[0]].same_as(select)
    cond, left, right = select.args
    assert bindings[cond].op.name == "tl.vmi.vcmps"
    assert bindings[left].op.name == ("tl.vmi.vload" if kind == "false" else "tl.vmi.vgather")
    assert bindings[right].op.name == ("tl.vmi.vload" if kind == "true" else "tl.vmi.vgather")
    if kind == "true":
        assert not calls(mod, "tl.vmi.vnot")
        then_mask = bindings[left].args[-1]
    else:
        else_mask = bindings[right].args[-1]
        then_mask = _complemented_mask(bindings, else_mask, root)
        if kind == "both":
            assert bindings[left].args[-1].same_as(then_mask)
            (sub,) = calls(mod, "tl.vmi.vsub")
            assert sub.args[-1].same_as(else_mask)
    assert _mask_condition(bindings, then_mask, root).same_as(cond)


@pytest.mark.pto
def test_single_iteration_masked_scatter_accepts_one_lane_offset():
    @T.prim_func
    def main(A: T.Tensor((128,), "float32"), C: T.Tensor((128,), "float32"), alpha: T.float32):
        with T.Kernel(1):
            a = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((128,), "float32")
            T.copy(A, a)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(1):
                    if a[i] > 1.0:
                        y[T.Select(alpha > 0.0, 3, 4)] = 1.0
            T.copy(y, C)

    _, captured = lower_case("masked_single_iteration_scatter", main)
    mod = captured["VectorizeParallelToPTO_after"]
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    values = binding_values(mod)
    assert values[scatter.args[-1]].op.name == "tl.vmi.vand"
    offsets = values[scatter.args[-2]]
    assert offsets.op.name == "tl.vmi.vbrc"
    select = values[offsets.args[0]]
    assert select.op.name == "tl.vmi.vsel" and select.dtype.lanes == 1
    assert not calls(mod, "tl.vmi.vstore")


@pytest.mark.pto
def test_uniform_scatter_offset_broadcasts_one_lane_select(source_module):
    def make_body(i, payload, index, output):
        offset = tvm.tirx.Select(payload[0] > 0, 3, 4)
        return tvm.tirx.IfThenElse(i == 7, tvm.tirx.BufferStore(output, payload[i], [offset]), None)

    mod = vectorize_body(source_module, make_body)
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    values = binding_values(mod)
    broadcast = values[scatter.args[-2]]
    assert broadcast.op.name == "tl.vmi.vbrc" and broadcast.dtype.lanes == 128
    select = values[broadcast.args[0]]
    assert select.op.name == "tl.vmi.vsel" and select.dtype.lanes == 1
    assert values[scatter.args[-1]].op.name == "tl.vmi.vand"


@pytest.mark.pto
def test_select_inside_branch_keeps_divmod_offsets_under_separate_masks(source_module):
    def make_body(i, payload, index, output):
        value = tvm.tirx.Select(i < 100, payload[index[i] // 3], payload[index[i] % 3])
        return tvm.tirx.IfThenElse(i < 150, tvm.tirx.BufferStore(output, value, [i]), None)

    mod = vectorize_body(source_module, make_body)
    (store,) = calls(mod, "tl.vmi.vstore")
    (select,) = calls(mod, "tl.vmi.vsel")
    left, right = calls(mod, "tl.vmi.vgather")
    bindings = binding_values(mod)
    parent = store.args[-1]
    assert bindings[parent].op.name == "tl.vmi.vand"
    assert _mask_condition(bindings, left.args[-1], parent).same_as(select.args[0])
    assert _complemented_mask(bindings, right.args[-1], parent).same_as(left.args[-1])
    for gather, op in ((left, "vfloordiv"), (right, "vfloormod")):
        offset = bindings[gather.args[-2]]
        assert offset.op.name == f"tl.vmi.{op}" and offset.args[-1].same_as(gather.args[-1])


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["address", "scatter_address"])
def test_address_select_narrows_nested_gather_only(kind):
    mod, bindings, root = _tail_case(kind)
    (select,) = calls(mod, "tl.vmi.vsel")
    cond, left, right = select.args
    assert bindings[left].op.name == "tl.vmi.vgather" and bindings[right].op.name == "tl.vmi.vload"
    assert _mask_condition(bindings, bindings[left].args[-1], root).same_as(cond)
    assert not calls(mod, "tl.vmi.vnot")
    if kind == "address":
        assert bindings[cond].op.name == "tl.vmi.vand"
        _, outer = calls(mod, "tl.vmi.vgather")
        (store,) = calls(mod, "tl.vmi.vstore")
        assert store.args[-1].same_as(root)
    else:
        (outer,) = calls(mod, "tl.vmi.vscatter")
    assert outer.args[-1].same_as(root)
    offset = bindings[outer.args[-2]]
    if isinstance(offset, tvm.tirx.Var):
        offset = bindings[offset]
    assert offset.same_as(select)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["load", "store", "uniform_store", "predicate_read", "nested_index"])
def test_nontrivial_access_predicate_is_rejected(source_module, kind):
    def make_body(i, payload, index, output):
        if kind == "load":
            value = tvm.tirx.BufferLoad(payload, [index[i]], predicate=i < 150)
            return tvm.tirx.BufferStore(output, value, [i])
        if kind == "store":
            return tvm.tirx.BufferStore(output, payload[i], [index[i]], predicate=i < 150)
        if kind == "uniform_store":
            return tvm.tirx.BufferStore(output, payload[i], [0], predicate=i < 150)
        if kind == "nested_index":
            return tvm.tirx.BufferStore(output, payload[index[index[i]]], [i], predicate=i < 150)
        return tvm.tirx.BufferStore(output, payload[i], [i], predicate=payload[index[i]] > 0)

    with pytest.raises(Exception) as error:
        verify_body(source_module, make_body)
    message = str(error.value)
    buffer = "x" if kind == "load" else "y"
    assert f"buffer `{buffer}` carries an access predicate that is not provably true" in message


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["branch", "select", "scatter_value_select", "predicate"])
def test_unconditional_gather_keeps_its_execution_position(source_module, kind):
    def make_body(i, payload, index, output):
        saved = tvm.tirx.Var("saved", "float32")
        bind = tvm.tirx.Bind(saved, payload[index[i]])
        store = tvm.tirx.BufferStore(output, saved, [i])
        if kind == "branch":
            store = tvm.tirx.IfThenElse(i < 150, store, None)
        elif kind == "select":
            store = tvm.tirx.BufferStore(output, tvm.tirx.Select(i < 150, saved, tvm.tirx.FloatImm("float32", 0)), [i])
        elif kind == "scatter_value_select":
            store = tvm.tirx.BufferStore(output, tvm.tirx.Select(i < 150, saved, tvm.tirx.FloatImm("float32", 0)), [index[i]])
        else:
            store = tvm.tirx.BufferStore(output, saved, [i], predicate=i < 150)
        return tvm.tirx.SeqStmt([bind, store])

    if kind == "predicate":
        with pytest.raises(Exception, match="access predicate that is not provably true"):
            verify_body(source_module, make_body)
    else:
        verify_body(source_module, make_body)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["branch", "select", "predicate", "unsupported_call"])
def test_continuous_control_flow_keeps_existing_contract(source_module, kind):
    def make_body(i, payload, index, output):
        store = tvm.tirx.BufferStore(output, payload[i], [i])
        if kind == "branch":
            return tvm.tirx.IfThenElse(i < 150, store, None)
        if kind == "predicate":
            return tvm.tirx.BufferStore(output, payload[i], [i], predicate=i < 150)
        if kind == "unsupported_call":
            value = tvm.tirx.if_then_else(i < 150, payload[index[i]], tvm.tirx.FloatImm("float32", 0))
        else:
            value = tvm.tirx.Select(i < 150, payload[i], tvm.tirx.FloatImm("float32", 0))
        return tvm.tirx.BufferStore(output, value, [i])

    if kind in ("predicate", "unsupported_call"):
        diagnostic = "access predicate that is not provably true" if kind == "predicate" else "unsupported Call"
        with pytest.raises(Exception, match=diagnostic):
            verify_body(source_module, make_body)
    else:
        verify_body(source_module, make_body)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "true_predicate", "scatter", "scalar_select_index", "uniform_select_load"])
def test_unconditional_indexed_access_remains_accepted(source_module, kind):
    def make_body(i, payload, index, output):
        if kind in ("gather", "true_predicate"):
            return tvm.tirx.BufferStore(output, payload[index[i]], [i], predicate=True if kind == "true_predicate" else None)
        if kind == "uniform_select_load":
            offset = index[i] + tvm.tirx.Select(index[0] > 0, index[0], index[1])
            return tvm.tirx.BufferStore(output, payload[i], [offset])
        offsets = index[i]
        if kind == "scalar_select_index":
            offsets = offsets + tvm.tirx.Select(index[0] > 0, 0, 1)
        return tvm.tirx.BufferStore(output, payload[i], [offsets])

    verify_body(source_module, make_body)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather_after_branch", "scatter_after_branch", "saved_index_in_select"])
def test_conditional_context_does_not_spread_to_unconditional_accesses(source_module, kind):
    def make_body(i, payload, index, output):
        if kind == "saved_index_in_select":
            saved = tvm.tirx.Var("saved_index", "int32")
            offset = index[i] + tvm.tirx.Select(saved > 0, 0, 1)
            return tvm.tirx.SeqStmt([tvm.tirx.Bind(saved, index[index[i]]), tvm.tirx.BufferStore(output, payload[i], [offset])])
        branch = tvm.tirx.IfThenElse(i < 150, tvm.tirx.BufferStore(output, payload[i], [i]), None)
        access = (
            tvm.tirx.BufferStore(output, payload[index[i]], [i])
            if kind == "gather_after_branch"
            else tvm.tirx.BufferStore(output, payload[i], [index[i]])
        )
        return tvm.tirx.SeqStmt([branch, access])

    mod = vectorize_body(source_module, make_body)
    bindings = binding_values(mod)
    for operation in calls(mod, "tl.vmi.vgather") + calls(mod, "tl.vmi.vscatter"):
        assert bindings[operation.args[-1]].op.name == "tl.vmi.create_mask"


@pytest.mark.pto
def test_branch_local_index_alias_is_used_for_access_classification(source_module):
    def make_body(i, payload, index, output):
        saved = tvm.tirx.Var("saved_index", "int32")
        body = tvm.tirx.SeqStmt([tvm.tirx.Bind(saved, index[i]), tvm.tirx.BufferStore(output, payload[saved], [i])])
        return tvm.tirx.IfThenElse(i < 150, body, None)

    mod = vectorize_body(source_module, make_body)
    (gather,) = calls(mod, "tl.vmi.vgather")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert gather.args[-1].same_as(store.args[-1])


@pytest.mark.pto
@pytest.mark.parametrize("continuous", [True, False])
def test_predicated_read_in_view_origin_is_checked_for_scalar_addresses(source_module, continuous):
    def make_body(i, payload, index, output):
        origin = tvm.tirx.BufferLoad(index, [0], predicate=i < 150)
        view = tvm.tirx.decl_buffer(payload.shape, payload.dtype, data=payload.data, elem_offset=origin)
        return tvm.tirx.BufferStore(output, view[i if continuous else 0], [i])

    with pytest.raises(Exception, match=r"buffer `idx` carries an access predicate that is not provably true"):
        verify_body(source_module, make_body)


@pytest.mark.pto
def test_unanalyzable_conditional_address_reports_its_context(source_module):
    def make_body(i, payload, index, output):
        offset = tvm.tirx.call_extern("int32", "opaque_index", i)
        return tvm.tirx.IfThenElse(i < 150, tvm.tirx.BufferStore(output, payload[offset], [i]), None)

    with pytest.raises(Exception, match="store value.*address expression.*unsupported call"):
        verify_body(source_module, make_body)
