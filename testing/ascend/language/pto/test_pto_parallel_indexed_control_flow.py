"""Check branch masks and indexed memory operations at the Verify boundary."""

import pytest

from test_pto_parallel_gather_scatter import ascend_transform, binding_values, calls, indexed_kernel, lower_case, tvm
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


def assert_branch_mask(mod, mask, *, otherwise=False):
    bindings = binding_values(mod)
    branch = bindings[mask]
    assert branch.op.name == "tl.vmi.vand"
    parent, condition = branch.args
    assert bindings[parent].op.name == "tl.vmi.create_mask"
    if otherwise:
        assert bindings[condition].op.name == "tl.vmi.vnot"
        then = bindings[bindings[condition].args[0]]
        assert then.op.name == "tl.vmi.vand" and then.args[0].same_as(parent)
        condition = then.args[1]
    assert bindings[condition].op.name in ("tl.vmi.vcmps", "tl.vmi.vcmp")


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

    mod = vectorize_body(captured["VerifyParallelToPTO_before"], make_body)
    (gather,) = calls(mod, "tl.vmi.vgather")
    (store,) = calls(mod, "tl.vmi.vstore")
    assert_branch_mask(mod, gather.args[-1])
    assert gather.args[-1].same_as(store.args[-1])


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
@pytest.mark.parametrize("malformed", ["arity", "dtype"])
def test_malformed_bitwise_mask_fails_verification(source_module, malformed):
    def make_body(i, payload, index, output):
        args = [payload[i] > 0]
        if malformed == "dtype":
            args.append(index[i])
        condition = tvm.tirx.call_intrin("bool", tvm.ir.Op.get("tirx.bitwise_and"), *args)
        return tvm.tirx.BufferStore(output, tvm.tirx.Select(condition, payload[i], tvm.tirx.FloatImm("float32", 0)), [i])

    with pytest.raises(Exception, match=r"tirx\.bitwise_and.*(?:operand count|matching bool)"):
        verify_body(source_module, make_body)


@pytest.mark.pto
def test_uniform_integer_complement_in_metadata(source_module):
    def make_body(i, payload, index, output):
        store = tvm.tirx.BufferStore(output, payload[i], [i])
        return tvm.tirx.AttrStmt(tvm.tirx.IntImm("int32", 0), "flags", ~index[0], store)

    verify_body(source_module, make_body)


def branch_body(kind, location):
    def make_body(i, payload, index, output):
        condition = i < 150
        access = tvm.tirx.BufferLoad(payload, [index[i]])
        if kind == "nested_index":
            access = tvm.tirx.BufferLoad(payload, [index[index[i]]])
        if kind in ("gather", "nested_index"):
            statement = tvm.tirx.BufferStore(output, access, [i])
        elif kind == "bind":
            saved = tvm.tirx.Var("saved", "float32")
            statement = tvm.tirx.SeqStmt([tvm.tirx.Bind(saved, access), tvm.tirx.BufferStore(output, saved, [i])])
        elif kind == "scatter":
            statement = tvm.tirx.BufferStore(output, payload[i], [index[i]])
        else:
            statement = tvm.tirx.BufferStore(output, payload[i], [0])
        if location == "condition":
            return tvm.tirx.IfThenElse(access > 0, tvm.tirx.BufferStore(output, payload[i], [i]), None)
        if location == "then":
            return tvm.tirx.IfThenElse(condition, statement, None)
        return tvm.tirx.IfThenElse(condition, tvm.tirx.BufferStore(output, payload[i], [i]), statement)

    return make_body


@pytest.mark.pto
@pytest.mark.parametrize(
    "kind,location",
    [
        ("gather", "condition"),
        ("gather", "then"),
        ("gather", "else"),
        ("bind", "then"),
        ("nested_index", "else"),
        ("scatter", "then"),
        ("scatter", "else"),
        ("uniform_store", "then"),
    ],
)
def test_branch_indexed_access_uses_active_mask(source_module, kind, location):
    mod = vectorize_body(source_module, branch_body(kind, location))
    operation = "vscatter" if kind in ("scatter", "uniform_store") else "vgather"
    accesses = calls(mod, "tl.vmi." + operation)
    assert len(accesses) == (2 if kind == "nested_index" else 1)
    mask = accesses[0].args[-1]
    assert all(access.args[-1].same_as(mask) for access in accesses)
    if location == "condition":
        (store,) = calls(mod, "tl.vmi.vstore")
        assert binding_values(mod)[store.args[-1]].args[0].same_as(mask)
        assert_branch_mask(mod, store.args[-1])
    else:
        assert_branch_mask(mod, mask, otherwise=location == "else")


@pytest.mark.pto
@pytest.mark.parametrize("location", ["condition", "true value", "false value", "nested index", "unconditional_scatter_index"])
def test_select_indexed_reads_use_their_arm_mask(source_module, location):
    def make_body(i, payload, index, output):
        gather = payload[index[i]]
        condition = gather > 0 if location == "condition" else i < 150
        true_value = gather if location == "true value" else payload[i]
        false_value = gather if location == "false value" else tvm.tirx.FloatImm("float32", 0)
        if location == "nested index":
            true_value = payload[index[index[i]]]
        if location == "unconditional_scatter_index":
            offset = tvm.tirx.Select(i < 150, index[index[i]], index[i])
            return tvm.tirx.BufferStore(output, payload[i], [offset])
        return tvm.tirx.BufferStore(output, tvm.tirx.Select(condition, true_value, false_value), [i])

    mod = vectorize_body(source_module, make_body)
    gathers = calls(mod, "tl.vmi.vgather")
    assert len(gathers) == (2 if location == "nested index" else 1)
    for gather in gathers:
        if location == "condition":
            assert binding_values(mod)[gather.args[-1]].op.name == "tl.vmi.create_mask"
        else:
            assert_branch_mask(mod, gather.args[-1], otherwise=location == "false value")
    if location == "unconditional_scatter_index":
        (scatter,) = calls(mod, "tl.vmi.vscatter")
        assert binding_values(mod)[scatter.args[-1]].op.name == "tl.vmi.create_mask"


@pytest.mark.pto
@pytest.mark.parametrize("scalar", [False, True])
def test_select_gathers_partition_the_enclosing_scatter_mask(source_module, scalar):
    def make_body(i, payload, index, output):
        condition = index[0] > 0 if scalar else i < 150
        value = tvm.tirx.Select(condition, payload[index[i]], payload[255 - index[i]])
        return tvm.tirx.IfThenElse(i >= 19, tvm.tirx.BufferStore(output, value, [index[i]]), None)

    mod = vectorize_body(source_module, make_body)
    bindings = binding_values(mod)
    (scatter,) = calls(mod, "tl.vmi.vscatter")
    parent = scatter.args[-1]
    assert_branch_mask(mod, parent)
    (select,) = calls(mod, "tl.vmi.vsel")
    condition, yes, no = select.args
    assert bindings[yes].op.name == bindings[no].op.name == "tl.vmi.vgather"
    then_mask, else_mask = bindings[yes].args[-1], bindings[no].args[-1]
    assert bindings[then_mask].op.name == bindings[else_mask].op.name == "tl.vmi.vand"
    assert bindings[then_mask].args[0].same_as(parent) and bindings[then_mask].args[1].same_as(condition)
    assert bindings[else_mask].args[0].same_as(parent)
    complement = bindings[bindings[else_mask].args[1]]
    assert complement.op.name == "tl.vmi.vnot" and complement.args[0].same_as(then_mask)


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
    operation = "vscatter" if kind == "scatter_after_branch" else "vgather"
    (access,) = calls(mod, "tl.vmi." + operation)
    assert binding_values(mod)[access.args[-1]].op.name == "tl.vmi.create_mask"


@pytest.mark.pto
def test_branch_local_index_alias_is_used_for_access_classification(source_module):
    def make_body(i, payload, index, output):
        saved = tvm.tirx.Var("saved_index", "int32")
        body = tvm.tirx.SeqStmt([tvm.tirx.Bind(saved, index[i]), tvm.tirx.BufferStore(output, payload[saved], [i])])
        return tvm.tirx.IfThenElse(i < 150, body, None)

    mod = vectorize_body(source_module, make_body)
    (gather,) = calls(mod, "tl.vmi.vgather")
    assert_branch_mask(mod, gather.args[-1])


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
def test_branch_definition_does_not_leak_into_else(source_module):
    def make_body(i, payload, index, output):
        alias = tvm.tirx.Var("then_only", "int32")
        return tvm.tirx.IfThenElse(
            i < 150,
            tvm.tirx.Bind(alias, i),
            tvm.tirx.BufferStore(output, payload[alias], [i]),
        )

    with pytest.raises(Exception, match="then_only.*never defined"):
        verify_body(source_module, make_body)


@pytest.mark.pto
def test_select_single_gather_arm_does_not_emit_else_mask(source_module):
    def make_body(i, payload, index, output):
        value = tvm.tirx.Select(i < 150, payload[index[i]], payload[i] + payload[i])
        return tvm.tirx.BufferStore(output, value, [i])

    mod = vectorize_body(source_module, make_body)
    (gather,) = calls(mod, "tl.vmi.vgather")
    assert_branch_mask(mod, gather.args[-1])
    assert calls(mod, "tl.vmi.vnot") == []


@pytest.mark.pto
@pytest.mark.parametrize("direct_cast", [False, True])
def test_malformed_mask_op_in_address_is_rejected_cleanly(source_module, direct_cast):
    def make_body(i, payload, index, output):
        bad = tvm.tirx.call_intrin("bool", tvm.ir.Op.get("tirx.bitwise_and"), i < 64)
        offset = tvm.tirx.Cast("int32", bad) if direct_cast else tvm.tirx.Select(bad, 0, 1)
        return tvm.tirx.BufferStore(output, payload[offset], [i])

    with pytest.raises(Exception, match=r"\[VerifyParallelToPTO\].*unsupported call"):
        verify_body(source_module, make_body)


@pytest.mark.pto
def test_unanalyzable_conditional_address_is_rejected(source_module):
    def make_body(i, payload, index, output):
        offset = tvm.tirx.call_extern("int32", "opaque_index", i)
        return tvm.tirx.IfThenElse(i < 150, tvm.tirx.BufferStore(output, payload[offset], [i]), None)

    with pytest.raises(Exception, match="buffer `x`.*unsupported call"):
        verify_body(source_module, make_body)
