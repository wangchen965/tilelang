"""Uniform local slots used by automatic SimdVF regions."""

import pytest
import tilelang.ascend.language as T
from tilelang import tvm
from testing.ascend.language.pto.test_pto_parallel_vectorize_structure import _lower_capture, _vmi_calls

pytestmark = pytest.mark.pto


def slot_kernel(n, dtype, array):
    @T.prim_func
    def main(Y: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            y = T.alloc_shared((128,), dtype)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                if array:
                    slot = T.alloc_local((1,), dtype)
                    slot[0] = 10
                    for i in T.Parallel(n):
                        y[i] = slot[0]
                else:
                    counter = T.alloc_var(dtype, init=10)
                    for i in T.Parallel(n):
                        y[i] = counter
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("n", [1, 128])
@pytest.mark.parametrize("dtype,array", [("int32", False), ("float32", False), ("int32", True)])
def test_uniform_slot(n, dtype, array):
    mod, _ = _lower_capture(slot_kernel(n, dtype, array))
    assert len(_vmi_calls(mod)["tl.vmi.vstore"]) == 1


def counter_kernel(captured, update):
    @T.prim_func
    def main(Y: T.Tensor((256,), "int32")):
        with T.Kernel(1):
            y = T.alloc_shared((256,), "int32")
            if captured:
                counter = T.alloc_var("int32", init=10)
            with T.SimdVF(lanes=128):
                if not captured:
                    counter = T.alloc_var("int32", init=10)
                for i in T.Parallel(128):
                    y[i] = counter
                if update:
                    counter += 1
                for i in T.Parallel(128):
                    y[128 + i] = counter
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("captured", [False, True])
def test_counter_between_units(captured):
    mod, _ = _lower_capture(counter_kernel(captured, not captured))
    ops = _vmi_calls(mod)
    assert len(ops["tl.vmi.vstore"]) == 2
    assert "tl.vmi.vadd" not in ops


def test_captured_counter_cannot_update_between_units():
    with pytest.raises(ValueError, match="counter.*outside the VF block"):
        _lower_capture(counter_kernel(True, True))


@pytest.mark.parametrize("n", [1, 128])
@pytest.mark.parametrize("mode", ["constant", "varying", "add", "serial", "integer", "float", "else", "alias"])
def test_captured_counter_cannot_update_in_parallel(n, mode):
    @T.prim_func
    def main(Y: T.Tensor((128,), "int32"), flag: T.int32, scale: T.float32):
        with T.Kernel(1):
            y = T.alloc_shared((128,), "int32")
            counter = T.alloc_local((1,), "int32")
            counter[0] = 10
            with T.SimdVF(lanes=128):
                for i in T.Parallel(n):
                    if mode == "constant":
                        counter[0] = 1
                    elif mode == "varying":
                        counter[0] = i
                    elif mode == "add":
                        counter[0] += 1
                    elif mode == "serial":
                        for _j in T.serial(2):
                            counter[0] = 1
                    elif mode == "integer":
                        if flag > 0:
                            counter[0] = 1
                    elif mode == "float":
                        if scale > 0:
                            counter[0] += 1
                    elif mode == "else":
                        if scale > 0:
                            y[i] = counter[0]
                        else:
                            counter[0] = 0
                    else:
                        alias = T.view(counter)
                        alias[0] = 1
                    y[i] = counter[0]
            T.copy(y, Y)

    with pytest.raises(tvm.error.InternalError, match="external ordinary storage write"):
        _lower_capture(main)


def scalar_address_kernel(mode):
    @T.prim_func
    def main(X: T.Tensor((256,), "int32"), Y: T.Tensor((128,), "int32"), row: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((256,), "int32")
            y = T.alloc_shared((128,), "int32")
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                counter = T.alloc_var("int32", init=row)
                for i in T.Parallel(128):
                    if mode == "bind":
                        following = T.bind(counter + 1)
                        y[i] = x[i] + following
                    else:
                        y[i] = x[(counter % 2) * 128 + i]
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("mode", ["offset", "bind"])
def test_external_scalar_address(mode):
    mod, _ = _lower_capture(scalar_address_kernel(mode))
    ops = _vmi_calls(mod)
    assert len(ops["tl.vmi.vload"]) == 1
    assert "tl.vmi.vgather" not in ops


def integer_row_kernel():
    @T.prim_func
    def main(X: T.Tensor((4, 128), "int32"), Y: T.Tensor((4, 128), "int32"), step: T.int32):
        with T.Kernel(1):
            x = T.alloc_shared((4, 128), T.int32)
            y = T.alloc_shared((4, 128), T.int32)
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                row = T.alloc_var(T.int32, init=0)
                boundary = T.alloc_var(T.int32, init=step)
                for r in T.serial(4):
                    if r >= boundary:
                        row += 1
                        boundary += step
                    for i in T.Parallel(128):
                        y[r, i] = x[row, i]
            T.copy(y, Y)

    return main


def test_integer_row_uses_contiguous_load():
    mod, _ = _lower_capture(integer_row_kernel())
    ops = _vmi_calls(mod)
    assert len(ops["tl.vmi.vload"]) == 1 and "tl.vmi.vgather" not in ops
    assert "tl.vmi.vadd" not in ops


@pytest.mark.parametrize("n", [1, 128])
@pytest.mark.parametrize("alias", [False, True])
def test_captured_variable_write(n, alias):
    @T.prim_func
    def main(Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            y = T.alloc_shared((128,), "int32")
            counter = T.alloc_var("int32", init=10)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(n):
                    if alias:
                        view = T.view(counter.buffer)
                        view += 1
                    else:
                        counter += 1
                    y[i] = counter
            T.copy(y, Y)

    with pytest.raises(ValueError, match="outside the VF block"):
        _lower_capture(main)


def local_row_kernel(private):
    @T.prim_func
    def main(X: T.Tensor((2, 128), "int32"), Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((2, 128), "int32")
            y = T.alloc_shared((128,), "int32")
            T.copy(X, x)
            with T.SimdVF(lanes=128):
                row = T.alloc_local((1 if private else 2,), "int32")
                row[0] = 0
                if private:
                    for _i in T.Parallel(1):
                        row[0] = 1
                for j in T.Parallel(128):
                    y[j] = x[row[0], j]
            T.copy(y, Y)

    return main


def test_invalid_local_row_shape():
    with pytest.raises(tvm.error.InternalError, match="requires shape"):
        _lower_capture(local_row_kernel(private=False))


def test_private_row_between_units_uses_gather():
    mod, _ = _lower_capture(local_row_kernel(private=True))
    ops = _vmi_calls(mod)
    assert len(ops["tl.vmi.vgather"]) == 1 and "tl.vmi.vload" not in ops


def masked_counter_kernel(n):
    @T.prim_func
    def main(X: T.Tensor((128,), "float32"), Y: T.Tensor((128,), "int32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((128,), "int32")
            T.copy(X, x)
            T.copy(Y, y)
            with T.SimdVF(lanes=128):
                counter = T.alloc_var("int32", init=10)
                # This write makes counter lane-private even when n == 1.
                if x[0] > 0.0:
                    for i in T.Parallel(n):
                        counter += i + 1
                if x[1] > 0.0:
                    counter = 7
                for j in T.Parallel(127):
                    y[j] = counter
            T.copy(y, Y)

    return main


@pytest.mark.parametrize("n", [1, 128])
def test_masked_private_counter(n):
    mod, _ = _lower_capture(masked_counter_kernel(n))
    ops = _vmi_calls(mod)
    # Both the wrapped unit and the assignment between units preserve old lanes.
    assert len([v for v in ops["tl.vmi.vsel"] if v.dtype.lanes == 128]) == 2
