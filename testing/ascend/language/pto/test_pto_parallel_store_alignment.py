"""Compile Parallel stores with static, dynamic, and assumed alignment."""

from pathlib import Path

import pytest

import tilelang
from tilelang.ascend import language as T
from tilelang.ascend.target import normalize_pto_target
from tilelang.contrib.pto_toolchain import compile_ptodsl_to_pto, parse_pto_kernel_names
from tilelang.engine.lower import lower


def _dynamic_store_kernel(assume_multiple, extra_offset, bind_condition=False):
    @T.prim_func
    def kernel(
        source: T.Tensor((256,), T.float32),
        output: T.Tensor((256,), T.float32),
        k: T.int32,
    ):
        with T.Kernel(1):
            source_ub = T.alloc_shared((256,), T.float32)
            output_ub = T.alloc_shared((256,), T.float32)
            T.copy(source, source_ub)
            T.copy(output, output_ub)
            if k >= 0 and k <= 120:
                if assume_multiple is not None:
                    if bind_condition:
                        aligned = k % assume_multiple == 0
                        T.assume(aligned)
                    else:
                        T.assume(k % assume_multiple == 0)
                with T.SimdVF(lanes=128):
                    for j in T.Parallel(8):
                        output_ub[k + extra_offset + j] = source_ub[j]
            T.copy(output_ub, output)

    return kernel


@pytest.mark.pto
@pytest.mark.parametrize(
    ("assume_multiple", "extra_offset", "bind_condition", "expected_op"),
    [
        (None, 0, False, "vscatter"),
        (4, 0, False, "vscatter"),
        (8, 0, False, "vstore"),
        (8, 0, True, "vstore"),
        (8, 1, False, "vscatter"),
        (8, 1, True, "vscatter"),
    ],
    ids=[
        "no-assumption",
        "insufficient-assumption",
        "aligned-assumption",
        "bound-aligned",
        "misaligned-extra-offset",
        "bound-extra-offset",
    ],
)
def test_dynamic_parallel_store_alignment_compiles(assume_multiple, extra_offset, bind_condition, expected_op, monkeypatch):
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    compiled = tilelang.compile(
        _dynamic_store_kernel(assume_multiple, extra_offset, bind_condition),
        target="pto",
        execution_backend="pto",
    )

    build_dir = Path(compiled.adapter.libpath).parent
    pto_source = (build_dir / "kernel.pto").read_text()
    memory_writes = [operation for operation in ("vstore", "vscatter") if f"pto.vmi.{operation} " in pto_source]
    assert memory_writes == [expected_op]
    assert (build_dir / "kernel.fatobj.o").read_bytes()[:4] == b"\x7fELF"
    assert (build_dir / "lib_kernel.so").is_file()


def _two_destinations(rows_per_tile):
    @T.prim_func
    def kernel(source: T.Tensor((128,), T.int32), scratch_out: T.Tensor((128,), T.int32), output: T.Tensor((128,), T.int32)):
        with T.Kernel(1):
            src = T.alloc_shared((128,), T.int32)
            scratch = T.alloc_shared((128,), T.int32)
            dst = T.alloc_shared((128,), T.int32)
            T.copy(source, src)
            T.copy(output, dst)
            T.copy(scratch_out, scratch)
            with T.SimdVF(lanes=128):
                for t in T.serial(4):
                    for j in T.Parallel(rows_per_tile):
                        value = src[j] + T.cast(t, T.int32)
                        scratch[j] = value
                        dst[t * rows_per_tile + j] = value
            T.copy(scratch, scratch_out)
            T.copy(dst, output)

    return kernel


@pytest.mark.pto
@pytest.mark.parametrize("rows_per_tile", [2, 4])
def test_two_destinations_in_one_serial_loop(rows_per_tile, monkeypatch):
    monkeypatch.setenv("TILELANG_DISABLE_CACHE", "1")
    compiled = tilelang.compile(_two_destinations(rows_per_tile), target="pto", execution_backend="pto")
    source = compiled.get_kernel_source()
    assert source.count("pto.vmi.vstore(") == 1
    assert source.count("pto.vmi.vscatter(") == 1


def _scalar_branch_store(extra_offset):
    @T.prim_func
    def kernel(
        source: T.Tensor((128,), T.float32),
        guarded_output: T.Tensor((256,), T.float32),
        unguarded_output: T.Tensor((256,), T.float32),
        k: T.int32,
    ):
        with T.Kernel(1):
            source_ub = T.alloc_shared((128,), T.float32)
            guarded_ub = T.alloc_shared((256,), T.float32)
            unguarded_ub = T.alloc_shared((256,), T.float32)
            T.copy(source, source_ub)
            T.copy(guarded_output, guarded_ub)
            T.copy(unguarded_output, unguarded_ub)
            if k % 8 == 0:
                with T.SimdVF(lanes=128):
                    for j in T.Parallel(128):
                        guarded_ub[k + extra_offset + j] = source_ub[j]
            with T.SimdVF(lanes=128):
                for j in T.Parallel(128):
                    unguarded_ub[k + extra_offset + j] = source_ub[j]
            T.copy(guarded_ub, guarded_output)
            T.copy(unguarded_ub, unguarded_output)

    return kernel


@pytest.mark.pto
@pytest.mark.parametrize("extra_offset,guarded_op", [(0, "vstore"), (1, "vscatter")])
def test_scalar_branch_selects_store_only_at_aligned_address(extra_offset, guarded_op, tmp_path):
    target = normalize_pto_target("pto")
    with target:
        source = lower(_scalar_branch_store(extra_offset), target=target).kernel_source
    path = tmp_path / "kernel.pto"
    compile_ptodsl_to_pto(source, parse_pto_kernel_names(source), tmp_path / "kernel.py", path)

    # Inspect the writes on either side of the scalar guard in the emitted PTO.
    lines = path.read_text().splitlines()
    guard = next(i for i, line in enumerate(lines) if line.lstrip().startswith("scf.if "))
    indent = lines[guard].index("scf.if")
    end = next(i for i in range(guard + 1, len(lines)) if lines[i].startswith(" " * indent + "}"))
    writes = [line.split()[0] for line in lines[guard + 1 : end] if line.lstrip().startswith(("pto.vmi.vstore ", "pto.vmi.vscatter "))]
    assert writes == [f"pto.vmi.{guarded_op}"]
    later = [line.split()[0] for line in lines[end + 1 :] if line.lstrip().startswith(("pto.vmi.vstore ", "pto.vmi.vscatter "))]
    assert later == ["pto.vmi.vscatter"]


@pytest.mark.pto
@pytest.mark.parametrize("dtype", ["uint8", "float16"])
def test_scatter_uses_inner_serial_loop_bounds(dtype):
    @T.prim_func
    def kernel(A: T.Tensor((512,), dtype), C: T.Tensor((512,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((512,), dtype)
            y = T.alloc_shared((512,), dtype)
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    for t in T.serial(3):
                        y[130 * t + i] = x[i]
            T.copy(y, C)

    target = normalize_pto_target("pto")
    with target:
        source = lower(kernel, target=target).kernel_source
    assert "pto.vmi.vscatter(" in source


@pytest.mark.pto
@pytest.mark.parametrize("stride", [16, 17])
def test_conditional_versioned_store_uses_inner_serial_loop_bounds(stride):
    @T.prim_func
    def kernel(A: T.Tensor((128,), "float16"), C: T.Tensor((2, 257), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float16")
            y = T.alloc_shared((2, 257), "float16")
            T.annotate_manual_multi_buffer(y)
            T.copy(A, x)
            T.copy(C[0, :], y[0, :])
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    for t in T.serial(3):
                        if i < 16:
                            y[0, stride * t + i] = x[i]
            T.copy(y[0, :], C[0, :])

    target = normalize_pto_target("pto")
    with target:
        source = lower(kernel, target=target).kernel_source
    mask = next(line.split("=")[0].strip() for line in source.splitlines() if "pto.vmi.vand(" in line)
    (store,) = [line for line in source.splitlines() if "pto.vmi.vstore(" in line or "pto.vmi.vscatter(" in line]
    assert ("pto.vmi.vstore(" if stride == 16 else "pto.vmi.vscatter(") in store
    assert store.endswith(f", {mask})")


@pytest.mark.pto
@pytest.mark.parametrize("stride", [16, 17])
def test_2d_conditional_versioned_store_uses_inner_serial_loop_bounds(stride):
    @T.prim_func
    def kernel(A: T.Tensor((2, 128), "float16"), C: T.Tensor((2, 513), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((2, 128), "float16")
            y = T.alloc_shared((2, 513), "float16")
            T.annotate_manual_multi_buffer(y)
            T.copy(A, x)
            T.copy(C[0, :], y[0, :])
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(2, 128):
                    for t in T.serial(3):
                        if j < 16:
                            y[0, 256 * i + stride * t + j] = x[i, j]
            T.copy(y[0, :], C[0, :])

    target = normalize_pto_target("pto")
    with target:
        source = lower(kernel, target=target).kernel_source
    (store,) = [line for line in source.splitlines() if "pto.vmi.vstore(" in line or "pto.vmi.vscatter(" in line]
    if stride == 16:
        mask = next(line.split("=")[0].strip() for line in source.splitlines() if "pto.vmi.vand(" in line)
        assert "pto.vmi.vstore(" in store
        assert store.endswith(f", {mask})")
    else:
        # Misaligned inner continuous store keeps the outer baseline axis (i),
        # so `if j < 16` stays a scalar guard around the scatter.
        assert "pto.vmi.vscatter(" in store
        assert "if " in source


@pytest.mark.pto
def test_2d_b16_indexed_access_uses_inner_serial_loop_bounds():
    @T.prim_func
    def kernel(A: T.Tensor((4, 128), "float16"), C: T.Tensor((4, 512), "float16")):
        with T.Kernel(1):
            x = T.alloc_shared((4, 128), "float16")
            y = T.alloc_shared((4, 512), "float16")
            T.copy(A, x)
            T.copy(C, y)
            with T.SimdVF(lanes=128):
                for i, j in T.Parallel(4, 128):
                    for t in T.serial(2):
                        y[i, 2 * j + t] = x[i, j]
            T.copy(y, C)

    target = normalize_pto_target("pto")
    with target:
        source = lower(kernel, target=target).kernel_source
    assert "pto.vmi.vscatter(" in source
