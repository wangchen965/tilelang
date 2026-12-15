"""Per-expression division precision in Ascend PTO Parallel."""

import re

import pytest

import tilelang
import tilelang.ascend.language as T
import tilelang.testing
from tilelang import tvm
from tilelang.ascend.language import vmi as V
from tilelang.ascend.target import normalize_pto_target
from tilelang.engine.lower import lower

pytestmark = pytest.mark.pto


def _divisions():
    @T.prim_func
    def main(a: T.Tensor((128,), "float32"), b: T.Tensor((128,), "float32"), out: T.Tensor((5, 128), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((128,), "float32")
            y = T.alloc_shared((128,), "float32")
            z = T.alloc_shared((5, 128), "float32")
            T.copy(a, x)
            T.copy(b, y)
            T.copy(out, z)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(97):
                    u = T.bind(x[i])
                    v = T.bind(y[i])
                    z[0, i] = u / v
                    z[1, i] = T.fdiv(u, v)
                    z[2, i] = T.fdiv(u, v, ftz=False)
                    z[3, i] = T.fdiv(u, v, ulp=1)
                    z[4, i] = T.fdiv(u, v, ulp=1, ftz=False)
            T.copy(z, out)

    return main


def _source(main):
    target = normalize_pto_target("pto")
    with target:
        return lower(main, target=target).kernel_source


def _uniform(dtype, ulp):
    @T.prim_func
    def main(a: T.Tensor((128,), dtype), out: T.Tensor((128,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((128,), dtype)
            z = T.alloc_shared((128,), dtype)
            T.copy(a, x)
            with T.SimdVF(lanes=128):
                for i in T.Parallel(128):
                    z[i] = T.sqrt(T.fdiv(x[0], x[1], ulp=ulp))
            T.copy(z, out)

    return main


def _combine(op, ulp=0, ftz=False):
    @T.prim_func
    def main(a: T.Tensor((64,), "float32"), b: T.Tensor((64,), "float32"), out: T.Tensor((64,), "float32")):
        with T.Kernel(1):
            x = T.alloc_shared((64,), "float32")
            y = T.alloc_shared((64,), "float32")
            z = T.alloc_shared((64,), "float32")
            T.copy(a, x)
            T.copy(b, y)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    u = T.bind(x[i])
                    v = T.bind(y[i])
                    if op == "select":
                        z[i] = T.Select(u > 0, T.fdiv(u, v), T.fdiv(u, v, ulp=ulp, ftz=ftz))
                    elif op == "bound":
                        q = T.bind(T.fdiv(u, v))
                        r = T.bind(T.fdiv(u, v, ulp=ulp, ftz=ftz))
                        z[i] = T.Select(u > 0, q, r)
                    else:
                        z[i] = T.fdiv(u, v) - T.fdiv(u, v, ulp=ulp, ftz=ftz)
            T.copy(z, out)

    return main


@T.prim_func
def _exact_vmi(a: T.Tensor((64,), "float32"), b: T.Tensor((64,), "float32"), out: T.Tensor((64,), "float32")):
    with T.Kernel(1):
        x = T.alloc_shared((64,), "float32")
        y = T.alloc_shared((64,), "float32")
        z = T.alloc_shared((64,), "float32")
        T.copy(a, x)
        T.copy(b, y)
        with T.SimdVF(lanes=64):
            mask = V.create_mask(64, size=64)
            q = V.vdiv(V.vload(x[0], size=64), V.vload(y[0], size=64), mask, precision="exact")
            V.vstore(q, z[0])
        T.copy(z, out)


@pytest.mark.parametrize("op", ["select", "sub"])
@pytest.mark.parametrize("ulp,ftz", [(0, False), (1, True)])
def test_simplify_preserves_distinct_fdiv_modes(op, ulp, ftz):
    source = _source(_combine(op, ulp, ftz))
    divisions = re.findall(r'(\w+) = pto\.vmi\.vdiv\([^)]*precision="(\w+)"\)', source)
    (q, first), (r, second) = divisions
    assert first == "precision_0ulp_ftz_true"
    assert second == f"precision_{ulp}ulp_ftz_{str(ftz).lower()}"
    if op == "select":
        consumer = rf"pto\.vmi\.vsel\(\w+, {q}, {r}\)"
    else:
        consumer = rf"pto\.vmi\.vsub\({q}, {r}, \w+\)"
    result = re.search(rf"(\w+) = {consumer}", source).group(1)
    assert f"pto.vmi.vstore({result}," in source


def test_fdiv_precision_and_tail_mask():
    source = _source(_divisions())
    mask = re.search(r"(\w+) = pto.vmi.create_mask\(remaining, size=64\)", source).group(1)
    divisions = re.findall(r'pto.vmi.vdiv\((\w+), (\w+), (\w+)(?:, precision="(\w+)")?\)', source)
    x, y, _, _ = divisions[0]
    assert divisions == [
        (x, y, mask, ""),
        (x, y, mask, "precision_0ulp_ftz_true"),
        (x, y, mask, "precision_0ulp_ftz_false"),
        (x, y, mask, "precision_1ulp_ftz_true"),
        (x, y, mask, "precision_1ulp_ftz_false"),
    ]


@pytest.mark.parametrize("dtype,ulp", [("float32", 0), ("float16", 1)])
def test_fdiv_uniform_operands_feed_vector_sqrt(dtype, ulp):
    source = _source(_uniform(dtype, ulp))
    x, y = re.findall(r"(\w+) = pto.vmi.vbrc\(", source)
    result, mask = re.search(rf'(\w+) = pto.vmi.vdiv\({x}, {y}, (\w+), precision="precision_{ulp}ulp_ftz_true"\)', source).groups()
    assert f"pto.vmi.vsqrt({result}, {mask})" in source


@pytest.mark.parametrize("options", [{}, {"ftz": False}, {"ulp": 1, "ftz": False}])
def test_fdiv_invalid_fp16(options):
    x = T.float16(1)
    with pytest.raises(ValueError, match="float16 requires ulp=1, ftz=True"):
        T.fdiv(x, x, **options)


@pytest.mark.parametrize("a,b", [("float16", "float32"), ("bfloat16", "bfloat16"), ("int32", "int32")])
def test_fdiv_invalid_dtype(a, b):
    with pytest.raises(TypeError, match="matching float16 or float32"):
        T.fdiv(T.Cast(a, 1), T.Cast(b, 2))


def test_fdiv_requires_static_keyword_options():
    x = T.float32(1)
    with pytest.raises(TypeError):
        T.fdiv(x, x, 1, True)
    with pytest.raises(ValueError, match="ulp must be 0 or 1"):
        T.fdiv(x, x, ulp=2)
    for ulp in (True, 1.0, T.dynamic("ulp")):
        with pytest.raises(TypeError, match="ulp must be a compile-time integer"):
            T.fdiv(x, x, ulp=ulp)
    for ftz in (1, "false", T.dynamic("ftz")):
        with pytest.raises(TypeError, match="ftz must be a compile-time bool"):
            T.fdiv(x, x, ftz=ftz)


def test_fdiv_requires_parallel():
    with pytest.raises(RuntimeError, match="T.Parallel inside T.SimdVF"):
        T.fdiv(T.float32(1), T.float32(2))

    with pytest.raises(RuntimeError, match="T.Parallel inside T.SimdVF"):

        @T.prim_func
        def main():
            with T.Kernel(1), T.SimdVF(lanes=64):
                T.evaluate(T.fdiv(T.float32(1), T.float32(2)))


@pytest.mark.parametrize(
    "dtype,options,diagnostic",
    [
        ("float32", (), "four arguments"),
        ("float32", (T.int32(0), T.int32(1)), "compile-time ulp"),
        ("float32", (T.int32(2), T.bool(True)), "compile-time ulp"),
        ("float16", (T.int32(1), T.bool(True)), "matching float16 or float32"),
    ],
)
def test_fdiv_verifier_rejects_malformed_tir(dtype, options, diagnostic):
    def unchecked(x):
        return tvm.tirx.call_intrin(dtype, tvm.ir.Op.get("tl.ascend_fdiv"), x, x, *options)

    @T.prim_func
    def main(a: T.Tensor((64,), "float32"), out: T.Tensor((64,), dtype)):
        with T.Kernel(1):
            x = T.alloc_shared((64,), "float32")
            y = T.alloc_shared((64,), dtype)
            T.copy(a, x)
            with T.SimdVF(lanes=64):
                for i in T.Parallel(64):
                    y[i] = unchecked(x[i])
            T.copy(y, out)

    with pytest.raises(tvm.error.InternalError, match=rf"VerifyParallelToPTO.*T.fdiv.*{diagnostic}"):
        _source(main)


@tilelang.testing.requires_ascend
def test_fdiv_inline_and_bound_select():
    import torch

    tiny = torch.finfo(torch.float32).tiny
    x = torch.tensor([-tiny, tiny], dtype=torch.float32).repeat(32).npu()
    y = torch.full((64,), tiny / 2, dtype=torch.float32).npu()
    expected = torch.tensor([-2.0, float("inf")], dtype=torch.float32).repeat(32)
    for op in ("select", "bound"):
        kernel = tilelang.compile(_combine(op), target="pto")
        out = torch.empty_like(x)
        kernel(x, y, out)
        torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=0)


@tilelang.testing.requires_ascend
def test_fdiv_tiny_dividend_matches_vmi():
    import torch

    # FTZ can flush correction residuals even when the quotient is normal.
    # Compare with the same VMI algorithm instead of assuming exact rounding.
    x = torch.full((128,), torch.finfo(torch.float32).tiny, dtype=torch.float32).npu()
    y = x.clone()
    out = torch.zeros((5, 128), dtype=torch.float32).npu()
    reference = torch.empty_like(x[:64])
    tilelang.compile(_divisions(), target="pto")(x, y, out)
    tilelang.compile(_exact_vmi, target="pto")(x[:64], y[:64], reference)
    assert torch.equal(out[1, :64].cpu().view(torch.int32), reference.cpu().view(torch.int32))
    assert (out[2, :64].cpu() == 1.0).all()


@tilelang.testing.requires_ascend
def test_fdiv_subnormals_and_tail():
    import torch

    # Exact powers of two isolate input and output flushing from rounding.
    tiny = torch.finfo(torch.float32).tiny
    x = torch.tensor([tiny / 2, tiny, tiny, tiny, 1.0, 5.0], dtype=torch.float32).repeat(22)[:128]
    y = torch.tensor([0.5, 2.0, 1.0, tiny / 2, 3.0, 7.0], dtype=torch.float32).repeat(22)[:128]
    out = torch.full((5, 128), -1.0, dtype=torch.float32).npu()
    kernel = tilelang.compile(_divisions(), target="pto")
    kernel(x.npu(), y.npu(), out)
    actual = out.cpu()
    assert (actual[:, 97:] == -1.0).all()
    for row, ftz in [(1, True), (2, False), (3, True), (4, False)]:
        expected = x / y
        if ftz:
            expected[0::6] = 0
            expected[1::6] = 0
            expected[3::6] = float("inf")
        # Positive FP32 bit patterns increase by one for each ULP.
        error = (actual[row, :97].view(torch.int32).long() - expected[:97].view(torch.int32).long()).abs()
        assert error.max().item() <= (0 if row <= 2 else 1)


@tilelang.testing.requires_ascend
@pytest.mark.parametrize("dtype,ulp", [("float32", 0), ("float16", 1)])
def test_fdiv_uniform_run(dtype, ulp):
    import torch

    x = torch.tensor([8.0, 2.0], dtype=getattr(torch, dtype)).repeat(64).npu()
    out = torch.empty_like(x)
    kernel = tilelang.compile(_uniform(dtype, ulp), target="pto")
    kernel(x, out)
    assert (out.cpu() == 2).all()
