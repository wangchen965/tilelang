"""Ascend scalar math operations."""

from tvm import tirx

from tilelang import _ffi_api
from tilelang.language.common import rsqrt as _common_rsqrt, sqrt as _common_sqrt
from tilelang.language.kernel import KernelLaunchFrame

from .frame import inside_simdvf
from .kernel import _get_current_simtvf

__all__ = ["fdiv", "rsqrt"]


def fdiv(x, y, *, ulp: int = 0, ftz: bool = True) -> tirx.PrimExpr:
    """Divide matching floats in a PTO T.Parallel loop inside T.SimdVF.

    The result has the input dtype. For float32, select 0 or 1 ULP and
    whether to flush subnormal inputs and results to zero. Float16 requires
    ``ulp=1, ftz=True``. Both options must be compile-time constants.
    These select PTO vdiv modes. With FTZ enabled, a tiny dividend can
    cause the 0 ULP correction to flush intermediate residuals to zero,
    so even a normal quotient can differ from the correctly rounded value.
    Ordinary ``x / y`` keeps the backend's default precision.
    """
    if isinstance(ulp, tirx.IntImm) and ulp.dtype != "bool":
        ulp = int(ulp.value)
    if isinstance(ftz, tirx.IntImm) and ftz.dtype == "bool":
        ftz = bool(ftz.value)
    if type(ulp) is not int:
        raise TypeError("T.fdiv ulp must be a compile-time integer (0 or 1)")
    if ulp not in (0, 1):
        raise ValueError("T.fdiv ulp must be 0 or 1")
    if type(ftz) is not bool:
        raise TypeError("T.fdiv ftz must be a compile-time bool")

    x, y = tirx.convert(x), tirx.convert(y)
    if x.dtype != y.dtype or x.dtype not in ("float16", "float32"):
        raise TypeError(f"T.fdiv requires matching float16 or float32 operands, got {x.dtype} and {y.dtype}")
    if x.dtype == "float16" and (ulp != 1 or not ftz):
        raise ValueError("T.fdiv on float16 requires ulp=1, ftz=True")
    if not inside_simdvf() or not _ffi_api.InSimdVFParallel():
        raise RuntimeError("T.fdiv requires T.Parallel inside T.SimdVF on the PTO backend")
    # Simplify compares call arguments but ignores annotations.
    return tirx.call_intrin(
        x.dtype,
        tirx.op.Op.get("tl.ascend_fdiv"),
        x,
        y,
        tirx.const(ulp, "int32"),
        tirx.const(ftz, "bool"),
    )


def rsqrt(x, *, dtype=None) -> tirx.PrimExpr:
    """Compose scalar float32 reciprocal sqrt, preserving existing VF intrinsics.

    As with the common math wrappers, the input determines the result dtype.
    The optional ``dtype`` keyword is accepted for the same frontend contract.
    """
    if KernelLaunchFrame.Current() is None or _get_current_simtvf() is not None or inside_simdvf():
        return _common_rsqrt(x, dtype=dtype)

    root = _common_sqrt(x, dtype=dtype)
    if root.dtype != "float32":
        return _common_rsqrt(x, dtype=dtype)
    return tirx.const(1, root.dtype) / root
