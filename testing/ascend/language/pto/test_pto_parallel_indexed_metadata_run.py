"""NPU numerics for lane-dependent metadata in real TileLang view kernels."""

import pytest
import torch

from test_pto_parallel_gather_scatter_run import _run, npu as _npu
from test_pto_parallel_indexed_metadata import (
    continuous_payload_view_stride,
    index_view_stride_kernel,
    nested_view_origin_kernel,
    payload_view_stride_kernel,
    unused_loaded_stride_kernel,
)

npu = _npu


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["inline", "stride", "offset"])
def test_nested_view_origin_uses_each_chunk_index(kind, npu):
    source = torch.arange(512, dtype=torch.float32)
    index = torch.arange(256, dtype=torch.int32) + 7
    output = torch.zeros(256, dtype=torch.float32)
    start = 0 if kind == "inline" else int(index[0])
    expected = source[index[start : start + 2].long()].repeat_interleave(128)
    _run(f"nested_view_origin_{kind}", nested_view_origin_kernel(kind), [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("storage_dtype", ["int32", "uint32"])
def test_nested_index_view_uses_each_chunk_stride(storage_dtype, npu):
    source = torch.arange(256, dtype=torch.float32)
    index = torch.arange(256, dtype=torch.int32) + 7
    output = torch.zeros(256, dtype=torch.float32)
    expected = source[index[:2].long()].repeat_interleave(128)
    index = index.to(getattr(torch, storage_dtype))
    _run(
        f"index_view_chunk_stride_{storage_dtype}", index_view_stride_kernel("chunk", storage_dtype), [source, index, output], expected, npu
    )


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
def test_payload_view_stride_numerics(kind, npu):
    source = torch.arange(512 if kind == "gather" else 128, dtype=torch.float32) % 113 - 56
    index = torch.arange(128, dtype=torch.int32)
    output = torch.full((128 if kind == "gather" else 512,), 211.0)
    offsets = torch.arange(128) * 3
    expected = output.clone()
    if kind == "gather":
        expected[:] = source[offsets]
    else:
        expected[offsets] = source
    _run(f"payload_stride_{kind}", payload_view_stride_kernel(kind), [source, index, output], expected, npu)


@pytest.mark.pto
@pytest.mark.parametrize("kind", ["gather", "scatter"])
@pytest.mark.parametrize("owner_size,loaded_index", [(70000, False), (512, True)], ids=["proven", "dynamic_origin"])
def test_b16_coordinate_view_stride_numerics(kind, owner_size, loaded_index, npu):
    source = (torch.arange(owner_size if kind == "gather" else 128, dtype=torch.float32) % 113 - 56).to(torch.float16)
    index = torch.ones((128,), dtype=torch.uint16)
    output = torch.full((128 if kind == "gather" else owner_size,), 211, dtype=torch.float16)
    offsets = torch.arange(128) * 2 + (1 if loaded_index else 0)
    expected = output.clone()
    if kind == "gather":
        expected[:] = source[offsets]
    else:
        expected[offsets] = source
    _run(
        f"b16_coordinate_payload_stride_{kind}_{owner_size}",
        payload_view_stride_kernel(kind, "float16", owner_size, loaded_index=loaded_index, index_stride=0),
        [source, index, output],
        expected,
        npu,
    )


@pytest.mark.pto
def test_continuous_payload_view_stride_numerics(npu):
    source = torch.arange(512, dtype=torch.float32) % 113 - 56
    output = torch.full((256,), 211.0)
    _run("continuous_payload_stride", continuous_payload_view_stride, [source, output], source[:256], npu)


@pytest.mark.pto
@pytest.mark.parametrize("uniform", [False, True])
def test_unused_loaded_view_stride_numerics(uniform, npu):
    source = torch.arange(256, dtype=torch.float32) % 113 - 56
    index = torch.arange(256, dtype=torch.int32) + 7
    output = torch.full((256,), 211.0)
    expected = source[:1].expand(256).clone() if uniform else source.clone()
    _run(f"unused_loaded_stride_{uniform}", unused_loaded_stride_kernel(uniform), [source, index, output], expected, npu)
