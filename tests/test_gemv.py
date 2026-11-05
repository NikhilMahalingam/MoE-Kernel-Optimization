"""Small GEMV correctness checks using the GPU when available."""

import numpy as np
import pytest


@pytest.fixture(scope="module")
def runtime():
    pytest.importorskip("pyopencl")
    from moe_opencl.device import build_kernel, create_runtime
    try:
        context, queue, _ = create_runtime()
    except Exception as exc:
        pytest.skip(f"NVIDIA OpenCL runtime unavailable: {exc}")
    return context, queue, build_kernel(context, "gemv.cl")


@pytest.mark.parametrize("m,k,n", [(1, 5, 3), (2, 7, 9), (4, 768, 32)])
def test_gemv_reference(runtime, m, k, n):
    from moe_opencl.benchmark import run_matmul
    context, queue, program = runtime
    rng = np.random.default_rng(42)
    x = rng.normal(size=(m, k)).astype(np.float32)
    w = rng.normal(size=(n, k)).astype(np.float32)
    actual = run_matmul(context, queue, program, "gemv_reference", x, w)
    np.testing.assert_allclose(actual, x @ w.T, rtol=1e-4, atol=1e-4)
