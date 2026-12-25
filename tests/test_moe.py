import numpy as np
import pytest

from moe_opencl.cpu import moe_direct_cpu, moe_grouped_cpu
from moe_opencl.gpu import moe_grouped_gpu


@pytest.mark.parametrize("method", ["naive", "gemv", "gemm", "hybrid"])
def test_moe(opencl, method):
    context, queue, program = opencl

    T, D, F, E = 32, 768, 3072, 8
    top_k = 1

    rng = np.random.default_rng(42)

    X = rng.normal(size=(T, D)).astype(np.float32)
    W1 = rng.normal(size=(E, F, D)).astype(np.float32)
    W2 = rng.normal(size=(E, D, F)).astype(np.float32)

    W1 /= np.float32(np.sqrt(D))
    W2 /= np.float32(np.sqrt(F))

    expert_ids = rng.integers(0, E, size=T, dtype=np.int32)
    expert_ids[0] = -1

    router_weights = rng.uniform(0.1, 1.0, size=T).astype(np.float32)

    Y_cpu = moe_grouped_cpu(X, W1, W2, expert_ids, router_weights, top_k)
    Y_gpu, timings = moe_grouped_gpu(context, queue, program, X, W1, W2, expert_ids, router_weights, top_k, method)

    np.testing.assert_allclose(Y_gpu, Y_cpu, rtol=1e-4, atol=1e-4)
    np.testing.assert_array_equal(Y_gpu[0], 0)

    print(method, timings)


def test_hybrid_boundary(opencl):
    rng = np.random.default_rng(42)
    # Seven and eight tokens exercise both sides of the hybrid threshold.
    ids = np.array([0, 1] * 7 + [1, -1], dtype=np.int32)
    X = rng.normal(size=(16, 32)).astype(np.float32)
    W1 = rng.normal(0, 0.1, size=(3, 64, 32)).astype(np.float32)
    W2 = rng.normal(0, 0.1, size=(3, 32, 64)).astype(np.float32)
    weights = rng.uniform(0.1, 1, size=16).astype(np.float32)

    expected = moe_direct_cpu(X, W1, W2, ids, weights)
    grouped = moe_grouped_cpu(X, W1, W2, ids, weights)
    np.testing.assert_allclose(grouped, expected, rtol=1e-4, atol=1e-4)

    for method in ["naive", "gemv", "gemm", "hybrid"]:
        Y, _ = moe_grouped_gpu(*opencl, X, W1, W2, ids, weights, method=method)
        np.testing.assert_allclose(Y, expected, rtol=1e-4, atol=1e-4, err_msg=method)
        np.testing.assert_array_equal(Y[-1], 0)
