import numpy as np
import pytest

from moe_opencl.cpu import moe_direct_cpu, moe_grouped_cpu
from moe_opencl.gpu import gather_tokens_gpu, group_tokens_gpu, matmul_gpu, moe_grouped_gpu
from moe_opencl.opencl_setup import setup_opencl


@pytest.fixture(scope="module")
def opencl():
    return setup_opencl()


def test_grouping(opencl):
    ids = np.array([2, 0, -1, 2, 0, 2], dtype=np.int32)
    X = np.arange(24, dtype=np.float32).reshape(6, 4)

    for privatized in [False, True]:
        counts, offsets, idx, inv, _ = group_tokens_gpu(*opencl, ids, 3, privatized)
        Xs, _ = gather_tokens_gpu(*opencl, X, idx, 1)

        # Tokens within an expert can come back in any order.
        np.testing.assert_array_equal(counts, [2, 0, 3])
        np.testing.assert_array_equal(offsets, [0, 2, 2, 5])
        np.testing.assert_array_equal(np.sort(idx), [0, 1, 3, 4, 5])
        np.testing.assert_array_equal(ids[idx], [0, 0, 2, 2, 2])
        np.testing.assert_array_equal(inv[idx], np.arange(5))
        np.testing.assert_array_equal(Xs, X[idx])
        assert inv[2] == -1


def test_matmul(opencl):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(17, 33)).astype(np.float32)
    W = rng.normal(size=(19, 33)).astype(np.float32)

    for method in ["naive", "gemv", "gemm"]:
        Y, _ = matmul_gpu(*opencl, X, W, method)
        np.testing.assert_allclose(Y, X @ W.T, rtol=1e-4, atol=1e-4, err_msg=method)


def test_moe(opencl):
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
