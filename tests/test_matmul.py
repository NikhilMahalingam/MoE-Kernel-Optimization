import numpy as np
import pytest
import pyopencl as cl

from moe_opencl.cpu import gemv_cpu, gemm_cpu
from moe_opencl.gpu import matmul_gpu, gemv_gpu, matmul_resident


def generate_matrices(M, N, K):
    rng = np.random.default_rng(42)

    X = rng.normal(size=(M, K)).astype(np.float32)
    W = rng.normal(size=(N, K)).astype(np.float32)

    W /= np.float32(np.sqrt(K))

    return X, W

@pytest.mark.parametrize("method", ["naive", "gemv", "gemm"])
def test_known_matmul(opencl, method):
    context, queue, program = opencl

    X = np.array([
        [1, 2, 3],
        [4, 5, 6]], dtype=np.float32)

    W = np.array([
        [1, 0, 2],
        [0, 1, 3]], dtype=np.float32)

    expected = np.array([
        [7, 11],
        [16, 23]], dtype=np.float32)

    Y, kernel_ms = matmul_gpu(context, queue, program, X, W, method)
    np.testing.assert_array_equal(Y, expected)

@pytest.mark.parametrize("method", ["naive", "gemv", "gemm"])
@pytest.mark.parametrize("M,N,K", [
    (1, 1, 1),
    (1, 4, 8),
    (4, 4, 4),
    (8, 16, 32),
    (16, 16, 16),
    (32, 64, 128),
    (64, 128, 256),
    (0, 16, 32)
])
def test_matmul_dimensions(opencl, method, M, N, K):
    context, queue, program = opencl
    X, W = generate_matrices(M, N, K)

    Y_cpu = gemm_cpu(X, W)
    Y_gpu, _ = matmul_gpu(context, queue, program, X, W, method)

    assert Y_gpu.shape == (M, N)

    np.testing.assert_allclose(Y_gpu, Y_cpu, rtol=1e-4, atol=1e-4)

@pytest.mark.parametrize("method", ["naive", "gemv", "gemm"])
@pytest.mark.parametrize("M,N,K", [
    (15, 15, 15),
    (16, 16, 16),
    (17, 17, 17),
    (7, 13, 37),
    (3, 19, 127),
    (3, 19, 128),
    (3, 19, 129),
    (31, 33, 65),
    (33, 65, 257)
])
def test_matmul_boundaries(opencl, method, M, N, K):
    context, queue, program = opencl
    X, W = generate_matrices(M, N, K)
    Y_cpu = gemm_cpu(X, W)
    Y_gpu, _ = matmul_gpu(context, queue, program, X, W, method)

    np.testing.assert_allclose(Y_gpu, Y_cpu, rtol=1e-4, atol=1e-4)

@pytest.mark.parametrize("N,K", [
    (4, 8),
    (16, 127),
    (16, 128),
    (16, 129),
    (3072, 768),
    (768, 3072)
])
def test_gemv(opencl, N, K):
    context, queue, program = opencl
    X, W = generate_matrices(1, N, K)
    x = X[0]
    Y_cpu = gemv_cpu(x, W)
    Y_gpu, _ = gemv_gpu(context, queue, program, x, W)

    assert Y_gpu.shape == (N,)

    np.testing.assert_allclose(Y_gpu, Y_cpu, rtol=1e-4, atol=1e-4)

@pytest.mark.parametrize("method", ["naive", "gemv", "gemm"])
@pytest.mark.parametrize("M", [1, 8, 16, 32, 64])
@pytest.mark.parametrize("N,K", [
    (3072, 768),
    (768, 3072)
])
def test_switch_matmul(opencl, method, M, N, K):
    context, queue, program = opencl
    X, W = generate_matrices(M, N, K)
    Y_cpu = gemm_cpu(X, W)
    Y_gpu, _ = matmul_gpu(context, queue, program, X, W, method)

    assert Y_gpu.shape == (M, N)
    assert np.all(np.isfinite(Y_gpu))

    np.testing.assert_allclose(Y_gpu, Y_cpu, rtol=1e-4, atol=1e-4)

#Since we want to connect these kernels directly to the resident pipeline, we should verify that repeatedly using the same buffers produces correct results
@pytest.mark.parametrize("method", ["naive", "gemv", "gemm"])
def test_matmul_buffer_reuse(opencl, method):
    context, queue, program = opencl
    M, N, K = 17, 33, 65
    X, W = generate_matrices(M, N, K)
    mf = cl.mem_flags

    Y = np.empty((M, N), dtype=np.float32)

    X_device = cl.Buffer(context, mf.READ_ONLY, X.nbytes)
    W_device = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=W)
    Y_device = cl.Buffer(context, mf.READ_WRITE, Y.nbytes)

    for scale in [1.0, 2.0, 0.0, -1.0]:
        X_new = np.ascontiguousarray(X * np.float32(scale))
        cl.enqueue_copy(queue, X_device, X_new).wait()
        event = matmul_resident(queue, program, Y_device, X_device, W_device, M, N, K, method)

        event.wait()

        cl.enqueue_copy(queue, Y, Y_device).wait()
        Y_cpu = gemm_cpu(X_new, W)

        np.testing.assert_allclose(Y, Y_cpu, rtol=1e-4, atol=1e-4)




def test_matmul(opencl):
    rng = np.random.default_rng(42)
    X = rng.normal(size=(17, 33)).astype(np.float32)
    W = rng.normal(size=(19, 33)).astype(np.float32)

    for method in ["naive", "gemv", "gemm"]:
        Y, _ = matmul_gpu(*opencl, X, W, method)
        np.testing.assert_allclose(Y, X @ W.T, rtol=1e-4, atol=1e-4, err_msg=method)
