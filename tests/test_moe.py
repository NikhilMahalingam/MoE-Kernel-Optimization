import numpy as np
import pytest
import pyopencl as cl

from moe_opencl.cpu import moe_direct_cpu, moe_grouped_cpu
from moe_opencl.gpu import allocate_expert_buffers, allocate_grouping_buffers, moe_grouped_gpu, moe_resident


@pytest.mark.parametrize("method", ["naive", "gemv", "gemm", "hybrid", "grouped_gemm", "grouped_hybrid"])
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

    for method in ["naive", "gemv", "gemm", "hybrid", "grouped_gemm", "grouped_hybrid"]:
        Y, _ = moe_grouped_gpu(*opencl, X, W1, W2, ids, weights, method=method)
        np.testing.assert_allclose(Y, expected, rtol=1e-4, atol=1e-4, err_msg=method)
        np.testing.assert_array_equal(Y[-1], 0)


def test_cached_dispatch(opencl):
    context, queue, program = opencl
    T, D, F, E = 9, 4, 8, 2
    grouping = allocate_grouping_buffers(context, T, D, E)
    experts = allocate_expert_buffers(context, T, T, D, F)
    offsets = grouping["host_offsets"]
    kernels = [program.gemv, program.gemm, program.count_privatized]

    def upload(shape):
        data = np.ones(shape, dtype=np.float32)
        return cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=data)

    X = upload((T, D))
    W1 = upload((E, F, D))
    W2 = upload((E, D, F))
    weights = upload(T)
    ids = cl.Buffer(context, cl.mem_flags.READ_ONLY, T * 4)

    #Swap the large expert between calls
    for first in [1, 8]:
        routing = np.array([0] * first + [1] * (T - first), dtype=np.int32)
        cl.enqueue_copy(queue, ids, routing)
        events = moe_resident(queue, program, X, W1, W2, ids, weights, grouping, experts, T, D, F, E, method="hybrid")
        events["combine"].wait()

        assert grouping["host_offsets"] is offsets
        np.testing.assert_array_equal(offsets, [0, first, T])
        for kernel in kernels:
            assert getattr(program, kernel.function_name) is kernel


@pytest.mark.parametrize("counts", [
    [0, 0, 0, 0],
    [0, 1, 0, 17],
    [7, 8, 0, 1],
    [7, 7, 7, 7],
    [15, 16, 17, 0],
    [33, 1, 1, 1],
])
@pytest.mark.parametrize("top_k", [1, 2])
@pytest.mark.parametrize("method", ["grouped_gemm", "grouped_hybrid"])
def test_grouped_experts(opencl, counts, top_k, method):
    rng = np.random.default_rng(42)
    E, D, F = len(counts), 19, 35
    ids = np.repeat(np.arange(E, dtype=np.int32), counts)
    ids = np.append(ids, np.array([-1, -1], dtype=np.int32))
    rng.shuffle(ids)

    T = len(ids) // top_k
    X = rng.normal(size=(T, D)).astype(np.float32)
    W1 = rng.normal(0, 0.1, size=(E, F, D)).astype(np.float32)
    W2 = rng.normal(0, 0.1, size=(E, D, F)).astype(np.float32)
    weights = rng.random(len(ids), dtype=np.float32)

    expected = moe_direct_cpu(X, W1, W2, ids, weights, top_k)
    Y, timings = moe_grouped_gpu(*opencl, X, W1, W2, ids, weights, top_k, method)

    np.testing.assert_allclose(Y, expected, rtol=1e-4, atol=1e-4)
    assert timings["offset_copy_ms"] == 0
    assert timings["layer1_ms"] == timings["layer1_grouped_ms"]
    assert timings["layer2_ms"] == timings["layer2_grouped_ms"]


def test_hybrid_tile_offsets(opencl):
    context, queue, program = opencl
    T, D, F, E = 15, 4, 8, 3
    grouping = allocate_grouping_buffers(context, T, D, E)
    experts = allocate_expert_buffers(context, T, T, D, F)

    def upload(data):
        return cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=data)

    X = upload(np.ones((T, D), dtype=np.float32))
    W1 = upload(np.ones((E, F, D), dtype=np.float32))
    W2 = upload(np.ones((E, D, F), dtype=np.float32))
    weights = upload(np.ones(T, dtype=np.float32))
    tiles = np.empty(E + 1, dtype=np.uint32)

    #Seven GEMV rows, one empty expert and one GEMM tile
    ids = upload(np.array([0] * 7 + [2] * 8, dtype=np.int32))
    events = moe_resident(queue, program, X, W1, W2, ids, weights, grouping, experts, T, D, F, E, method="grouped_hybrid")
    cl.enqueue_copy(queue, tiles, grouping["tile_offsets"]).wait()

    np.testing.assert_array_equal(tiles, [0, 7, 7, 8])
    assert "offset_copy" not in events
    assert [name for name in events if name.startswith(("layer", "relu"))] == ["layer1_grouped", "relu", "layer2_grouped"]
