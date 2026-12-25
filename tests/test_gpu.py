import numpy as np
import pytest
import pyopencl as cl

from moe_opencl.cpu import count_cpu, prefix_sum_cpu, gather_tokens_cpu
from moe_opencl.gpu import group_tokens_gpu, gather_tokens_gpu, group_and_gather_gpu, download_grouping_results, group_tokens_resident, allocate_grouping_buffers, grouping_timings
from moe_opencl.gpu import BLOCK, DEFAULT_BLOCKS_PER_SM


def validate_grouping(expert_ids, counts, offsets, sorted_idx, inv_idx, E):
    valid = (expert_ids >= 0) & (expert_ids < E)

    #Verify counts and offsets
    np.testing.assert_array_equal(counts, count_cpu(expert_ids, E))
    np.testing.assert_array_equal(offsets, prefix_sum_cpu(counts))

    #Verify every valid assignment appears exactly once
    np.testing.assert_array_equal(np.sort(sorted_idx), np.flatnonzero(valid))

    #Verify expert grouping
    for e in range(E):
        start = offsets[e]
        end = offsets[e + 1]

        assert np.all(expert_ids[sorted_idx[start:end]] == e)

    #Verify inverse mapping
    assert len(inv_idx) == len(expert_ids)

    for i in range(len(expert_ids)):
        if valid[i]:
            assert 0 <= inv_idx[i] < len(sorted_idx)
            assert sorted_idx[inv_idx[i]] == i
        else:
            assert inv_idx[i] == -1


def compare_gpu_grouping(opencl, X, expert_ids, E, top_k, privatized):
    context, queue, program = opencl

    counts, offsets, sorted_idx, inv_idx, timings = group_tokens_gpu(context, queue, program, expert_ids, E, privatized)

    validate_grouping(expert_ids, counts, offsets, sorted_idx, inv_idx, E)

    #Verify token gathering
    Xs_gpu, gather_ms = gather_tokens_gpu(context, queue, program, X, sorted_idx, top_k)
    Xs_cpu = gather_tokens_cpu(X, sorted_idx, top_k)

    np.testing.assert_array_equal(Xs_gpu, Xs_cpu)

    return counts, offsets, sorted_idx, inv_idx

@pytest.mark.parametrize("privatized", [False, True])
def test_normal_routing(opencl, privatized):
    T, D, E = 6, 4, 3

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = np.array(
        [2, 0, 2, 1, 0, 2],
        dtype=np.int32
    )

    compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

@pytest.mark.parametrize("privatized", [False, True])
def test_dropped_tokens(opencl, privatized):
    T, D, E = 6, 4, 3

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = np.array(
        [2, -1, 2, 1, -1, 0],
        dtype=np.int32
    )

    counts, offsets, sorted_idx, inv_idx = compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

    np.testing.assert_array_equal(counts, [1, 1, 2])
    np.testing.assert_array_equal(offsets, [0, 1, 2, 4])
    np.testing.assert_array_equal(inv_idx[expert_ids == -1], -1)

    assert len(sorted_idx) == 4

@pytest.mark.parametrize("privatized", [False, True])
def test_empty_experts(opencl, privatized):
    T, D, E = 6, 4, 4

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = np.array(
        [0, 2, 0, 2, 2, 0],
        dtype=np.int32
    )

    counts, offsets, _, _ = compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

    np.testing.assert_array_equal(counts, [3, 0, 3, 0])
    np.testing.assert_array_equal(offsets, [0, 3, 3, 6, 6])

@pytest.mark.parametrize("privatized", [False, True])
def test_single_expert(opencl, privatized):
    T, D, E = 1024, 16, 4

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = np.full(T, 2, dtype=np.int32)

    counts, offsets, _, _ = compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

    np.testing.assert_array_equal(counts, [0, 0, T, 0])
    np.testing.assert_array_equal(offsets, [0, 0, 0, T, T])

@pytest.mark.parametrize("privatized", [False, True])
def test_all_tokens_dropped(opencl, privatized):
    T, D, E = 16, 4, 3

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = np.full(T, -1, dtype=np.int32)

    counts, offsets, sorted_idx, inv_idx = compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

    np.testing.assert_array_equal(counts, [0, 0, 0])
    np.testing.assert_array_equal(offsets, [0, 0, 0, 0])
    np.testing.assert_array_equal(inv_idx, -1)

    assert len(sorted_idx) == 0

@pytest.mark.parametrize("privatized", [False, True])
def test_top2_routing(opencl, privatized):
    T, D, E = 4, 4, 3
    top_k = 2

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = np.array(
        [0, 1,
         1, 2,
         0, 2,
         2, 1],
        dtype=np.int32
    )

    counts, offsets, _, _ = compare_gpu_grouping(opencl, X, expert_ids, E, top_k, privatized)

    np.testing.assert_array_equal(counts, [2, 3, 3])
    np.testing.assert_array_equal(offsets, [0, 2, 5, 8])

@pytest.mark.parametrize("privatized", [False, True])
@pytest.mark.parametrize("T", [0, 1, 31, 32, 33, 127, 128, 129, 255, 256, 257, 511, 512, 513])
def test_workgroup_boundaries(opencl, privatized, T):
    D, E = 37, 8

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = rng.integers(-1, E, size=T, dtype=np.int32)

    compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

#Grid stride counting
@pytest.mark.parametrize("privatized", [False, True])
def test_grid_stride(opencl, privatized):
    _, queue, _ = opencl

    num_sm = queue.device.max_compute_units
    max_blocks = num_sm * DEFAULT_BLOCKS_PER_SM

    T = max_blocks * BLOCK * 3 + 17
    D, E = 4, 8

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = rng.integers(-1, E, size=T, dtype=np.int32)

    compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

#Now using switch8
@pytest.mark.parametrize("privatized", [False, True])
@pytest.mark.parametrize("T", [1, 32, 128, 512, 1024])
def test_switch_dimensions(opencl, privatized, T):
    D, E = 768, 8

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = rng.integers(0, E, size=T, dtype=np.int32)

    compare_gpu_grouping(opencl, X, expert_ids, E, 1, privatized)

#Comparison helper
def compare_resident_grouping(opencl, X, expert_ids, E, top_k, privatized):
    context, queue, program = opencl
    T, D = X.shape
    N = len(expert_ids)

    buffers, events = group_and_gather_gpu(context, queue, program, X, expert_ids, E, top_k, privatized)
    counts, offsets, sorted_idx, inv_idx, Xs_gpu = download_grouping_results(queue, buffers, N, D, E)

    validate_grouping(expert_ids, counts, offsets, sorted_idx, inv_idx, E)

    Xs_cpu = gather_tokens_cpu(X, sorted_idx, top_k)
    np.testing.assert_array_equal(Xs_gpu, Xs_cpu)
    timings = grouping_timings(events)

    assert timings["pipeline_ms"] >= 0

    return counts, offsets, sorted_idx, inv_idx

@pytest.mark.parametrize("privatized", [False, True])
@pytest.mark.parametrize("expert_ids,E,top_k", [
    ([2, 0, 2, 1, 0, 2], 3, 1),
    ([2, -1, 2, 1, -1, 0], 3, 1),
    ([0, 2, 0, 2, 2, 0], 4, 1),
    ([2, 2, 2, 2, 2, 2], 4, 1),
    ([-1, -1, -1, -1], 3, 1),
    ([0, 1, 1, 2, 0, 2, 2, 1], 3, 2),
    ([-1, 0, 2, -1, 1, 2], 3, 2),
    ([], 8, 1)
])
def test_resident_routing(opencl, privatized, expert_ids, E, top_k):
    expert_ids = np.array(expert_ids, dtype=np.int32)

    T = len(expert_ids) // top_k
    D = 37

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    compare_resident_grouping(opencl, X, expert_ids, E, top_k, privatized)

#W/ switch8 dim
@pytest.mark.parametrize("privatized", [False, True])
@pytest.mark.parametrize("T", [1, 32, 128, 255, 256, 257, 512, 1024])
def test_resident_switch(opencl, privatized, T):
    D, E = 768, 8

    rng = np.random.default_rng(42)
    X = rng.normal(size=(T, D)).astype(np.float32)

    expert_ids = rng.integers(-1, E, size=T, dtype=np.int32)

    compare_resident_grouping(opencl, X, expert_ids, E, 1, privatized)

@pytest.mark.parametrize("privatized", [False, True])
def test_buffer_reuse(opencl, privatized):
    context, queue, program = opencl
    T, D, E = 513, 37, 8
    rng = np.random.default_rng(42)

    X = rng.normal(size=(T, D)).astype(np.float32)
    X_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=X)

    expert_ids_device = cl.Buffer(context, cl.mem_flags.READ_ONLY, T * 4)

    buffers = allocate_grouping_buffers(context, T, D, E)

    #Reuse the same buffers for different assignments
    for expert_ids in [
        rng.integers(0, E, size=T, dtype=np.int32),
        np.full(T, 2, dtype=np.int32),
        np.full(T, -1, dtype=np.int32),
        rng.integers(-1, E, size=T, dtype=np.int32)
    ]:
        cl.enqueue_copy(queue, expert_ids_device, expert_ids).wait()
        events = group_tokens_resident(queue, program, expert_ids_device, X_device, buffers, T, D, E, 1, privatized)
        counts, offsets, sorted_idx, inv_idx, Xs_gpu = download_grouping_results(queue, buffers, T, D, E)

        validate_grouping(expert_ids, counts, offsets, sorted_idx, inv_idx, E)

        Xs_cpu = gather_tokens_cpu(X, sorted_idx, 1)
        np.testing.assert_array_equal(Xs_gpu, Xs_cpu)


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
