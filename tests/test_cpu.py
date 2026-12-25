import numpy as np
import time

from moe_opencl.cpu import (
    count_cpu,
    prefix_sum_cpu,
    scatter_cpu,
    group_tokens_cpu,
    gather_tokens_cpu,
    gemv_cpu,
    gemm_cpu,
    expert_forward_cpu,
    grouped_experts_cpu,
    combine_cpu,
    moe_direct_cpu,
    moe_grouped_cpu)


#Testing
#-------------------------------------------------------------------------
def test_moe_cpu():
    #Going to test smaller moe before switch 8
    rng = np.random.default_rng(42)
    T = 6
    D = 4
    F = 8
    E = 3
    X = rng.normal(size=(T, D)).astype(np.float32)
    W1 = rng.normal(size=(E, F, D)).astype(np.float32)
    W2 = rng.normal(size=(E, D, F)).astype(np.float32)
    expert_ids = np.array([2, 0, 2, 1, 0, 2], dtype=np.int32)

    router_weights = np.ones(T, dtype=np.float32)
    Y_direct = moe_direct_cpu(X, W1, W2, expert_ids, router_weights)
    Y_grouped = moe_grouped_cpu(X, W1, W2, expert_ids, router_weights)

    np.testing.assert_allclose(Y_direct, Y_grouped, rtol=1e-4, atol=1e-4)
    print("MoE testing works")

#Input activations and expert weights generation
def generate_test_data(T, D, F, E, seed=42):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(T, D)).astype(np.float32)
    W1 = rng.normal(size=(E, F, D)).astype(np.float32) / np.sqrt(D).astype(np.float32)
    W2 = rng.normal(size=(E, D, F)).astype(np.float32) / np.sqrt(F).astype(np.float32)
    return X, W1, W2

#Output testing
def compare_moe_outputs(X, W1, W2, expert_ids, router_weights, top_k=1):
    Y_direct = moe_direct_cpu(X, W1, W2, expert_ids, router_weights, top_k)
    Y_grouped = moe_grouped_cpu(X, W1, W2, expert_ids, router_weights, top_k)

    np.testing.assert_allclose(Y_direct, Y_grouped, rtol=1e-4, atol=1e-4)
    return Y_grouped

#each expert receives at least one token
def test_normal_routing():
    T, D, F, E = 6, 4, 8, 3
    X, W1, W2 = generate_test_data(T, D, F, E)
    expert_ids = np.array([2, 0, 2, 1, 0, 2], dtype=np.int32)
    router_weights = np.ones(T, dtype=np.float32)

    compare_moe_outputs(X, W1, W2, expert_ids, router_weights)
    print("Normal routing test passed")

#Tokens assigned to expert -1 should not be processed by any expert
def test_dropped_tokens():
    T, D, F, E = 6, 4, 8, 3
    X, W1, W2 = generate_test_data(T, D, F, E)
    expert_ids = np.array([2, -1, 2, 1, -1, 0], dtype=np.int32)
    router_weights = np.ones(T, dtype=np.float32)

    Y = compare_moe_outputs(X, W1, W2, expert_ids, router_weights)

    #Dropped tokens should have zero expert output
    np.testing.assert_array_equal(Y[expert_ids == -1], 0)

    print("Dropped tokens test passed")

#Skips experts that receive no tokens
def test_empty_experts():
    T, D, F, E = 6, 4, 8, 4
    X, W1, W2 = generate_test_data(T, D, F, E)

    expert_ids = np.array([0, 2, 0, 2, 2, 0], dtype=np.int32)
    router_weights = np.ones(T, dtype=np.float32)
    counts, offsets, sorted_idx, inv_idx = group_tokens_cpu(expert_ids, E)

    np.testing.assert_array_equal(counts, [3, 0, 3, 0])
    np.testing.assert_array_equal(offsets, [0, 3, 3, 6, 6])

    compare_moe_outputs(X, W1, W2, expert_ids, router_weights)

    print("Empty experts test passed")

#Maximum routing imbalance where all tokens go to one expert
def test_single_expert():
    T, D, F, E = 16, 4, 8, 4
    X, W1, W2 = generate_test_data(T, D, F, E)
    expert_ids = np.full(T, 2, dtype=np.int32)
    router_weights = np.ones(T, dtype=np.float32)

    counts, offsets, sorted_idx, inv_idx = group_tokens_cpu(expert_ids, E)

    np.testing.assert_array_equal(counts, [0, 0, 16, 0])
    np.testing.assert_array_equal(offsets, [0, 0, 0, 16, 16])

    Y = compare_moe_outputs(X, W1, W2, expert_ids, router_weights)
    expected = expert_forward_cpu(X, W1[2], W2[2])

    np.testing.assert_allclose(Y, expected, rtol=1e-4, atol=1e-4)

    print("Single expert test passed")

#Edge case where grouped activation and output arrays will have zero rows
def test_all_tokens_dropped():
    T, D, F, E = 8, 4, 8, 3
    X, W1, W2 = generate_test_data(T, D, F, E)
    expert_ids = np.full(T, -1, dtype=np.int32)
    router_weights = np.ones(T, dtype=np.float32)

    counts, offsets, sorted_idx, inv_idx = group_tokens_cpu(expert_ids, E)

    np.testing.assert_array_equal(counts, [0, 0, 0])
    np.testing.assert_array_equal(offsets, [0, 0, 0, 0])
    np.testing.assert_array_equal(inv_idx, -1)

    assert len(sorted_idx) == 0

    Y = compare_moe_outputs(X, W1, W2, expert_ids, router_weights)

    np.testing.assert_array_equal(Y, 0)

    print("All tokens dropped test passed")

#Apply routing weights correctly instead of routing weights of 1
def test_router_weights():
    T, D, F, E = 6, 4, 8, 3
    X, W1, W2 = generate_test_data(T, D, F, E)
    expert_ids = np.array([2, 0, 2, 1, 0, 2], dtype=np.int32)
    router_weights = np.array([0.8, 0.2, 0.5, 1.0, 0.0, 0.7],dtype=np.float32)

    Y = compare_moe_outputs(X, W1, W2, expert_ids, router_weights)
    Y_unweighted = moe_grouped_cpu(X, W1, W2, expert_ids, np.ones(T, dtype=np.float32))

    np.testing.assert_allclose(Y, Y_unweighted * router_weights[:, None], rtol=1e-4, atol=1e-4)

    print("Router weights test passed")

def test_inverse_index():
    E = 4
    expert_ids = np.array([2, 0, -1, 1, 0, 2, 3, -1], dtype=np.int32)
    counts, offsets, sorted_idx, inv_idx = group_tokens_cpu(expert_ids, E)

    for i in range(len(expert_ids)):
        if expert_ids[i] == -1:
            assert inv_idx[i] == -1
        else:
            assert sorted_idx[inv_idx[i]] == i

    for e in range(E):
        start = offsets[e]
        end = offsets[e + 1]
        for j in range(start, end):
            assert expert_ids[sorted_idx[j]] == e
    assert counts.sum() == np.count_nonzero(expert_ids >= 0)

    print("Inverse index test passed")

#In case we expand to top-k, test k = 2
def test_top2_routing():
    T, D, F, E = 4, 4, 8, 3
    top_k = 2
    X, W1, W2 = generate_test_data(T, D, F, E)

    expert_ids = np.array(
        [0, 1,
         1, 2,
         0, 2,
         2, 1],
         dtype=np.int32)

    router_weights = np.array(
        [0.7, 0.3,
         0.6, 0.4,
         0.8, 0.2,
         0.5, 0.5],
        dtype=np.float32)

    Y = compare_moe_outputs(X, W1, W2, expert_ids, router_weights, top_k)
    expected = ( 0.7 * expert_forward_cpu(X[0:1], W1[0], W2[0]) + 0.3 * expert_forward_cpu(X[0:1], W1[1], W2[1]))
    np.testing.assert_allclose(Y[0:1], expected, rtol=1e-4, atol=1e-4)

    print("Top-2 routing test passed")

#Actual expert dimensions from Google's Switch8 model
def test_switch_dimensions(T=128):
    D = 768
    F = 3072
    E = 8
    rng = np.random.default_rng(42)
    X, W1, W2 = generate_test_data(T, D, F, E)
    expert_ids = rng.integers(0, E, size=T, dtype=np.int32)

    router_weights = rng.uniform(0.1, 1.0, size=T).astype(np.float32)

    start = time.perf_counter()
    Y = compare_moe_outputs(X, W1, W2, expert_ids, router_weights)
    elapsed = time.perf_counter() - start

    assert Y.shape == (T, D)
    assert np.all(np.isfinite(Y))

    print(f"Switch dimensions test passed: T={T}")
    print(f"Elapsed time: {elapsed} seconds")

if __name__ == "__main__":
    test_moe_cpu()
    test_normal_routing()
    test_dropped_tokens()
    test_empty_experts()
    test_single_expert()
    test_all_tokens_dropped()
    test_router_weights()
    test_inverse_index()
    test_top2_routing()

    test_switch_dimensions(T=1)
    test_switch_dimensions(T=32)
    test_switch_dimensions(T=128)

    print("\nAll CPU tests passed")
