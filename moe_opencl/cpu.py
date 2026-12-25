import numpy as np

'''
        Date 12/16/2026
        Written by Nikhil Mahalingam
'''

def relu(x):
    return  np.maximum(0, x)

def count_cpu(expert_ids, E):
    counts = np.zeros(E, dtype=np.uint32)

    for e in expert_ids:
        if 0 <= e < E:
            counts[e] += 1

    return counts

def prefix_sum_cpu(counts):
    E = len(counts)
    offsets = np.zeros(E + 1, dtype=np.uint32)

    for e in range(E):
        offsets[e + 1] = offsets[e] + counts[e]

    return offsets

def scatter_cpu(expert_ids, offsets):
    N = len(expert_ids)
    E = len(offsets) - 1

    sorted_idx = np.empty(offsets[-1], dtype=np.int32)
    inv_idx = np.full(N, -1, dtype=np.int32)
    cursor = np.zeros(E, dtype=np.uint32)

    for i in range(N):
        e = expert_ids[i]
        #For an expert in range slot it and increment cursor
        if 0 <= e < E:
            slot = offsets[e] + cursor[e]
            sorted_idx[slot] = i
            inv_idx[i] = slot
            cursor[e] += 1
    return sorted_idx, inv_idx

def group_tokens_cpu(expert_ids, E):
    counts = count_cpu(expert_ids, E)
    offsets = prefix_sum_cpu(counts)
    sorted_idx, inv_idx = scatter_cpu(expert_ids, offsets)
    return counts, offsets, sorted_idx, inv_idx

def gather_tokens_cpu(X, sorted_idx, top_k):
    #Essentially do Xs[j] = X[t] where t = sorted_idx[j] // top_k but with numpy indexing
    return X[sorted_idx // top_k]

#x: [D]
#W: [F, D]
#Output: [F]
def gemv_cpu(x, W):
    return W @ x

#X: [M, D]
#W: [F, D]
#Output: [M, F]
def gemm_cpu(X, W):
    return X @ W.T

#Calculate fwd pass by X->linear->relu-linear->Y
def expert_forward_cpu(X, W1, W2):
    H = X @ W1.T
    H = relu(H)
    Y = H @ W2.T

    return Y

#After grouping tokens
def grouped_experts_cpu(Xs, W1, W2, offsets):
    E = len(offsets) - 1
    Ys = np.zeros_like(Xs)

    for e in range(E):
        start = offsets[e]
        end = offsets[e + 1]

        if start == end:
            continue

        Xe = Xs[start:end]
        Ys[start:end] = expert_forward_cpu(Xe, W1[e], W2[e])

    return Ys

#Outputs still in grouped oreder so we return to original positions
def combine_cpu(Ys, sorted_idx, router_weights, T, top_k):
    D = Ys.shape[1]
    Y = np.zeros((T, D), dtype=np.float32)

    for j in range(len(sorted_idx)):
        a = sorted_idx[j]
        t = a // top_k
        Y[t] += router_weights[a] * Ys[j]

    return Y

#MoE with token grouping
def moe_grouped_cpu(X, W1, W2, expert_ids, router_weights, top_k=1):
    E = W1.shape[0]
    T = X.shape[0]
    counts, offsets, sorted_idx, inv_idx = group_tokens_cpu(expert_ids, E)

    Xs = gather_tokens_cpu(X, sorted_idx, top_k)
    Ys = grouped_experts_cpu(Xs, W1, W2, offsets)
    Y = combine_cpu(Ys, sorted_idx, router_weights, T, top_k)

    return Y

#MoE no grouping for testing
def moe_direct_cpu(X, W1, W2, expert_ids, router_weights, top_k=1):
    T, D = X.shape
    E = W1.shape[0]
    Y = np.zeros((T, D), dtype=np.float32)

    for a in range(len(expert_ids)):
        e = expert_ids[a]

        if not 0 <= e < E:
            continue

        t = a // top_k
        H = relu(W1[e] @ X[t])
        out = W2[e] @ H
        Y[t] += router_weights[a] * out
    return Y
