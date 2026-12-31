import numpy as np
import pyopencl as cl
from moe_opencl.clblast import clblast_gemm
from moe_opencl.opencl_setup import round_up, elapsed_ms

'''
        Date 12/16/2026
        Written by Nikhil Mahalingam
        AI assistance was used to help debug
'''

BLOCK = 256
MAX_EXPERTS = 256
MAX_N = 2 ** 25
DEFAULT_BLOCKS_PER_SM = 6
TILE = 16
GEMV_WG = 128
GEMV_THRESHOLD = 8 #Based on results 8 tokens is where GEMM > GEMV

#Token Grouping
#-------------------------------------------------------

def count_gpu(context, queue, program, expert_ids, E, privatized=True):
    expert_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    N = len(expert_ids)

    if not 1 <= E <= MAX_EXPERTS:
        #print("Invalid")
        raise ValueError("Invalid number of experts")

    counts = np.zeros(E, dtype=np.uint32)

    if N == 0:
        return counts, 0.0

    #Allocate device buffers
    expert_ids_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=expert_ids)
    counts_device = cl.Buffer(context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=counts)
    global_size = round_up(N, BLOCK)

    #Choose counting kernel
    if privatized:
        num_sm = queue.device.max_compute_units
        max_blocks = num_sm * DEFAULT_BLOCKS_PER_SM
        global_size = min(global_size, max_blocks * BLOCK)
        kernel = program.count_privatized
    else:
        kernel = program.count_naive

    #Launch kernel
    event = kernel(queue, (global_size,), (BLOCK,), counts_device, expert_ids_device, np.uint32(N), np.uint32(E))
    kernel_ms = elapsed_ms(event)
    cl.enqueue_copy(queue, counts, counts_device).wait()

    return counts, kernel_ms


def prefix_sum_gpu(context, queue, program, counts):
    counts = np.ascontiguousarray(counts, dtype=np.uint32)
    E = len(counts)
    offsets = np.zeros(E + 1, dtype=np.uint32)

    if E == 0:
        return offsets, 0.0

    #Allocate device buffers
    counts_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=counts)
    offsets_device = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, offsets.nbytes)

    #Launch a single work-item
    event = program.prefix_sum( queue, (1,), (1,), counts_device, offsets_device, np.uint32(E))
    kernel_ms = elapsed_ms(event)
    cl.enqueue_copy(queue, offsets, offsets_device).wait()
    return offsets, kernel_ms


def scatter_gpu(context, queue, program, expert_ids, offsets, privatized=True):
    expert_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    offsets = np.ascontiguousarray(offsets, dtype=np.uint32)

    N = len(expert_ids)
    E = len(offsets) - 1

    if not 1 <= E <= MAX_EXPERTS:
        raise ValueError("Invalid number of experts")

    N_valid = int(offsets[-1])

    sorted_idx = np.empty(N_valid, dtype=np.int32)
    inv_idx = np.full(N, -1, dtype=np.int32)
    cursor = np.zeros(E, dtype=np.uint32)

    if N == 0:
        return sorted_idx, inv_idx, 0.0

    #Allocate device buffers
    expert_ids_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=expert_ids)
    offsets_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=offsets)
    cursor_device = cl.Buffer(context, cl.mem_flags.READ_WRITE | cl.mem_flags.COPY_HOST_PTR, hostbuf=cursor)
    sorted_idx_device = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, max(sorted_idx.nbytes, np.dtype(np.int32).itemsize))
    inv_idx_device = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, inv_idx.nbytes)

    #Choose scattering kernel
    if privatized:
        kernel = program.scatter_privatized
    else:
        kernel = program.scatter_naive

    global_size = round_up(N, BLOCK)

    #Launch kernel
    event = kernel(queue, (global_size,), (BLOCK,), sorted_idx_device, inv_idx_device, cursor_device, expert_ids_device, offsets_device, np.uint32(N), np.uint32(E))
    kernel_ms = elapsed_ms(event)

    #Copy results back to host
    if N_valid > 0:
        cl.enqueue_copy(queue, sorted_idx, sorted_idx_device).wait()

    cl.enqueue_copy(queue, inv_idx, inv_idx_device).wait()
    return sorted_idx, inv_idx, kernel_ms


def group_tokens_gpu(context, queue, program, expert_ids, E, privatized=True):
    counts, count_ms = count_gpu(context, queue, program, expert_ids, E, privatized)
    offsets, prefix_ms = prefix_sum_gpu(context, queue, program, counts)
    sorted_idx, inv_idx, scatter_ms = scatter_gpu(context, queue, program, expert_ids, offsets, privatized)

    timings = {"count_ms": count_ms, "prefix_ms": prefix_ms, "scatter_ms": scatter_ms, "total_kernel_ms": count_ms + prefix_ms + scatter_ms}

    return counts, offsets, sorted_idx, inv_idx, timings


#Token Gathering
#-------------------------------------------------------

def gather_tokens_gpu(context, queue, program, X, sorted_idx, top_k=1):
    X = np.ascontiguousarray(X, dtype=np.float32)

    sorted_idx = np.ascontiguousarray(sorted_idx, dtype=np.int32)

    T, D = X.shape
    N = len(sorted_idx)
    Xs = np.empty((N, D), dtype=np.float32)

    if top_k < 1:
        raise ValueError("Invalid top_k")

    if N == 0 or D == 0:
        return Xs, 0.0

    if np.any(sorted_idx < 0) or np.any(sorted_idx >= T * top_k):
        raise ValueError("Invalid assignment index")

    #Allocate device buffers
    X_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=X)
    sorted_idx_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=sorted_idx)
    Xs_device = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, Xs.nbytes)

    #2D work-group
    local_size = (32, 8)
    global_size = (round_up(D, local_size[0]), round_up(N, local_size[1]))

    #Launch kernel
    event = program.gather_tokens(queue, global_size, local_size, Xs_device, X_device, sorted_idx_device, np.uint32(N), np.uint32(D), np.uint32(top_k))
    kernel_ms = elapsed_ms(event)
    cl.enqueue_copy(queue, Xs, Xs_device).wait()

    return Xs, kernel_ms

#Allocate all the necessary device buffers so that we can allocate for max valid assignments rather than needing to know exact number
def allocate_grouping_buffers(context, N, D, E):
    int_bytes = np.dtype(np.int32).itemsize
    uint_bytes = np.dtype(np.uint32).itemsize
    float_bytes = np.dtype(np.float32).itemsize

    buffers = {
        "counts": cl.Buffer(context, cl.mem_flags.READ_WRITE, E * uint_bytes),
        "tile_offsets": cl.Buffer(context, cl.mem_flags.READ_WRITE, (E + 1) * uint_bytes),
        "host_offsets": np.empty(E + 1, dtype=np.uint32),
        "offsets": cl.Buffer(context, cl.mem_flags.READ_WRITE, (E + 1) * uint_bytes),
        "cursor": cl.Buffer(context, cl.mem_flags.READ_WRITE, E * uint_bytes),
        "sorted_idx": cl.Buffer(context, cl.mem_flags.READ_WRITE, max(N, 1) * int_bytes),
        "inv_idx": cl.Buffer(context, cl.mem_flags.READ_WRITE, max(N, 1) * int_bytes),
        "Xs": cl.Buffer(context, cl.mem_flags.READ_WRITE, max(N * D, 1) * float_bytes)
    }

    return buffers

#Launch all 4 kernels without transferring intermediate results to cpu
def group_tokens_resident(queue, program, expert_ids_device, X_device, buffers, N, D, E, top_k=1, privatized=True, grouped=False, threshold=0):
    if not 1 <= E <= MAX_EXPERTS:
        raise ValueError("Invalid number of experts")
    if not 0 <= N <= MAX_N:
        raise ValueError("Invalid number of assignments")
    if D < 1 or top_k < 1:
        raise ValueError("Invalid dimensions")
    if N % top_k != 0:
        raise ValueError("Invalid number of assignments for top_k")
    #Hashmap of events
    events = {}

    #Initialize counts and cursor
    events["reset_counts"] = cl.enqueue_fill_buffer(queue, buffers["counts"], np.uint32(0), 0, E * 4)
    events["reset_cursor"] = cl.enqueue_fill_buffer(queue, buffers["cursor"], np.uint32(0), 0, E * 4)

    #Choose counting kernel
    if privatized:
        num_sm = queue.device.max_compute_units
        max_blocks = num_sm * DEFAULT_BLOCKS_PER_SM
        count_size = min(round_up(N, BLOCK), max_blocks * BLOCK)
        count_kernel = program.count_privatized
        scatter_kernel = program.scatter_privatized
    else:
        count_size = round_up(N, BLOCK)
        count_kernel = program.count_naive
        scatter_kernel = program.scatter_naive

    #Count assignments
    if N > 0:
        events["count"] = count_kernel(queue, (count_size,), (BLOCK,), buffers["counts"], expert_ids_device, np.uint32(N), np.uint32(E))

    #Calculate expert offsets
    if grouped:
        events["prefix"] = program.grouped_prefix(queue, (1,), (1,), buffers["counts"], buffers["offsets"], buffers["tile_offsets"], np.uint32(E), np.uint32(program.tile_size), np.uint32(threshold))
    else:
        events["prefix"] = program.prefix_sum(queue, (1,), (1,), buffers["counts"], buffers["offsets"], np.uint32(E))

    if N == 0:
        return events

    #Scatter assignments
    scatter_size = round_up(N, BLOCK)
    events["scatter"] = scatter_kernel(queue, (scatter_size,), (BLOCK,), buffers["sorted_idx"], buffers["inv_idx"], buffers["cursor"], expert_ids_device, buffers["offsets"], np.uint32(N), np.uint32(E))

    #Gather input activations
    local_size = (32, 8)
    global_size = (round_up(D, local_size[0]), round_up(N, local_size[1]))
    events["gather"] = program.gather_tokens_resident(queue, global_size, local_size, buffers["Xs"], X_device, buffers["sorted_idx"], buffers["offsets"], np.uint32(E), np.uint32(D), np.uint32(top_k))

    return events

def download_grouping_results(queue, buffers, N, D, E):
    counts = np.empty(E, dtype=np.uint32)
    offsets = np.empty(E + 1, dtype=np.uint32)
    inv_idx = np.empty(N, dtype=np.int32)

    #Retrieve counts and offsets
    cl.enqueue_copy(queue, counts, buffers["counts"]).wait()
    cl.enqueue_copy(queue, offsets, buffers["offsets"]).wait()

    N_valid = int(offsets[-1])

    sorted_idx = np.empty(N_valid, dtype=np.int32)
    Xs = np.empty((N_valid, D), dtype=np.float32)

    #Retrieve inverse indices
    if N > 0:
        cl.enqueue_copy(queue, inv_idx, buffers["inv_idx"]).wait()

    #Retrieve valid sorted indices and activations
    if N_valid > 0:
        cl.enqueue_copy(queue, sorted_idx, buffers["sorted_idx"]).wait()
        cl.enqueue_copy(queue, Xs, buffers["Xs"]).wait()

    return counts, offsets, sorted_idx, inv_idx, Xs

def group_and_gather_gpu(context, queue, program, X, expert_ids, E, top_k=1, privatized=True):
    X = np.ascontiguousarray(X, dtype=np.float32)
    expert_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)

    T, D = X.shape
    N = len(expert_ids)

    if top_k < 1 or N != T * top_k:
        raise ValueError("Invalid number of expert assignments")
    if not 1 <= E <= MAX_EXPERTS:
        raise ValueError("Invalid number of experts")
    if N > MAX_N or D < 1:
        raise ValueError("Invalid dimensions")

    #Upload inputs
    if N > 0:
        expert_ids_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=expert_ids)
        X_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=X)
    else:
        expert_ids_device = cl.Buffer(context, cl.mem_flags.READ_ONLY, 4)
        X_device = cl.Buffer(context, cl.mem_flags.READ_ONLY, 4)

    #Allocate intermediate buffers
    buffers = allocate_grouping_buffers(context, N, D, E)

    #Execute grouping and gathering
    events = group_tokens_resident(queue, program, expert_ids_device, X_device, buffers, N, D, E, top_k, privatized)

    return buffers, events

def grouping_timings(events):
    timings = {}

    for name, event in events.items():
        timings[name + "_ms"] = elapsed_ms(event)

    kernel_names = ["count", "prefix", "scatter", "gather"]

    timings["total_kernel_ms"] = sum(timings.get(name + "_ms", 0.0) for name in kernel_names)

    timings["total_command_ms"] = sum(elapsed_ms(event) for event in events.values())

    first_event = next(iter(events.values()))
    last_event = list(events.values())[-1]

    timings["pipeline_ms"] = (last_event.profile.end - first_event.profile.start) / 1e6

    return timings

#Matrix Multiplication
#-------------------------------------------------------

def matmul_resident(queue, program, Y_device, X_device, W_device, M, N, K, method="naive",  X_offset=0, W_offset=0, Y_offset=0, tile=None, gemv_wg=None):
    if method not in ("naive", "gemv", "gemm", "hybrid", "clblast"):
        raise ValueError("Invalid multiplication method")

    if M < 0 or N < 1 or K < 1:
        raise ValueError("Invalid matrix dimensions")

    if min(X_offset, W_offset, Y_offset) < 0:
        raise ValueError("Invalid offset")

    if M == 0:
        return None

    if method == "clblast":
        return clblast_gemm(queue, Y_device, X_device, W_device, M, N, K, X_offset, W_offset, Y_offset)

    #Match the work-group to the compiled kernel
    if tile is None:
        tile = program.tile_size
    if gemv_wg is None:
        gemv_wg = program.gemv_wg

    #Naive matrix multiplication
    if method == "naive":
        local_size = (16, 16)
        global_size = (round_up(N, 16), round_up(M, 16))
        kernel = program.matmul_naive

    #Matrix vector multiplication
    elif method == "gemv":
        local_size = (gemv_wg, 1)
        global_size = (N * gemv_wg, M)
        kernel = program.gemv

    #Tiled matrix matrix multiplication
    else:
        local_size = (tile, tile)
        global_size = (round_up(N, tile), round_up(M, tile))
        kernel = program.gemm


    event = kernel(queue, global_size, local_size, Y_device, X_device, W_device, np.uint32(M), np.uint32(N), np.uint32(K), np.uint64(X_offset), np.uint64(W_offset), np.uint64(Y_offset))

    return event

#Standalone matmul to independently test matmul kernels
def matmul_gpu(context, queue, program, X, W, method="naive"):
    X = np.ascontiguousarray(X, dtype=np.float32)
    W = np.ascontiguousarray(W, dtype=np.float32)

    if X.ndim != 2 or W.ndim != 2:
        raise ValueError("Inputs must be matrices")

    M, K = X.shape
    N, WK = W.shape

    if K != WK:
        raise ValueError("Incompatible matrix dimensions")

    if N < 1 or K < 1:
        raise ValueError("Invalid matrix dimensions")

    Y = np.empty((M, N), dtype=np.float32)

    if M == 0:
        return Y, 0.0

    #Allocate device buffers
    X_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=X)
    W_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=W)
    Y_device = cl.Buffer(context, cl.mem_flags.WRITE_ONLY, Y.nbytes)

    #Perform matrix multiplication
    event = matmul_resident(queue, program, Y_device, X_device, W_device, M, N, K, method)
    kernel_ms = elapsed_ms(event)
    cl.enqueue_copy(queue, Y, Y_device).wait()

    return Y, kernel_ms

#Individual functions:
def matmul_naive_gpu(context, queue, program, X, W):
    return matmul_gpu(context, queue, program, X, W, "naive")


def gemv_gpu(context, queue, program, x, W):
    x = np.asarray(x, dtype=np.float32)

    if x.ndim != 1:
        raise ValueError("Input must be a vector")

    Y, kernel_ms = matmul_gpu(context, queue, program, x.reshape(1, -1), W, "gemv")
    return Y[0], kernel_ms


def gemm_gpu(context, queue, program, X, W):
    return matmul_gpu(context, queue, program, X, W, "gemm")

#Activation Functions
#-------------------------------------------------------

def relu_resident(queue, program, H_device, N):
    if N == 0:
        return None
    event = program.relu(queue, (round_up(N, BLOCK),), (BLOCK,), H_device, np.uint64(N))
    return event


#Output Combination
#-------------------------------------------------------

def combine_resident(queue, program, Y_device, Ys_device, inv_idx_device, router_weights_device, T, D, top_k=1):
    if T == 0:
        return None
    local_size = (32, 8)
    global_size = (round_up(D, local_size[0]), round_up(T, local_size[1]))

    event = program.combine_outputs(queue, global_size, local_size, Y_device, Ys_device, inv_idx_device, router_weights_device, np.uint32(T), np.uint32(D), np.uint32(top_k))

    return event

#Expert Computation
#-------------------------------------------------------

def allocate_expert_buffers(context, N, T, D, F):
    float_bytes = np.dtype(np.float32).itemsize

    buffers = {
        "H": cl.Buffer(context, cl.mem_flags.READ_WRITE, max(N * F, 1) * float_bytes),
        "Ys": cl.Buffer(context, cl.mem_flags.READ_WRITE, max(N * D, 1) * float_bytes),
        "Y": cl.Buffer(context, cl.mem_flags.READ_WRITE, max(T * D, 1) * float_bytes)
    }

    return buffers

#To use only one ReLU kernel lauch, the first loop performs the first linear layer for all experts
#Then we apply ReLU to the entire valid hidden activation buffer. Finally, the second loop performs the second linear layer
def grouped_experts_resident(queue, program, Xs_device, W1_device, W2_device, buffers, offsets, D, F, method="naive", threshold=GEMV_THRESHOLD):
    E = len(offsets) - 1
    N_valid = int(offsets[-1])

    events = {}

    #First linear layer
    for e in range(E):
        start = int(offsets[e])
        end = int(offsets[e + 1])

        M = end - start

        if M == 0:
            continue

        #Here we know when GEMV performs better than GEMM so we add "workload-aware" scheduling
        m = method
        if method == "hybrid":
            m = "gemv" if M < threshold else "gemm"

        X_offset = start * D
        W_offset = e * F * D
        Y_offset = start * F

        event = matmul_resident(queue, program, buffers["H"], Xs_device, W1_device, M, F, D, m, X_offset, W_offset, Y_offset)
        events[f"layer1_expert{e}"] = event

    #Apply activation
    if N_valid > 0:
        events["relu"] = relu_resident(queue, program, buffers["H"], N_valid * F)

    #Second linear layer
    for e in range(E):
        start = int(offsets[e])
        end = int(offsets[e + 1])

        M = end - start

        if M == 0:
            continue

        if method == "hybrid":
            m = "gemv" if M < threshold else "gemm"

        X_offset = start * F
        W_offset = e * D * F
        Y_offset = start * D

        event = matmul_resident(queue, program, buffers["Ys"], buffers["H"], W2_device, M, D, F, m, X_offset, W_offset, Y_offset)
        events[f"layer2_expert{e}"] = event

    return events

def max_row_tiles(N, E, tile, threshold=0):
    #Reserve one group per small row, then one per extra full tile
    rows = min(N, E * max(1, threshold - 1))
    return rows + (N - rows) // tile


def grouped_gemm_resident(queue, program, W1, W2, grouping, experts, N, D, F, E, threshold=0):
    if N == 0:
        return {}

    kernel = program.grouped_gemm
    args = ()
    if threshold:
        kernel = program.grouped_hybrid
        args = (np.uint32(threshold),)

    tile = program.tile_size
    rows = max_row_tiles(N, E, tile, threshold) * tile
    local_size = (tile, tile)
    offsets = grouping["offsets"]
    tile_offsets = grouping["tile_offsets"]
    events = {}

    #Both projections use the same row tiles
    events["layer1_grouped"] = kernel(queue, (round_up(F, tile), rows), local_size, experts["H"], grouping["Xs"], W1, offsets, tile_offsets, np.uint32(E), np.uint32(F), np.uint32(D), *args)
    events["relu"] = program.grouped_relu(queue, (round_up(N * F, BLOCK),), (BLOCK,), experts["H"], offsets, np.uint32(E), np.uint32(F))
    events["layer2_grouped"] = kernel(queue, (round_up(D, tile), rows), local_size, experts["Ys"], experts["H"], W2, offsets, tile_offsets, np.uint32(E), np.uint32(D), np.uint32(F), *args)

    return events


#***** Complete MoE Implementation **** - Important
#-------------------------------------------------------

def moe_resident(queue, program, X_device, W1_device, W2_device, expert_ids_device, router_weights_device, grouping_buffers, expert_buffers, T, D, F, E, top_k=1, method="naive", privatized=True, threshold=GEMV_THRESHOLD):
    N = T * top_k

    grouped = method in ("grouped_gemm", "grouped_hybrid")
    if method == "grouped_gemm":
        threshold = 0

    #Group and gather assignments
    events = group_tokens_resident(queue, program, expert_ids_device, X_device, grouping_buffers, N, D, E, top_k, privatized, grouped, threshold)

    if grouped:
        expert_events = grouped_gemm_resident(queue, program, W1_device, W2_device, grouping_buffers, expert_buffers, N, D, F, E, threshold)
    else:
        #Reuse the host array between forward passes
        offsets = grouping_buffers.get("host_offsets")
        if offsets is None or offsets.size != E + 1:
            offsets = np.empty(E + 1, dtype=np.uint32)

        events["offset_copy"] = cl.enqueue_copy(queue, offsets, grouping_buffers["offsets"], is_blocking=True)

        #Perform expert computation
        expert_events = grouped_experts_resident(queue, program, grouping_buffers["Xs"], W1_device, W2_device, expert_buffers, offsets, D, F, method, threshold)

    events.update(expert_events)

    #Combine expert outputs
    event = combine_resident(queue, program, expert_buffers["Y"], expert_buffers["Ys"], grouping_buffers["inv_idx"], router_weights_device, T, D, top_k)

    if event is not None:
        events["combine"] = event

    return events

def moe_grouped_gpu(context, queue, program, X, W1, W2, expert_ids, router_weights, top_k=1, method="naive", privatized=True):
    X = np.ascontiguousarray(X, dtype=np.float32)
    W1 = np.ascontiguousarray(W1, dtype=np.float32)
    W2 = np.ascontiguousarray(W2, dtype=np.float32)

    expert_ids = np.ascontiguousarray(expert_ids, dtype=np.int32)
    router_weights = np.ascontiguousarray(router_weights, dtype=np.float32)

    T, D = X.shape
    E, F, _ = W1.shape

    N = T * top_k

    if top_k < 1 or len(expert_ids) != N:
        raise ValueError("Invalid expert assignments")

    if expert_ids.ndim != 1 or router_weights.shape != (N,):
        raise ValueError("Invalid routing dimensions")

    if W1.shape != (E, F, D) or W2.shape != (E, D, F):
        raise ValueError("Invalid expert weight dimensions")

    if not 1 <= E <= MAX_EXPERTS:
        raise ValueError("Invalid number of experts")

    if N > MAX_N or D < 1 or F < 1:
        raise ValueError("Invalid dimensions")

    Y = np.empty((T, D), dtype=np.float32)

    if T == 0:
        return Y, {}

    #Upload inputs and weights
    X_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=X)
    W1_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=W1)
    W2_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=W2)

    expert_ids_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=expert_ids)
    router_weights_device = cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=router_weights)

    #Allocate intermediate buffers
    grouping_buffers = allocate_grouping_buffers(context, N, D, E)
    expert_buffers = allocate_expert_buffers(context, N, T, D, F)

    #Perform MoE computation
    events = moe_resident(queue, program, X_device, W1_device, W2_device, expert_ids_device, router_weights_device, grouping_buffers, expert_buffers, T, D, F, E, top_k, method, privatized)

    #Retrieve final output
    cl.enqueue_copy(queue, Y, expert_buffers["Y"]).wait()

    timings = moe_timings(events)

    return Y, timings

def moe_timings(events):
    #Use hashmap to store timings per launch
    timings = {}

    if not events:
        return timings

    for name, event in events.items():
        timings[name + "_ms"] = elapsed_ms(event)

    timings.setdefault("offset_copy_ms", 0.0)
    grouping_names = ["count", "prefix", "scatter", "gather"]

    timings["grouping_ms"] = sum(timings.get(name + "_ms", 0.0) for name in grouping_names)
    timings["layer1_ms"] = sum(value for name, value in timings.items() if name.startswith("layer1_"))
    timings["layer2_ms"] = sum(value for name, value in timings.items() if name.startswith("layer2_"))
    timings["matmul_ms"] = timings["layer1_ms"] + timings["layer2_ms"]

    timings["total_kernel_ms"] = (
        timings["grouping_ms"] +
        timings["matmul_ms"] +
        timings.get("relu_ms", 0.0) +
        timings.get("combine_ms", 0.0)
    )

    first_event = next(iter(events.values()))
    last_event = list(events.values())[-1]

    timings["pipeline_ms"] = (last_event.profile.end - first_event.profile.start) / 1e6

    return timings
