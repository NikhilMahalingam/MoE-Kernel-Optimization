#define MAX_EXPERTS 256

//Token Grouping
//------------------------------------------------------

//The following code for token grouping has taken inspiration from homework assignment 4 from E4750 Fall 2026
//First 4 are reimplementations from homework assignment 4
//Date 12/14/2026
//Other kernels are written by Nikhil Mahalingam
__kernel void count_naive(
    __global unsigned int* counts, __global const int* expert_ids,
    const unsigned int N, const unsigned int E
) {
    //global index
    unsigned int i = get_global_id(0);

    //bounds check
    if (i < N) {
        //atomic add by 1
        int e = expert_ids[i];

        if (e >= 0 && e < (int)E) {
            atomic_add(&counts[e], 1u);
        }
    }
}

__kernel void count_privatized(
    __global unsigned int* counts, __global const int* expert_ids,
    const unsigned int N, const unsigned int E
) {
     __local unsigned int local_counts[MAX_EXPERTS];

    //global index
    unsigned int i = get_global_id(0);
    unsigned int tid = get_local_id(0);
    unsigned int stride = get_global_size(0);

    //Initialize shared histogram
    if (tid < E) {
        local_counts[tid] = 0;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Count assignments using local memory
    for (unsigned int j = i; j < N; j += stride) {
        int e = expert_ids[j];
        atomic_add(&local_counts[e], 1u);
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Merge shared histogram into global memory
    if (tid < E) {
        if (local_counts[tid] > 0) {
            atomic_add(&counts[tid], local_counts[tid]);
        }
    }
}

__kernel void scatter_naive(
    __global int* sorted_idx, __global int* inv_idx,
    __global unsigned int* cursor, __global const int* expert_ids,
    __global const unsigned int* offsets,
    const unsigned int N,
    const unsigned int E
) {
    unsigned int i = get_global_id(0);

    if (i < N) {
        int e = expert_ids[i];

        if (e >= 0 && e < (int)E) {
            unsigned int rank = atomic_add(&cursor[e], 1u);
            unsigned int slot = offsets[e] + rank;

            sorted_idx[slot] = i;
            inv_idx[i] = slot;
        } else {
            inv_idx[i] = -1;
        }
    }
}

__kernel void scatter_privatized_old(
    __global int* sorted_idx, __global unsigned int* cursor,
    __global const int* expert_ids, __global const unsigned int* offsets,
    const unsigned int N, const unsigned int E
) {
    __local unsigned int local_counts[MAX_EXPERTS];
    __local unsigned int block_offsets[MAX_EXPERTS];

    //global and local index
    unsigned int i = get_global_id(0);
    unsigned int tid = get_local_id(0);

    int e = 0;
    unsigned int rank = 0;

    //initialize shared histogram
    if (tid < E) {
        local_counts[tid] = 0;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Calculate each thread local rank
    if (i < N) {
        e = expert_ids[i];
        rank = atomic_add(&local_counts[e], 1u);
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Reserve a range of slots for each expert
    if (tid < E) {
        if (local_counts[tid] > 0) {
            unsigned int start = atomic_add(&cursor[tid], local_counts[tid]);
            block_offsets[tid] = offsets[tid] + start;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Write each assignment into reserved slot
    if (i < N) {
        unsigned int slot = block_offsets[e] + rank;
        sorted_idx[slot] = i;
    }
}

__kernel void scatter_privatized(
    __global int* sorted_idx, __global int* inv_idx, __global unsigned int* cursor,
    __global const int* expert_ids, __global const unsigned int* offsets,
    const unsigned int N, const unsigned int E
) {
    __local unsigned int local_counts[MAX_EXPERTS];
    __local unsigned int block_offsets[MAX_EXPERTS];

    //global and local index
    unsigned int i = get_global_id(0);
    unsigned int tid = get_local_id(0);
    unsigned int lsz = get_local_size(0);

    int e = -1;
    unsigned int rank = 0;

    //initialize shared histogram (strided so it works when local size < E)
    for (unsigned int j = tid; j < E; j += lsz) {
        local_counts[j] = 0;
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Calculate each thread local rank (skip dropped / invalid assignments)
    if (i < N) {
        e = expert_ids[i];
        if (e >= 0 && (unsigned int)e < E) {
            rank = atomic_add(&local_counts[e], 1u);
        } else {
            e = -1;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Reserve a range of slots for each expert
    for (unsigned int j = tid; j < E; j += lsz) {
        if (local_counts[j] > 0) {
            unsigned int start = atomic_add(&cursor[j], local_counts[j]);
            block_offsets[j] = offsets[j] + start;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);

    //Write each assignment into reserved slot, and record the inverse mapping
    if (i < N) {
        if (e >= 0) {
            unsigned int slot = block_offsets[e] + rank;
            sorted_idx[slot] = i;
            inv_idx[i] = slot;
        } else {
            inv_idx[i] = -1;
        }
    }
}

//Token Gathering
//------------------------------------------------------

//Xs[j, d] = X[sorted_idx[j] / top_k, d]   for j in 0 to N, d in 0 to D
//2D NDRange: dim 0 = d (coalesced), dim 1 = j
//Gets valid assignments from CPU
__kernel void gather_tokens(
    __global float* Xs, __global const float* X,
    __global const int* sorted_idx,
    const unsigned int N, const unsigned int D, const unsigned int top_k
) {
    unsigned int d = get_global_id(0);
    unsigned int j = get_global_id(1);
    if (j < N && d < D) {
        //Implemented a read on the source token row and a copy for one element
        unsigned int d = get_global_id(0);
        unsigned int j = get_global_id(1);
        if (j < N && d < D) {
            //Find the source token for this sorted slot
            unsigned int a = (unsigned int)sorted_idx[j];
            unsigned int t = a / top_k;

            //Copy one element of the source token row into the sorted row
            Xs[(size_t)j * D + d] = X[(size_t)t * D + d];
        }
    }
}

//Second gathering kernel that reads the number of valid assignments directly from device memory
__kernel void gather_tokens_resident(
    __global float* Xs, __global const float* X,
    __global const int* sorted_idx, __global const unsigned int* offsets,
    const unsigned int E, const unsigned int D, const unsigned int top_k
) {
    unsigned int d = get_global_id(0);
    unsigned int j = get_global_id(1);

    unsigned int N_valid = offsets[E];

    if (j < N_valid && d < D) {
        unsigned int t = sorted_idx[j] / top_k;

        Xs[(size_t)j * D + d] = X[(size_t)t * D + d];
    }
}


//Prefix Sum
//-----------------------------------------------------
__kernel void prefix_sum(
    __global const unsigned int* counts,
    __global unsigned int* offsets,
    const unsigned int E
) {
    if (get_global_id(0) == 0) {
        offsets[0] = 0;

        for (unsigned int e = 0; e < E; e++) {
            offsets[e + 1] = offsets[e] + counts[e];
        }
    }
}

//Build both prefix sums in the same launch
__kernel void grouped_prefix(
    __global const uint* counts, __global uint* offsets,
    __global uint* tile_offsets, const uint E, const uint tile, const uint threshold
) {
    offsets[0] = 0;
    tile_offsets[0] = 0;

    for (uint e = 0; e < E; e++) {
        offsets[e + 1] = offsets[e] + counts[e];
        //GEMV takes one row per group
        uint rows = counts[e];
        uint tiles = rows < threshold ? rows : (rows + tile - 1) / tile;
        tile_offsets[e + 1] = tile_offsets[e] + tiles;
    }
}
