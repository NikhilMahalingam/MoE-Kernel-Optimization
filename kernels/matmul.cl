#ifndef TILE
#define TILE 16
#endif

#ifndef GEMV_WG
#define GEMV_WG 128
#endif

//Date 12/14/2026
//Kernels are written by Nikhil Mahalingam

//Naive Matrix Multiplication
//------------------------------------------------------

__kernel void matmul_naive(
    __global float* Y, __global const float* X,
    __global const float* W,
    const unsigned int M, const unsigned int N, const unsigned int K,
    const unsigned long X_offset, const unsigned long W_offset,
    const unsigned long Y_offset
) {
    unsigned int n = get_global_id(0);
    unsigned int m = get_global_id(1);

    if (m < M && n < N) {
        float sum = 0.0f;

        for (unsigned int k = 0; k < K; k++) {
            sum += X[X_offset + (size_t)m * K + k] *
                   W[W_offset + (size_t)n * K + k];
        }

        Y[Y_offset + (size_t)m * N + n] = sum;
    }
}

//Matrix Vector Multiplication
//------------------------------------------------------

__kernel void gemv(
    __global float* Y, __global const float* X,
    __global const float* W,
    const unsigned int M, const unsigned int N, const unsigned int K,
    const unsigned long X_offset, const unsigned long W_offset,
    const unsigned long Y_offset
) {
    __local float partial_sums[GEMV_WG];

    unsigned int tid = get_local_id(0);
    unsigned int n = get_group_id(0);
    unsigned int m = get_group_id(1);

    float sum = 0.0f;

    //Calculate partial dot product
    for (unsigned int k = tid; k < K; k += GEMV_WG) {
        sum += X[X_offset + (size_t)m * K + k] *
               W[W_offset + (size_t)n * K + k];
    }

    partial_sums[tid] = sum;

    barrier(CLK_LOCAL_MEM_FENCE);

    //Parallel reduction
    for (unsigned int stride = GEMV_WG / 2; stride > 0; stride /= 2) {
        if (tid < stride) {
            partial_sums[tid] += partial_sums[tid + stride];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (tid == 0) {
        Y[Y_offset + (size_t)m * N + n] = partial_sums[0];
    }
}

//Tiled Matrix Matrix Multiplication
//------------------------------------------------------

inline void gemm_tile(
    __global float* Y, __global const float* X, __global const float* W,
    uint M, uint N, uint K, uint m,
    __local float X_tile[][TILE], __local float W_tile[][TILE]
) {
    unsigned int tx = get_local_id(0);
    unsigned int ty = get_local_id(1);

    unsigned int n = get_global_id(0);
    unsigned int weight_row = get_group_id(0) * TILE + ty;

    float sum = 0.0f;

    unsigned int num_tiles = (K + TILE - 1) / TILE;

    for (unsigned int t = 0; t < num_tiles; t++) {
        unsigned int k = t * TILE + tx;

        //Load input tile
        if (m < M && k < K) {
            X_tile[ty][tx] = X[(size_t)m * K + k];
        } else {
            X_tile[ty][tx] = 0.0f;
        }

        //Load weight tile
        if (weight_row < N && k < K) {
            W_tile[ty][tx] = W[(size_t)weight_row * K + k];
        } else {
            W_tile[ty][tx] = 0.0f;
        }

        barrier(CLK_LOCAL_MEM_FENCE);

        //Calculate partial matrix product
        for (unsigned int j = 0; j < TILE; j++) {
            sum += X_tile[ty][j] * W_tile[tx][j];
        }

        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (m < M && n < N) {
        Y[(size_t)m * N + n] = sum;
    }
}

__kernel void gemm(
    __global float* Y, __global const float* X,
    __global const float* W,
    const unsigned int M, const unsigned int N, const unsigned int K,
    const unsigned long X_offset, const unsigned long W_offset,
    const unsigned long Y_offset
) {
    __local float X_tile[TILE][TILE];
    __local float W_tile[TILE][TILE];

    gemm_tile(Y + Y_offset, X + X_offset, W + W_offset, M, N, K, get_global_id(1), X_tile, W_tile);
}

//Each local row computes one output feature
inline void gemv_row(
    __global float* Y, __global const float* X, __global const float* W,
    uint N, uint K, __local float partial[TILE][TILE]
) {
    uint tx = get_local_id(0);
    uint ty = get_local_id(1);
    uint n = get_group_id(0) * TILE + ty;
    float sum = 0.0f;

    if (n < N) {
        for (uint k = tx; k < K; k += TILE) {
            sum += X[k] * W[(size_t)n * K + k];
        }
    }
    partial[ty][tx] = sum;

    //Keep the extra term for odd reduction sizes
    for (uint active = TILE; active > 1; active = (active + 1) / 2) {
        barrier(CLK_LOCAL_MEM_FENCE);
        if (tx < active / 2) {
            partial[ty][tx] += partial[ty][tx + (active + 1) / 2];
        }
    }

    if (tx == 0 && n < N) {
        Y[n] = partial[ty][0];
    }
}

//One launch for all experts
inline void expert_tile(
    __global float* Y, __global const float* X, __global const float* W,
    __global const uint* offsets, __global const uint* tile_offsets,
    uint E, uint N, uint K, uint threshold,
    __local float X_tile[][TILE], __local float W_tile[][TILE]
) {
    //The whole work-group owns one expert tile
    uint tile = get_group_id(1);
    if (tile >= tile_offsets[E]) {
        return;
    }

    uint e = 0;
    while (tile >= tile_offsets[e + 1]) {
        e++;
    }

    size_t start = offsets[e];
    uint M = offsets[e + 1] - start;
    uint index = tile - tile_offsets[e];
    W += (size_t)e * N * K;

    //All threads in the group take the same path
    if (M < threshold) {
        size_t row = start + index;
        gemv_row(Y + row * N, X + row * K, W, N, K, X_tile);
    } else {
        uint m = index * TILE + get_local_id(1);
        gemm_tile(Y + start * N, X + start * K, W, M, N, K, m, X_tile, W_tile);
    }
}

__kernel void grouped_gemm(
    __global float* Y, __global const float* X, __global const float* W,
    __global const uint* offsets, __global const uint* tile_offsets,
    const uint E, const uint N, const uint K
) {
    __local float X_tile[TILE][TILE];
    __local float W_tile[TILE][TILE];

    expert_tile(Y, X, W, offsets, tile_offsets, E, N, K, 0, X_tile, W_tile);
}

__kernel void grouped_hybrid(
    __global float* Y, __global const float* X, __global const float* W,
    __global const uint* offsets, __global const uint* tile_offsets,
    const uint E, const uint N, const uint K, const uint threshold
) {
    __local float X_tile[TILE][TILE];
    __local float W_tile[TILE][TILE];

    expert_tile(Y, X, W, offsets, tile_offsets, E, N, K, threshold, X_tile, W_tile);
}
