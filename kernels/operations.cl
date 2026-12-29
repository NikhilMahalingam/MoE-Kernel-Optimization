//Date 12/15/2026
//Kernels are written by Nikhil Mahalingam

__kernel void relu(
    __global float* H,
    const unsigned long N
) {
    size_t i = get_global_id(0);

    if (i < N) {
        H[i] = fmax(H[i], 0.0f);
    }
}

//Output Combination
//------------------------------------------------------

__kernel void combine_outputs(
    __global float* Y, __global const float* Ys,
    __global const int* inv_idx,
    __global const float* router_weights,
    const unsigned int T, const unsigned int D,
    const unsigned int top_k
) {
    unsigned int d = get_global_id(0);
    unsigned int t = get_global_id(1);

    if (t < T && d < D) {
        float sum = 0.0f;

        for (unsigned int k = 0; k < top_k; k++) {
            unsigned int a = t * top_k + k;

            int slot = inv_idx[a];

            //Skip dropped assignments
            if (slot >= 0) {
                sum += router_weights[a] * Ys[(size_t)slot * D + d];
            }
        }

        Y[(size_t)t * D + d] = sum;
    }
}

//Skip unused rows when tokens are dropped
__kernel void grouped_relu(
    __global float* H, __global const uint* offsets,
    const uint E, const uint F
) {
    size_t i = get_global_id(0);
    if (i < (size_t)offsets[E] * F) {
        H[i] = fmax(H[i], 0.0f);
    }
}
