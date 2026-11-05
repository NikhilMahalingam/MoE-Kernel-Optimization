// One work-item per output element. Tiling comes later.
__kernel void gemm_reference(
    __global const float *x,
    __global const float *w,
    __global float *y,
    const int m,
    const int k,
    const int n
) {
    int col = get_global_id(0);
    int row = get_global_id(1);
    if (row >= m || col >= n) return;

    float value = 0.0f;
    for (int i = 0; i < k; i++) {
        value += x[row * k + i] * w[col * k + i];
    }
    y[row * n + col] = value;
}
