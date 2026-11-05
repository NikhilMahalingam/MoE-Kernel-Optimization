// One output element per work-item. Simple correctness baseline.
__kernel void gemv_reference(
    __global const float *x,
    __global const float *w,
    __global float *y,
    const int m,
    const int k,
    const int n
) {
    int output = get_global_id(0);
    if (output >= m * n) return;

    int row = output / n;
    int col = output % n;
    float value = 0.0f;
    for (int i = 0; i < k; i++) {
        value += x[row * k + i] * w[col * k + i];
    }
    y[output] = value;
}
