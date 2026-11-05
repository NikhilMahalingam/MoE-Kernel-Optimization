"""Shared timing and correctness helpers for kernel experiments."""

from statistics import median
from time import perf_counter

import numpy as np
import pyopencl as cl


def run_matmul(context, queue, program, kernel_name, x, w):
    """Run Y = X @ W.T, with row-major W shaped [N, K]."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    w = np.ascontiguousarray(w, dtype=np.float32)
    if x.ndim != 2 or w.ndim != 2 or x.shape[1] != w.shape[1]:
        raise ValueError("Expected X[M,K] and W[N,K] with matching K.")

    m, k = x.shape
    n = w.shape[0]
    output = np.empty((m, n), dtype=np.float32)
    flags = cl.mem_flags
    x_buf = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
    w_buf = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=w)
    y_buf = cl.Buffer(context, flags.WRITE_ONLY, output.nbytes)
    kernel = getattr(program, kernel_name)
    global_size = (m * n,) if kernel_name == "gemv_reference" else (n, m)

    event = kernel(queue, global_size, None, x_buf, w_buf, y_buf,
                   np.int32(m), np.int32(k), np.int32(n))
    event.wait()
    cl.enqueue_copy(queue, output, y_buf).wait()
    return output


def measure_kernel(queue, kernel, global_size, args, warmup=5, repeats=30):
    """Time already-allocated buffers without host-to-device transfers."""
    if warmup < 0 or repeats < 1:
        raise ValueError("Invalid warmup/repeats.")
    for _ in range(warmup):
        kernel(queue, global_size, None, *args).wait()

    device_ms = []
    host_ms = []
    for _ in range(repeats):
        start = perf_counter()
        event = kernel(queue, global_size, None, *args)
        event.wait()
        host_ms.append((perf_counter() - start) * 1000)
        device_ms.append((event.profile.end - event.profile.start) / 1e6)

    return {
        "kernel_ms": median(device_ms),
        "host_dispatch_ms": median(host_ms),
        "min_kernel_ms": min(device_ms),
        "repeats": repeats,
    }
