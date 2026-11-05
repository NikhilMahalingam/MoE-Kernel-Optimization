"""Check OpenCL setup with a small vector addition."""

import numpy as np
import pyopencl as cl

from moe_opencl.device import build_kernel, create_runtime


def main():
    context, queue, device = create_runtime()
    print("Device:", device.name)
    print("Vendor:", device.vendor)
    print("Platform:", device.platform.name)
    print("OpenCL version:", device.version)
    print("Compute units:", device.max_compute_units)
    print("Max work-group size:", device.max_work_group_size)
    print("Local memory (bytes):", device.local_mem_size)
    print("Extensions:", device.extensions)

    a = np.arange(16, dtype=np.float32)
    b = np.ones_like(a)
    out = np.empty_like(a)
    flags = cl.mem_flags
    a_buf = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=a)
    b_buf = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=b)
    out_buf = cl.Buffer(context, flags.WRITE_ONLY, out.nbytes)
    program = build_kernel(context, "probes.cl")
    event = program.vector_add(queue, (a.size,), None, a_buf, b_buf, out_buf, np.int32(a.size))
    event.wait()
    cl.enqueue_copy(queue, out, out_buf).wait()
    np.testing.assert_allclose(out, a + b)
    print("Vector addition: PASS")
    print(f"Kernel time: {(event.profile.end - event.profile.start) / 1e6:.4f} ms")


if __name__ == "__main__":
    main()
