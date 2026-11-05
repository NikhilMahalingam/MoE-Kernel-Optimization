"""Compare minimal GEMV-style and GEMM correctness baselines."""

import argparse
import csv
from pathlib import Path

import numpy as np
import pyopencl as cl

from moe_opencl.benchmark import measure_kernel
from moe_opencl.device import build_kernel, create_runtime


def run_case(context, queue, program, kernel_name, x, w, repeats):
    m, k = x.shape
    n = w.shape[0]
    y = np.empty((m, n), dtype=np.float32)
    flags = cl.mem_flags
    xb = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=x)
    wb = cl.Buffer(context, flags.READ_ONLY | flags.COPY_HOST_PTR, hostbuf=w)
    yb = cl.Buffer(context, flags.WRITE_ONLY, y.nbytes)
    kernel = getattr(program, kernel_name)
    size = (m * n,) if kernel_name == "gemv_reference" else (n, m)
    args = (xb, wb, yb, np.int32(m), np.int32(k), np.int32(n))

    kernel(queue, size, None, *args).wait()
    cl.enqueue_copy(queue, y, yb).wait()
    ref = x @ w.T
    error = float(np.max(np.abs(y - ref)))
    np.testing.assert_allclose(y, ref, rtol=1e-4, atol=1e-4)
    result = measure_kernel(queue, kernel, size, args, repeats=repeats)
    return {"kernel": kernel_name, "m": m, "k": k, "n": n,
            "max_error": error, **result}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ms", type=int, nargs="+", default=[1, 2, 4, 8])
    parser.add_argument("--repeats", type=int, default=30)
    parser.add_argument("--output", type=Path, default=Path("results/raw/microbenchmark.csv"))
    args = parser.parse_args()
    if any(m < 1 for m in args.ms) or args.repeats < 1:
        parser.error("Token counts and repetitions must be positive.")
    context, queue, device = create_runtime()
    print("Device:", device.name)
    programs = {
        "gemv_reference": build_kernel(context, "gemv.cl"),
        "gemm_reference": build_kernel(context, "gemm.cl"),
    }
    rng = np.random.default_rng(0)
    rows = []
    for k, n in [(768, 3072), (3072, 768)]:
        for m in args.ms:
            x = rng.normal(size=(m, k)).astype(np.float32)
            w = rng.normal(size=(n, k)).astype(np.float32)
            for name, program in programs.items():
                row = run_case(context, queue, program, name, x, w, args.repeats)
                rows.append(row)
                print(name, (m, k, n), f"{row['kernel_ms']:.4f} ms")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
