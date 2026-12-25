"""Run from the project root with python -m benchmarks.profile_moe."""
import csv
from pathlib import Path

import numpy as np
import nvtx
import pyopencl as cl

from moe_opencl.opencl_setup import setup_opencl
from moe_opencl.gpu import allocate_grouping_buffers, allocate_expert_buffers, moe_resident

D, F, E = 768, 3072, 8
METHODS = ["naive", "gemv", "gemm", "hybrid"]
SIZES = [1, 8, 32, 64, 128, 256, 512]
REPEATS = 20
OUT = Path(__file__).resolve().parents[1] / "results" / "nsight"


def workloads(rng):
    # Advance the RNG in the same order as benchmark_moe.py, including method shuffles.
    for distribution in ["balanced", "skewed"]:
        for T in SIZES:
            X = rng.normal(size=(T, D)).astype(np.float32)
            weights = rng.uniform(0.1, 1.0, size=T).astype(np.float32)
            if distribution == "balanced":
                ids = np.arange(T, dtype=np.int32) % E
            else:
                ids = rng.integers(1, E, size=T, dtype=np.int32)
                ids[:max(1, int(T * 0.8))] = 0
            rng.shuffle(ids)
            orders = [rng.permutation(METHODS) for _ in range(REPEATS)]
            if T == 64:
                yield distribution, X, ids, weights, orders


def event_rows(events):
    previous, end = "", None
    for name, event in sorted(events.items(), key=lambda pair: pair[1].profile.start):
        start = event.profile.start
        gap = "" if end is None else (start - end) / 1000
        end = event.profile.end
        yield previous, name, (end - start) / 1000, gap
        previous = name


def main():
    context, queue, program = setup_opencl()
    rng = np.random.default_rng(42)

    def upload(array):
        return cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=array)

    W1 = rng.normal(size=(E, F, D)).astype(np.float32) / np.float32(np.sqrt(D))
    W2 = rng.normal(size=(E, D, F)).astype(np.float32) / np.float32(np.sqrt(F))
    W1_gpu, W2_gpu = upload(W1), upload(W2)
    rows = []

    for distribution, X, ids, weights, orders in workloads(rng):
        T = len(ids)
        print(distribution, np.bincount(ids, minlength=E))
        grouping = allocate_grouping_buffers(context, T, D, E)
        experts = allocate_expert_buffers(context, T, T, D, F)
        args = (queue, program, upload(X), W1_gpu, W2_gpu, upload(ids), upload(weights), grouping, experts, T, D, F, E)
        queue.finish()

        for method in METHODS:
            for _ in range(5):
                moe_resident(*args, 1, method, True)
                queue.finish()

        for trial, order in enumerate(orders, 1):
            for method in order:
                method = str(method)
                label = f"{distribution} T=64 {method} run={trial:02d}"
                with nvtx.annotate(label, color="green" if method == "hybrid" else "blue"):
                    with nvtx.annotate("Submit MoE including blocking offset read", color="orange"):
                        events = moe_resident(*args, 1, method, True)
                    with nvtx.annotate("Wait for queue", color="purple"):
                        queue.finish()
                for row in event_rows(events):
                    rows.append((distribution, T, method, trial, *row))

    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "opencl_gaps.csv"
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["distribution", "tokens", "method", "run", "previous", "command", "duration_us", "gap_before_us"])
        writer.writerows(rows)
    print(path)


if __name__ == "__main__":
    main()
