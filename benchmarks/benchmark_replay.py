import argparse
import csv
import time
from pathlib import Path

import numpy as np
import pyopencl as cl

from benchmarks.workloads import routes, synthetic, traces
from moe_opencl.gpu import allocate_expert_buffers, allocate_grouping_buffers, moe_resident
from moe_opencl.opencl_setup import setup_opencl

METHODS = ["naive", "gemv", "gemm", "hybrid", "grouped_gemm", "grouped_hybrid"]
FIXED = ["gemv", "gemm", "grouped_gemm", "clblast"]
RAW = Path("results/raw")


def configurations(methods, thresholds):
    for method in methods:
        if method in ("hybrid", "grouped_hybrid"):
            for threshold in thresholds:
                yield method, threshold
        else:
            yield method, 0


def check_output(output, expected, ids):
    #Check each token separately so large activations cannot hide bad rows
    np.testing.assert_array_equal(output[ids < 0], 0)
    diff = output.astype(np.float64) - expected
    scale = np.maximum(1.0, np.linalg.norm(expected.astype(np.float64), axis=1))
    error = np.max(np.linalg.norm(diff, axis=1) / scale)
    if not np.isfinite(error) or error > 1e-4:
        raise ValueError(f"Maximum scaled row error: {error}")
    strict = np.allclose(output, expected, rtol=1e-4, atol=1e-4)
    return np.max(np.abs(diff)), error, strict


def benchmark(runtime, case, runs, warmup, repeats):
    context, queue, program = runtime
    name, X, W1, W2, ids, weights, expected = case
    E, F, D = W1.shape
    T = len(X)

    def upload(data):
        return cl.Buffer(context, cl.mem_flags.READ_ONLY | cl.mem_flags.COPY_HOST_PTR, hostbuf=data)

    grouping = allocate_grouping_buffers(context, T, D, E)
    experts = allocate_expert_buffers(context, T, T, D, F)
    args = (queue, program, upload(X), upload(W1), upload(W2), upload(ids), upload(weights), grouping, experts, T, D, F, E)
    output = np.empty_like(X)
    errors = {}
    samples = {run: [] for run in runs}

    #Check every configuration before timing
    for method, threshold in runs:
        cl.enqueue_fill_buffer(queue, experts["Y"], np.float32(np.nan), 0, output.nbytes)
        moe_resident(*args, method=method, threshold=threshold)
        cl.enqueue_copy(queue, output, experts["Y"]).wait()
        try:
            errors[method, threshold] = check_output(output, expected, ids)
        except (AssertionError, ValueError) as error:
            raise ValueError(f"{name}, {method}, threshold={threshold}") from error
        for _ in range(warmup):
            moe_resident(*args, method=method, threshold=threshold)
            queue.finish()

    rng = np.random.default_rng(123)
    order = list(runs)
    for _ in range(repeats):
        rng.shuffle(order)
        for method, threshold in order:
            start = time.perf_counter_ns()
            events = moe_resident(*args, method=method, threshold=threshold)
            queue.finish()
            wall = (time.perf_counter_ns() - start) / 1e6

            #CLBlast can enqueue more than one kernel per call
            first = next(iter(events.values()))
            span = (events["combine"].profile.end - first.profile.start) / 1e6
            samples[method, threshold].append((wall, span))

    medians = {run: np.median(values, axis=0) for run, values in samples.items()}
    best = min((values[0] for (method, _), values in medians.items() if method in FIXED), default=np.nan)
    counts = np.bincount(ids[ids >= 0], minlength=E)
    for run in runs:
        wall, span = medians[run]
        low, high = np.percentile(samples[run], [25, 75], axis=0)[:, 0]
        yield [name, T, E, np.count_nonzero(counts), T - counts.sum(), counts.max(), *run,
               wall, high - low, span, best / wall, *errors[run]]


def main(args):
    methods = args.methods or METHODS
    if args.clblast:
        from moe_opencl.clblast import load_sgemm
        load_sgemm()
        methods = methods + ["clblast"]

    tuning = args.suite == "tuning"
    tiles = args.tiles or ([8, 12, 16] if tuning else [16])
    thresholds = args.thresholds or (range(2, 17) if tuning else [8])
    runs = list(configurations(methods, thresholds))
    output = args.output or RAW / f"{args.suite}.csv"
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["device", "driver", "suite", "tile", "repeats", "case", "tokens", "experts", "active",
                         "dropped", "max_load", "method", "threshold", "wall_ms", "wall_iqr_ms", "pipeline_ms",
                         "speedup_vs_best_fixed", "max_abs_error", "max_scaled_row_error", "elementwise_allclose"])
        for tile in tiles:
            runtime = setup_opencl(tile=tile, device_name=args.device)
            device = runtime[1].device
            if args.suite == "traces":
                workloads = traces(args.traces or Path("data/switch"), args.limit)
            elif args.suite == "routes":
                workloads = routes(args.traces or Path("results/traces"), args.limit)
            else:
                workloads = synthetic(args.suite, args.limit)
            for case in workloads:
                for row in benchmark(runtime, case, runs, args.warmup, args.repeats):
                    writer.writerow([device.name, device.driver_version, args.suite, tile, args.repeats] + row)
                f.flush()
                print(f"Tile={tile}, {case[0]}")

    print(f"Saved {output}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("suite", choices=["routes", "traces", "coverage", "tuning"])
    parser.add_argument("--traces", type=Path)
    parser.add_argument("--methods", nargs="+", choices=METHODS)
    parser.add_argument("--clblast", action="store_true")
    parser.add_argument("--device", help="OpenCL device name substring")
    parser.add_argument("--tiles", nargs="+", type=int, choices=[8, 12, 16])
    parser.add_argument("--thresholds", nargs="+", type=int)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeats", type=int, default=20)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.repeats < 1 or args.warmup < 0 or (args.limit is not None and args.limit < 1):
        parser.error("Invalid benchmark counts")
    if args.thresholds and min(args.thresholds) < 1:
        parser.error("Thresholds must be positive")
    main(args)
