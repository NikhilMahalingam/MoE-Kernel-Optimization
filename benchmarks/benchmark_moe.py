import argparse
import csv
import time
from pathlib import Path
import numpy as np
import pyopencl as cl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from moe_opencl.opencl_setup import setup_opencl
from moe_opencl.gpu import allocate_grouping_buffers, allocate_expert_buffers, moe_resident, moe_timings, max_row_tiles, GEMV_THRESHOLD

'''
        Date 12/16/2026
        Written by Nikhil Mahalingam
        The code has used inspiration from homework 4 E4750 and some AI assistance for debugging
'''

WARMUP = 5
REPEATS = 20
SIZES = [1, 8, 32, 64, 128, 256, 512]
METHODS = ['naive', 'gemv', 'gemm', 'hybrid']
D, F, E = 768, 3072, 8
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'results' / 'raw'
PLOTS = ROOT / 'results' / 'plots'


def dispatch_stats(events, submit_ms, counts, tile, method):
    #Include every command on the in-order queue
    profiles = [event.profile for event in events.values()]
    gaps = sum(b.start - a.end for a, b in zip(profiles, profiles[1:])) / 1e6
    launches = sum(name.startswith(("layer1_", "layer2_", "relu")) for name in events)

    tiles = (counts + tile - 1) // tile
    used = int(tiles.sum())
    if method == "grouped_hybrid":
        used = int(np.where(counts < GEMV_THRESHOLD, counts, tiles).sum())
        launched = max_row_tiles(int(counts.sum()), len(counts), tile, GEMV_THRESHOLD)
    elif method == "grouped_gemm":
        launched = max_row_tiles(int(counts.sum()), len(counts), tile)
    elif method == "gemm":
        launched = used
    else:
        #Per-expert GEMV uses a different grid
        used = launched = np.nan

    return [submit_ms, gaps, launches, used, launched]


def main(compare_cache=False, compare_grouped=False, compare_hybrid=False):
    RAW.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    context, queue, program = setup_opencl()
    mf = cl.mem_flags

    methods = METHODS
    output = "moe"
    if compare_cache:
        #Same compiled program, fresh kernel lookups
        original = cl.Program.from_int_ptr(program.int_ptr)
        methods = ["original", "kernels", "offsets", "both"]
        output = "moe_cache"

    if compare_grouped:
        methods = METHODS + ["grouped_gemm"]
        output = "moe_grouped"

    if compare_hybrid:
        methods = ["gemv", "gemm", "hybrid", "grouped_gemm", "grouped_hybrid"]
        output = "moe_grouped_hybrid"

    profile_dispatch = compare_grouped or compare_hybrid
    rng = np.random.default_rng(42)

    W1 = rng.normal(size=(E, F, D)).astype(np.float32) / np.float32(np.sqrt(D))
    W2 = rng.normal(size=(E, D, F)).astype(np.float32) / np.float32(np.sqrt(F))

    W1_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=W1)
    W2_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=W2)

    stages = [
        "grouping_ms",
        "layer1_ms",
        "relu_ms",
        "layer2_ms",
        "combine_ms",
        "offset_copy_ms",
        "total_kernel_ms",
        "pipeline_ms"
    ]

    extra = []
    if profile_dispatch:
        extra = ["prefix_ms", "submit_ms", "gaps_ms", "expert_launches", "used_row_tiles", "launched_row_tiles"]

    with open(RAW / f"{output}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["distribution", "tokens", "method", "wall_ms"] + stages + extra)

        for distribution in ["balanced", "skewed", "mixed", "single"]:
            results = {method: [] for method in methods}

            for T in SIZES:
                X = rng.normal(size=(T, D)).astype(np.float32)
                router_weights = rng.uniform(0.1, 1.0, size=T).astype(np.float32)

                #Generate expert assignments
                if distribution == "balanced":
                    ids = np.arange(T, dtype=np.int32) % E

                elif distribution == "skewed":
                    ids = rng.integers(1, E, size=T, dtype=np.int32)
                    ids[:max(1, int(T * 0.8))] = 0

                elif distribution == "mixed":
                    counts = [1, 2, 3, 4, 6, 8, 16, 24]

                    if T >= 64:
                        counts[-1] += T - 64
                        ids = np.repeat(np.arange(E, dtype=np.int32), counts)
                    else:
                        ids = rng.integers(0, E, size=T, dtype=np.int32)

                else:
                    ids = np.zeros(T, dtype=np.int32)

                rng.shuffle(ids)
                counts = np.bincount(ids, minlength=E)

                X_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=X)
                ids_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ids)
                weights_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=router_weights)

                grouping = allocate_grouping_buffers(context, T, D, E)
                experts = allocate_expert_buffers(context, T, T, D, F)

                runs = {m: (program, grouping, m) for m in methods}
                if compare_cache:
                    #Share all device buffers across runs
                    fresh = grouping.copy()
                    del fresh["host_offsets"]
                    runs = {
                        "original": (original, fresh, "hybrid"),
                        "kernels": (program, fresh, "hybrid"),
                        "offsets": (original, grouping, "hybrid"),
                        "both": (program, grouping, "hybrid")
                    }

                queue.finish()

                samples = {method: [] for method in methods}

                #Warmup
                for method in methods:
                    kernels, buffers, mode = runs[method]
                    for _ in range(WARMUP):
                        moe_resident(queue, kernels, X_gpu, W1_gpu, W2_gpu, ids_gpu, weights_gpu, buffers, experts, T, D, F, E, 1, mode, True)
                        queue.finish()

                #Benchmark
                for _ in range(REPEATS):
                    for method in rng.permutation(methods):
                        kernels, buffers, mode = runs[method]
                        start = time.perf_counter()

                        events = moe_resident(queue, kernels, X_gpu, W1_gpu, W2_gpu, ids_gpu, weights_gpu, buffers, experts, T, D, F, E, 1, mode, True)

                        if profile_dispatch:
                            submit_ms = (time.perf_counter() - start) * 1000
                        queue.finish()

                        wall_ms = (time.perf_counter() - start) * 1000

                        timings = moe_timings(events)

                        sample = [wall_ms] + [timings[s] for s in stages]
                        if profile_dispatch:
                            sample.append(timings["prefix_ms"])
                            sample.extend(dispatch_stats(events, submit_ms, counts, program.tile_size, method))
                        samples[method].append(sample)

                #Save median timings
                for method in methods:
                    medians = np.median(samples[method], axis=0)

                    results[method].append(medians)

                    writer.writerow([distribution, T, method] + medians.tolist())

                    print(f"{distribution}, T={T}, {method}: {medians[0]:.4f} ms")

                f.flush()

            #Plot execution time
            plt.figure()

            for method in methods:
                times = np.array(results[method])[:, 0]
                plt.plot(SIZES, times, marker="o", label=method)

            plt.xscale("log", base=2)
            plt.xlabel("Total tokens")
            plt.ylabel("Resident wall time (ms)")
            plt.title(f"MoE: {distribution}")
            plt.legend()
            plt.tight_layout()
            plt.savefig(PLOTS / f"{output}_{distribution}_latency.png", dpi=150)
            plt.close()

            #Plot time breakdown at 512 tokens
            plt.figure()

            bottom = np.zeros(len(methods))

            for i, stage in enumerate(stages[:6]):
                values = np.array([results[m][-1][i + 1] for m in methods])

                plt.bar(methods, values, bottom=bottom, label=stage)

                bottom += values

            plt.ylabel("Median command time (ms)")
            plt.title(f"{distribution}, T={SIZES[-1]}")
            plt.legend(fontsize=8)
            plt.tight_layout()
            plt.savefig(PLOTS / f"{output}_{distribution}_breakdown.png", dpi=150)
            plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--compare-hybrid", action="store_true", help="Compare grouped hybrid with grouped GEMM and cached baselines")
    group.add_argument("--compare-grouped", action="store_true", help="Compare GPU grouped GEMM with cached per-expert launches")
    group.add_argument("--compare-cache", action="store_true", help="Compare kernel and offset reuse with hybrid dispatch")
    args = parser.parse_args()
    main(args.compare_cache, args.compare_grouped, args.compare_hybrid)
