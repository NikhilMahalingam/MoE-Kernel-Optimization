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
from moe_opencl.gpu import allocate_grouping_buffers, allocate_expert_buffers, moe_resident, moe_timings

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


def main(compare_cache=False):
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

    with open(RAW / f"{output}.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["distribution", "tokens", "method", "wall_ms"] + stages)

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

                        queue.finish()

                        wall_ms = (time.perf_counter() - start) * 1000

                        timings = moe_timings(events)

                        samples[method].append([wall_ms] + [timings[s] for s in stages])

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
    parser.add_argument("--compare-cache", action="store_true", help="Compare kernel and offset reuse with hybrid dispatch")
    args = parser.parse_args()
    main(args.compare_cache)
