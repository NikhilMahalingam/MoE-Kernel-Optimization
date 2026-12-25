import csv
import time
from pathlib import Path
import numpy as np
import pyopencl as cl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from moe_opencl.opencl_setup import setup_opencl, elapsed_ms
from moe_opencl.gpu import group_tokens_gpu, gather_tokens_gpu, group_and_gather_gpu
from moe_opencl.gpu import allocate_grouping_buffers, group_tokens_resident, download_grouping_results
from moe_opencl.cpu import count_cpu, gather_tokens_cpu

'''
        Date 12/16/2026
        Written by Nikhil Mahalingam
        The code has used inspiration from homework 4 E4750 and some AI assistance for debugging
'''

WARMUP = 5
REPEATS = 20
SIZES = [128, 256, 1024, 4096, 16384]
D, E = 768, 8
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'results' / 'raw'
PLOTS = ROOT / 'results' / 'plots'


def run(context, queue, program, X, ids, X_device, ids_device, buffers, privatized, mode):
    T = len(ids)
    start = time.perf_counter()
    if mode == 'host':
        counts, offsets, sorted_idx, inv_idx, timings = group_tokens_gpu(context, queue, program, ids, E, privatized)
        Xs, gather_ms = gather_tokens_gpu(context, queue, program, X, sorted_idx, 1)
        wall_ms = (time.perf_counter() - start) * 1000
        return timings['total_kernel_ms'] + gather_ms, wall_ms

    if mode == 'roundtrip':
        output, events = group_and_gather_gpu(context, queue, program, X, ids, E, 1, privatized)
        download_grouping_results(queue, output, T, D, E)
    else:
        events = group_tokens_resident(queue, program, ids_device, X_device, buffers, T, D, E, 1, privatized)
        queue.finish()

    wall_ms = (time.perf_counter() - start) * 1000
    kernel_ms = sum(elapsed_ms(events[name]) for name in ['count', 'prefix', 'scatter', 'gather'])
    return kernel_ms, wall_ms


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    context, queue, program = setup_opencl()
    mf = cl.mem_flags
    rng = np.random.default_rng(42)
    modes = ['host', 'roundtrip', 'resident']

    with (RAW / 'grouping.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['distribution', 'tokens', 'method', 'mode', 'kernel_ms', 'wall_ms'])

        for distribution in ['balanced', 'single_expert']:
            results = {}
            for T in SIZES:
                X = rng.normal(size=(T, D)).astype(np.float32)
                ids = np.arange(T, dtype=np.int32) % E if distribution == 'balanced' else np.zeros(T, dtype=np.int32)
                rng.shuffle(ids)
                X_device = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=X)
                ids_device = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=ids)
                buffers = allocate_grouping_buffers(context, T, D, E)
                queue.finish()

                for privatized in [False, True]:
                    method = 'privatized' if privatized else 'naive'
                    group_tokens_resident(queue, program, ids_device, X_device, buffers, T, D, E, 1, privatized)
                    counts, offsets, sorted_idx, inv_idx, Xs = download_grouping_results(queue, buffers, T, D, E)
                    np.testing.assert_array_equal(counts, count_cpu(ids, E))
                    np.testing.assert_array_equal(Xs, gather_tokens_cpu(X, sorted_idx, 1))
                    np.testing.assert_array_equal(np.sort(sorted_idx), np.arange(T))
                    np.testing.assert_array_equal(ids[sorted_idx], np.repeat(np.arange(E), counts.astype(int)))

                    for mode in modes:
                        for _ in range(WARMUP):
                            run(context, queue, program, X, ids, X_device, ids_device, buffers, privatized, mode)
                        samples = []
                        for _ in range(REPEATS):
                            samples.append(run(context, queue, program, X, ids, X_device, ids_device, buffers, privatized, mode))
                        kernel_ms, wall_ms = np.median(samples, axis=0)
                        results.setdefault((method, mode), []).append((kernel_ms, wall_ms))
                        writer.writerow([distribution, T, method, mode, kernel_ms, wall_ms])
                        f.flush()
                        print(f'{distribution}, T={T}, {method}, {mode}: {wall_ms:.4f} ms')

            for index, metric in [(0, 'kernel'), (1, 'wall')]:
                plt.figure()
                for (method, mode), values in results.items():
                    if index == 0 and mode != 'resident':
                        continue
                    plt.plot(SIZES, np.array(values)[:, index], marker='o', label=f'{method} {mode}')
                plt.xscale('log', base=2)
                plt.xlabel('Tokens')
                plt.ylabel(f'{metric.capitalize()} time (ms)')
                plt.title(distribution.replace('_', ' ').title())
                plt.legend(fontsize=8)
                plt.tight_layout()
                plt.savefig(PLOTS / f'grouping_{distribution}_{metric}.png', dpi=150)
                plt.close()


if __name__ == '__main__':
    main()
