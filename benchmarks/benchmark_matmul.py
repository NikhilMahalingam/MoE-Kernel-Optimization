import csv
from pathlib import Path
import numpy as np
import pyopencl as cl
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from moe_opencl.opencl_setup import setup_opencl, elapsed_ms
from moe_opencl.gpu import matmul_resident

'''
        Date 12/16/2026
        Written by Nikhil Mahalingam
        The code has used inspiration from homework 4 E4750 and some AI assistance for debugging
'''

WARMUP = 5
REPEATS = 20
SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]
METHODS = ['naive', 'gemv', 'gemm']
ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / 'results' / 'raw'
PLOTS = ROOT / 'results' / 'plots'


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)
    context, queue, program = setup_opencl()
    mf = cl.mem_flags
    rng = np.random.default_rng(42)

    with (RAW / 'matmul.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['layer', 'M', 'N', 'K', 'method', 'kernel_ms', 'gflops'])

        for layer, N, K in [(1, 3072, 768), (2, 768, 3072)]:
            W = rng.normal(size=(N, K)).astype(np.float32) / np.float32(np.sqrt(K))
            W_device = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=W)
            times = {method: [] for method in METHODS}
            flops = {method: [] for method in METHODS}

            for M in SIZES:
                X = rng.normal(size=(M, K)).astype(np.float32)
                X_device = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=X)
                Y_device = cl.Buffer(context, mf.READ_WRITE, M * N * 4)
                Y = np.empty((M, N), dtype=np.float32)
                expected = X @ W.T

                for method in METHODS:
                    for _ in range(WARMUP):
                        matmul_resident(queue, program, Y_device, X_device, W_device, M, N, K, method).wait()
                    matmul_resident(queue, program, Y_device, X_device, W_device, M, N, K, method).wait()
                    cl.enqueue_copy(queue, Y, Y_device).wait()
                    np.testing.assert_allclose(Y, expected, rtol=1e-4, atol=1e-4)

                    samples = []
                    for _ in range(REPEATS):
                        event = matmul_resident(queue, program, Y_device, X_device, W_device, M, N, K, method)
                        samples.append(elapsed_ms(event))

                    ms = float(np.median(samples))
                    gflops = 2 * M * N * K / (ms * 1e6)
                    times[method].append(ms)
                    flops[method].append(gflops)
                    writer.writerow([layer, M, N, K, method, ms, gflops])
                    f.flush()
                    print(f'Layer {layer}, M={M}, {method}: {ms} ms')

            for data, metric, ylabel in [(times, 'time', 'Kernel time (ms)'), (flops, 'gflops', 'Useful GFLOPS')]:
                plt.figure()
                for method in METHODS:
                    plt.plot(SIZES, data[method], marker='o', label=method)
                plt.xscale('log', base=2)
                plt.xlabel('Tokens per expert')
                plt.ylabel(ylabel)
                plt.title(f'Expert layer {layer}')
                plt.legend()
                plt.tight_layout()
                plt.savefig(PLOTS / f'matmul_layer{layer}_{metric}.png', dpi=150)
                plt.close()


if __name__ == '__main__':
    main()
