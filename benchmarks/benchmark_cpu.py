import csv
import time
import numpy as np
import matplotlib.pyplot as plt

from numba import njit
from pathlib import Path

SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256]

REPEATS = 5

RAW = Path("results/raw")
PLOTS = Path("results/plots")

#numba to avoid benchmarking Python interpreter overhead.
@njit
def matmul_cpu(X, W, Y):
    M = X.shape[0]
    N = W.shape[0]
    K = X.shape[1]

    for i in range(M):
        for j in range(N):
            total = np.float32(0)

            for k in range(K):
                total += X[i, k] * W[j, k]

            Y[i, j] = total


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    with open(RAW / "cpu_matmul.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["layer", "M", "N", "K", "time_ms", "gflops"])

        for layer, N, K in [(1, 3072, 768), (2, 768, 3072)]:
            W = rng.normal(size=(N, K)).astype(np.float32)
            times = []

            for M in SIZES:
                X = rng.normal(size=(M, K)).astype(np.float32)
                Y = np.empty((M, N), dtype=np.float32)

                # Compile before timing
                matmul_cpu(X, W, Y)

                samples = []

                for _ in range(REPEATS):
                    start = time.perf_counter()

                    matmul_cpu(X, W, Y)

                    end = time.perf_counter()

                    samples.append((end - start) * 1000)

                ms = np.median(samples)
                gflops = 2 * M * N * K / (ms * 1e6)

                times.append(ms)

                writer.writerow([layer, M, N, K, ms, gflops])

                print(f"Layer={layer}, M={M}, Time={ms:.4f} ms")

            plt.plot(SIZES, times, marker="o", label=f"Layer {layer}")

    plt.xlabel("Tokens per expert")
    plt.ylabel("Execution time (ms)")
    plt.title("Serial CPU Matrix Multiplication")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / "cpu_matmul.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
