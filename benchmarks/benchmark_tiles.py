import csv
import numpy as np
import pyopencl as cl
import matplotlib.pyplot as plt

from pathlib import Path
from moe_opencl.opencl_setup import setup_opencl, elapsed_ms
from moe_opencl.gpu import matmul_resident

TILES = [4, 6, 8, 10, 12, 16]
SIZES = sorted({b + i for b in TILES for i in (-1, 0, 1)} | {31, 32, 33, 64, 128, 256})

WARMUP = 5
REPEATS = 20

RAW = Path("results/raw")
PLOTS = Path("results/plots")


def main():
    RAW.mkdir(parents=True, exist_ok=True)
    PLOTS.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(42)

    N = 3072
    K = 768

    W = rng.normal(size=(N, K)).astype(np.float32)
    X = rng.normal(size=(max(SIZES), K)).astype(np.float32)

    with open(RAW / "tiles.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["tile", "threads", "local_bytes", "private_bytes", "max_wg", "M", "time_ms", "gflops"])

        for tile in TILES:
            context, queue, program = setup_opencl(tile=tile)
            mf = cl.mem_flags

            # Get kernel memory information
            kernel = cl.Kernel(program, "gemm")
            info = cl.kernel_work_group_info

            local_mem = kernel.get_work_group_info(info.LOCAL_MEM_SIZE, queue.device)
            private_mem = kernel.get_work_group_info(info.PRIVATE_MEM_SIZE, queue.device)
            max_wg = kernel.get_work_group_info(info.WORK_GROUP_SIZE, queue.device)

            if tile * tile > max_wg or tile > min(queue.device.max_work_item_sizes[:2]) or local_mem > queue.device.local_mem_size:
                print(f"Skipping unsupported tile {tile}")
                continue

            print(f"Tile: {tile}x{tile}")
            print("Local memory:", local_mem)
            print("Private memory:", private_mem)
            print("Maximum work-group size:", max_wg)

            W_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=W)

            times = []

            for M in SIZES:
                X_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=X[:M])
                Y_gpu = cl.Buffer(context, mf.READ_WRITE, M * N * 4)

                for _ in range(WARMUP):
                    matmul_resident(queue, program, Y_gpu, X_gpu, W_gpu, M, N, K, "gemm", tile=tile).wait()

                samples = []

                for _ in range(REPEATS):
                    event = matmul_resident(queue, program, Y_gpu, X_gpu, W_gpu, M, N, K, "gemm", tile=tile)
                    event.wait()
                    samples.append(elapsed_ms(event))

                ms = np.median(samples)
                gflops = 2 * M * N * K / (ms * 1e6)

                threads = tile * tile
                local_bytes = local_mem

                times.append(ms)

                writer.writerow([tile, threads, local_bytes, private_mem, max_wg, M, ms, gflops])

                print(f"Tile={tile}, M={M}, Time={ms:.4f} ms")

            plt.plot(SIZES, times, marker="o", label=f"{tile}x{tile}")

    plt.xlabel("Tokens per expert")
    plt.ylabel("Kernel time (ms)")
    plt.title("GEMM Tile Size Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / "tile_comparison.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
