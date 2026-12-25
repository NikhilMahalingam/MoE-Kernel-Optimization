import csv
import numpy as np
import pyopencl as cl
import matplotlib.pyplot as plt

from pathlib import Path
from moe_opencl.opencl_setup import setup_opencl, elapsed_ms
from moe_opencl.gpu import matmul_resident

GROUPS = [8, 16, 32, 64, 128, 256]
SIZES = [1, 2, 4, 8, 16, 32]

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

    with open(RAW / "gemv_groups.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["group_size", "local_bytes", "private_bytes", "max_wg", "M", "time_ms", "gflops"])

        for wg in GROUPS:
            context, queue, program = setup_opencl(gemv_wg=wg)
            mf = cl.mem_flags

            # Get kernel memory information
            kernel = cl.Kernel(program, "gemv")
            info = cl.kernel_work_group_info

            local_mem = kernel.get_work_group_info(info.LOCAL_MEM_SIZE, queue.device)
            private_mem = kernel.get_work_group_info(info.PRIVATE_MEM_SIZE, queue.device)
            max_wg = kernel.get_work_group_info(info.WORK_GROUP_SIZE, queue.device)

            if wg > max_wg:
                print(f"Skipping WG={wg}, exceeds maximum of {max_wg}")
                continue

            print(f"Work-group size: {wg}")
            print("Local memory:", local_mem)
            print("Private memory:", private_mem)
            print("Maximum work-group size:", max_wg)

            W_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=W)

            times = []

            for M in SIZES:
                X_gpu = cl.Buffer(context, mf.READ_ONLY | mf.COPY_HOST_PTR, hostbuf=X[:M])
                Y_gpu = cl.Buffer(context, mf.READ_WRITE, M * N * 4)

                # Warmup
                for _ in range(WARMUP):
                    matmul_resident(queue, program, Y_gpu, X_gpu, W_gpu, M, N, K, "gemv", gemv_wg=wg).wait()

                samples = []

                for _ in range(REPEATS):
                    event = matmul_resident(queue, program, Y_gpu, X_gpu, W_gpu, M, N, K, "gemv", gemv_wg=wg)
                    event.wait()
                    samples.append(elapsed_ms(event))

                ms = np.median(samples)
                gflops = 2 * M * N * K / (ms * 1e6)

                times.append(ms)

                writer.writerow([wg, local_mem, private_mem, max_wg, M, ms, gflops])

                print(f"WG={wg}, M={M}, Time={ms:.4f} ms")

            plt.plot(SIZES, times, marker="o", label=f"WG={wg}")

    plt.xlabel("Tokens per expert")
    plt.ylabel("Kernel time (ms)")
    plt.title("GEMV Work-Group Size Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(PLOTS / "gemv_groups.png", dpi=150)
    plt.close()


if __name__ == "__main__":
    main()
