"""Compare OpenCL methods with an FP64 reference."""
import argparse
import csv
from pathlib import Path

import numpy as np

D, F, E = 768, 3072, 8
METHODS = ["naive", "gemv", "gemm", "hybrid"]
SIZES = [8, 64, 256, 512]
RAW = Path("results/raw")


def cpu_reference(X, W1, W2, ids, router_weights):
    X = X.astype(np.float64)
    Y = np.zeros_like(X)
    for e in range(len(W1)):
        indices = np.where(ids == e)[0]
        if len(indices) == 0:
            continue
        H = X[indices] @ W1[e].astype(np.float64).T
        H = np.maximum(H, 0)
        Y[indices] = H @ W2[e].astype(np.float64).T
    return Y * router_weights[:, None]


def main(grouped=False, hybrid=False):
    from moe_opencl.opencl_setup import setup_opencl
    from moe_opencl.gpu import moe_grouped_gpu

    RAW.mkdir(parents=True, exist_ok=True)
    context, queue, program = setup_opencl()
    rng = np.random.default_rng(42)
    W1 = rng.normal(size=(E, F, D)).astype(np.float32)
    W2 = rng.normal(size=(E, D, F)).astype(np.float32)
    W1 /= np.float32(np.sqrt(D))
    W2 /= np.float32(np.sqrt(F))

    methods = ["grouped_gemm"] if grouped else METHODS
    output = "accuracy_grouped.csv" if grouped else "accuracy.csv"
    if hybrid:
        methods = ["grouped_hybrid"]
        output = "accuracy_grouped_hybrid.csv"

    with (RAW / output).open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["distribution", "tokens", "method", "max_error", "mae", "rmse", "allclose"])
        for distribution in ["balanced", "skewed", "single"]:
            for T in SIZES:
                X = rng.normal(size=(T, D)).astype(np.float32)
                weights = rng.uniform(0.1, 1.0, size=T).astype(np.float32)
                if distribution == "balanced":
                    ids = np.arange(T, dtype=np.int32) % E
                elif distribution == "skewed":
                    ids = rng.integers(1, E, size=T, dtype=np.int32)
                    ids[:int(T * 0.8)] = 0
                else:
                    ids = np.zeros(T, dtype=np.int32)
                rng.shuffle(ids)
                expected = cpu_reference(X, W1, W2, ids, weights)
                for method in methods:
                    Y, _ = moe_grouped_gpu(context, queue, program, X, W1, W2, ids, weights, 1, method)
                    error = Y - expected
                    max_error = np.max(np.abs(error))
                    mae = np.mean(np.abs(error))
                    rmse = np.sqrt(np.mean(error ** 2))
                    passed = np.allclose(Y, expected, rtol=1e-4, atol=1e-4)
                    writer.writerow([distribution, T, method, max_error, mae, rmse, passed])
                    print(distribution, T, method, max_error, passed)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--grouped-hybrid", action="store_true", help="Check grouped hybrid against the FP64 reference")
    group.add_argument("--grouped", action="store_true", help="Check grouped GEMM against the FP64 reference")
    args = parser.parse_args()
    main(args.grouped, args.grouped_hybrid)
