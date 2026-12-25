import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "results" / "raw"
PLOTS = ROOT / "results" / "plots"

PLOTS.mkdir(parents=True, exist_ok=True)


with open(RAW / "matmul.csv", "r") as f:
    rows = list(csv.DictReader(f))


#Calculate arithmetic intensity and effective bandwidth
for row in rows:
    M = int(row["M"])
    N = int(row["N"])
    K = int(row["K"])

    kernel_ms = float(row["kernel_ms"])

    flops = 2 * M * N * K
    num_bytes = 4 * (M * K + N * K + M * N)

    row["arithmetic_intensity"] = flops / num_bytes
    row["effective_bandwidth"] = num_bytes / (kernel_ms * 1e6)


#Save results
with open(RAW / "matmul_analysis.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


#Plot arithmetic intensity
data = [r for r in rows if r["layer"] == "1" and r["method"] == "gemm"]
data.sort(key=lambda r: int(r["M"]))

plt.figure()

plt.plot(
    [int(r["M"]) for r in data],
    [r["arithmetic_intensity"] for r in data],
    marker="o"
)

plt.xlabel("Tokens per Expert")
plt.ylabel("Arithmetic Intensity (FLOPs/Byte)")
plt.title("Arithmetic Intensity vs. Expert Workload")
plt.xscale("log", base=2)
plt.grid(True)
plt.tight_layout()
plt.savefig(PLOTS / "arithmetic_intensity.png", dpi=200)
plt.close()


#Plot effective bandwidth
for layer in ["1", "2"]:
    plt.figure()

    for method in ["naive", "gemv", "gemm"]:
        data = [r for r in rows if r["layer"] == layer and r["method"] == method]
        data.sort(key=lambda r: int(r["M"]))

        plt.plot(
            [int(r["M"]) for r in data],
            [r["effective_bandwidth"] for r in data],
            marker="o",
            label=method
        )

    plt.xlabel("Tokens per Expert")
    plt.ylabel("Effective Bandwidth (GB/s)")
    plt.title(f"Effective Bandwidth - Layer {layer}")
    plt.xscale("log", base=2)
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(PLOTS / f"matmul_layer{layer}_bandwidth.png", dpi=200)
    plt.close()
