# MoE Kernel Optimization

This project benchmarks one mixture-of-experts layer in OpenCL. It uses synthetic top-1 routing with eight experts and FP32 projections from 768 to 3072 features and back. No model download or training is needed.

The hybrid method runs matrix-vector multiplication for experts with 1–7 tokens and tiled matrix multiplication for experts with 8 or more. Empty experts are skipped. On the RTX 3060, the 64-token skewed workload showed a 35.2% reduction in summed kernel time and a 6.4% reduction in resident wall time. The [report](docs/report.pdf) covers the other workloads and all 48 numerical comparisons.

## Setup

Run from the repository root with Python 3.10+ and an NVIDIA GPU with an OpenCL driver. See the [measured environment](environment.md).

```sh
python -m venv .venv
```

Activate with `./.venv/Scripts/Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on Linux.

```sh
python -m pip install -r requirements.txt
python -m scripts.check_environment
python -m pytest tests -q
```

## Run the benchmarks

The scripts can overwrite the [recorded results](results/raw) and [plots](results/plots). Use a clean checkout for new runs.

```sh
python -m benchmarks.benchmark_accuracy
python -m benchmarks.benchmark_moe
```

To measure host overhead, run `python -m benchmarks.benchmark_moe --compare-cache`. This keeps hybrid dispatch fixed and compares the original path, cached kernels, a reusable host offsets array, and both changes together. The uncached runs can trigger PyOpenCL's repeated kernel retrieval warning. The offsets still move to the CPU on every pass.

Compare `wall_ms` and `total_kernel_ms` in `results/raw/moe_cache.csv`. The plots use the `moe_cache_` prefix. Each host thread should use its own setup and buffers because kernel arguments and offsets change between calls.

### Grouped expert execution

`grouped_gemm` computes row tile offsets alongside token offsets on the GPU. Each work-group finds its expert from the tile offsets and uses the same tiled multiply as the per-expert GEMM. This removes the blocking offset read. With eight active experts, the two projections and ReLU take three launches instead of seventeen.

```sh
python -m benchmarks.benchmark_accuracy --grouped
python -m benchmarks.benchmark_moe --compare-grouped
```

The first command checks the grouped outputs against FP64 in `results/raw/accuracy_grouped.csv`. The second writes `results/raw/moe_grouped.csv` and plots with the `moe_grouped_` prefix. Compare `gemm` with `grouped_gemm` to measure the scheduling change. Compare with `hybrid` to see whether that change helps on small experts.

- `expert_launches` counts the projections and ReLU only.
- `submit_ms` measures host time through the last enqueue, including any blocking offset read. It overlaps GPU work.
- `gaps_ms` sums gaps between consecutive commands on this queue. It does not measure device-wide idle time.
- `prefix_ms` includes tile metadata construction for grouped GEMM.
- `used_row_tiles` and `launched_row_tiles` count row tiles per projection for fixed GEMM methods. Excess grouped tiles exit early.

### Grouped hybrid execution

`grouped_hybrid` keeps both projections and ReLU on the GPU in three launches. The prefix kernel assigns one row per work-group for experts with 1–7 tokens and one row tile per group for larger experts. Empty experts get no tiles. Each group computes a block of output features.

The small path uses one local row per dot product, so the original eight-token crossover needs to be remeasured for this layout. The grid reserves room for small experts. Check `used_row_tiles` against `launched_row_tiles` to see how much of that grid exits early.

```sh
python -m benchmarks.benchmark_accuracy --grouped-hybrid
python -m benchmarks.benchmark_moe --compare-hybrid
```

Results go to `results/raw/accuracy_grouped_hybrid.csv` and `results/raw/moe_grouped_hybrid.csv`. The plots use the `moe_grouped_hybrid_` prefix. Compare resident wall time with `grouped_gemm` and the cached `hybrid`, `gemm` and `gemv` paths on the same inputs.

### Individual studies

```sh
python -m benchmarks.device_info
python -m benchmarks.benchmark_cpu
python -m benchmarks.benchmark_grouping
python -m benchmarks.benchmark_matmul
python -m benchmarks.matmul_analysis
python -m benchmarks.benchmark_gemv
python -m benchmarks.benchmark_tiles
python -m benchmarks.plot_tiles
```

For profiling, run `python -m benchmarks.profile_moe`. The [profiling directory](results/nsight) contains OpenCL event logs and summaries. The raw system-wide trace is omitted.

The full pipeline uses `kernels/grouping.cl`, `kernels/matmul.cl` and `kernels/operations.cl`. The original standalone kernels remain available through `python -m scripts.microbenchmark`.

## Report

Run `pdflatex main.tex` twice from [docs/source](docs/source) with IEEEtran installed. The source uses the plots in this repository.

The grouping kernels build on E4750 Homework 4. AI tools assisted with implementation, testing, debugging and editing. The accuracy benchmark was reconstructed from the course project conversation when consolidating the files.
