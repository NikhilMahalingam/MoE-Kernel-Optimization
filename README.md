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

## Pretrained routing and workload benchmarks

Start with the included Switch-Base-8 routing decisions. No model download is needed for these commands.

```sh
python -m benchmarks.benchmark_replay routes --limit 6 --output results/raw/preview.csv
python -m benchmarks.benchmark_replay routes
python -m benchmarks.benchmark_replay routes --traces results/traces/capacity --output results/raw/capacity.csv
python -m benchmarks.benchmark_replay coverage
python -m benchmarks.benchmark_replay tuning
```

The default device is an NVIDIA GPU. Use `--device` with part of an OpenCL device name to select another device. Use `--limit` for a shorter run. Each suite creates a new CSV in `results/raw`. Choose a different `--output` to repeat a run.

| Suite | Inputs |
| --- | --- |
| routes | Recorded expert IDs and probabilities with synthetic FP32 activations and expert weights |
| traces | Captured inputs, routing decisions, trained weights and sparse layer outputs |
| coverage | 73 synthetic workloads covering 1–4096 tokens, 8/16/32 experts, 1/2/4/8 active experts and four levels of skew |
| tuning | 11 synthetic workloads, tile edges 8/12/16 and thresholds 2 through 16 for both hybrid methods |

Coverage varies one or more factors per workload. It does not run the full Cartesian product. Synthetic workloads are uncapped. Use tuning to select settings, then evaluate on the recorded routes with fixed settings such as `--tiles 12 --thresholds 8`.

### CLBlast baseline

Install the native CLBlast shared library. Add `--clblast` to any replay command to include per-expert FP32 SGEMM. If the library is outside the system search path, set its full path first. For example, in PowerShell you can run the following.

```powershell
$env:CLBLAST_LIBRARY = 'C:\path\to\clblast.dll'
python -m benchmarks.benchmark_replay routes --clblast --output results/raw/routes_clblast.csv
```

CLBlast uses the same grouping, offset read, ReLU, and combination as the per-expert OpenCL kernels. It can run several internal kernels for one call. Compare resident wall times and queue spans across implementations.

### Capture full traces

Run the following from the repo root with PyTorch installed for your device. The optional dependencies pin the Transformers router interface. The capture script downloads a fixed revision of `google/switch-base-8`. Supply a UTF-8 text file with enough tokens for the requested windows.

```sh
python -m pip install -e ".[traces]"
python -m scripts.capture_traces --text corpus.txt
python -m benchmarks.benchmark_replay traces --clblast
```

Capture uses contiguous windows without padding, encoder and decoder blocks 1 and 11, and two greedy cached decoder steps of fixed length. The hook reads the post-capacity mask. Dropped assignments have ID -1. Each selected layer saves weights once. Inputs and model outputs stay under `data/switch` by default. Use a fresh `--output` directory for another capture and pass it to replay with `--traces`.

The [included records](results/traces) come from [Alice's Adventures in Wonderland](https://www.gutenberg.org/cache/epub/11/pg11.txt) using the entire downloaded UTF-8 file, including its header. The two sets overlap. They are one text source and should not be treated as independent documents. Each manifest row identifies a layer invocation. Step -1 marks the encoder. The metadata includes file hashes and model details.

```sh
python -m scripts.capture_traces --text pg11.txt --samples 104 --batches 4 8 --lengths 32 128 --output data/alice
python -m scripts.capture_traces --text pg11.txt --samples 2 --batches 1 2 --lengths 32 512 --output data/capacity
```

### Reading the CSV

Each run checks outputs before five warmups and 20 timed passes in shuffled order. Input transfers, model inference and compilation are excluded. `wall_ms` includes submission and queue completion. `pipeline_ms` spans the first device command through output combination. `speedup_vs_best_fixed` divides the fastest enabled fixed median (GEMV, GEMM, grouped GEMM or CLBlast) by the method median for that workload and tile. Values above one beat that baseline.

The CSV records maximum absolute error and elementwise agreement at `rtol=atol=1e-4`. Some pretrained activations have very large magnitudes. Replay stops if any token's L2 error divided by `max(1, reference L2 norm)` exceeds 1e-4, or if any dropped output is nonzero. An elementwise failure stays visible even when the row check passes.

## Report

Run `pdflatex main.tex` twice from [docs/source](docs/source) with IEEEtran installed. The source uses the plots in this repository.

The grouping kernels build on E4750 Homework 4. AI tools assisted with implementation, testing, debugging and editing. The accuracy benchmark was reconstructed from the course project conversation when consolidating the files.
