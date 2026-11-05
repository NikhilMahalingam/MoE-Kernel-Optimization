# MoE Kernel Optimization

Workload-aware OpenCL kernels for Mixture-of-Experts inference.

The project begins with small FP32 matrix multiplication kernels for Switch-Base-8 expert dimensions. The first goal is correctness and reliable measurement. Token grouping, tuned tiling, and scheduling will follow after the reference kernels are validated.

## Setup

Use native Windows or Linux with an NVIDIA OpenCL driver. These steps assume Python 3.10+ and a virtual environment.

```bash
python -m venv .venv
# Activate .venv with your shell's activation command
python -m pip install -r requirements.txt
python -m scripts.check_environment
python -m pytest -q
python -m scripts.microbenchmark --ms 1 2 4 8 --repeats 30
```

The microbenchmark writes `results/raw/microbenchmark.csv`. Recorded GPU timings exclude buffer allocation and host/device transfers. `host_dispatch_ms` includes Python kernel submission and event waiting, but not input setup.

## Current layout

- `kernels/probes.cl`: vector-add environment probe
- `kernels/gemv.cl`: basic per-output FP32 reference kernel
- `kernels/gemm.cl`: basic 2D-grid FP32 reference kernel
- `moe_opencl/device.py`: NVIDIA device selection, profiling queue, and program build
- `moe_opencl/benchmark.py`: shared correctness and timing helpers
- `scripts/`: environment checks and reproducible microbenchmarks
- `tests/`: small reference-kernel correctness tests

Both GEMV and GEMM kernels currently use straightforward scalar dot products. The kernels differ in work-item mapping, **not** yet in algorithmic optimization. Do not interpret these results as a tuned GEMV-versus-GEMM comparison.

## Matrix convention

Inputs are `X[M,K]` and weights are `W[N,K]`, stored row-major in FP32.
Both kernels compute `Y[M,N] = X @ W.T`. This matches PyTorch's linear weight layout.

The target Switch expert shapes are `K=768, N=3072` and `K=3072, N=768`. The token count `M` varies.

## Measurement rules

- Verify numerical correctness against NumPy before reporting latency.
- Run warmups before collecting device profiling events.
- Keep inputs and weights resident on the GPU during timed repetitions.
- Compare kernels on identical arrays.
- Benchmark on the RTX 3060 before making performance claims.
- Add tuned local-memory tiling only after the reference implementation passes tests.

## Planned next stages

1. Confirm runtime and record driver/hardware details in `environment.md`.
2. Implement bandwidth and FP32 probes with checks against compiler optimization.
3. Implement and test a true GEMV-style kernel.
4. Implement and test tiled GEMM.
5. Sweep `M=1,2,4,8,16,32,64,128,256`, then decide whether workload-dependent execution is justified.
6. Only then integrate pretrained weights, routing traces, and token grouping.
