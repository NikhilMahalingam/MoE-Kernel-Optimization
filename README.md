# MoE Kernel Optimization

Correctness-first OpenCL kernels for workload-aware Mixture-of-Experts inference.

This repository starts with small, standalone kernels and benchmarks. Pretrained-model integration, token grouping, and scheduling will be added only after the basic kernels pass correctness tests.

The initial work focuses on:
- Checking the OpenCL environment on an NVIDIA RTX 3060.
- Measuring small device operations with profiling events.
- Comparing a simple FP32 matrix-vector-style implementation with NumPy.

See the implementation branch for setup and test instructions.
