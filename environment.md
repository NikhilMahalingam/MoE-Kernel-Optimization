# Recorded benchmark environment

The final measurements used Windows 11, an NVIDIA GeForce RTX 3060 with 12 GB of memory and driver 621.47. The NVIDIA CUDA platform reported OpenCL 3.0 and OpenCL C 1.2.

The recorded Python environment used Python 3.14.4, NumPy 2.5.5, PyOpenCL 2026.1.5 and Numba 0.68.1. The installation requirements allow other versions.

The [device log](results/raw/device_info.txt) includes memory usage and work-group limits for each kernel configuration. The device reported a maximum work-group size of 1024, while the tested matrix kernels reported 256. The final square tile sweep used edges of 4, 6, 8, 10, 12 and 16.
