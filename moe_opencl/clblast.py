import ctypes as ct
import os
from ctypes.util import find_library
from functools import lru_cache

import pyopencl as cl


@lru_cache(maxsize=1)
def load_sgemm():
    path = os.getenv("CLBLAST_LIBRARY") or find_library("clblast")
    if not path:
        raise RuntimeError("Set CLBLAST_LIBRARY to the full path of the CLBlast shared library")

    sgemm = ct.CDLL(path).CLBlastSgemm
    size = ct.c_size_t
    ptr = ct.c_void_p
    sgemm.argtypes = [
        ct.c_int, ct.c_int, ct.c_int, size, size, size,
        ct.c_float, ptr, size, size, ptr, size, size,
        ct.c_float, ptr, size, size, ct.POINTER(ptr), ct.POINTER(ptr)
    ]
    sgemm.restype = ct.c_int
    return sgemm


def clblast_gemm(queue, Y, X, W, M, N, K, X_offset, W_offset, Y_offset):
    #Row major X @ W.T, offsets are in elements
    row_major, normal, transpose = 101, 111, 112
    command_queue = ct.c_void_p(queue.int_ptr)
    event = ct.c_void_p()
    sgemm = load_sgemm()
    status = sgemm(row_major, normal, transpose, M, N, K,
                   1.0, X.int_ptr, X_offset, K, W.int_ptr, W_offset, K,
                   0.0, Y.int_ptr, Y_offset, N, ct.byref(command_queue), ct.byref(event))
    if status != 0:
        raise RuntimeError(f"CLBlast SGEMM failed with status {status}")

    return cl.Event.from_int_ptr(event.value, retain=False)
