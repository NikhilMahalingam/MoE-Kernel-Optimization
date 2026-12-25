import pytest


@pytest.fixture(scope="session")
def opencl():
    cl = pytest.importorskip("pyopencl")
    from moe_opencl.opencl_setup import setup_opencl

    try:
        return setup_opencl()
    except cl.LogicError as exc:
        if exc.code == cl.status_code.PLATFORM_NOT_FOUND_KHR:
            pytest.skip("No OpenCL platform installed")
        raise
    except RuntimeError as exc:
        if str(exc) == "NVIDIA GPU not found":
            pytest.skip(str(exc))
        raise
