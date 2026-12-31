from pathlib import Path
import pyopencl as cl

'''
        Date 12/16/2026
        Written by Nikhil Mahalingam
'''

def cache_kernels(program):
    #Keep one handle per kernel for this program
    for name in program.kernel_names.split(";"):
        setattr(program, name, cl.Kernel(program, name))


def setup_opencl(tile=16, gemv_wg=128, device_name=None):
    platforms = cl.get_platforms()
    device = None

    #Default to NVIDIA unless a device is requested
    for platform in platforms:
        for dev in platform.get_devices():
            if device_name:
                if device_name.lower() in dev.name.lower():
                    device = dev
                    break
            elif "NVIDIA" in dev.vendor and dev.type & cl.device_type.GPU:
                device = dev
                break
        if device is not None:
            break

    if device is None:
        if device_name:
            raise RuntimeError(f"OpenCL device not found: {device_name}")
        raise RuntimeError("NVIDIA GPU not found")

    #Create context and command queue
    context = cl.Context([device])
    queue = cl.CommandQueue(context, properties=cl.command_queue_properties.PROFILING_ENABLE)

    #Load OpenCL kernels
    kernel_dir = Path(__file__).resolve().parent.parent / "kernels"
    kernel_files = ["grouping.cl", "matmul.cl", "operations.cl"]
    kernel_code = "\n".join((kernel_dir / filename).read_text() for filename in kernel_files)

    #Compile kernels
    options = [f"-DTILE={tile}", f"-DGEMV_WG={gemv_wg}"]
    program = cl.Program(context, kernel_code).build(options=options)
    program.gemv_wg = gemv_wg
    program.tile_size = tile
    cache_kernels(program)
    print("Device:", device.name)

    return context, queue, program


def round_up(N, block):
    return ((N + block - 1) // block) * block


def elapsed_ms(event):
    event.wait()
    return (event.profile.end - event.profile.start) / 1e6
