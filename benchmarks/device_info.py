from importlib.metadata import version
from pathlib import Path
import platform
import pyopencl as cl
from moe_opencl.opencl_setup import setup_opencl

def main():
    _, queue, program = setup_opencl()
    d = queue.device
    lines = [platform.platform(), 'Python ' + platform.python_version(), 'Platform: ' + d.platform.name]
    for pkg in ('numpy', 'pyopencl', 'numba'):
        try:
            lines.append(pkg + ' ' + version(pkg))
        except Exception:
            lines.append(pkg + ' unavailable')
    for key in ('name', 'vendor', 'driver_version', 'version', 'opencl_c_version', 'max_compute_units',
                'max_work_group_size', 'max_work_item_sizes', 'local_mem_size', 'global_mem_size', 'global_mem_cache_size'):
        lines.append(f'{key}: {getattr(d,key)}')
    info = cl.kernel_work_group_info
    for b in [4,6,8,10,12,16,20,24]:
        _, q, prg = setup_opencl(tile=b)
        kernel = cl.Kernel(prg, 'gemm')
        limit = kernel.get_work_group_info(info.WORK_GROUP_SIZE,q.device)
        mem = kernel.get_work_group_info(info.LOCAL_MEM_SIZE,q.device)
        lines.append(f'GEMM tile={b}, threads={b*b}, max_wg={limit}, local_bytes={mem}')
    path = Path('results/raw/device_info.txt')
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(path.read_text(encoding='utf-8'))

if __name__ == '__main__':
    main()
