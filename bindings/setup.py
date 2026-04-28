from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name='custom_hip_ops',
    ext_modules=[
        CUDAExtension(
            name='custom_hip_ops',
            sources=[
                'pybind_module.cpp',
                '../kernels/src/rmsnorm.hip',
                '../kernels/src/rope.hip',
                '../kernels/src/swiglu.hip',
                '../kernels/src/flash_decode.hip',
            ],
            extra_compile_args={
                'cxx': ['-O3'],
                'nvcc': ['-O3', '--offload-arch=gfx1030', '-ffast-math']
            }
        )
    ],
    cmdclass={
        'build_ext': BuildExtension
    }
)