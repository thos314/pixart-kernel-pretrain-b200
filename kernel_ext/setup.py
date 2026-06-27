"""编译 AlphaKernel fused CUDA 扩展 (mix_ln 中间段加速)。

纯 CPU 编译, 不需要 GPU 在场(nvcc 按目标 arch 交叉编译):
    # B200 (Blackwell, sm_100):
    TORCH_CUDA_ARCH_LIST="10.0" CUDA_HOME=/usr/local/cuda-12.8 CUDA_VISIBLE_DEVICES="" \
        python setup.py build_ext --inplace
    # 其它卡: 8.9=L40S/Ada, 9.0=H100/Hopper, 10.0=B200/Blackwell; 多架构用分号: "8.9;9.0;10.0"

需要: 系统 CUDA toolkit(含 nvcc) ≥12.8 (sm_100 自 CUDA 12.8 起支持), 且与当前 torch 的 cu 版本一致(cu128)。
产物: alpha_kernel_ext*.so (放在本目录, 由 diffusion/model/nets/kernel_layers.py 加载)。
"""
import os
from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# 默认 B200(sm_100); 可用环境变量 TORCH_CUDA_ARCH_LIST 覆盖
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "10.0")

setup(
    name="alpha_kernel_ext",
    ext_modules=[
        CUDAExtension(
            name="alpha_kernel_ext",
            sources=["csrc/kernel_mix_ln.cu"],
            extra_compile_args={
                "cxx": ["-O3"],
                "nvcc": ["-O3", "-lineinfo"],
            },
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
