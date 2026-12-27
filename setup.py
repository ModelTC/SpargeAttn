"""
Copyright (c) 2025 by SpargeAttn team.

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
"""

import os
import runpy
import subprocess
import warnings
from contextlib import contextmanager
from copy import copy
from pathlib import Path
from typing import List, Set

import torch
from packaging.version import Version, parse
from setuptools import find_packages, setup
from torch.utils import cpp_extension
from torch.utils.cpp_extension import BuildExtension, CUDAExtension, CUDA_HOME


def attention_sources(family: str, dtype: str) -> List[str]:
    directory = Path("csrc/qattn") / f"instantiations_{family}"
    filenames = runpy.run_path(str(directory / "autogen.py"))["filenames"]
    return [
        f"csrc/qattn/qk_int_sv_{dtype}_cuda_{family}.cu",
        *(str(directory / name) for name in sorted(filenames)),
    ]


# Supported NVIDIA GPU architectures.
SUPPORTED_ARCHS = {"8.0", "8.6", "8.7", "8.9", "9.0", "12.0"}

# Let PyTorch choose the matching C++ standard for both the host and CUDA compilers.
CXX_FLAGS = ["-g", "-O3", "-fopenmp", "-lgomp", "-DENABLE_BF16"]
NVCC_FLAGS = [
    "-O3",
    "-U__CUDA_NO_HALF_OPERATORS__",
    "-U__CUDA_NO_HALF_CONVERSIONS__",
    "--use_fast_math",
    "--threads=8",
    "-Xptxas=-v",
    "-diag-suppress=174", # suppress the specific warning
]

ABI = 1 if torch._C._GLIBCXX_USE_CXX11_ABI else 0
CXX_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]
NVCC_FLAGS += [f"-D_GLIBCXX_USE_CXX11_ABI={ABI}"]

if CUDA_HOME is None:
    raise RuntimeError(
        "Cannot find CUDA_HOME. CUDA must be available to build the package.")

def get_nvcc_cuda_version(cuda_dir: str) -> Version:
    """Get the CUDA version from nvcc.

    Adapted from https://github.com/NVIDIA/apex/blob/8b7a1ff183741dd8f9b87e7bafd04cfde99cea28/setup.py
    """
    nvcc_output = subprocess.check_output([cuda_dir + "/bin/nvcc", "-V"],
                                          universal_newlines=True)
    output = nvcc_output.split()
    release_idx = output.index("release") + 1
    nvcc_cuda_version = parse(output[release_idx].split(",")[0])
    return nvcc_cuda_version

def get_torch_arch_list() -> Set[str]:
    # TORCH_CUDA_ARCH_LIST can have one or more architectures,
    # e.g. "8.0" or "7.5,8.0,8.6+PTX". Here, the "8.6+PTX" option asks the
    # compiler to additionally include PTX code that can be runtime-compiled
    # and executed on the 8.6 or newer architectures. While the PTX code will
    # not give the best performance on the newer architectures, it provides
    # forward compatibility.
    env_arch_list = os.environ.get("TORCH_CUDA_ARCH_LIST", None)
    if env_arch_list is None:
        return set()

    # List are separated by ; or space.
    torch_arch_list = set(env_arch_list.replace(" ", ";").split(";"))
    if not torch_arch_list:
        return set()

    # Filter out the invalid architectures and print a warning.
    valid_archs = SUPPORTED_ARCHS.union({s + "+PTX" for s in SUPPORTED_ARCHS})
    arch_list = torch_arch_list.intersection(valid_archs)
    # If none of the specified architectures are valid, raise an error.
    if not arch_list:
        raise RuntimeError(
            "None of the CUDA architectures in `TORCH_CUDA_ARCH_LIST` env "
            f"variable ({env_arch_list}) is supported. "
            f"Supported CUDA architectures are: {valid_archs}.")
    invalid_arch_list = torch_arch_list - valid_archs
    if invalid_arch_list:
        warnings.warn(
            f"Unsupported CUDA architectures ({invalid_arch_list}) are "
            "excluded from the `TORCH_CUDA_ARCH_LIST` env variable "
            f"({env_arch_list}). Supported CUDA architectures are: "
            f"{valid_archs}.")
    return arch_list

# First, check the TORCH_CUDA_ARCH_LIST environment variable.
compute_capabilities = get_torch_arch_list()
if not compute_capabilities:
    # If TORCH_CUDA_ARCH_LIST is not defined or empty, target all available
    # GPUs on the current machine.
    device_count = torch.cuda.device_count()
    for i in range(device_count):
        major, minor = torch.cuda.get_device_capability(i)
        if major < 8:
            raise RuntimeError(
                "GPUs with compute capability below 8.0 are not supported.")
        compute_capabilities.add(f"{major}.{minor}")

nvcc_cuda_version = get_nvcc_cuda_version(CUDA_HOME)
if not compute_capabilities:
    raise RuntimeError("No GPUs found. Please specify the target GPU architectures or build on a machine with GPUs.")

# Validate the NVCC CUDA version.
if nvcc_cuda_version < Version("12.0"):
    raise RuntimeError("CUDA 12.0 or higher is required to build the package.")
if nvcc_cuda_version < Version("12.4"):
    if any(cc.startswith("8.9") for cc in compute_capabilities):
        raise RuntimeError(
            "CUDA 12.4 or higher is required for compute capability 8.9.")
    if any(cc.startswith("9.0") for cc in compute_capabilities):
        raise RuntimeError(
            "CUDA 12.4 or higher is required for compute capability 9.0.")
targets = {cc.split("+")[0] for cc in compute_capabilities}
if "12.0" in targets and nvcc_cuda_version < Version("12.8"):
    raise RuntimeError("CUDA 12.8 or higher is required for compute capability 12.0.")


def gencode_flags(archs: Set[str]) -> List[str]:
    flags = []
    for capability in sorted(archs):
        num = "90a" if capability == "9.0" else capability.replace(".", "")
        flags += ["-gencode", f"arch=compute_{num},code=sm_{num}"]
        if f"{capability}+PTX" in compute_capabilities:
            flags += ["-gencode", f"arch=compute_{num},code=compute_{num}"]
    return flags


# Both public Sage1 APIs use the FP16-V implementation on every GPU.
# Sage2 dispatches Ampere to FP16-V, Hopper to WGMMA, and Ada/SM120 to FP8-V.
groups = {"sm80": (targets, attention_sources("sm80", "f16"))}
fp8_targets = targets - {"8.0", "8.6", "8.7", "9.0"}
if fp8_targets:
    groups["sm89"] = (fp8_targets, attention_sources("sm89", "f8"))
    CXX_FLAGS += ["-DHAS_SM89"]
    if nvcc_cuda_version >= Version("12.8"):
        CXX_FLAGS += ["-DSAGE2PP_ENABLED"]
if "9.0" in targets:
    groups["sm90"] = ({"9.0"}, attention_sources("sm90", "f8"))
    CXX_FLAGS += ["-DHAS_SM90"]


def cuda_compile_groups():
    # Start all PyTorch dispatchers first, then fill free jobs with templates.
    for family, (archs, sources) in groups.items():
        yield f"{family}_dispatch", archs, sources[:1]
    for family, (archs, sources) in groups.items():
        yield f"{family}_templates", archs, sources[1:]


@contextmanager
def parallel_cuda_families(root: Path, use_ninja: bool):
    """Let PyTorch write per-family rules, then run one Ninja with a shared job limit."""
    if not use_ninja:
        yield
        return

    # BuildExtension normally starts Ninja immediately after writing each file.
    # Defer only our own groups. Other extensions may be built concurrently.
    run_ninja = cpp_extension._run_ninja_build
    manifests = []

    def defer(build_directory, verbose, error_prefix):
        directory = Path(build_directory)
        if directory.parent == root:
            manifests.append(f"subninja {directory.name}/build.ninja\n")
        else:
            run_ninja(build_directory, verbose, error_prefix)

    cpp_extension._run_ninja_build = defer
    try:
        yield
    finally:
        cpp_extension._run_ninja_build = run_ninja

    (root / "build.ninja").write_text("".join(manifests))
    run_ninja(str(root), verbose=True, error_prefix="Error compiling SpargeAttention kernels")


class SpargeBuildExtension(BuildExtension):
    """Compile each CUDA family with its own targets, then link one _qattn module."""

    def build_extension(self, ext):
        if ext.name != "spas_sage_attn._qattn":
            return super().build_extension(ext)

        # Keep the original source list intact for packaging and editable installs.
        ext = copy(ext)
        ext.sources = [src for src in ext.sources if not src.endswith(".cu")]
        ext.extra_objects = list(ext.extra_objects or [])
        root = Path(self.build_temp).absolute() / "qattn"
        with parallel_cuda_families(root, self.use_ninja):
            for name, archs, sources in cuda_compile_groups():
                flags = ext.extra_compile_args.copy()
                flags["nvcc"] = flags["nvcc"] + gencode_flags(archs)
                objects = self.compiler.compile(
                    sources,
                    output_dir=str(root / name),
                    macros=ext.define_macros,
                    include_dirs=ext.include_dirs,
                    debug=self.debug,
                    extra_postargs=flags,
                    depends=ext.depends,
                )
                ext.extra_objects.extend(objects)
        ext.depends = [*ext.depends, *ext.extra_objects]
        super().build_extension(ext)


ext_modules = [
    CUDAExtension(
        name="spas_sage_attn._qattn",
        sources=["csrc/qattn/pybind.cpp"] + [src for _, sources in groups.values() for src in sources],
        extra_compile_args={"cxx": CXX_FLAGS.copy(), "nvcc": NVCC_FLAGS.copy()},
        extra_link_args=["-lcuda"],
    ),
    CUDAExtension(
        name="spas_sage_attn._fused",
        sources=["csrc/fused/pybind.cpp", "csrc/fused/fused.cu"],
        extra_compile_args={"cxx": CXX_FLAGS.copy(), "nvcc": NVCC_FLAGS + gencode_flags(targets)},
    ),
]

setup(
    name='spas_sage_attn', 
    version='0.1.0',  
    author='Jintao Zhang, Chendong Xiang, Haofeng Huang',  
    author_email='jt-zhang6@gmail.com', 
    packages=find_packages(),  
    description='Accurate and efficient Sparse SageAttention.',  
    long_description=open('README.md', encoding='utf-8').read(),  
    long_description_content_type='text/markdown', 
    url='https://github.com/thu-ml/SpargeAttn', 
    license='BSD 3-Clause License', 
    python_requires='>=3.9', 
    classifiers=[  
        'Development Status :: 3 - Alpha', 
        'Intended Audience :: Developers',  
        'Topic :: Software Development :: Libraries :: Python Modules',
        'License :: OSI Approved :: BSD License',
        'Programming Language :: Python :: 3', 
        'Programming Language :: Python :: 3.9',
        'Programming Language :: Python :: 3.10',
        'Programming Language :: Python :: 3.11',
        'Operating System :: OS Independent',
    ],
    ext_modules=ext_modules,
    cmdclass={"build_ext": SpargeBuildExtension},
)
