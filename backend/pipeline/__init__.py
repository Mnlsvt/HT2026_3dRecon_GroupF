"""Pipeline package. Sets process-wide environment defaults before torch/gsplat are imported."""

import os
import sys

# Model code copied into the repo (see third_party/README.md): VGGT-Omega and Depth Anything 3.
# Appended, so a pip-installed copy of either package takes precedence over the bundled one.
_THIRD_PARTY = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "third_party")
if os.path.isdir(_THIRD_PARTY) and _THIRD_PARTY not in sys.path:
    sys.path.append(_THIRD_PARTY)

# gsplat compiles its CUDA kernels the first time it runs. By default the build starts one
# nvcc process per CPU thread, and each can take 2-3 GB of RAM. On a 16-thread laptop with
# 16 GB that exhausts memory and freezes the machine, so cap the parallel jobs by available RAM.
if "MAX_JOBS" not in os.environ:
    try:
        ram_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    except (ValueError, OSError, AttributeError):
        ram_gb = 8
    os.environ["MAX_JOBS"] = str(max(1, min(os.cpu_count() or 1, int(ram_gb // 5))))

# conda's cuda-toolkit keeps its headers in $PREFIX/targets/<arch>/include, where the plain C++
# compiler doesn't look. gsplat's .cpp files then fail with "cuda_runtime.h: No such file".
# Add that folder to CPATH, which gcc reads.
import shutil as _shutil
import glob as _glob

_nvcc = _shutil.which("nvcc")
if not _nvcc:
    # Env not activated (e.g. started via the env's python directly): gsplat checks PATH for nvcc
    # and silently disables itself without it, even if its kernels are already compiled.
    import sys as _sys
    _cand = os.path.join(_sys.prefix, "bin", "nvcc")
    if os.path.exists(_cand):
        os.environ["PATH"] = os.path.dirname(_cand) + os.pathsep + os.environ.get("PATH", "")
        _nvcc = _cand
if _nvcc:
    _prefix = os.path.dirname(os.path.dirname(os.path.realpath(_nvcc)))
    os.environ.setdefault("CUDA_HOME", _prefix)
    for _inc in _glob.glob(os.path.join(_prefix, "targets", "*", "include")):
        if os.path.exists(os.path.join(_inc, "cuda_runtime.h")):
            _paths = [x for x in os.environ.get("CPATH", "").split(os.pathsep) if x]
            if _inc not in _paths:
                os.environ["CPATH"] = os.pathsep.join(_paths + [_inc])

# Build gsplat only for the GPU that's actually installed. conda's cuda-nvcc activation script sets
# TORCH_CUDA_ARCH_LIST to *every* architecture (7.5 ... 12.1), which makes the first build ~9x
# slower and heavier. Worse, any change to this value later forces a full rebuild. "native" means
# "detect the installed GPU", the same as leaving the variable unset, so every entry point builds
# identically. Set GSPLAT_ARCH_LIST to override (e.g. "8.6;8.9" to share a build across machines).
os.environ["TORCH_CUDA_ARCH_LIST"] = os.environ.get("GSPLAT_ARCH_LIST", "native")

# Apple Silicon: run ops that MPS lacks on the CPU instead of erroring (must precede torch import).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
