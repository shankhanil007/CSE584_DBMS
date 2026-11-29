"""CPU twin: compile the generated kernel source as plain C++ and run it.

A small shim defines the CUDA names the kernel uses (``__global__``,
``blockIdx``, ``atomicAdd`` and so on). A driver then calls the kernel once
for every (block, thread) pair, one after another. This tests the generated
source itself on a machine without a GPU. It says nothing about GPU speed.
"""

from __future__ import annotations

import atexit
import ctypes
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path

import numpy as np

from . import codegen
from .catalog import Catalog
from .result import init_raw
from .sqlfront import BoundQuery

SHIM = """\
// CPU stand-ins for the CUDA names used by generated kernels.
#define __global__
#define __device__ static
#define __forceinline__ inline __attribute__((always_inline))
struct twin_dim3 { unsigned int x, y, z; };
static twin_dim3 blockIdx, threadIdx, blockDim, gridDim;
static inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
    const unsigned long long old = *p; *p = old + v; return old;
}
static inline long long atomicMin(long long* p, long long v) {
    const long long old = *p; if (v < old) *p = v; return old;
}
static inline long long atomicMax(long long* p, long long v) {
    const long long old = *p; if (v > old) *p = v; return old;
}
"""

DRIVER_NAME = "twin_run"
_CTYPES = {"int": ctypes.c_int, "long long": ctypes.c_longlong}
_build_dir: Path | None = None
_loaded: dict[str, tuple] = {}  # source signature -> (function, compile seconds)


def twin_source(kernel: codegen.Kernel) -> str:
    """The full C++ translation unit: shim, kernel, driver."""
    decl = ", ".join(f"{p.ctype} {p.name}" for p in kernel.params)
    call = ", ".join(p.name for p in kernel.params)
    driver = (
        f'extern "C" void {DRIVER_NAME}({decl}, int twin_grid, int twin_block) {{\n'
        "    gridDim.x = twin_grid; blockDim.x = twin_block;\n"
        "    for (int b = 0; b < twin_grid; ++b)\n"
        "        for (int t = 0; t < twin_block; ++t) {\n"
        "            blockIdx.x = b; threadIdx.x = t;\n"
        f"            {kernel.name}({call});\n"
        "        }\n"
        "}\n"
    )
    return SHIM + "\n" + kernel.source + "\n" + driver


def _dir() -> Path:
    global _build_dir
    if _build_dir is None:
        _build_dir = Path(tempfile.mkdtemp(prefix="packedjit-twin-"))
        atexit.register(shutil.rmtree, _build_dir, ignore_errors=True)
    return _build_dir


def build(kernel: codegen.Kernel, compiler: str = "c++") -> tuple:
    """Compile a kernel and return ``(function, compile_seconds)``.

    Identical source is compiled once per process.
    """
    key = kernel.signature
    if key in _loaded:
        return _loaded[key][0], 0.0
    src = _dir() / f"{key}.cpp"
    lib = _dir() / f"{key}.so"
    src.write_text(twin_source(kernel))
    start = time.perf_counter()
    proc = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-Wall", "-Wno-unused",
         "-o", str(lib), str(src)],
        capture_output=True, text=True,
    )
    seconds = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"generated kernel failed to compile:\n{proc.stderr}\n{kernel.source}")
    fn = getattr(ctypes.CDLL(str(lib)), DRIVER_NAME)
    fn.restype = None
    fn.argtypes = [_CTYPES.get(p.ctype, ctypes.c_void_p) for p in kernel.params] + [ctypes.c_int] * 2
    _loaded[key] = (fn, seconds)
    return fn, seconds


def compile_seconds(kernel: codegen.Kernel, compiler: str = "c++") -> float:
    """Time one fresh compilation of a kernel (no in-process cache)."""
    tag = f"{kernel.signature}-{uuid.uuid4().hex[:8]}"
    src, lib = _dir() / f"{tag}.cpp", _dir() / f"{tag}.so"
    src.write_text(twin_source(kernel))
    start = time.perf_counter()
    proc = subprocess.run(
        [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-w", "-o", str(lib), str(src)],
        capture_output=True, text=True,
    )
    seconds = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"generated kernel failed to compile:\n{proc.stderr}")
    return seconds


def run(kernel: codegen.Kernel, bound: BoundQuery, cat: Catalog, layout: str | None = None,
        grid: int = 3, block: int = 5, counters: np.ndarray | None = None) -> np.ndarray:
    """Run a kernel on the CPU and return the raw ``(ngroups, nslots)`` result.

    The default 3 blocks of 5 threads is deliberately odd-sized, to exercise
    the grid-stride loop and the merging of per-thread totals. For a kernel
    that counts unpacks, pass a uint64 array of ``len(kernel.columns)`` as
    ``counters`` to receive the counts (it is zeroed first).
    """
    fn, _ = build(kernel)
    raw = init_raw(bound)
    out = raw.view(np.uint64)
    if kernel.counted:
        if counters is None:
            counters = np.zeros(len(kernel.columns), dtype=np.uint64)
        counters[:] = 0
    args = codegen.host_args(kernel, cat, out, layout, counters)
    c_args = []
    for p, a in zip(kernel.params, args):
        if isinstance(a, np.ndarray):
            expect = {"const int*": np.int32, "const long long*": np.int64}.get(p.ctype, np.uint64)
            if a.dtype != expect or not a.flags.c_contiguous:
                raise TypeError(f"argument {p.name}: expected contiguous {np.dtype(expect)}, got {a.dtype}")
            c_args.append(a.ctypes.data)
        else:
            c_args.append(int(a))
    fn(*c_args, grid, block)
    return raw
