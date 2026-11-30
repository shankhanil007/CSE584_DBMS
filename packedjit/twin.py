"""CPU twin: compile the generated kernel source as plain C++ and run it.

A small shim defines the CUDA names the kernel uses (``__global__``,
``blockIdx``, ``atomicAdd`` and so on). This tests the generated source
itself on a machine without a GPU. It says nothing about GPU speed.

Two drivers:

- A kernel whose threads never wait for each other is called once for every
  (block, thread) pair, one after another.
- A kernel that uses warp shuffles or ``__syncthreads`` (the warp and block
  reductions) runs one block at a time with one OS thread per CUDA thread.
  ``__syncthreads`` waits for the whole block and ``__shfl_down_sync`` for
  the warp, through real barriers, so the cooperative code runs as written.
  This is stricter than CUDA in one way: every thread of a warp must call
  each shuffle, which the generated kernels always do.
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
#define __shared__ static  // one block runs at a time, so one copy is enough
struct twin_dim3 { unsigned int x, y, z; };
// blockIdx and threadIdx are hidden parameters of the kernel (see
// twin_source), not thread-locals: on macOS every loaded library with
// thread-locals takes one of 512 pthread keys, and a test run loads more
// kernels than that.
static twin_dim3 blockDim, gridDim;
static inline unsigned long long atomicAdd(unsigned long long* p, unsigned long long v) {
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
}
static inline long long atomicMin(long long* p, long long v) {
    long long old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v < old && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
static inline long long atomicMax(long long* p, long long v) {
    long long old = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (v > old && !__atomic_compare_exchange_n(p, &old, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
"""

# Only for kernels whose threads cooperate: one OS thread per CUDA thread,
# with barriers for __syncthreads (whole block) and __shfl_down_sync (warp).
COOPERATIVE_SHIM = """\
#include <pthread.h>
struct twin_barrier {
    pthread_mutex_t m; pthread_cond_t cv; unsigned n, waiting, round;
    void init(unsigned count) {
        pthread_mutex_init(&m, 0); pthread_cond_init(&cv, 0); n = count; waiting = round = 0;
    }
    void wait() {
        pthread_mutex_lock(&m);
        const unsigned r = round;
        if (++waiting == n) { waiting = 0; ++round; pthread_cond_broadcast(&cv); }
        else while (round == r) pthread_cond_wait(&cv, &m);
        pthread_mutex_unlock(&m);
    }
};
static twin_barrier twin_block_barrier;
static twin_barrier twin_warp_barriers[32];
// Two exchange slots per thread, used in turn: a thread can write the next
// shuffle's value while a slower lane still reads this one, and cannot get
// two shuffles ahead because each shuffle waits for the whole warp.
static long long twin_lanes[2][1024];
static int twin_turn[1024];  // per thread: which exchange slot its next shuffle uses
static inline void __syncthreads() { twin_block_barrier.wait(); }
static inline long long twin_shfl_down(unsigned int t, long long v, unsigned int d) {
    const unsigned int lane = t & 31;
    long long* slots = twin_lanes[twin_turn[t]];
    twin_turn[t] ^= 1;
    slots[t] = v;
    twin_warp_barriers[t >> 5].wait();
    return lane + d < 32 ? slots[t + d] : v;  // a source lane past the warp: own value
}
// Expanded inside the kernel, where threadIdx is the kernel's own parameter.
// The mask is ignored: generated kernels always shuffle across the full warp.
#define __shfl_down_sync(mask, v, d) twin_shfl_down(threadIdx.x, (v), (d))
"""

DRIVER_NAME = "twin_run"
_CTYPES = {"int": ctypes.c_int, "long long": ctypes.c_longlong}
_build_dir: Path | None = None
_loaded: dict[str, tuple] = {}  # source signature -> (function, compile seconds)


def twin_source(kernel: codegen.Kernel) -> str:
    """The full C++ translation unit: shim, kernel, driver."""
    decl = ", ".join(f"{p.ctype} {p.name}" for p in kernel.params)
    call = ", ".join(p.name for p in kernel.params)
    # The thread's indices become the kernel's first two parameters.
    header = f"void {kernel.name}("
    if kernel.source.count(header) != 1:
        raise ValueError(f"expected one definition of {kernel.name} in the kernel source")
    source = kernel.source.replace(header, f"{header}twin_dim3 blockIdx, twin_dim3 threadIdx, ")
    head = (f'extern "C" void {DRIVER_NAME}({decl}, int twin_grid, int twin_block) {{\n'
            "    gridDim = {(unsigned)twin_grid, 1, 1}; blockDim = {(unsigned)twin_block, 1, 1};\n")
    if not codegen.uses_sync(kernel.source):
        driver = head + (
            "    for (int b = 0; b < twin_grid; ++b)\n"
            "        for (int t = 0; t < twin_block; ++t)\n"
            f"            {kernel.name}(twin_dim3{{(unsigned)b, 0, 0}}, twin_dim3{{(unsigned)t, 0, 0}}, {call});\n"
            "}\n"
        )
        return SHIM + "\n" + source + "\n" + driver
    # The arguments go through statics, so a plain pthread function can run the kernel.
    statics = "".join(f"static {p.ctype} twin_arg_{p.name};\n" for p in kernel.params)
    stored = "".join(f"    twin_arg_{p.name} = {p.name};\n" for p in kernel.params)
    worker = (
        "static void* twin_worker(void* index) {\n"
        "    const unsigned t = (unsigned)(unsigned long)index;\n"
        "    twin_turn[t] = 0;\n"
        "    for (unsigned b = 0; b < gridDim.x; ++b) {\n"
        f"        {kernel.name}(twin_dim3{{b, 0, 0}}, twin_dim3{{t, 0, 0}}, "
        f"{', '.join(f'twin_arg_{p.name}' for p in kernel.params)});\n"
        "        twin_block_barrier.wait();  // the block is done before the next starts\n"
        "    }\n"
        "    return 0;\n"
        "}\n"
    )
    driver = head + stored + (
        "    twin_block_barrier.init(twin_block);\n"
        "    for (int w = 0; w < twin_block / 32; ++w) twin_warp_barriers[w].init(32);\n"
        "    pthread_t threads[1024];\n"
        "    for (int t = 0; t < twin_block; ++t)\n"
        "        if (pthread_create(&threads[t], 0, twin_worker, (void*)(unsigned long)t) != 0) __builtin_trap();\n"
        "    for (int t = 0; t < twin_block; ++t) pthread_join(threads[t], 0);\n"
        "}\n"
    )
    return (SHIM + COOPERATIVE_SHIM + "\n" + source + "\n" + statics + worker + driver)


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
        [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread", "-Wall", "-Wno-unused",
         "-Wno-unknown-pragmas",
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
        [compiler, "-std=c++17", "-O2", "-shared", "-fPIC", "-pthread", "-w", "-o", str(lib), str(src)],
        capture_output=True, text=True,
    )
    seconds = time.perf_counter() - start
    if proc.returncode != 0:
        raise RuntimeError(f"generated kernel failed to compile:\n{proc.stderr}")
    return seconds


def check_launch(kernel: codegen.Kernel, block: int) -> None:
    if codegen.uses_sync(kernel.source) and (block % 32 or not 32 <= block <= 1024):
        raise ValueError("a kernel with warp or block reduction needs a block of 32 to 1024 "
                         f"threads, a multiple of 32; got {block}")


def run(kernel: codegen.Kernel, bound: BoundQuery, cat: Catalog, layout: str | None = None,
        grid: int = 3, block: int | None = None, counters: np.ndarray | None = None) -> np.ndarray:
    """Run a kernel on the CPU and return the raw ``(ngroups, nslots)`` result.

    The default is 3 blocks, of 5 threads for a kernel whose threads work
    alone (deliberately odd-sized, to exercise the grid-stride loop and the
    merging of per-thread totals) and of 64 threads (two warps) for one with
    a warp or block reduction. For a kernel
    that counts unpacks, pass a uint64 array of ``len(kernel.columns)`` as
    ``counters`` to receive the counts (it is zeroed first).
    """
    if block is None:
        block = 64 if codegen.uses_sync(kernel.source) else 5
    check_launch(kernel, block)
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
