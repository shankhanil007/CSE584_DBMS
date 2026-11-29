"""A stand-in for the small part of CuPy that packedjit/gpu.py uses.

It lets the GPU runtime's own code (argument order, scalar types, device
buffers, counters, timing calls, result decoding) run on a machine without a
GPU. Kernels are compiled and run by the CPU twin (packedjit/twin.py).

What this does NOT test: CuPy itself, NVRTC, or anything about the GPU. The
API surface copied here is: RawModule(code, options).compile() and
.get_function(name); calling a kernel as fn(grid, block, args); asarray,
asnumpy, ndarray.set; cuda.Event (record, synchronize), cuda.get_elapsed_time
(milliseconds), cuda.get_current_stream().synchronize(), cuda.Device
(id, mem_info), cuda.runtime.getDeviceProperties, get_default_memory_pool().

It is stricter than CuPy in one useful way: a scalar argument must be a
NumPy scalar of exactly the parameter's size, since a wrong size passes
garbage to a real kernel without any error.
"""

from __future__ import annotations

import re
import time
import types

import numpy as np

from packedjit import codegen, twin

__version__ = "fake-0"

_SCALARS = {"int": np.int32, "long long": np.int64}
launches: list[dict] = []  # every launch, for tests to inspect


class ndarray:
    def __init__(self, host: np.ndarray):
        self._a = np.array(host, copy=True, order="C")

    def set(self, host: np.ndarray) -> None:
        if host.shape != self._a.shape or host.dtype != self._a.dtype:
            raise ValueError("set() needs the same shape and dtype")
        self._a[...] = host

    @property
    def nbytes(self) -> int:
        return self._a.nbytes

    @property
    def dtype(self):
        return self._a.dtype


def asarray(a) -> ndarray:
    return a if isinstance(a, ndarray) else ndarray(np.asarray(a))


def asnumpy(d: ndarray) -> np.ndarray:
    return d._a.copy()


MAX_COOPERATIVE_BLOCKS = 2


class RawKernel:
    def __init__(self, source: str, name: str):
        m = re.search(rf"void\s+{name}\((.*?)\)\s*\{{", source, re.S)
        if m is None:
            raise RuntimeError(f"kernel {name} not found")
        params = []
        for part in m.group(1).split(","):
            ctype, pname = part.strip().rsplit(" ", 1)
            params.append(codegen.Param(ctype, pname, ("fake",)))
        self.kernel = codegen.Kernel(name, source, params, codegen.Options(), 1, 1)
        self.fn, _ = twin.build(self.kernel)

    def __call__(self, grid, block, args):
        if len(args) != len(self.kernel.params):
            raise TypeError(f"expected {len(self.kernel.params)} arguments, got {len(args)}")
        c_args = []
        for p, a in zip(self.kernel.params, args):
            if p.ctype.endswith("*"):
                if not isinstance(a, ndarray):
                    raise TypeError(f"{p.name}: expected a device array, got {type(a).__name__}")
                c_args.append(a._a.ctypes.data)
            else:
                want = _SCALARS[p.ctype]
                if not isinstance(a, np.generic) or a.dtype != want:
                    raise TypeError(f"{p.name}: expected a NumPy {np.dtype(want)} scalar, got {a!r}")
                c_args.append(int(a))
        launches.append({"grid": grid, "block": block, "params": [p.name for p in self.kernel.params]})
        nblocks, nthreads = int(grid[0]), int(block[0])
        twin.check_launch(self.kernel, nthreads)
        if codegen.uses_sync(self.kernel.source):
            # The twin runs a cooperative kernel with one OS thread per CUDA
            # thread, which is slow for hundreds of blocks. The grid-stride
            # loop makes the answer independent of the number of blocks
            # (tests/test_kernels.py checks this), so run at most two.
            nblocks = min(nblocks, MAX_COOPERATIVE_BLOCKS)
        self.fn(*c_args, nblocks, nthreads)


class RawModule:
    def __init__(self, code: str, options=()):
        self.code, self.options, self._compiled = code, options, False

    def compile(self):
        self._compiled = True

    def get_function(self, name: str) -> RawKernel:
        if not self._compiled:
            raise RuntimeError("module not compiled")
        return RawKernel(self.code, name)


class _Event:
    def __init__(self):
        self.t = None

    def record(self, stream=None):
        self.t = time.perf_counter()

    def synchronize(self):
        pass


class _Stream:
    def synchronize(self):
        pass


class _Device:
    id = 0
    mem_info = (8 * 2**30, 16 * 2**30)


class _Pool:
    def free_all_blocks(self):
        pass


def _elapsed(a: _Event, b: _Event) -> float:
    return (b.t - a.t) * 1e3


cuda = types.SimpleNamespace(
    Event=_Event,
    get_elapsed_time=_elapsed,
    get_current_stream=lambda: _Stream(),
    Device=_Device,
    runtime=types.SimpleNamespace(getDeviceProperties=lambda i: {"name": b"Fake GPU"}),
)


def get_default_memory_pool():
    return _Pool()
