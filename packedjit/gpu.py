"""CuPy runtime: compile with NVRTC, cache, transfer columns, launch, time.

NOT YET RUN ON A GPU. This module was written on a machine without an NVIDIA
GPU. It is tested against a stand-in for CuPy (tests/fake_cupy.py) that runs
kernels through the CPU twin, which checks the argument order, buffers,
counters and result decoding, but not CuPy itself, NVRTC or the GPU. Treat
it as unverified until ``packedjit fuzz --backend cuda`` passes on a real GPU.
The kernel source it compiles is the same text the CPU twin tests, and the
test suite also type-checks that text as CUDA device code with clang.

Timing uses CUDA events around the launch, so it covers the kernel only:
columns are already on the device and the result is not yet copied back.
"""

from __future__ import annotations

import time
import uuid

import numpy as np

from . import codegen
from .catalog import Catalog
from .result import init_raw
from .sqlfront import BoundQuery

DEFAULT_BLOCK = 256
MAX_GRID = 4096
NVRTC_OPTIONS = ("--std=c++14",)


class GpuRuntime:
    def __init__(self):
        import cupy  # imported here so the rest of the package works without it

        self.cp = cupy
        self._functions: dict[str, object] = {}  # source signature -> kernel function
        self._device: dict[tuple, object] = {}  # (catalog path, layout, kind, column) -> device array

    # -- compiling ---------------------------------------------------------

    def _compile(self, source: str, name: str):
        module = self.cp.RawModule(code=source, options=NVRTC_OPTIONS)
        module.compile()  # RawModule compiles lazily without this
        return module.get_function(name)

    def compile(self, kernel: codegen.Kernel):
        """Compiled function for a kernel, reused when the source is the same."""
        key = kernel.signature
        if key not in self._functions:
            self._functions[key] = self._compile(kernel.source, kernel.name)
        return self._functions[key]

    def compile_seconds(self, kernel: codegen.Kernel) -> float:
        """Time one real NVRTC compilation of this kernel.

        CuPy keeps compiled kernels in memory and on disk, keyed by source
        text. A unique trailing comment forces a fresh compile every call.
        """
        source = kernel.source + f"// nonce {uuid.uuid4().hex}\n"
        start = time.perf_counter()
        self._compile(source, kernel.name)
        return time.perf_counter() - start

    # -- data --------------------------------------------------------------

    def _to_device(self, key: tuple, array: np.ndarray):
        if key not in self._device:
            self._device[key] = self.cp.asarray(array)
        return self._device[key]

    def device_args(self, kernel: codegen.Kernel, cat: Catalog, d_out, layout: str | None = None,
                    d_counters=None):
        layout = codegen.layout_for(kernel.options, layout)
        host = codegen.host_args(kernel, cat, None, layout)
        args = []
        for p, a in zip(kernel.params, host):
            if p.bind[0] == "out":
                args.append(d_out)
            elif p.bind[0] == "counters":
                args.append(d_counters)
            elif isinstance(a, np.ndarray):
                args.append(self._to_device((str(cat.path), layout, *p.bind), a))
            else:
                args.append(a)  # NumPy scalars are passed by value
        return tuple(args)

    def free(self) -> None:
        """Drop cached device arrays and return their memory to the device."""
        self._device.clear()
        self.cp.get_default_memory_pool().free_all_blocks()

    def synchronize(self) -> None:
        self.cp.cuda.get_current_stream().synchronize()

    # -- running -----------------------------------------------------------

    def run(self, kernel: codegen.Kernel, bound: BoundQuery, cat: Catalog,
            layout: str | None = None, repeats: int = 1, block: int = DEFAULT_BLOCK,
            grid: int | None = None, counters: np.ndarray | None = None
            ) -> tuple[np.ndarray, list[float]]:
        """Run a kernel. Returns the raw result and the time of each repeat.

        Times cover the kernel only (CUDA events around the launch). For a
        kernel that counts unpacks, ``counters`` (uint64, one entry per
        ``kernel.columns``) receives the counts of the last repeat.
        """
        if block % 32:
            raise ValueError("block size must be a multiple of 32, so warps cover aligned rows")
        fn = self.compile(kernel)
        if grid is None:
            grid = max(1, min((cat.n + block - 1) // block, MAX_GRID))
        start_values = init_raw(bound).view(np.uint64).ravel()
        d_out = self.cp.asarray(start_values)
        zero_counts = np.zeros(len(kernel.columns), dtype=np.uint64)
        d_counters = self.cp.asarray(zero_counts) if kernel.counted else None
        args = self.device_args(kernel, cat, d_out, layout, d_counters)

        begin, end = self.cp.cuda.Event(), self.cp.cuda.Event()
        seconds = []
        for _ in range(repeats):
            d_out.set(start_values)
            if d_counters is not None:
                d_counters.set(zero_counts)
            self.synchronize()
            begin.record()
            fn((grid,), (block,), args)
            end.record()
            end.synchronize()  # the launch returns before the kernel finishes
            seconds.append(self.cp.cuda.get_elapsed_time(begin, end) / 1e3)
        raw = self.cp.asnumpy(d_out).view(np.int64).reshape(bound.ngroups, bound.nslots)
        if counters is not None and d_counters is not None:
            counters[:] = self.cp.asnumpy(d_counters)
        return raw, seconds

    def describe(self) -> str:
        device = self.cp.cuda.Device()
        name = self.cp.cuda.runtime.getDeviceProperties(device.id)["name"]
        name = name.decode() if isinstance(name, bytes) else name
        free, total = device.mem_info
        return f"{name}, {total / 2**30:.1f} GiB ({free / 2**30:.1f} GiB free), CuPy {self.cp.__version__}"
