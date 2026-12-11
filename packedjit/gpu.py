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
        import cupy

        self.cp = cupy
        self._functions: dict[str, object] = {}
        self._device: dict[tuple, object] = {}


    def _compile(self, source: str, name: str):
        module = self.cp.RawModule(code=source, options=NVRTC_OPTIONS)
        module.compile()
        return module.get_function(name)

    def compile(self, kernel: codegen.Kernel):
        key = kernel.signature
        if key not in self._functions:
            self._functions[key] = self._compile(kernel.source, kernel.name)
        return self._functions[key]

    def compile_seconds(self, kernel: codegen.Kernel) -> float:
        source = kernel.source + f"// nonce {uuid.uuid4().hex}\n"
        start = time.perf_counter()
        self._compile(source, kernel.name)
        return time.perf_counter() - start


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
                args.append(a)
        return tuple(args)

    def free(self) -> None:
        self._device.clear()
        self.cp.get_default_memory_pool().free_all_blocks()

    def synchronize(self) -> None:
        self.cp.cuda.get_current_stream().synchronize()


    def run(self, kernel: codegen.Kernel, bound: BoundQuery, cat: Catalog,
            layout: str | None = None, repeats: int = 1, block: int = DEFAULT_BLOCK,
            grid: int | None = None, counters: np.ndarray | None = None
            ) -> tuple[np.ndarray, list[float]]:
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
            end.synchronize()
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
