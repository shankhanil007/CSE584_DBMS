from __future__ import annotations

from . import codegen, data, numpy_ref, result, sqlfront, twin
from .catalog import Catalog

BACKENDS = ("numpy", "twin", "cuda")
_gpu = None


def gpu_runtime():
    global _gpu
    if _gpu is None:
        from .gpu import GpuRuntime

        _gpu = GpuRuntime()
    return _gpu


def run_kernel(kernel: codegen.Kernel, bound, cat: Catalog, backend: str,
               layout: str | None = None, counters=None):
    if backend == "twin":
        return twin.run(kernel, bound, cat, layout, counters=counters)
    if backend == "cuda":
        raw, _ = gpu_runtime().run(kernel, bound, cat, layout, counters=counters)
        return raw
    raise ValueError(f"kernel backend must be 'twin' or 'cuda', got {backend!r}")


def run_query(sql: str, cat: Catalog, backend: str = "twin",
              options: codegen.Options = codegen.Options(), layout: str | None = None):
    bound = sqlfront.bind(sql, cat)
    if backend == "numpy":
        raw = numpy_ref.execute(bound, cat, layout or "uniform")
    elif backend in ("twin", "cuda"):
        raw = run_kernel(codegen.generate(bound, cat, options, layout), bound, cat, backend, layout)
    else:
        raise ValueError(f"backend must be one of {BACKENDS}, got {backend!r}")
    return bound, result.finalize(bound, raw, cat)


def reference_rows(sql: str, cat: Catalog, con=None) -> list[tuple]:
    if con is not None:
        return con.execute(sql).fetchall()
    con = data.connect_source(cat)
    try:
        return con.execute(sql).fetchall()
    finally:
        con.close()
