"""Type-check CUDA code with clang's CUDA front end, without a GPU or the SDK.

tools/cuda_stub/cuda_runtime.h declares the few CUDA names the code uses.
This catches syntax and type errors in generated kernels (as NVRTC would see
them) and in prototype/benchmark_gpu.cu. It does not run anything, and the
stub's declarations stand in for the real CUDA headers.
"""

import functools
import shutil
import subprocess
from pathlib import Path

import pytest

from packedjit import codegen, queries, sqlfront
from packedjit.codegen import Options

ROOT = Path(__file__).resolve().parent.parent
STUB = ROOT / "tools" / "cuda_stub"
PROTOTYPE = ROOT / "prototype"
CLANG = shutil.which("clang++")


def _cmd(path: Path, side: str, *extra: str) -> list[str]:
    cmd = [CLANG, "-x", "cuda", f"--cuda-{side}-only", "-nocudainc", "-nocudalib",
           "-std=c++14", "-I", str(STUB), *extra, "-fsyntax-only", str(path)]
    if side == "device":
        cmd.insert(4, "--cuda-gpu-arch=sm_80")
    return cmd


@functools.lru_cache(maxsize=1)
def clang_cuda_available() -> bool:
    if CLANG is None:
        return False
    probe = STUB / "cuda_runtime.h"
    proc = subprocess.run(_cmd(probe, "device"), capture_output=True, text=True)
    return proc.returncode == 0


pytestmark = pytest.mark.skipif(not clang_cuda_available(), reason="clang++ without CUDA support")


def check(path: Path, side: str, *extra: str) -> None:
    proc = subprocess.run(_cmd(path, side, *extra), capture_output=True, text=True)
    assert proc.returncode == 0, proc.stderr


KERNEL_OPTIONS = [
    Options("P"),
    Options("A", late_unpack=True, const_args=True),
    Options("C", True, True),
    Options("C", True, True, True, plan="warp", merge_ranges=True, zone_skip=True, count_unpacks=True),
    Options("P", late_unpack=True, plan="rank", merge_ranges=True, zone_skip=True, count_unpacks=True),
    Options("A", plan="selectivity", zone_skip=True, local_limit=0),
    Options("C", True, True, reduce="thread"),
    Options("C", True, True, reduce="warp"),
    Options("C", True, True, plan="warp", merge_ranges=True, zone_skip=True, split="warp", narrow=True),
    Options("P", narrow=True, acc="index"),
    Options("A", late_unpack=True, plan="rank", split="warp", narrow=True),
]


@pytest.mark.parametrize("opt", KERNEL_OPTIONS, ids=lambda o: o.label)
@pytest.mark.parametrize("name", sorted(queries.TPCH))
def test_generated_kernels_compile_as_cuda(cat, sorted_cat, tmp_path, name, opt):
    for c in (cat, sorted_cat):
        bound = sqlfront.bind(queries.TPCH[name], c)
        src = tmp_path / f"{name}.cu"
        # NVRTC compiles the source as is; the stub supplies the CUDA keywords.
        src.write_text(codegen.generate(bound, c, opt).source)
        check(src, "device", "-include", "cuda_runtime.h")


@pytest.mark.parametrize("side", ["host", "device"])
def test_prototype_benchmark_compiles(side):
    check(PROTOTYPE / "benchmark_gpu.cu", side, "-I", str(PROTOTYPE))
