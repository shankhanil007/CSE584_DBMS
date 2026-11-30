"""Compile generated kernels to PTX with clang and count what is in them.

A check that needs no GPU: clang's NVPTX back end (LLVM, the same compiler
family NVRTC is built on) turns the kernel source into PTX, NVIDIA's virtual
instruction set. The counts are static (instructions in the code, not
instructions executed) and come before ptxas, NVIDIA's final optimizer, so
they show tendencies, not GPU times. They do show reliably:

- whether an array lives in local memory (``.local`` and ``ld.local`` /
  ``st.local``), which is slow per-thread memory in DRAM, cached in L1/L2;
- how many 64-bit integer instructions a kernel needs (the GPU has no
  native 64-bit integer ALU; each one becomes two or more 32-bit
  instructions in the final machine code).

Needs a clang with the NVPTX target (Apple's clang has none; Homebrew's
``llvm`` has it). Set ``PACKEDJIT_PTX_CLANG`` to choose one.

    python tools/ptx_stats.py --data data/sf1 --tpch q1 --level C
"""

from __future__ import annotations

import argparse
import functools
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
STUB = ROOT / "tools" / "cuda_stub"
CANDIDATES = ("/opt/homebrew/opt/llvm/bin/clang++", "/usr/local/opt/llvm/bin/clang++", "clang++")
ARCH = "sm_89"  # the newest architecture every recent clang knows; enough for static counts


@functools.lru_cache(maxsize=1)
def find_clang() -> str | None:
    """A clang++ that can emit PTX, or None."""
    choices = [os.environ["PACKEDJIT_PTX_CLANG"]] if os.environ.get("PACKEDJIT_PTX_CLANG") else CANDIDATES
    for c in choices:
        path = shutil.which(c) or (c if Path(c).exists() else None)
        if path is None:
            continue
        probe = subprocess.run([path, "-print-targets"], capture_output=True, text=True)
        if "nvptx64" in probe.stdout:
            return path
    return None


def to_ptx(source: str, clang: str | None = None) -> str:
    """PTX for a generated kernel source (raises RuntimeError if clang fails)."""
    clang = clang or find_clang()
    if clang is None:
        raise RuntimeError("no clang with the NVPTX target; install Homebrew llvm or set PACKEDJIT_PTX_CLANG")
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "k.cu", Path(tmp) / "k.ptx"
        src.write_text(source)
        cmd = [clang, "-x", "cuda", "--cuda-device-only", f"--cuda-gpu-arch={ARCH}", "-nocudainc",
               "-nocudalib", "-std=c++14", "-I", str(STUB), "-include", "cuda_runtime.h", "-O3",
               "-S", str(src), "-o", str(out)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode != 0:
            raise RuntimeError(proc.stderr)
        return out.read_text()


_INSTR = re.compile(r"^\s+(@!?%p\d+\s+)?([a-z][a-z0-9_.]*)\s")


def _ops(lines: list[str]) -> list[str]:
    ops = [m.group(2) for line in lines if (m := _INSTR.match(line))]
    return [o for o in ops if not o.startswith((".", "ret"))]


def _wide(ops: list[str]) -> list[str]:
    return [o for o in ops if re.search(r"\.(s64|u64|b64)$", o) and not o.startswith(("ld.", "st.", "mov.", "cvt"))]


def row_loop(lines: list[str]) -> list[str]:
    """The lines of the grid-stride loop: the per-row work.

    A loop in PTX runs from a label to the last branch back to it. Of all
    such regions, the row loop is the one with the most global loads (the
    reductions after it load from shared memory or shuffle registers).
    """
    best, best_loads = [], -1
    for i, line in enumerate(lines):
        m = re.match(r"^(\$L__BB\d+_\d+):", line)
        if not m:
            continue
        ends = [j for j in range(i + 1, len(lines)) if re.search(rf"bra(\.uni)?\s+{re.escape(m.group(1))};", lines[j])]
        if not ends:
            continue
        region = lines[i:ends[-1] + 1]
        loads = sum("ld.global" in r for r in region)
        if loads > best_loads or (loads == best_loads and len(region) > len(best)):
            best, best_loads = region, loads
    return best


def stats(ptx: str) -> dict:
    """Static counts for the kernel ``packed_query`` in a PTX listing.

    ``loop_*`` count only the per-row loop, which runs once per row; the
    rest (setup and the final reduction) runs once per thread.
    """
    body = ptx.split(".entry packed_query", 1)[-1]
    lines = body.splitlines()
    local_bytes = sum(int(m) for m in re.findall(r"\.local \.align \d+ \.b8\s+\S+\[(\d+)\]", body))
    ops = _ops(lines)
    loop = _ops(row_loop(lines))
    wide = _wide(ops)
    return {
        "loop_instructions": len(loop),
        "loop_int64_ops": len(_wide(loop)),
        "instructions": len(ops),
        "int64_ops": len(wide),
        "mul64": sum(o.startswith(("mul.lo.s64", "mul.lo.u64", "mad.lo.s64", "mad.lo.u64")) for o in ops),
        "local_bytes": local_bytes,
        "ld_local": sum(o.startswith("ld.local") for o in ops),
        "st_local": sum(o.startswith("st.local") for o in ops),
        "ld_global": sum(o.startswith("ld.global") for o in ops),
        "branches": sum(o.startswith("bra") for o in ops),
    }


def main(argv=None) -> int:
    sys.path.insert(0, str(ROOT))
    from packedjit import cli, codegen, sqlfront
    from packedjit.catalog import Catalog

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    cli._add_query_args(p)
    p.add_argument("--ptx", help="also write the PTX to this file")
    args = p.parse_args(argv)
    cat = Catalog.load(args.data)
    kernel = codegen.generate(sqlfront.bind(cli._sql(args), cat), cat, cli._options(args), args.layout)
    ptx = to_ptx(kernel.source)
    if args.ptx:
        Path(args.ptx).write_text(ptx)
    print(f"{kernel.options.label}: " + ", ".join(f"{k} {v}" for k, v in stats(ptx).items()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
