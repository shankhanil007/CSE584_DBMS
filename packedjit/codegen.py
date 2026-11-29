"""Kernel source generator.

One fused CUDA kernel per query: unpack, filter and aggregate in one loop.
The same source also compiles as plain C++ for the CPU twin (see twin.py).

Levels, which differ only in how a column value is read:

- "P"  plain: uncompressed int32/int64 arrays. The uncompressed baseline.
- "A"  generic: base, width and word offset come from metadata arrays at run
       time. Nothing about the encoding appears in the source.
- "C"  specialized: width and base are written into the source as constants.

Options:

- encoded_predicates (level C only): compare the packed value directly with
  a constant moved into the encoded domain, ``delta >= const - base``.
- late_unpack: unpack the filter columns first and the other columns only
  for rows that pass the filter.
- const_args: pass the constants of the WHERE clause as kernel arguments, so
  one compiled kernel serves the same query with different constants.

Level B (a switch over pre-built unpackers) is not implemented yet.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from .catalog import Catalog
from .result import slot_identity
from .sqlfront import Arith, BoolConst, BoundQuery, Cmp, Col, Const, Logic, Not

LEVELS = ("P", "A", "C")
KERNEL_NAME = "packed_query"

# Level A reads a column through its chunk metadata: three int64 per chunk.
GENERIC_UNPACK = """\
__device__ __forceinline__
long long unpack_generic(const unsigned long long* data, const long long* meta,
                         int chunk_shift, long long i) {
    const long long chunk = i >> chunk_shift;
    const long long* m = meta + 3 * chunk;  // word offset, base, width
    const unsigned long long width = (unsigned long long)m[2];
    const unsigned long long bit = (unsigned long long)(i - (chunk << chunk_shift)) * width;
    const unsigned long long word = (unsigned long long)m[0] + (bit >> 6), sh = bit & 63;
    unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));
    v &= (1ull << width) - 1;
    return (long long)v + m[1];
}
"""


@dataclass(frozen=True)
class Options:
    level: str = "C"
    encoded_predicates: bool = False
    late_unpack: bool = False
    const_args: bool = False
    local_limit: int = 64  # most accumulators a thread keeps privately

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        if self.encoded_predicates and self.level != "C":
            raise ValueError("encoded_predicates needs the base at code-generation time (level C)")

    @property
    def label(self) -> str:
        flags = [name for name, on in (("enc", self.encoded_predicates),
                                       ("late", self.late_unpack),
                                       ("args", self.const_args)) if on]
        return "+".join([self.level] + flags)


@dataclass(frozen=True)
class Param:
    ctype: str
    name: str
    # What the runtime passes: ("data", col), ("meta", col), ("chunk_shift",),
    # ("n",), ("const", value) or ("out",).
    bind: tuple


@dataclass
class Kernel:
    name: str
    source: str
    params: list[Param]
    options: Options
    ngroups: int
    nslots: int
    columns: list[str] = field(default_factory=list)

    @property
    def signature(self) -> str:
        """Identifies the source text; the key for a compiled-kernel cache."""
        return hashlib.sha256(self.source.encode()).hexdigest()[:16]


def _lit(value: int) -> str:
    if value == -(2**63):
        return "(-0x7fffffffffffffffLL - 1)"
    return f"{value}LL" if value >= 0 else f"({value}LL)"


class _Emitter:
    """Turns bound expressions into C++ and records what they need."""

    def __init__(self, cat: Catalog, opt: Options):
        self.cat = cat
        self.opt = opt
        self.raw_used: set[str] = set()  # columns read as packed deltas
        self.val_used: set[str] = set()  # columns read as logical values
        self.consts: list[int] = []  # values of the k0, k1, ... arguments

    def _const(self, value: int) -> str:
        if not self.opt.const_args:
            return _lit(value)
        self.consts.append(value)
        return f"k{len(self.consts) - 1}"

    def expr(self, e) -> str:
        if isinstance(e, Col):
            self.val_used.add(e.name)
            return f"v_{e.name}"
        if isinstance(e, Const):
            return _lit(e.value)
        if isinstance(e, Arith):
            return f"({self.expr(e.left)} {e.op} {self.expr(e.right)})"
        if isinstance(e, Cmp):
            return self.cmp(e)
        if isinstance(e, Logic):
            joiner = " && " if e.op == "and" else " || "
            return "(" + joiner.join(self.expr(a) for a in e.args) + ")"
        if isinstance(e, Not):
            return f"(!{self.expr(e.arg)})"
        if isinstance(e, BoolConst):
            return "true" if e.value else "false"
        raise TypeError(f"cannot generate code for {e!r}")

    def cmp(self, e: Cmp) -> str:
        if not isinstance(e.right, Const):
            return f"({self.expr(e.left)} {e.op} {self.expr(e.right)})"
        if self.opt.encoded_predicates and isinstance(e.left, Col):
            # value <op> c  is  delta + base <op> c  is  delta <op> c - base.
            # Both sides are signed 64-bit, so a constant outside the packed
            # range still compares correctly.
            self.raw_used.add(e.left.name)
            base = self.cat.column(e.left.name).base
            return f"(r_{e.left.name} {e.op} {self._const(e.right.value - base)})"
        return f"({self.expr(e.left)} {e.op} {self._const(e.right.value)})"


def _specialized_reader(name: str, width: int) -> str:
    """Level C: a reader with the column's width written in as a constant."""
    head = f"__device__ __forceinline__\nlong long get_{name}(const unsigned long long* data, long long i) {{\n"
    if width == 0:
        return head + "    return 0;  // width 0: every value equals the base\n}\n"
    mask = f"0x{(1 << width) - 1:x}ull"
    body = f"    const unsigned long long bit = (unsigned long long)i * {width};\n"
    if 64 % width == 0:
        # The width divides 64, so no value crosses a word boundary.
        body += f"    return (long long)((data[bit >> 6] >> (bit & 63)) & {mask});\n"
    else:
        body += (
            "    const unsigned long long word = bit >> 6, sh = bit & 63;\n"
            "    const unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));\n"
            f"    return (long long)(v & {mask});\n"
        )
    return head + body + "}\n"


def _indent(lines: list[str], levels: int) -> list[str]:
    return ["    " * levels + line for line in lines]


def generate(bound: BoundQuery, cat: Catalog, options: Options = Options()) -> Kernel:
    """Generate the kernel source for a bound query."""
    opt = options
    em = _Emitter(cat, opt)
    ngroups, nslots = bound.ngroups, bound.nslots
    local = ngroups * nslots <= opt.local_limit

    # Generate the expressions first; this records which columns are needed
    # where, and in which form.
    predicate = em.expr(bound.where) if bound.where is not None else None
    filter_raw, filter_val = set(em.raw_used), set(em.val_used)

    gid_expr = ""
    for key in bound.groups:
        em.val_used.add(key.col)
        part = f"(v_{key.col} - {_lit(key.lo)})"
        gid_expr = part if not gid_expr else f"({gid_expr} * {key.card} + {part})"

    slot_exprs = [None if s.func == "count" else em.expr(s.expr) for s in bound.slots]

    columns = bound.columns

    def declare(names, raw_set, val_set) -> list[str]:
        lines = []
        for name in names:
            col = cat.column(name)
            if opt.level == "C":
                if name in raw_set or name in val_set:
                    lines.append(f"const long long r_{name} = get_{name}(d_{name}, i);")
                if name in val_set:
                    lines.append(f"const long long v_{name} = r_{name} + {_lit(col.base)};")
            elif name in val_set:
                if opt.level == "A":
                    read = f"unpack_generic(d_{name}, m_{name}, chunk_shift, i)"
                else:
                    read = f"(long long)d_{name}[i]"
                lines.append(f"const long long v_{name} = {read};")
        return lines

    loop: list[str] = []
    if opt.late_unpack and predicate is not None:
        loop += declare(columns, filter_raw, filter_val)
        loop.append(f"if (!{predicate}) continue;")
        # After the filter: values not read yet. A column the filter read only
        # in packed form already has its r_ variable.
        late_val = em.val_used - filter_val
        for name in columns:
            if name in late_val:
                col = cat.column(name)
                if opt.level == "C" and name in filter_raw:
                    loop.append(f"const long long v_{name} = r_{name} + {_lit(col.base)};")
                else:
                    loop += declare([name], set(), {name})
    else:
        loop += declare(columns, em.raw_used, em.val_used)
        if predicate is not None:
            loop.append(f"if (!{predicate}) continue;")

    # Accumulate. `a` points at this row's group, in the thread's private
    # array or, for many groups, straight into the shared result.
    if local:
        target = f"acc + {gid_expr} * {nslots}" if gid_expr else "acc"
        loop.append(f"long long* a = {target};")
        for s, slot in enumerate(bound.slots):
            if slot.func == "count":
                loop.append(f"a[{s}] += 1;")
            elif slot.func == "sum":
                loop.append(f"a[{s}] += {slot_exprs[s]};")
            else:
                op = "<" if slot.func == "min" else ">"
                loop.append(f"{{ const long long e = {slot_exprs[s]}; if (e {op} a[{s}]) a[{s}] = e; }}")
    else:
        target = f"out + {gid_expr} * {nslots}" if gid_expr else "out"
        loop.append(f"unsigned long long* o = {target};")
        for s, slot in enumerate(bound.slots):
            if slot.func == "count":
                loop.append(f"atomicAdd(o + {s}, 1ull);")
            elif slot.func == "sum":
                loop.append(f"atomicAdd(o + {s}, (unsigned long long){slot_exprs[s]});")
            else:
                fn = "atomicMin" if slot.func == "min" else "atomicMax"
                loop.append(f"{fn}((long long*)(o + {s}), {slot_exprs[s]});")

    # Parameters.
    params: list[Param] = []
    for name in columns:
        col = cat.column(name)
        if opt.level == "P":
            ctype = "const int*" if col.plain_dtype == "int32" else "const long long*"
            params.append(Param(ctype, f"d_{name}", ("data", name)))
        else:
            params.append(Param("const unsigned long long*", f"d_{name}", ("data", name)))
            if opt.level == "A":
                params.append(Param("const long long*", f"m_{name}", ("meta", name)))
    if opt.level == "A":
        params.append(Param("int", "chunk_shift", ("chunk_shift",)))
    params.append(Param("long long", "n", ("n",)))
    for j, value in enumerate(em.consts):
        params.append(Param("long long", f"k{j}", ("const", value)))
    params.append(Param("unsigned long long*", "out", ("out",)))

    # Assemble the source.
    src: list[str] = [f"// {' '.join(bound.sql.split())}", f"// level {opt.label}", ""]
    if opt.level == "A":
        src += [GENERIC_UNPACK]
    elif opt.level == "C":
        for name in columns:
            col = cat.column(name)
            src += [f"// {name}: width {col.width}, base {col.base}", _specialized_reader(name, col.width)]

    arglist = ",\n        ".join(f"{p.ctype} {p.name}" for p in params)
    src += ['extern "C" __global__', f"void {KERNEL_NAME}({arglist}) {{"]
    body: list[str] = []
    if local:
        total = ngroups * nslots
        body.append(f"long long acc[{total}];")
        body.append(f"for (int g = 0; g < {ngroups}; ++g) {{")
        for s, slot in enumerate(bound.slots):
            body.append(f"    acc[g * {nslots} + {s}] = {_lit(slot_identity(slot.func))};")
        body.append("}")
    body += [
        "const long long stride = (long long)gridDim.x * blockDim.x;",
        "for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {",
        *_indent(loop, 1),
        "}",
    ]
    if local:
        # Add this thread's totals to the shared result, once.
        body.append(f"for (int g = 0; g < {ngroups}; ++g) {{")
        body.append(f"    const long long* a = acc + g * {nslots};")
        body.append("    if (a[0] == 0) continue;")
        body.append(f"    unsigned long long* o = out + g * {nslots};")
        for s, slot in enumerate(bound.slots):
            if slot.func in ("count", "sum"):
                body.append(f"    atomicAdd(o + {s}, (unsigned long long)a[{s}]);")
            else:
                fn = "atomicMin" if slot.func == "min" else "atomicMax"
                body.append(f"    {fn}((long long*)(o + {s}), a[{s}]);")
        body.append("}")
    src += _indent(body, 1)
    src.append("}")

    return Kernel(KERNEL_NAME, "\n".join(src) + "\n", params, opt, ngroups, nslots, columns)


def layout_for(options: Options, layout: str | None = None) -> str:
    """The data layout a kernel reads. Only level A has a choice."""
    if options.level == "P":
        chosen = "plain"
    elif options.level == "C":
        chosen = "uniform"
    else:
        chosen = layout or "uniform"
        if chosen not in ("uniform", "chunked"):
            raise ValueError(f"level A reads the uniform or chunked layout, not {chosen!r}")
    if layout is not None and layout != chosen:
        raise ValueError(f"level {options.level} reads the {chosen} layout, not {layout}")
    return chosen


def host_args(kernel: Kernel, cat: Catalog, out: np.ndarray, layout: str | None = None) -> list:
    """The value for every kernel parameter, as NumPy arrays and scalars."""
    layout = layout_for(kernel.options, layout)
    args = []
    for p in kernel.params:
        kind = p.bind[0]
        if kind == "data":
            if layout == "plain":
                args.append(cat.plain(p.bind[1]))
            elif layout == "uniform":
                args.append(cat.uniform(p.bind[1]))
            else:
                args.append(cat.chunked(p.bind[1])[0])
        elif kind == "meta":
            meta = cat.uniform_meta(p.bind[1]) if layout == "uniform" else cat.chunked(p.bind[1])[1]
            args.append(meta)
        elif kind == "chunk_shift":
            args.append(np.int32(cat.chunk_shift))
        elif kind == "n":
            args.append(np.int64(cat.n))
        elif kind == "const":
            args.append(np.int64(p.bind[1]))
        elif kind == "out":
            args.append(out)
        else:
            raise ValueError(f"unknown parameter binding {p.bind!r}")
    return args


def data_bytes(kernel: Kernel, cat: Catalog, layout: str | None = None) -> int:
    """Bytes of column data (and metadata) the kernel needs on the device."""
    layout = layout_for(kernel.options, layout)
    return sum(cat.nbytes(name, layout) for name in kernel.columns)
