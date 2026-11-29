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

Planner options (see planner.py for the five rules):

- plan: "off" tests the whole WHERE clause at once, after unpacking every
  filter column. Any other value ("sql", "selectivity", "rank", "warp") turns
  range filters into stages: unpack one column, test it, drop the row, in
  the order the planner chooses.
- merge_ranges: test ``lo <= x <= hi`` as one unsigned comparison.
- zone_skip: skip a whole chunk when its min/max cannot pass a stage.
- count_unpacks: count, per column, the values each thread unpacks, and add
  them to an extra ``cnt`` output. Instrumentation for the unpack counter.

Level B (a switch over pre-built unpackers) is not implemented yet.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from . import planner
from .catalog import Catalog
from .result import slot_identity
from .sqlfront import Arith, BoolConst, BoundQuery, Cmp, Col, Const, Logic, Not

LEVELS = ("P", "A", "C")
PLANS = ("off",) + planner.ORDERS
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
    plan: str = "off"  # "off" or a planner order: "sql", "selectivity", "rank", "warp"
    merge_ranges: bool = False
    zone_skip: bool = False
    count_unpacks: bool = False

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        if self.encoded_predicates and self.level != "C":
            raise ValueError("encoded_predicates needs the base at code-generation time (level C)")
        if self.plan not in PLANS:
            raise ValueError(f"plan must be one of {PLANS}, got {self.plan!r}")
        if self.plan == "off" and (self.merge_ranges or self.zone_skip):
            raise ValueError("merge_ranges and zone_skip work on planner stages: set plan")

    @property
    def label(self) -> str:
        flags = [name for name, on in (("enc", self.encoded_predicates),
                                       ("late", self.late_unpack),
                                       ("args", self.const_args),
                                       (f"plan:{self.plan}", self.plan != "off"),
                                       ("merge", self.merge_ranges),
                                       ("zone", self.zone_skip),
                                       ("count", self.count_unpacks)) if on]
        return "+".join([self.level] + flags)


@dataclass(frozen=True)
class Param:
    ctype: str
    name: str
    # What the runtime passes: ("data", col), ("meta", col), ("zone", col),
    # ("chunk_shift",), ("n",), ("const", value), ("out",) or ("counters",).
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
    plan: "planner.Plan | None" = None

    @property
    def counted(self) -> bool:
        """True when the kernel writes per-column unpack counts to ``cnt``."""
        return any(p.bind[0] == "counters" for p in self.params)

    @property
    def signature(self) -> str:
        """Identifies the compiled code; the key for a compiled-kernel cache.

        Comment lines (the query text, the plan's estimates) are left out, so
        two queries that differ only in constants passed as arguments share
        one compiled kernel.
        """
        code = "\n".join(line for line in self.source.splitlines() if not line.lstrip().startswith("//"))
        return hashlib.sha256(code.encode()).hexdigest()[:16]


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


def generate(bound: BoundQuery, cat: Catalog, options: Options = Options(),
             layout: str | None = None) -> Kernel:
    """Generate the kernel source for a bound query.

    ``layout`` matters only to the planner (a chunked column's read cost is
    its mean chunk width); the source of a level A kernel without a plan is
    the same for both layouts.
    """
    opt = options
    em = _Emitter(cat, opt)
    ngroups, nslots = bound.ngroups, bound.nslots
    local = ngroups * nslots <= opt.local_limit
    plan = None
    if opt.plan != "off":
        plan = planner.make_plan(bound, cat, opt.plan, opt.level, layout_for(opt, layout),
                                 clip=not opt.const_args, zone_skip=opt.zone_skip)
    columns = planner.kernel_columns(bound, plan)

    # 1. Generate the text of every step in kernel order, recording which
    #    columns each step needs, packed ("raw") or as values.
    steps: list[tuple] = []  # (kind, text, raw needs, value needs)

    def capture(kind: str, make) -> None:
        em.raw_used, em.val_used = set(), set()
        text = make()
        steps.append((kind, text, set(em.raw_used), set(em.val_used)))

    if plan is None:
        if bound.where is not None:
            capture("filter", lambda: em.expr(bound.where))
    elif plan.never:
        steps.append(("never", "", set(), set()))
    else:
        if opt.zone_skip and plan.zone_columns:
            capture("zone", lambda: _zone_test(plan, em))
        for stage in plan.stages:
            capture("stage", lambda st=stage: _stage_fail(st, cat, opt, em))
        if plan.residual is not None:
            capture("filter", lambda: em.expr(plan.residual))

    def accumulation():
        parts = []
        for key in bound.groups:
            em.val_used.add(key.col)
            part = f"(v_{key.col} - {_lit(key.lo)})"
            parts.append(part)
        exprs = [None if s.func == "count" else em.expr(s.expr) for s in bound.slots]
        return parts, exprs

    em.raw_used, em.val_used = set(), set()
    gid_parts, slot_exprs = accumulation()
    acc_raw, acc_val = set(em.raw_used), set(em.val_used)
    gid_expr = ""
    for key, part in zip(bound.groups, gid_parts):
        gid_expr = part if not gid_expr else f"({gid_expr} * {key.card} + {part})"

    all_raw = acc_raw.union(*(st[2] for st in steps))
    all_val = acc_val.union(*(st[3] for st in steps))

    # 2. Emit the loop body. Columns are read on first need; a packed read
    #    is turned into a value only where a value is needed.
    declared_raw: set[str] = set()
    declared_val: set[str] = set()

    def count(name: str) -> list[str]:
        return [f"++u_{name};"] if opt.count_unpacks else []

    def ensure(raw: set[str], val: set[str]) -> list[str]:
        lines = []
        for name in columns:
            col = cat.column(name)
            if opt.level == "C":
                if (name in raw or name in val) and name not in declared_raw:
                    lines.append(f"const long long r_{name} = get_{name}(d_{name}, i);")
                    lines += count(name)
                    declared_raw.add(name)
                if name in val and name not in declared_val:
                    lines.append(f"const long long v_{name} = r_{name} + {_lit(col.base)};")
                    declared_val.add(name)
            elif (name in val or name in raw) and name not in declared_val:
                if opt.level == "A":
                    read = f"unpack_generic(d_{name}, m_{name}, chunk_shift, i)"
                else:
                    read = f"(long long)d_{name}[i]"
                lines.append(f"const long long v_{name} = {read};")
                lines += count(name)
                declared_val.add(name)
        return lines

    loop: list[str] = []
    eager = not opt.late_unpack and not (plan is not None and plan.never)
    staged = set(plan.stage_columns) if plan is not None else set()
    if plan is not None and opt.zone_skip:
        for kind, text, _, _ in steps:
            if kind == "zone":
                loop.append("const long long zc = i >> chunk_shift;")
                loop.append(f"if ({text}) continue;")
    if eager:
        early = [c for c in columns if c not in staged]
        loop += ensure(all_raw & set(early), all_val & set(early))
    for kind, text, raw, val in steps:
        if kind == "zone":
            continue
        if kind == "never":
            loop.append("continue;  // the catalog shows no row can pass")
            continue
        loop += ensure(raw, val)
        if kind == "stage":
            loop.append(f"if ({text}) continue;")
        else:
            loop.append(f"if (!{text}) continue;")
    loop += ensure(acc_raw, acc_val)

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
    zone_cols = list(plan.zone_columns) if plan is not None and opt.zone_skip and not plan.never else []
    for name in zone_cols:
        params.append(Param("const long long*", f"z_{name}", ("zone", name)))
    if opt.level == "A" or zone_cols:
        params.append(Param("int", "chunk_shift", ("chunk_shift",)))
    params.append(Param("long long", "n", ("n",)))
    for j, value in enumerate(em.consts):
        params.append(Param("long long", f"k{j}", ("const", value)))
    params.append(Param("unsigned long long*", "out", ("out",)))
    if opt.count_unpacks:
        params.append(Param("unsigned long long*", "cnt", ("counters",)))

    # Assemble the source.
    src: list[str] = [f"// {' '.join(bound.sql.split())}", f"// level {opt.label}", ""]
    if plan is not None:
        src += [f"// {line}" for line in planner.describe(plan).splitlines()] + [""]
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
    if opt.count_unpacks:
        body += [f"unsigned long long u_{name} = 0;" for name in columns]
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
    if opt.count_unpacks:
        body += [f"if (u_{name}) atomicAdd(cnt + {k}, u_{name});" for k, name in enumerate(columns)]
    src += _indent(body, 1)
    src.append("}")

    return Kernel(KERNEL_NAME, "\n".join(src) + "\n", params, opt, ngroups, nslots, columns, plan)


def _bound_text(value: int, em: _Emitter) -> str:
    return em._const(value)


def _stage_fail(stage: "planner.Stage", cat: Catalog, opt: Options, em: _Emitter) -> str:
    """C++ condition that is true when a row fails a stage."""
    if opt.level == "C" and opt.encoded_predicates:
        em.raw_used.add(stage.col)
        x, shift = f"r_{stage.col}", cat.column(stage.col).base
    else:
        em.val_used.add(stage.col)
        x, shift = f"v_{stage.col}", 0
    lo = None if stage.lo is None else stage.lo - shift
    hi = None if stage.hi is None else stage.hi - shift
    if opt.merge_ranges and lo is not None and hi is not None:
        if opt.const_args:
            k_lo, k_span = em._const(lo), em._const(hi - lo)
            # A negative span (an empty range) must reject every row.
            return f"({k_span} < 0 || (unsigned long long)({x} - {k_lo}) > (unsigned long long){k_span})"
        return f"((unsigned long long)({x} - {_lit(lo)}) > {hi - lo}ull)"
    parts = []
    if lo is not None:
        parts.append(f"{x} < {_bound_text(lo, em)}")
    if hi is not None:
        parts.append(f"{x} > {_bound_text(hi, em)}")
    return "(" + " || ".join(parts) + ")"


def _zone_test(plan: "planner.Plan", em: _Emitter) -> str:
    """C++ condition that is true when a chunk's min/max rules out every row."""
    parts = []
    for stage in plan.stages:
        if stage.col not in plan.zone_columns:
            continue
        if stage.lo is not None:
            parts.append(f"z_{stage.col}[2 * zc + 1] < {_bound_text(stage.lo, em)}")
        if stage.hi is not None:
            parts.append(f"z_{stage.col}[2 * zc] > {_bound_text(stage.hi, em)}")
    return " || ".join(parts)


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


def host_args(kernel: Kernel, cat: Catalog, out: np.ndarray, layout: str | None = None,
              counters: np.ndarray | None = None) -> list:
    """The value for every kernel parameter, as NumPy arrays and scalars.

    ``counters`` is the uint64 array (one entry per ``kernel.columns``) that
    receives unpack counts; needed only when the kernel counts.
    """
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
        elif kind == "zone":
            args.append(cat.zone(p.bind[1]))
        elif kind == "counters":
            args.append(counters)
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
    total = sum(cat.nbytes(name, layout) for name in kernel.columns)
    total += sum(cat.zone(p.bind[1]).nbytes for p in kernel.params if p.bind[0] == "zone")
    return total
