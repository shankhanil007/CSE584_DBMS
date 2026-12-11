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
REDUCTIONS = ("thread", "warp", "block")
ACC_MODES = ("switch", "index")
ZONE_CHECKS = ("chunk", "row")
WARP_MASK = "0xffffffffu"
SHARED_LIMIT = 48 * 1024
KERNEL_NAME = "packed_query"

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
    local_limit: int = 64
    plan: str = "off"
    merge_ranges: bool = False
    zone_skip: bool = False
    count_unpacks: bool = False
    reduce: str = "block"
    split: str = "each"
    acc: str = "switch"
    narrow: bool = False
    zone_check: str = "chunk"

    def __post_init__(self):
        if self.level not in LEVELS:
            raise ValueError(f"level must be one of {LEVELS}, got {self.level!r}")
        if self.encoded_predicates and self.level != "C":
            raise ValueError("encoded_predicates needs the base at code-generation time (level C)")
        if self.plan not in PLANS:
            raise ValueError(f"plan must be one of {PLANS}, got {self.plan!r}")
        if self.plan == "off" and (self.merge_ranges or self.zone_skip):
            raise ValueError("merge_ranges and zone_skip work on planner stages: set plan")
        if self.reduce not in REDUCTIONS:
            raise ValueError(f"reduce must be one of {REDUCTIONS}, got {self.reduce!r}")
        if self.split not in planner.SPLITS:
            raise ValueError(f"split must be one of {planner.SPLITS}, got {self.split!r}")
        if self.zone_check not in ZONE_CHECKS:
            raise ValueError(f"zone_check must be one of {ZONE_CHECKS}, got {self.zone_check!r}")
        if self.acc not in ACC_MODES:
            raise ValueError(f"acc must be one of {ACC_MODES}, got {self.acc!r}")
        if self.plan == "off" and self.split != "each":
            raise ValueError("split works on planner stages: set plan")

    @property
    def label(self) -> str:
        flags = [name for name, on in (("enc", self.encoded_predicates),
                                       ("late", self.late_unpack),
                                       ("args", self.const_args),
                                       (f"plan:{self.plan}", self.plan != "off"),
                                       ("merge", self.merge_ranges),
                                       ("zone", self.zone_skip),
                                       ("zone:row", self.zone_skip and self.zone_check == "row"),
                                       (f"split:{self.split}", self.split != "each"),
                                       ("narrow", self.narrow),
                                       ("count", self.count_unpacks),
                                       (f"red:{self.reduce}", self.reduce != "block"),
                                       (f"acc:{self.acc}", self.acc != "switch")) if on]
        return "+".join([self.level] + flags)


@dataclass(frozen=True)
class Param:
    ctype: str
    name: str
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
    def synchronizes(self) -> bool:
        return uses_sync(self.source)

    @property
    def counted(self) -> bool:
        return any(p.bind[0] == "counters" for p in self.params)

    @property
    def signature(self) -> str:
        code = "\n".join(line for line in self.source.splitlines() if not line.lstrip().startswith("//"))
        return hashlib.sha256(code.encode()).hexdigest()[:16]


def uses_sync(source: str) -> bool:
    return "__shfl_down_sync" in source or "__syncthreads" in source


def _lit32(value: int) -> str:
    return f"{value}u" if 0 <= value < 2**32 else _lit(value)


def narrow_fits(cat: Catalog, columns, level: str) -> bool:
    if cat.n + (1 << 23) >= 2**31:
        return False
    return level != "C" or all(cat.n * cat.column(c).width < 2**32 for c in columns)


def _lit(value: int) -> str:
    if value == -(2**63):
        return "(-0x7fffffffffffffffLL - 1)"
    return f"{value}LL" if value >= 0 else f"({value}LL)"


class _Emitter:

    def __init__(self, cat: Catalog, opt: Options):
        self.cat = cat
        self.opt = opt
        self.raw_used: set[str] = set()
        self.val_used: set[str] = set()
        self.consts: list[int] = []
        self.narrow = False

    def code_const(self, value: int) -> str:
        if self.opt.const_args:
            return self._const(value)
        return _lit32(value) if self.narrow else _lit(value)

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
            self.raw_used.add(e.left.name)
            base = self.cat.column(e.left.name).base
            return f"(r_{e.left.name} {e.op} {self.code_const(e.right.value - base)})"
        return f"({self.expr(e.left)} {e.op} {self._const(e.right.value)})"


def _specialized_reader(name: str, width: int, narrow: bool = False) -> str:
    if narrow:
        return _narrow_reader(name, width)
    head = f"__device__ __forceinline__\nlong long get_{name}(const unsigned long long* data, long long i) {{\n"
    if width == 0:
        return head + "    return 0;  // width 0: every value equals the base\n}\n"
    mask = f"0x{(1 << width) - 1:x}ull"
    body = f"    const unsigned long long bit = (unsigned long long)i * {width};\n"
    if 64 % width == 0:
        body += f"    return (long long)((data[bit >> 6] >> (bit & 63)) & {mask});\n"
    else:
        body += (
            "    const unsigned long long word = bit >> 6, sh = bit & 63;\n"
            "    const unsigned long long v = (data[word] >> sh) | ((data[word + 1] << 1) << (63 - sh));\n"
            f"    return (long long)(v & {mask});\n"
        )
    return head + body + "}\n"


def _narrow_reader(name: str, width: int) -> str:
    head = (f"__device__ __forceinline__\nunsigned int get_{name}(const unsigned long long* data, "
            f"unsigned int i) {{\n")
    if width == 0:
        return head + "    return 0u;  // width 0: every value equals the base\n}\n"
    mask = f"0x{(1 << width) - 1:x}u"
    body = ("    const unsigned int* w = (const unsigned int*)data;\n"
            f"    const unsigned int bit = i * {width}u;\n")
    if 32 % width == 0:
        body += f"    return (w[bit >> 5] >> (bit & 31)) & {mask};\n"
    else:
        body += ("    const unsigned int k = bit >> 5;\n"
                 "    const unsigned long long pair = ((unsigned long long)w[k + 1] << 32) | w[k];\n"
                 f"    return (unsigned int)(pair >> (bit & 31)) & {mask};\n")
    return head + body + "}\n"


def _indent(lines: list[str], levels: int) -> list[str]:
    return ["    " * levels + line for line in lines]


def generate(bound: BoundQuery, cat: Catalog, options: Options = Options(),
             layout: str | None = None) -> Kernel:
    opt = options
    em = _Emitter(cat, opt)
    ngroups, nslots = bound.ngroups, bound.nslots
    local = ngroups * nslots <= opt.local_limit
    plan = None
    if opt.plan != "off":
        plan = planner.make_plan(bound, cat, opt.plan, opt.level, layout_for(opt, layout),
                                 clip=not opt.const_args, zone_skip=opt.zone_skip, split=opt.split)
    columns = planner.kernel_columns(bound, plan)
    narrow = opt.narrow and narrow_fits(cat, columns, opt.level)
    em.narrow = narrow and opt.level == "C"

    steps: list[tuple] = []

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
        for group in plan.stage_groups():
            parts, raw, val = [], set(), set()
            for stage in group:
                capture("stage", lambda st=stage: _stage_fail(st, cat, opt, em))
                _, text, r, v = steps.pop()
                parts.append(text)
                raw |= r
                val |= v
            steps.append(("stage", " | ".join(parts), raw, val))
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
                    rtype = "unsigned int" if narrow else "long long"
                    lines.append(f"const {rtype} r_{name} = get_{name}(d_{name}, i);")
                    lines += count(name)
                    declared_raw.add(name)
                if name in val and name not in declared_val:
                    cast = "(long long)" if narrow else ""
                    lines.append(f"const long long v_{name} = {cast}r_{name} + {_lit(col.base)};")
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
    zone_text = next((text for kind, text, _, _ in steps if kind == "zone"), None)
    if zone_text is not None and opt.zone_check == "row":
        loop.append("const long long zc = i >> chunk_shift;")
        loop.append(f"if ({zone_text}) continue;")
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

    if local:
        def update(a: str, exprs: list) -> list[str]:
            lines = []
            for s, slot in enumerate(bound.slots):
                if slot.func == "count":
                    lines.append(f"{a}[{s}] += 1;")
                elif slot.func == "sum":
                    lines.append(f"{a}[{s}] += {exprs[s]};")
                else:
                    op = "<" if slot.func == "min" else ">"
                    lines.append(f"if ({exprs[s]} {op} {a}[{s}]) {a}[{s}] = {exprs[s]};")
            return lines

        if gid_expr and opt.acc == "switch":
            names = [None if e is None else f"e{s}" for s, e in enumerate(slot_exprs)]
            loop += [f"const long long {n} = {e};" for n, e in zip(names, slot_exprs) if n]
            loop.append(f"switch ({gid_expr}) {{")
            for g in range(ngroups):
                loop.append(f"case {g}: {{")
                loop += _indent(update(f"(acc + {g * nslots})", names), 1)
                loop.append("    break;")
                loop.append("}")
            loop.append("}")
        else:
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

    src: list[str] = [f"// {' '.join(bound.sql.split())}", f"// level {opt.label}", ""]
    if plan is not None:
        src += [f"// {line}" for line in planner.describe(plan).splitlines()] + [""]
    if opt.level == "A":
        src += [GENERIC_UNPACK]
    elif opt.level == "C":
        for name in columns:
            col = cat.column(name)
            src += [f"// {name}: width {col.width}, base {col.base}", _specialized_reader(name, col.width, narrow)]

    arglist = ",\n        ".join(f"{p.ctype} {p.name}" for p in params)
    src += ['extern "C" __global__', f"void {KERNEL_NAME}({arglist}) {{"]
    body: list[str] = []
    if local:
        total = ngroups * nslots
        body.append(f"long long acc[{total}];")
        body.append("#pragma unroll")
        body.append(f"for (int g = 0; g < {ngroups}; ++g) {{")
        for s, slot in enumerate(bound.slots):
            body.append(f"    acc[g * {nslots} + {s}] = {_lit(slot_identity(slot.func))};")
        body.append("}")
    if opt.count_unpacks:
        body += [f"unsigned long long u_{name} = 0;" for name in columns]
    if narrow:
        loop_head = ["const unsigned int stride = gridDim.x * blockDim.x;  // 32-bit: n < 2^31 (catalog)",
                     "for (unsigned int i = blockIdx.x * blockDim.x + threadIdx.x; i < (unsigned int)n; i += stride) {"]
    else:
        loop_head = ["const long long stride = (long long)gridDim.x * blockDim.x;",
                     "for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {"]
        if opt.narrow:
            loop_head.insert(0, "// narrow requested, but the catalog shows 32 bits would not fit: 64-bit")
    if zone_text is not None and opt.zone_check == "chunk":
        t = "unsigned int" if narrow else "long long"
        rows = f"(({t})1 << chunk_shift)"
        loop_head = [f"const {t} nchunks = (({t})n + {rows} - 1) >> chunk_shift;",
                     f"for ({t} zc = blockIdx.x; zc < nchunks; zc += gridDim.x) {{",
                     f"    if ({zone_text}) continue;  // no row of this chunk can pass: skip it whole",
                     f"    const {t} first = zc << chunk_shift;",
                     f"    const {t} last = first + {rows} < ({t})n ? first + {rows} : ({t})n;",
                     f"    for ({t} i = first + threadIdx.x; i < last; i += blockDim.x) {{"]
        body += [*loop_head, *_indent(loop, 2), "    }", "}"]
    else:
        body += [
            *loop_head,
            *_indent(loop, 1),
            "}",
        ]
    if local:
        body += _reduction(bound, opt.reduce)
    if opt.count_unpacks:
        body += [f"if (u_{name}) atomicAdd(cnt + {k}, u_{name});" for k, name in enumerate(columns)]
    src += _indent(body, 1)
    src.append("}")

    return Kernel(KERNEL_NAME, "\n".join(src) + "\n", params, opt, ngroups, nslots, columns, plan)


def _combine(func: str, into: str, other: str) -> str:
    if func in ("count", "sum"):
        return f"{into} += {other};"
    op = "<" if func == "min" else ">"
    return f"if ({other} {op} {into}) {into} = {other};"


def _reduction(bound: BoundQuery, reduce: str) -> list[str]:
    ngroups, nslots, slots = bound.ngroups, bound.nslots, bound.slots
    total = ngroups * nslots
    if reduce == "block" and 32 * total * 8 > SHARED_LIMIT:
        reduce = "warp"

    def flush(indent: str) -> list[str]:
        lines = [f"{indent}for (int g = 0; g < {ngroups}; ++g) {{",
                 f"{indent}    const long long* a = acc + g * {nslots};",
                 f"{indent}    if (a[0] == 0) continue;",
                 f"{indent}    unsigned long long* o = out + g * {nslots};"]
        for s, slot in enumerate(slots):
            if slot.func in ("count", "sum"):
                lines.append(f"{indent}    atomicAdd(o + {s}, (unsigned long long)a[{s}]);")
            else:
                fn = "atomicMin" if slot.func == "min" else "atomicMax"
                lines.append(f"{indent}    {fn}((long long*)(o + {s}), a[{s}]);")
        lines.append(f"{indent}}}")
        return lines

    if reduce == "thread":
        return ["// Add this thread's totals to the shared result, once."] + flush("")

    lines = ["// Combine the totals of the warp's 32 threads; lane 0 ends up with them.",
             "#pragma unroll",
             "for (int d = 16; d > 0; d >>= 1) {",
             "    #pragma unroll",
             f"    for (int g = 0; g < {ngroups}; ++g) {{",
             f"        long long* a = acc + g * {nslots};"]
    for s, slot in enumerate(slots):
        lines.append(f"        {{ const long long e = __shfl_down_sync({WARP_MASK}, a[{s}], d); "
                     f"{_combine(slot.func, f'a[{s}]', 'e')} }}")
    lines += ["    }", "}"]
    if reduce == "warp":
        return lines + ["if ((threadIdx.x & 31) == 0) {"] + flush("    ") + ["}"]

    lines += [
        "// Combine the warps of the block through shared memory; thread 0 adds the block's totals.",
        f"__shared__ long long warp_acc[32 * {total}];  // at most 32 warps per block",
        "if ((threadIdx.x & 31) == 0) {",
        f"    for (int k = 0; k < {total}; ++k) warp_acc[(threadIdx.x >> 5) * {total} + k] = acc[k];",
        "}",
        "__syncthreads();",
        "if (threadIdx.x == 0) {",
        "    for (unsigned int w = 1; w < (blockDim.x >> 5); ++w) {",
        f"        for (int g = 0; g < {ngroups}; ++g) {{",
        f"            long long* a = acc + g * {nslots};",
        f"            const long long* p = warp_acc + w * {total} + g * {nslots};",
    ]
    for s, slot in enumerate(slots):
        lines.append(f"            {_combine(slot.func, f'a[{s}]', f'p[{s}]')}")
    lines += ["        }", "    }"] + flush("    ") + ["}"]
    return lines


def _bound_text(value: int, em: _Emitter) -> str:
    return em._const(value)


def _stage_fail(stage: "planner.Stage", cat: Catalog, opt: Options, em: _Emitter) -> str:
    if opt.level == "C" and opt.encoded_predicates:
        em.raw_used.add(stage.col)
        x, shift = f"r_{stage.col}", cat.column(stage.col).base
    else:
        em.val_used.add(stage.col)
        x, shift = f"v_{stage.col}", 0
    lo = None if stage.lo is None else stage.lo - shift
    hi = None if stage.hi is None else stage.hi - shift
    code32 = em.narrow and x.startswith("r_") and not opt.const_args
    if opt.merge_ranges and lo is not None and hi is not None:
        if code32 and 0 <= lo < 2**32 and 0 <= hi - lo < 2**32:
            return f"((unsigned int)({x} - {lo}u) > {hi - lo}u)"
        if opt.const_args:
            k_lo, k_span = em._const(lo), em._const(hi - lo)
            return f"({k_span} < 0 || (unsigned long long)({x} - {k_lo}) > (unsigned long long){k_span})"
        return f"((unsigned long long)({x} - {_lit(lo)}) > {hi - lo}ull)"
    parts = []
    bound_text = em.code_const if code32 else (lambda v: _bound_text(v, em))
    if lo is not None:
        parts.append(f"{x} < {bound_text(lo)}")
    if hi is not None:
        parts.append(f"{x} > {bound_text(hi)}")
    return "(" + " || ".join(parts) + ")"


def _zone_test(plan: "planner.Plan", em: _Emitter) -> str:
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
    layout = layout_for(kernel.options, layout)
    total = sum(cat.nbytes(name, layout) for name in kernel.columns)
    total += sum(cat.zone(p.bind[1]).nbytes for p in kernel.params if p.bind[0] == "zone")
    return total
