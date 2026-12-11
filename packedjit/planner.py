from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog
from .numpy_ref import evaluate
from .sqlfront import BoundQuery, Cmp, Col, Const, Logic, columns_of

ORDERS = ("sql", "selectivity", "rank", "warp")
SPLITS = ("each", "warp")
SPLIT_KEEP = 0.5
WARP = 32
SAMPLE_CHUNKS = 4096
MAX_PERMUTE = 7


@dataclass(frozen=True)
class Stage:

    col: str
    lo: int | None
    hi: int | None
    est_sel: float
    bits: float

    @property
    def empty(self) -> bool:
        return self.lo is not None and self.hi is not None and self.lo > self.hi


@dataclass(frozen=True)
class Plan:
    order: str
    stages: tuple[Stage, ...]
    residual: object
    never: bool
    always_true: tuple[str, ...]
    est_thread_bits: float
    est_warp_bits: float
    zone_columns: tuple[str, ...] = ()
    groups: tuple[int, ...] = ()
    warp_reach: tuple[float, ...] = ()

    @property
    def stage_columns(self) -> list[str]:
        return [s.col for s in self.stages]

    def stage_groups(self) -> list[list[Stage]]:
        groups = self.groups or tuple(range(len(self.stages)))
        out: list[list[Stage]] = []
        for stage, g in zip(self.stages, groups):
            if g == len(out):
                out.append([])
            out[g].append(stage)
        return out


def read_bits(cat: Catalog, name: str, level: str, layout: str | None = None) -> float:
    col = cat.column(name)
    if level == "P":
        return 32.0 if col.plain_dtype == "int32" else 64.0
    if layout == "chunked":
        return float(cat.chunked(name)[1][:, 2].mean())
    return float(col.width)


def _conjuncts(where) -> list:
    if where is None:
        return []
    if isinstance(where, Logic) and where.op == "and":
        return list(where.args)
    return [where]


def _as_range(e):
    if not (isinstance(e, Cmp) and isinstance(e.left, Col) and isinstance(e.right, Const)):
        return None
    c = e.right.value
    return {
        "<": (e.left.name, None, c - 1),
        "<=": (e.left.name, None, c),
        ">": (e.left.name, c + 1, None),
        ">=": (e.left.name, c, None),
        "==": (e.left.name, c, c),
    }.get(e.op)


def estimate_selectivity(lo: int | None, hi: int | None, vmin: int, vmax: int) -> float:
    low = vmin if lo is None else max(lo, vmin)
    high = vmax if hi is None else min(hi, vmax)
    if high < low:
        return 0.0
    return (high - low + 1) / (vmax - vmin + 1)


def chunk_selectivity(stage: Stage, cat: Catalog) -> np.ndarray:
    zone = cat.zone(stage.col)
    return _pass_fraction(stage, zone[:, 0], zone[:, 1])


def _pass_fraction(stage: Stage, zmin: np.ndarray, zmax: np.ndarray) -> np.ndarray:
    low = zmin if stage.lo is None else np.maximum(stage.lo, zmin)
    high = zmax if stage.hi is None else np.minimum(stage.hi, zmax)
    sel = (high - low + 1) / (zmax - zmin + 1)
    return np.clip(sel, 0.0, 1.0)


def warp_prob(p: np.ndarray | float) -> np.ndarray | float:
    return 1.0 - (1.0 - p) ** WARP


def thread_cost(stages) -> float:
    alive, total = 1.0, 0.0
    for s in stages:
        total += s.bits * alive
        alive *= s.est_sel
    return total


def warp_cost(stages, sels: dict[str, np.ndarray], weights: np.ndarray,
              zone_skip: bool = False, groups=None) -> float:
    if not stages:
        return 0.0
    groups = tuple(range(len(stages))) if groups is None else groups
    alive = np.ones_like(weights)
    total = np.zeros_like(weights)
    reach = warp_prob(alive)
    for k, s in enumerate(stages):
        if k == 0 or groups[k] != groups[k - 1]:
            reach = warp_prob(alive)
        total += s.bits * reach
        alive = alive * sels[s.col]
    if zone_skip:
        total[_dead_chunks(stages, sels)] = 0.0
    return float((total * weights).sum() / weights.sum())


def _dead_chunks(stages, sels: dict[str, np.ndarray]) -> np.ndarray:
    dead = np.zeros(next(iter(sels.values())).shape, dtype=bool) if sels else np.zeros(0, dtype=bool)
    for s in stages:
        dead |= sels[s.col] <= 0.0
    return dead


def warp_reach(stages, sels: dict[str, np.ndarray], weights: np.ndarray,
               zone_skip: bool = False) -> list[float]:
    if not stages:
        return []
    w = weights.astype(float).copy()
    if zone_skip:
        w[_dead_chunks(stages, sels)] = 0.0
    if w.sum() <= 0:
        return [0.0] * len(stages)
    alive = np.ones_like(w)
    out = []
    for s in stages:
        out.append(float((warp_prob(alive) * w).sum() / w.sum()))
        alive = alive * sels[s.col]
    return out


def group_stages(reach: list[float], split: str = "each") -> tuple[int, ...]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, got {split!r}")
    if split == "each":
        return tuple(range(len(reach)))
    groups, g, start = [], -1, 0.0
    for k, r in enumerate(reach):
        if k == 0 or (start > 0.0 and r <= SPLIT_KEEP * start):
            g, start = g + 1, r
        groups.append(g)
    return tuple(groups)


def _chunk_weights(cat: Catalog) -> np.ndarray:
    rows = 1 << cat.chunk_shift
    w = np.full(cat.nchunks, float(rows))
    w[-1] = cat.n - rows * (cat.nchunks - 1) if cat.n else 1.0
    return w


class WarpModel:

    def __init__(self, stages, cat: Catalog, zone_skip: bool = False, sample_chunks: int | None = None):
        sample_chunks = sample_chunks or SAMPLE_CHUNKS
        self.stages = list(stages)
        self.bit = {s.col: 1 << i for i, s in enumerate(self.stages)}
        n, rows = cat.nchunks, 1 << cat.chunk_shift
        bounds = [cat.zone_bounds(s.col) for s in self.stages]
        self.zone_ok = {}
        live = None
        for s, (zmin, zmax) in zip(self.stages, bounds):
            ok = np.ones(zmin.shape, dtype=bool)
            if s.lo is not None:
                ok &= zmax >= s.lo
            if s.hi is not None:
                ok &= zmin <= s.hi
            self.zone_ok[s.col] = bool(ok.all())
            if zone_skip and (s.empty or not self.zone_ok[s.col]):
                ok = np.broadcast_to(ok & (not s.empty), (n,))
                live = ok.copy() if live is None else live & ok
        chunks = None if live is None else np.flatnonzero(live)
        count = n if chunks is None else chunks.size
        last = cat.n - rows * (n - 1) if cat.n else 1
        self.total = float(rows * (n - 1) + last)
        self.live = float(rows * count)
        if live is None or live[-1]:
            self.live -= rows - last
        weights = np.full(count, float(rows))
        if count and (live is None or live[-1]):
            weights[-1] = last
        if count > sample_chunks:
            pick = (np.arange(sample_chunks) * count + count // 2) // sample_chunks
            chunks = pick if chunks is None else chunks[pick]
            weights = np.full(sample_chunks, self.live / sample_chunks)
        self.weights = weights
        self.sels = []
        for s, (zmin, zmax) in zip(self.stages, bounds):
            if zmin.size == 1:
                self.sels.append(float(_pass_fraction(s, zmin, zmax)[0]))
            else:
                self.sels.append(_pass_fraction(s, zmin, zmax) if chunks is None
                                 else _pass_fraction(s, zmin[chunks], zmax[chunks]))
        self._alive: dict[int, object] = {0: 1.0}
        self._rows: dict[int, float] = {}

    def _share(self, mask: int):
        if mask not in self._alive:
            low = mask & -mask
            self._alive[mask] = self._share(mask ^ low) * self.sels[low.bit_length() - 1]
        return self._alive[mask]

    def alive_rows(self, mask: int) -> float:
        if mask not in self._rows:
            p = self._share(mask)
            self._rows[mask] = (float(warp_prob(p) * self.live) if isinstance(p, float)
                                else float(np.dot(_warp_prob_fast(p), self.weights)))
        return self._rows[mask]

    def reach(self, order) -> list[float]:
        if self.live <= 0:
            return [0.0] * len(order)
        out, mask = [], 0
        for s in order:
            out.append(self.alive_rows(mask) / self.live)
            mask |= self.bit[s.col]
        return out

    def cost(self, order, groups) -> float:
        bits, mask, rows = 0.0, 0, 0.0
        for k, s in enumerate(order):
            if k == 0 or groups[k] != groups[k - 1]:
                rows = self.alive_rows(mask)
            bits += s.bits * rows
            mask |= self.bit[s.col]
        return bits / self.total

    def best_order(self, start, split: str) -> list[Stage]:
        groups = group_stages(self.reach(start), split)
        best, best_cost, best_tests = list(start), self.cost(start, groups), groups[-1] + 1
        n, live = len(start), self.live or 1.0
        path: list[Stage] = []

        def walk(mask: int, bits: float, rows: float, reach0: float, tests: int):
            nonlocal best, best_cost, best_tests
            if len(path) == n:
                cost = bits / self.total
                if cost < best_cost - 1e-12 or (abs(cost - best_cost) <= 1e-12 and tests < best_tests):
                    best, best_cost, best_tests = list(path), cost, tests
                return
            here = self.alive_rows(mask)
            reach = here / live
            if not path or split == "each" or (reach0 > 0.0 and reach <= SPLIT_KEEP * reach0):
                rows, reach0, tests = here, reach, tests + 1
            for s in start:
                if mask & self.bit[s.col]:
                    continue
                total = bits + s.bits * rows
                if total / self.total > best_cost + 1e-12:
                    continue
                path.append(s)
                walk(mask | self.bit[s.col], total, rows, reach0, tests)
                path.pop()

        walk(0, 0.0, 0.0, 0.0, 0)
        return best


def _warp_prob_fast(p: np.ndarray) -> np.ndarray:
    q = 1.0 - p
    for _ in range(5):
        np.multiply(q, q, out=q)
    return np.subtract(1.0, q, out=q)


def order_stages(stages: list[Stage], order: str, cat: Catalog, zone_skip: bool = False,
                 split: str = "each", model: WarpModel | None = None) -> list[Stage]:
    if order == "sql":
        return list(stages)
    if order == "selectivity":
        return sorted(stages, key=lambda s: s.est_sel)
    by_rank = sorted(stages, key=lambda s: s.bits / (1.0 - s.est_sel) if s.est_sel < 1.0 else float("inf"))
    if order == "rank" or len(stages) < 2:
        return by_rank
    if order == "warp":
        if len(stages) > MAX_PERMUTE:
            return by_rank
        return (model or WarpModel(stages, cat, zone_skip)).best_order(by_rank, split)
    raise ValueError(f"order must be one of {ORDERS}, got {order!r}")


def make_plan(bound: BoundQuery, cat: Catalog, order: str = "warp", level: str = "C",
              layout: str | None = None, clip: bool = True, zone_skip: bool = False,
              split: str = "each") -> Plan:
    if order not in ORDERS:
        raise ValueError(f"order must be one of {ORDERS}, got {order!r}")
    ranges: dict[str, list] = {}
    residual = []
    for conj in _conjuncts(bound.where):
        r = _as_range(conj)
        if r is None:
            residual.append(conj)
            continue
        name, lo, hi = r
        cur = ranges.setdefault(name, [None, None])
        if lo is not None:
            cur[0] = lo if cur[0] is None else max(cur[0], lo)
        if hi is not None:
            cur[1] = hi if cur[1] is None else min(cur[1], hi)

    stages, always_true, never = [], [], False
    for name, (lo, hi) in ranges.items():
        col = cat.column(name)
        sel = estimate_selectivity(lo, hi, col.min, col.max)
        if clip:
            if lo is not None and lo <= col.min:
                lo = None
            if hi is not None and hi >= col.max:
                hi = None
            if sel == 0.0:
                never = True
            if lo is None and hi is None:
                always_true.append(name)
                continue
        stages.append(Stage(name, lo, hi, sel, read_bits(cat, name, level, layout)))

    model = WarpModel(stages, cat, zone_skip)
    stages = order_stages(stages, order, cat, zone_skip, split, model)
    res = None if not residual else residual[0] if len(residual) == 1 else Logic("and", tuple(residual))
    zone_cols = tuple(s.col for s in stages
                      if not clip or not model.zone_ok[s.col])
    reach = model.reach(stages)
    groups = group_stages(reach, split)
    return Plan(order, tuple(stages), res, never, tuple(always_true),
                thread_cost(stages), model.cost(stages, groups), zone_cols, groups, tuple(reach))


def accumulation_columns(bound: BoundQuery) -> list[str]:
    cols: list[str] = []
    for g in bound.groups:
        if g.col not in cols:
            cols.append(g.col)
    for s in bound.slots:
        for c in columns_of(s.expr):
            if c not in cols:
                cols.append(c)
    return cols


def kernel_columns(bound: BoundQuery, plan: Plan | None) -> list[str]:
    if plan is None:
        return bound.columns
    cols = plan.stage_columns if not plan.never else []
    for c in (columns_of(plan.residual) if plan.residual is not None else []) + accumulation_columns(bound):
        if c not in cols:
            cols.append(c)
    return cols


@dataclass
class Work:

    n: int
    bits: dict[str, float]
    reads: dict[str, int]
    warp_reads: dict[str, int]
    ngroups: int
    chunks_skipped: int
    nchunks: int
    passed: int

    @property
    def values_per_row(self) -> float:
        return sum(self.reads.values()) / self.n if self.n else 0.0

    @property
    def thread_bits_per_row(self) -> float:
        return sum(self.reads[c] * self.bits[c] for c in self.reads) / self.n if self.n else 0.0

    @property
    def warp_values_per_row(self) -> float:
        return sum(self.warp_reads.values()) / self.ngroups if self.ngroups else 0.0

    @property
    def warp_bits_per_row(self) -> float:
        if not self.ngroups:
            return 0.0
        return sum(self.warp_reads[c] * self.bits[c] for c in self.warp_reads) / self.ngroups


def _zone_ok(stage: Stage, cat: Catalog) -> np.ndarray:
    zone = cat.zone(stage.col)
    ok = np.ones(zone.shape[0], dtype=bool)
    if stage.lo is not None:
        ok &= zone[:, 1] >= stage.lo
    if stage.hi is not None:
        ok &= zone[:, 0] <= stage.hi
    return ok


def zone_alive(plan: Plan, cat: Catalog) -> np.ndarray:
    alive = np.ones(cat.nchunks, dtype=bool)
    for s in plan.stages:
        if s.col in plan.zone_columns:
            alive &= _zone_ok(s, cat)
    return alive


def simulate(bound: BoundQuery, cat: Catalog, plan: Plan | None, late_unpack: bool,
             zone_skip: bool = False, level: str = "C", layout: str | None = None) -> Work:
    n = cat.n
    cols = kernel_columns(bound, plan)
    bits = {c: read_bits(cat, c, level, layout) for c in cols}
    reads = {c: 0 for c in cols}
    warp_reads = {c: 0 for c in cols}
    ngroups = (n + WARP - 1) // WARP
    pad = ngroups * WARP - n
    values: dict[str, np.ndarray] = {}
    done: set[str] = set()

    def value(c):
        if c not in values:
            values[c] = cat.decode(c, "plain")
        return values[c]

    def read(names, alive):
        cnt = int(alive.sum())
        groups = int(np.pad(alive, (0, pad)).reshape(-1, WARP).any(axis=1).sum()) if cnt else 0
        for c in names:
            if c not in done:
                done.add(c)
                reads[c] += cnt
                warp_reads[c] += groups

    alive = np.ones(n, dtype=bool)
    skipped = 0
    if plan is None:
        if not late_unpack:
            read(cols, alive)
        if bound.where is not None:
            read(bound.filter_columns, alive)
            alive &= evaluate(bound.where, {c: value(c) for c in bound.filter_columns}, n)
    elif plan.never:
        alive[:] = False
    else:
        if zone_skip and plan.zone_columns:
            chunk_ok = zone_alive(plan, cat)
            skipped = int((~chunk_ok).sum())
            alive &= np.repeat(chunk_ok, 1 << cat.chunk_shift)[:n]
        if not late_unpack:
            read([c for c in cols if c not in plan.stage_columns], alive)
        for group in plan.stage_groups():
            read([s.col for s in group], alive)
            for s in group:
                v = value(s.col)
                if s.lo is not None:
                    alive &= v >= s.lo
                if s.hi is not None:
                    alive &= v <= s.hi
        if plan.residual is not None:
            rcols = columns_of(plan.residual)
            read(rcols, alive)
            alive &= evaluate(plan.residual, {c: value(c) for c in rcols}, n)
    read(cols, alive)
    return Work(n, bits, reads, warp_reads, ngroups, skipped, cat.nchunks, int(alive.sum()))


def describe(plan: Plan) -> str:
    lines = [f"order: {plan.order}"]
    if plan.never:
        lines.append("no row can pass: a filter's range lies outside the column's min/max")
    groups = plan.groups or tuple(range(len(plan.stages)))
    reach = plan.warp_reach or (None,) * len(plan.stages)
    for i, (s, g, r) in enumerate(zip(plan.stages, groups, reach), 1):
        lo = "-inf" if s.lo is None else s.lo
        hi = "+inf" if s.hi is None else s.hi
        warps = "" if r is None else f"  warps reaching {r:.0%}"
        lines.append(f"stage {i}: {s.col} in [{lo}, {hi}]  est. pass {s.est_sel:.2%}  {s.bits:g} bits"
                     f"  test {g + 1}{warps}")
    if plan.always_true:
        lines.append("dropped (always true by min/max): " + ", ".join(plan.always_true))
    if plan.residual is not None:
        lines.append("residual: tested after the stages")
    if plan.zone_columns:
        lines.append("zone maps can skip chunks on: " + ", ".join(plan.zone_columns))
    lines.append(f"model: {plan.est_thread_bits:.2f} filter bits/row per thread, "
                 f"{plan.est_warp_bits:.2f} per warp")
    return "\n".join(lines)
