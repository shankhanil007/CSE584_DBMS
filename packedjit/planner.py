"""Encoding-aware planner: decides how a generated kernel filters and unpacks.

It uses only catalog facts (per-column min, max, base and bit width, and the
per-chunk min/max zone maps), never the data itself. The five rules from the
project proposal map onto this module and codegen.py as follows:

1. Order filters by cost (``Options.plan``). Each range filter becomes a
   *stage*: the kernel unpacks one column, tests it, and drops the row before
   touching the next column. Orders:

   - ``sql``          the order the filters appear in the query (no planning)
   - ``selectivity``  most selective first (the midterm prototype's rule)
   - ``rank``         per-thread cost: minimise expected bits unpacked per row,
                      which sorts stages by ``bits / (1 - selectivity)``
                      (Hellerstein's predicate rank)
   - ``warp``         per-warp cost: a warp of 32 threads reads a column if any
                      of its rows is still alive. Estimated per chunk from the
                      zone maps, so it sees clustering (sorted data) as well
                      as random order (shuffled data).

2. Merge two bounds into one unsigned test (``Options.merge_ranges``).
   ``lo <= x && x <= hi`` becomes ``(unsigned)(x - lo) <= hi - lo``.
   Range filters on the same column are always intersected into one stage.
3. Packed constants (``Options.encoded_predicates``): bounds are moved into
   the packed domain (``bound - base``) and the test reads packed codes.
4. Late unpack (``Options.late_unpack``): columns that are not filtered are
   unpacked only for rows that pass every stage.
5. Block skip (``Options.zone_skip``): a chunk whose min/max cannot pass a
   stage is skipped without reading any column. Only stages whose zone map
   actually rules out a chunk are checked; on TPC-H's own row order that is
   usually none, so the check costs nothing there.

Splitting stages (``Options.split``), a refinement of rule 1 added after the
second GPU run (SF 10, 2026-11-29):

- ``each``  every stage is its own test: unpack, test, drop, then the next
            column. This is what rules 1-5 did in both GPU runs.
- ``warp``  consecutive stages are tested together (their columns are read
            first, then one branch-free test) unless starting a new test
            removes at least half of the warps that reached the current one
            (``SPLIT_KEEP``). A separate test only saves reads when whole
            warps drop out, while every test makes the next column's load
            wait for the previous comparison. On the GPU, staging was about
            13% slower than one test on unclustered rows, where nearly every
            warp still needs every column, and faster on sorted rows, where
            whole warps drop out. The 0.5 threshold is calibrated on that
            run's 2-filter queries (one split decision each): splitting won
            when at most 50% of warps still needed the second column and
            lost when 90% or more did. This is the classic branching against
            no-branching choice for conjunctions (Ross, "Selection conditions
            in main memory", ACM TODS 2004), decided per warp from zone maps.

Filters that are not a range on one column (OR, NOT, <>, column against
column, arithmetic) stay in a *residual* predicate, tested after the stages.

``simulate`` counts exactly what a generated kernel reads, per thread and
per warp, by walking the same schedule the code generator emits. In the
generated grid-stride loop a warp always covers 32 consecutive rows starting
at a multiple of 32, so the per-warp counts match the GPU (unless the CUDA
compiler moves loads across branches, which only a GPU profile can show).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .catalog import Catalog
from .numpy_ref import evaluate
from .sqlfront import BoundQuery, Cmp, Col, Const, Logic, columns_of

ORDERS = ("sql", "selectivity", "rank", "warp")
SPLITS = ("each", "warp")
SPLIT_KEEP = 0.5  # split only if at most this share of the group's warps reaches the next stage
WARP = 32
SAMPLE_CHUNKS = 4096  # the warp model is evaluated on at most this many chunks (4 Mi rows)
MAX_PERMUTE = 7  # exhaustive search over stage orders up to 7! = 5040


# -- plan ----------------------------------------------------------------------


@dataclass(frozen=True)
class Stage:
    """One range filter: ``lo <= col <= hi`` on logical values.

    ``lo`` or ``hi`` is None when that side needs no test (the query has no
    such bound, or the catalog shows every value already satisfies it).
    """

    col: str
    lo: int | None
    hi: int | None
    est_sel: float  # estimated fraction of rows passing, from catalog min/max
    bits: float  # bits unpacked per row when this column is read

    @property
    def empty(self) -> bool:
        return self.lo is not None and self.hi is not None and self.lo > self.hi


@dataclass(frozen=True)
class Plan:
    order: str
    stages: tuple[Stage, ...]
    residual: object  # boolean expression tested after the stages, or None
    never: bool  # some stage can never pass, so no row qualifies
    always_true: tuple[str, ...]  # columns whose filter the catalog proves always true
    est_thread_bits: float  # model estimate for this order, filters only
    est_warp_bits: float
    zone_columns: tuple[str, ...] = ()  # stages whose zone map rules out some chunk
    groups: tuple[int, ...] = ()  # per stage, the test it belongs to (consecutive, from 0)
    warp_reach: tuple[float, ...] = ()  # per stage, estimated share of warps that reach it

    @property
    def stage_columns(self) -> list[str]:
        return [s.col for s in self.stages]

    def stage_groups(self) -> list[list[Stage]]:
        """Stages in test order, consecutive stages of one test together."""
        groups = self.groups or tuple(range(len(self.stages)))
        out: list[list[Stage]] = []
        for stage, g in zip(self.stages, groups):
            if g == len(out):
                out.append([])
            out[g].append(stage)
        return out


def read_bits(cat: Catalog, name: str, level: str, layout: str | None = None) -> float:
    """Bits a kernel reads per value of a column."""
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
    """``(column, lo, hi)`` for a single-column range test, else None."""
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
    """Fraction of ``[vmin, vmax]`` inside ``[lo, hi]``, assuming a uniform spread."""
    low = vmin if lo is None else max(lo, vmin)
    high = vmax if hi is None else min(hi, vmax)
    if high < low:
        return 0.0
    return (high - low + 1) / (vmax - vmin + 1)


def chunk_selectivity(stage: Stage, cat: Catalog) -> np.ndarray:
    """Estimated pass fraction of a stage in every chunk, from the zone map."""
    zone = cat.zone(stage.col)
    return _pass_fraction(stage, zone[:, 0], zone[:, 1])


def _pass_fraction(stage: Stage, zmin: np.ndarray, zmax: np.ndarray) -> np.ndarray:
    low = zmin if stage.lo is None else np.maximum(stage.lo, zmin)
    high = zmax if stage.hi is None else np.minimum(stage.hi, zmax)
    sel = (high - low + 1) / (zmax - zmin + 1)
    return np.clip(sel, 0.0, 1.0)


def warp_prob(p: np.ndarray | float) -> np.ndarray | float:
    """Chance that a warp of 32 rows, each alive with chance p, has one alive."""
    return 1.0 - (1.0 - p) ** WARP


def thread_cost(stages) -> float:
    """Expected bits per row for the filters, per thread (independent filters)."""
    alive, total = 1.0, 0.0
    for s in stages:
        total += s.bits * alive
        alive *= s.est_sel
    return total


def warp_cost(stages, sels: dict[str, np.ndarray], weights: np.ndarray,
              zone_skip: bool = False, groups=None) -> float:
    """Expected bits per row for the filters, per warp, averaged over chunks.

    With ``groups``, the stages of one test are read together: a warp that
    reaches the test reads all of their columns.
    """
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
    """Per stage, the estimated share of warps with a row still alive there.

    A warp has to read a stage's column only if one of its 32 rows is still
    alive. Chunks that block skipping drops never reach any stage.
    """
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
    """Which stages share one test (see the module docstring, "Splitting stages").

    ``each`` gives every stage its own test. ``warp`` starts a new test only
    where at most ``SPLIT_KEEP`` of the warps that reached the current test
    still reach the next stage, so the split drops at least half of them.
    """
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
    """The warp model's numbers for one set of stages, shared by every order of them.

    ``warp_reach`` and ``warp_cost`` state the model; this computes the same
    values faster. The share of warps alive when a stage runs depends only on
    *which* stages ran before it, not on their order, so one number per subset
    of stages (``alive_rows``) gives the reach and the cost of every order:
    at most 2^k passes over the chunks instead of about 2k per order (k!
    orders). Searching the orders is then scalar arithmetic. Chunks that block
    skipping drops are removed first (exactly), and a column with the same
    min/max in every chunk counts as one number. With more than
    ``sample_chunks`` chunks left, the model is evaluated on that many, evenly
    spaced (so in proportion to how the data is laid out); with fewer it is exact.
    """

    def __init__(self, stages, cat: Catalog, zone_skip: bool = False, sample_chunks: int | None = None):
        sample_chunks = sample_chunks or SAMPLE_CHUNKS
        self.stages = list(stages)
        self.bit = {s.col: 1 << i for i, s in enumerate(self.stages)}
        n, rows = cat.nchunks, 1 << cat.chunk_shift
        bounds = [cat.zone_bounds(s.col) for s in self.stages]
        self.zone_ok = {}  # per stage, can every chunk pass its zone check?
        live = None  # chunks that block skipping keeps (None: all of them)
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
        self._alive: dict[int, object] = {0: 1.0}  # per chunk, the share of rows that pass these stages
        self._rows: dict[int, float] = {}

    def _share(self, mask: int):
        if mask not in self._alive:
            low = mask & -mask
            self._alive[mask] = self._share(mask ^ low) * self.sels[low.bit_length() - 1]
        return self._alive[mask]

    def alive_rows(self, mask: int) -> float:
        """Rows in warps with a row alive after the stages in ``mask`` (a bit set)."""
        if mask not in self._rows:
            p = self._share(mask)
            self._rows[mask] = (float(warp_prob(p) * self.live) if isinstance(p, float)
                                else float(np.dot(_warp_prob_fast(p), self.weights)))
        return self._rows[mask]

    def reach(self, order) -> list[float]:
        """Same as ``warp_reach``."""
        if self.live <= 0:
            return [0.0] * len(order)
        out, mask = [], 0
        for s in order:
            out.append(self.alive_rows(mask) / self.live)
            mask |= self.bit[s.col]
        return out

    def cost(self, order, groups) -> float:
        """Same as ``warp_cost``."""
        bits, mask, rows = 0.0, 0, 0.0
        for k, s in enumerate(order):
            if k == 0 or groups[k] != groups[k - 1]:
                rows = self.alive_rows(mask)
            bits += s.bits * rows
            mask |= self.bit[s.col]
        return bits / self.total

    def best_order(self, start, split: str) -> list[Stage]:
        """The cheapest order; of equally cheap ones the one with fewer tests.

        Walks the orders of ``start`` in ``itertools.permutations`` order,
        stage by stage, and drops a prefix once its cost alone exceeds the
        best complete order (later stages only add cost).
        """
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
            # The rule of group_stages, one stage at a time.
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
    """``warp_prob`` by five squarings (2^5 = 32 rows); ``**`` is about 5x slower."""
    q = 1.0 - p
    for _ in range(5):
        np.multiply(q, q, out=q)
    return np.subtract(1.0, q, out=q)


def order_stages(stages: list[Stage], order: str, cat: Catalog, zone_skip: bool = False,
                 split: str = "each", model: WarpModel | None = None) -> list[Stage]:
    """Put stages in the order the chosen rule prefers. Ties keep query order.

    The ``warp`` order minimises the warp model's bits. With ``split="warp"``
    each candidate order is costed with the tests it would be grouped into,
    and of equally cheap orders the one with fewer tests wins.
    """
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
    """Split the WHERE clause into ordered range stages and a residual.

    ``clip`` lets the catalog remove bounds every value already satisfies.
    It is turned off when constants are kernel arguments, so that the kernel
    text depends only on the query's shape and one kernel serves any
    constants. ``split`` decides which stages share one test.
    """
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
        # Without clipping an empty range stays a stage: the kernel must keep
        # the same shape for any constants, and the test itself rejects every row.
        stages.append(Stage(name, lo, hi, sel, read_bits(cat, name, level, layout)))

    model = WarpModel(stages, cat, zone_skip)
    stages = order_stages(stages, order, cat, zone_skip, split, model)
    res = None if not residual else residual[0] if len(residual) == 1 else Logic("and", tuple(residual))
    # Without clipping the kernel must work for any constants, so it checks
    # every stage's zone map; otherwise only those that rule out a chunk.
    zone_cols = tuple(s.col for s in stages
                      if not clip or not model.zone_ok[s.col])
    reach = model.reach(stages)
    groups = group_stages(reach, split)
    return Plan(order, tuple(stages), res, never, tuple(always_true),
                thread_cost(stages), model.cost(stages, groups), zone_cols, groups, tuple(reach))


# -- what a kernel reads ---------------------------------------------------------


def accumulation_columns(bound: BoundQuery) -> list[str]:
    """Columns the GROUP BY and the aggregates read."""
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
    """Columns a kernel reads, in the order it first needs them."""
    if plan is None:
        return bound.columns
    cols = plan.stage_columns if not plan.never else []
    for c in (columns_of(plan.residual) if plan.residual is not None else []) + accumulation_columns(bound):
        if c not in cols:
            cols.append(c)
    return cols


@dataclass
class Work:
    """What one kernel reads, counted exactly over the data."""

    n: int
    bits: dict[str, float]  # bits per value read, per column
    reads: dict[str, int]  # values read per column (per thread)
    warp_reads: dict[str, int]  # 32-row groups that read the column
    ngroups: int  # 32-row groups in the table
    chunks_skipped: int
    nchunks: int
    passed: int  # rows that reach the aggregation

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
        """Bits per row moved when a warp reads a column for all its 32 rows."""
        if not self.ngroups:
            return 0.0
        return sum(self.warp_reads[c] * self.bits[c] for c in self.warp_reads) / self.ngroups


def _zone_ok(stage: Stage, cat: Catalog) -> np.ndarray:
    """Per chunk: can any row pass this stage, judging by its zone map?"""
    zone = cat.zone(stage.col)
    ok = np.ones(zone.shape[0], dtype=bool)
    if stage.lo is not None:
        ok &= zone[:, 1] >= stage.lo
    if stage.hi is not None:
        ok &= zone[:, 0] <= stage.hi
    return ok


def zone_alive(plan: Plan, cat: Catalog) -> np.ndarray:
    """Per chunk: can any row pass every checked stage?"""
    alive = np.ones(cat.nchunks, dtype=bool)
    for s in plan.stages:
        if s.col in plan.zone_columns:
            alive &= _zone_ok(s, cat)
    return alive


def simulate(bound: BoundQuery, cat: Catalog, plan: Plan | None, late_unpack: bool,
             zone_skip: bool = False, level: str = "C", layout: str | None = None) -> Work:
    """Count the values a generated kernel reads. Mirrors codegen.generate."""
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
            read([s.col for s in group], alive)  # one test reads all of its columns first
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
    read(cols, alive)  # the aggregation reads whatever is left
    return Work(n, bits, reads, warp_reads, ngroups, skipped, cat.nchunks, int(alive.sum()))


def describe(plan: Plan) -> str:
    """A short human-readable account of a plan."""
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
