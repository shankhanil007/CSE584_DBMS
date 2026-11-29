"""Planner regret: how far is the planner's filter order from the best order?

The planner picks the filter order using only the catalog (min/max and zone
maps). To check how good that choice is, we try every possible order, count
exactly how many bits each one reads (with planner.simulate), and take the
cheapest one as the best. Regret = bits read by the planner's order minus
bits read by the best order. We look at per thread and per warp separately
because the best order is not the same for both.

We also test the planner when its statistics are wrong:

- drift: min/max of the filter columns are made wider by a random amount
  (up to drift * range on each side), like old statistics.
- stats: plan with another catalog, for example zone maps from sorted data
  when the data is actually shuffled.
- skewed data (skewed_catalog): values are pushed toward the column minimum
  with min + span * ((v - min) / span) ** theta. Min and max do not change,
  so the planner still thinks the data is uniform, but the real pass rates
  are different from its estimates.

Block skipping always uses the real zone maps, so answers stay correct.
Wrong statistics only change which order the planner picks. All counts are
exact and do not depend on the hardware.
"""

from __future__ import annotations

import dataclasses
import itertools
import random

import numpy as np

from . import planner
from . import catalog as catalog_mod
from .catalog import Catalog
from .planner import MAX_PERMUTE, Plan
from .sqlfront import BoundQuery


class PlanningStats:
    """Catalog used only for planning, with some min/max values changed.
    Everything else comes from the real catalog."""

    def __init__(self, base, minmax: dict[str, tuple[int, int]] | None = None):
        self._base = base
        self._minmax = dict(minmax or {})

    def column(self, name: str):
        col = self._base.column(name)
        if name in self._minmax:
            lo, hi = self._minmax[name]
            col = dataclasses.replace(col, min=lo, max=hi)
        return col

    def __getattr__(self, attr):
        return getattr(self._base, attr)


def drifted_stats(cat: Catalog, columns, drift: float, seed: int = 0) -> PlanningStats:
    """Make min/max wider by up to drift * range on each side."""
    if drift < 0:
        raise ValueError("drift must be >= 0")
    rng = random.Random(seed)
    minmax = {}
    for name in columns:
        col = cat.column(name)
        span = col.max - col.min + 1
        minmax[name] = (col.min - int(rng.uniform(0, drift) * span),
                        col.max + int(rng.uniform(0, drift) * span))
    return PlanningStats(cat, minmax)


SKEW_KINDS = ("int", "decimal", "date")


def skewed_catalog(cat: Catalog, out_dir, columns, theta: float = 3.0) -> Catalog:
    """Save a copy of the data with these columns skewed toward the minimum.
    There is no DuckDB copy, so query --check does not work on it. regret
    does not need it because it only counts reads and checks that every
    order passes the same rows."""
    if theta <= 0:
        raise ValueError("theta must be > 0")
    columns = set(columns)
    raw = {}
    for name, col in cat.columns.items():
        values = cat.plain(name).astype(np.int64)
        if name in columns:
            if col.kind not in SKEW_KINDS:
                raise ValueError(f"cannot skew {col.kind} column {name!r}")
            span = col.max - col.min
            if span > 0:
                frac = (values - col.min) / span
                values = col.min + np.rint(frac ** theta * span).astype(np.int64)
        raw[name] = (col.kind, col.scale, values, col.dictionary)
    order = f"{cat.order}, skewed theta={theta:g}"
    return catalog_mod.build(out_dir, cat.table, raw, cat.chunk_shift, cat.skipped, order)


def selectivity_error(plan: Plan, cat: Catalog) -> float:
    """Biggest difference between estimated and real pass rate of a stage."""
    worst = 0.0
    for s in plan.stages:
        v = cat.decode(s.col, "plain")
        ok = np.ones(v.shape, dtype=bool)
        if s.lo is not None:
            ok &= v >= s.lo
        if s.hi is not None:
            ok &= v <= s.hi
        worst = max(worst, abs(s.est_sel - float(ok.mean())) if v.size else 0.0)
    return worst


def _for_real_data(plan: Plan, cat: Catalog) -> Plan:
    """Decide block skipping with the real zone maps."""
    zone_cols = tuple(s.col for s in plan.stages if not planner._zone_ok(s, cat).all())
    return dataclasses.replace(plan, zone_columns=zone_cols)


def _measure(bound, cat, plan, zone_skip, level, layout) -> dict:
    work = planner.simulate(bound, cat, plan, True, zone_skip, level, layout)
    return {"stage_order": " > ".join(plan.stage_columns),
            "thread_bits": work.thread_bits_per_row,
            "warp_bits": work.warp_bits_per_row,
            "values_per_row": work.values_per_row,
            "passed": work.passed}


def all_orders(bound: BoundQuery, cat: Catalog, zone_skip: bool = False, level: str = "C",
               layout: str | None = None) -> list[dict]:
    """Try every order of the filters and count what each one reads."""
    base = planner.make_plan(bound, cat, "sql", level, layout, zone_skip=zone_skip)
    if base.never or len(base.stages) > MAX_PERMUTE:
        return [_measure(bound, cat, base, zone_skip, level, layout)]
    out = []
    for perm in itertools.permutations(base.stages):
        plan = dataclasses.replace(base, order="perm", stages=tuple(perm))
        out.append(_measure(bound, cat, _for_real_data(plan, cat), zone_skip, level, layout))
    return out


def regret(bound: BoundQuery, cat: Catalog, stats=None, zone_skip: bool = False,
           level: str = "C", layout: str | None = None, name: str = "") -> list[dict]:
    """For each planner order, return its cost and its regret.
    stats is what the planner sees (the real catalog by default). Costs are
    always counted on cat. Fails if some plan gives a different answer."""
    stats = cat if stats is None else stats
    perms = all_orders(bound, cat, zone_skip, level, layout)
    best_thread = min(p["thread_bits"] for p in perms)
    best_warp = min(p["warp_bits"] for p in perms)
    passed = perms[0]["passed"]
    rows = []
    for order in planner.ORDERS:
        plan = planner.make_plan(bound, stats, order, level, layout, zone_skip=zone_skip)
        m = _measure(bound, cat, _for_real_data(plan, cat), zone_skip, level, layout)
        if m["passed"] != passed:
            raise AssertionError(f"{name} order {order}: {m['passed']} rows pass, expected {passed}")
        rows.append({
            "query": name, "order": order, "stage_order": m["stage_order"],
            "filters": len(plan.stages), "orders_tried": len(perms),
            "pass_rate": passed / cat.n if cat.n else 0.0,
            "thread_bits": m["thread_bits"], "best_thread_bits": best_thread,
            "thread_regret": m["thread_bits"] - best_thread,
            "warp_bits": m["warp_bits"], "best_warp_bits": best_warp,
            "warp_regret": m["warp_bits"] - best_warp,
            "sel_error_max": selectivity_error(plan, cat),
        })
    return rows


def summarize(records: list[dict]) -> list[dict]:
    """For each order: average regret, worst regret, and how many times it was the best."""
    out = []
    for order in planner.ORDERS:
        rs = [r for r in records if r["order"] == order]
        if not rs:
            continue
        n = len(rs)

        def pct(key, best):
            return sum(r[key] / r[best] for r in rs if r[best] > 0) / n * 100.0

        out.append({
            "order": order, "queries": n,
            "thread_regret_mean": sum(r["thread_regret"] for r in rs) / n,
            "thread_regret_max": max(r["thread_regret"] for r in rs),
            "thread_regret_pct": pct("thread_regret", "best_thread_bits"),
            "thread_best": sum(r["thread_regret"] <= 1e-9 for r in rs),
            "warp_regret_mean": sum(r["warp_regret"] for r in rs) / n,
            "warp_regret_max": max(r["warp_regret"] for r in rs),
            "warp_regret_pct": pct("warp_regret", "best_warp_bits"),
            "warp_best": sum(r["warp_regret"] <= 1e-9 for r in rs),
            "sel_error_mean": sum(r.get("sel_error_max", 0.0) for r in rs) / n,
        })
    return out


def format_summary(summary: list[dict]) -> str:
    head = (f"{'order':<12}{'queries':>8} | {'thread regret: mean':>20}{'max':>8}{'mean %':>8}{'best':>6}"
            f" | {'warp regret: mean':>18}{'max':>8}{'mean %':>8}{'best':>6}")
    lines = [head, "-" * len(head)]
    for s in summary:
        lines.append(
            f"{s['order']:<12}{s['queries']:>8} | {s['thread_regret_mean']:>20.2f}{s['thread_regret_max']:>8.2f}"
            f"{s['thread_regret_pct']:>7.1f}%{s['thread_best']:>6} | {s['warp_regret_mean']:>18.2f}"
            f"{s['warp_regret_max']:>8.2f}{s['warp_regret_pct']:>7.1f}%{s['warp_best']:>6}")
    if summary:
        err = sum(s["sel_error_mean"] for s in summary) / len(summary)
        lines.append(f"pass-rate estimates: worst stage is off by {err:.1%} on average")
    lines.append("regret = extra bits per row compared to the best filter order; "
                 "best = number of queries where this order was the best")
    return "\n".join(lines)
