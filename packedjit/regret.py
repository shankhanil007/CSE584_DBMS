"""Planner regret: how far each planner order is from the best possible order.

The planner chooses a filter order from catalog facts only (min/max and zone
maps). This module answers two questions from the project plan:

1. **Planner vs. hand-tuned (E1).** Try *every* order of the filter stages,
   count exactly what each kernel reads with ``planner.simulate``, and take
   the cheapest as the "oracle" (the best a person tuning by hand could do).
   The *regret* of an order is its cost minus the oracle's cost. Per thread
   and per warp are judged separately, since their best orders differ.

2. **Stale statistics (stretch goal).** Plan with statistics that are out of
   date, then measure on the real data:

   - ``drift``: every filter column's recorded min/max is widened by a random
     fraction (up to ``drift`` of its range on each side), as if the
     statistics came from different data. Selectivity estimates go wrong,
     so the order can change. Widening never drops a bound the real data
     needs, so answers stay correct.
   - ``stats``: plan with another catalog's statistics, for example zone
     maps from data sorted by ship date while the data is really shuffled.
     The warp order then believes rows are clustered when they are not.

   Zone maps used to *skip* chunks always come from the real data (they are
   rebuilt with each block), so block skipping stays correct; stale stats
   only mislead the planner's choices.

Counts are exact and do not depend on the hardware, like the rest of
``planner.simulate``'s output.
"""

from __future__ import annotations

import dataclasses
import itertools
import random

from . import planner
from .catalog import Catalog
from .planner import MAX_PERMUTE, Plan
from .sqlfront import BoundQuery


class PlanningStats:
    """A view of a catalog for planning only, with some column min/max replaced.

    Everything else (zone maps, widths, row counts) is forwarded to ``base``.
    """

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
    """Widen each column's min/max by up to ``drift`` of its range on each side."""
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


def _for_real_data(plan: Plan, cat: Catalog) -> Plan:
    """Use the real zone maps to decide which stages may skip chunks."""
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
    """Exact cost of every order of the query's filter stages on the real data."""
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
    """One record per planner order: its exact cost and its regret.

    ``stats`` is what the planner sees (default: the real catalog). Costs are
    always measured on ``cat``. Raises if any plan changes the answer, which
    would mean stale statistics broke correctness.
    """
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
        })
    return rows


def summarize(records: list[dict]) -> list[dict]:
    """Per order: mean regret, worst regret, and how often it found the best."""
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
    lines.append("regret = bits read per row above the best of all filter orders (exact counts); "
                 "best = queries where the order was optimal")
    return "\n".join(lines)
