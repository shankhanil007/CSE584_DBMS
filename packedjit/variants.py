"""Q6-shaped query variants for the planner experiment (E1).

Every variant is ``select sum(l_extendedprice * l_discount) from lineitem
where <k range filters>``, with 1 to 5 filters and a target overall pass rate
from 1% to 90%. Each filter keeps about ``rate ** (1/k)`` of the rows, so the
filters together keep about ``rate``. Ranges are cut from the data's
quantiles. A column is used only if it has enough distinct values to keep
that fraction (at least ``2 / keep``), so a 1% single filter never lands on
discount's 11 values. Ties still make the actual rate differ from the
target, so experiments report the measured rate.

The filter columns have different bit widths (shipdate 12, discount 4,
quantity 6, tax 4, partkey 11 to 18), so filter order matters for cost, not
just for selectivity.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal

import numpy as np

from .catalog import Catalog
from .sqlfront import days_to_date

CANDIDATES = ("l_shipdate", "l_discount", "l_quantity", "l_tax", "l_partkey")
FILTER_COUNTS = (1, 2, 3, 4, 5)
PASS_RATES = (0.01, 0.05, 0.10, 0.25, 0.50, 0.90)
PAYLOAD = "sum(l_extendedprice * l_discount) as revenue"


@dataclass(frozen=True)
class Variant:
    name: str
    sql: str
    filters: int
    target_rate: float


def literal(cat: Catalog, name: str, value: int) -> str:
    """A SQL literal for a stored integer value of a column."""
    col = cat.column(name)
    if col.kind == "date":
        return f"date '{days_to_date(value).isoformat()}'"
    if col.scale:
        return str(Decimal(int(value)).scaleb(-col.scale))
    return str(int(value))


def _range(sorted_values: np.ndarray, keep: float, rng: random.Random) -> tuple[int, int]:
    n = sorted_values.size
    start = rng.uniform(0.0, max(0.0, 1.0 - keep))
    lo_i = min(int(start * n), n - 1)
    hi_i = min(max(int((start + keep) * n) - 1, lo_i), n - 1)
    return int(sorted_values[lo_i]), int(sorted_values[hi_i])


def q6_variants(cat: Catalog, filter_counts=FILTER_COUNTS, pass_rates=PASS_RATES,
                seed: int = 0) -> list[Variant]:
    """All combinations of filter count and pass rate, reproducible by seed."""
    candidates = [c for c in CANDIDATES if c in cat.columns]
    sorted_cols = {c: np.sort(cat.decode(c, "plain")) for c in candidates}
    out = []
    for k in filter_counts:
        if k > len(candidates):
            continue
        for rate in pass_rates:
            rng = random.Random(f"{seed}/{k}/{rate}")
            keep = rate ** (1.0 / k)
            fine = [c for c in candidates if cat.column(c).cardinality_bound >= 2 / keep]
            pool = fine if len(fine) >= k else candidates
            cols = rng.sample(pool, k)
            conds = []
            for c in cols:
                lo, hi = _range(sorted_cols[c], keep, rng)
                conds.append(f"{c} between {literal(cat, c, lo)} and {literal(cat, c, hi)}")
            sql = f"select {PAYLOAD} from {cat.table} where " + " and ".join(conds)
            out.append(Variant(f"q6v_{k}f_{round(rate * 100)}pct", sql, k, rate))
    return out
