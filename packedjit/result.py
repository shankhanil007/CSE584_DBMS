"""Turn raw accumulators into result rows, and compare rows with DuckDB.

Every backend (NumPy reference, CPU twin, CUDA) produces the same raw form:
an int64 array of shape ``(ngroups, nslots)``. Slot 0 is the row count.
"""

from __future__ import annotations

import math
from decimal import Decimal

import numpy as np

from .catalog import Catalog
from .sqlfront import BoundQuery, days_to_date

INT64_MAX = np.iinfo(np.int64).max
INT64_MIN = np.iinfo(np.int64).min


def slot_identity(func: str) -> int:
    """The starting value of an accumulator."""
    return {"min": INT64_MAX, "max": INT64_MIN}.get(func, 0)


def init_raw(bound: BoundQuery) -> np.ndarray:
    raw = np.zeros((bound.ngroups, bound.nslots), dtype=np.int64)
    for s, slot in enumerate(bound.slots):
        raw[:, s] = slot_identity(slot.func)
    return raw


def _scaled(value: int, scale: int):
    return int(value) if scale == 0 else Decimal(int(value)).scaleb(-scale)


def _present(value: int, out, cat: Catalog):
    if out.value_kind == "date":
        return days_to_date(value)
    if out.value_kind == "dict":
        return cat.column(out.col).dictionary[int(value)]
    return _scaled(value, out.scale)


def _sort_key(value):
    # None sorts last; Decimal, int and float compare with each other.
    return (value is None, 0 if value is None else value)


def finalize(bound: BoundQuery, raw: np.ndarray, cat: Catalog) -> list[tuple]:
    """Decode group ids, apply scales, compute averages and sort."""
    rows = []
    for gid in range(bound.ngroups):
        count = int(raw[gid, 0])
        if count == 0 and bound.groups:
            continue  # this combination of group values has no rows
        key_parts = []
        rest = gid
        for key in reversed(bound.groups):
            rest, part = divmod(rest, key.card)
            key_parts.append(key.lo + part)
        key_parts.reverse()

        row = []
        for out in bound.outputs:
            if out.kind == "group":
                row.append(_present(key_parts[out.index], out, cat))
            elif out.kind == "count":
                row.append(count)
            elif count == 0:
                row.append(None)  # SQL: an aggregate over no rows is NULL
            elif out.kind == "avg":
                row.append(float(Decimal(int(raw[gid, out.index])).scaleb(-out.scale) / count))
            else:
                row.append(_present(int(raw[gid, out.index]), out, cat))
        rows.append(tuple(row))

    for index, desc in reversed(bound.order_by):
        rows.sort(key=lambda r: _sort_key(r[index]), reverse=desc)
    return rows


def _same(a, b, rel_tol: float) -> bool:
    if a is None or b is None:
        return a is None and b is None
    if isinstance(a, float) or isinstance(b, float):
        return math.isclose(float(a), float(b), rel_tol=rel_tol, abs_tol=1e-12)
    if isinstance(a, (int, Decimal)) and isinstance(b, (int, Decimal)):
        return Decimal(a) == Decimal(b)
    return a == b


def rows_match(bound: BoundQuery, ours: list[tuple], theirs: list[tuple],
               rel_tol: float = 1e-9) -> bool:
    """Compare result rows. Row order counts only as far as ORDER BY fixes it."""
    if len(ours) != len(theirs):
        return False
    if not bound.order_by:
        group_cols = [i for i, out in enumerate(bound.outputs) if out.kind == "group"]

        def key(row):
            return [str(row[i]) for i in group_cols]

        ours, theirs = sorted(ours, key=key), sorted(theirs, key=key)
    return all(
        len(a) == len(b) and all(_same(x, y, rel_tol) for x, y in zip(a, b))
        for a, b in zip(ours, theirs)
    )
