"""Reference executor in NumPy.

Shares nothing with the code generator: it unpacks whole columns with
bitpack.py and evaluates the bound query with array operations.
"""

from __future__ import annotations

import numpy as np

from .catalog import Catalog
from .result import init_raw
from .sqlfront import Arith, BoolConst, BoundQuery, Cmp, Col, Const, Logic, Not

_ARITH = {"+": np.add, "-": np.subtract, "*": np.multiply}
_CMP = {"<": np.less, "<=": np.less_equal, ">": np.greater, ">=": np.greater_equal,
        "==": np.equal, "!=": np.not_equal}


def evaluate(expr, columns: dict[str, np.ndarray], n: int) -> np.ndarray:
    """Evaluate an expression over whole columns."""
    if isinstance(expr, Col):
        return columns[expr.name]
    if isinstance(expr, Const):
        return np.full(n, expr.value, dtype=np.int64)
    if isinstance(expr, Arith):
        return _ARITH[expr.op](evaluate(expr.left, columns, n), evaluate(expr.right, columns, n))
    if isinstance(expr, Cmp):
        return _CMP[expr.op](evaluate(expr.left, columns, n), evaluate(expr.right, columns, n))
    if isinstance(expr, Logic):
        combine = np.logical_and if expr.op == "and" else np.logical_or
        result = evaluate(expr.args[0], columns, n)
        for arg in expr.args[1:]:
            result = combine(result, evaluate(arg, columns, n))
        return result
    if isinstance(expr, Not):
        return np.logical_not(evaluate(expr.arg, columns, n))
    if isinstance(expr, BoolConst):
        return np.full(n, expr.value, dtype=bool)
    raise TypeError(f"cannot evaluate {expr!r}")


def execute(bound: BoundQuery, cat: Catalog, layout: str = "uniform") -> np.ndarray:
    """Run a bound query and return the raw ``(ngroups, nslots)`` accumulators."""
    n = cat.n
    columns = {name: cat.decode(name, layout) for name in bound.columns}
    keep = evaluate(bound.where, columns, n) if bound.where is not None else np.ones(n, dtype=bool)

    gid = np.zeros(n, dtype=np.int64)
    for key in bound.groups:
        gid = gid * key.card + (columns[key.col] - key.lo)
    gid = gid[keep]

    raw = init_raw(bound)
    for s, slot in enumerate(bound.slots):
        if slot.func == "count":
            np.add.at(raw[:, s], gid, 1)
            continue
        values = evaluate(slot.expr, columns, n)[keep]
        ufunc = {"sum": np.add, "min": np.minimum, "max": np.maximum}[slot.func]
        ufunc.at(raw[:, s], gid, values)
    return raw
