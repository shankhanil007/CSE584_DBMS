"""SQL front end: parse with sqlglot, bind against a catalog, fold constants.

The result is a ``BoundQuery`` in which everything is an integer:

- dates are days since 1970-01-01,
- decimals are scaled integers and every expression carries its scale,
- strings compared with a dictionary column are replaced by their code.

Supported subset: one table; WHERE with comparisons, BETWEEN and IN joined by
AND, OR and NOT; SUM, COUNT, MIN, MAX and AVG over arithmetic; GROUP BY on
small-domain columns; ORDER BY on output columns.
"""

from __future__ import annotations

import bisect
import calendar
import datetime
from dataclasses import dataclass
from decimal import Decimal

import sqlglot
from sqlglot import exp

from .catalog import Catalog

EPOCH = datetime.date(1970, 1, 1)
MAX_GROUPS = 1 << 20


class UnsupportedSQL(ValueError):
    """The query is outside the supported subset."""


class OverflowRisk(UnsupportedSQL):
    """An expression or a SUM could exceed 64-bit integers on this data.

    Every backend computes in 64-bit integers (DuckDB uses 128 bits), so such
    a query would silently wrap around. The bound comes from catalog min/max.
    """


INT64_MAX = 2**63 - 1


# -- expression tree ---------------------------------------------------------


@dataclass(frozen=True)
class Col:
    name: str
    scale: int = 0


@dataclass(frozen=True)
class Const:
    value: int
    scale: int = 0


@dataclass(frozen=True)
class Arith:
    op: str  # "+", "-" or "*"
    left: object
    right: object
    scale: int


@dataclass(frozen=True)
class Cmp:
    op: str  # "<", "<=", ">", ">=", "==" or "!="
    left: object
    right: object


@dataclass(frozen=True)
class Logic:
    op: str  # "and" or "or"
    args: tuple


@dataclass(frozen=True)
class Not:
    arg: object


@dataclass(frozen=True)
class BoolConst:
    value: bool


def columns_of(expr) -> list[str]:
    """Column names used by an expression, in first-use order."""
    seen: list[str] = []

    def walk(e):
        if isinstance(e, Col):
            if e.name not in seen:
                seen.append(e.name)
        elif isinstance(e, (Arith, Cmp)):
            walk(e.left)
            walk(e.right)
        elif isinstance(e, Logic):
            for a in e.args:
                walk(a)
        elif isinstance(e, Not):
            walk(e.arg)

    walk(expr)
    return seen


# -- bound query -------------------------------------------------------------


@dataclass(frozen=True)
class Slot:
    """One accumulator kept per group. Slot 0 is always the row count."""

    func: str  # "count", "sum", "min" or "max"
    expr: object = None


@dataclass(frozen=True)
class GroupKey:
    """A GROUP BY column. Its part of the group id is ``value - lo``."""

    col: str
    lo: int
    card: int


@dataclass(frozen=True)
class Output:
    name: str
    kind: str  # "group", "count", "sum", "min", "max" or "avg"
    index: int  # group key number for "group", otherwise slot number
    scale: int = 0
    value_kind: str = "num"  # "num", "date" or "dict": how to present the value
    col: str | None = None  # the dictionary column when value_kind is "dict"


@dataclass(frozen=True)
class BoundQuery:
    sql: str
    table: str
    where: object  # boolean expression or None
    groups: tuple[GroupKey, ...]
    slots: tuple[Slot, ...]
    outputs: tuple[Output, ...]
    order_by: tuple[tuple[int, bool], ...]  # (output number, descending)

    @property
    def ngroups(self) -> int:
        total = 1
        for g in self.groups:
            total *= g.card
        return total

    @property
    def nslots(self) -> int:
        return len(self.slots)

    @property
    def filter_columns(self) -> list[str]:
        return columns_of(self.where) if self.where is not None else []

    @property
    def columns(self) -> list[str]:
        """Every column the query reads, filter columns first."""
        cols = self.filter_columns
        for g in self.groups:
            if g.col not in cols:
                cols.append(g.col)
        for s in self.slots:
            for c in columns_of(s.expr):
                if c not in cols:
                    cols.append(c)
        return cols


# -- constants met while binding ---------------------------------------------


@dataclass(frozen=True)
class _Date:
    value: datetime.date


@dataclass(frozen=True)
class _Interval:
    amount: int
    unit: str


@dataclass(frozen=True)
class _Str:
    value: str


def date_to_days(d: datetime.date) -> int:
    return (d - EPOCH).days


def days_to_date(days: int) -> datetime.date:
    return EPOCH + datetime.timedelta(days=int(days))


def _add_months(d: datetime.date, months: int) -> datetime.date:
    index = d.year * 12 + (d.month - 1) + months
    year, month = divmod(index, 12)
    last = calendar.monthrange(year, month + 1)[1]
    return datetime.date(year, month + 1, min(d.day, last))


def _add_interval(d: datetime.date, iv: _Interval, sign: int) -> datetime.date:
    amount = sign * iv.amount
    if iv.unit == "YEAR":
        return _add_months(d, 12 * amount)
    if iv.unit == "MONTH":
        return _add_months(d, amount)
    if iv.unit == "WEEK":
        return d + datetime.timedelta(days=7 * amount)
    if iv.unit == "DAY":
        return d + datetime.timedelta(days=amount)
    raise UnsupportedSQL(f"interval unit {iv.unit}")


def _parse_date(text: str) -> datetime.date:
    try:
        return datetime.date.fromisoformat(text.strip())
    except ValueError:
        raise UnsupportedSQL(f"cannot read {text!r} as a date") from None


_FLIP = {"<": ">", "<=": ">=", ">": "<", ">=": "<=", "==": "==", "!=": "!="}
_COMPARE = {
    "<": lambda a, b: a < b,
    "<=": lambda a, b: a <= b,
    ">": lambda a, b: a > b,
    ">=": lambda a, b: a >= b,
    "==": lambda a, b: a == b,
    "!=": lambda a, b: a != b,
}
_CMP_NODES = {exp.LT: "<", exp.LTE: "<=", exp.GT: ">", exp.GTE: ">=", exp.EQ: "==", exp.NEQ: "!="}
_ARITH_NODES = {exp.Add: "+", exp.Sub: "-", exp.Mul: "*"}


def _rescale(e, digits: int):
    """The same value with ``digits`` more decimal digits of scale."""
    if digits == 0:
        return e
    if isinstance(e, Const):
        return Const(e.value * 10**digits, e.scale + digits)
    # Multiply by 1.0 written at scale `digits`.
    return Arith("*", e, Const(10**digits, digits), e.scale + digits)


def _align(left, right):
    """Bring two expressions to a common scale."""
    if left.scale == right.scale:
        return left, right
    if left.scale > right.scale:
        right, left = _align(right, left)
        return left, right
    # left has the smaller scale. Prefer shrinking a constant on the right,
    # which leaves a bare column bare (0.50 against scale 1 becomes 5).
    digits = right.scale - left.scale
    if isinstance(right, Const) and right.value % 10**digits == 0:
        return left, Const(right.value // 10**digits, left.scale)
    return _rescale(left, digits), right


class _Binder:
    def __init__(self, cat: Catalog):
        self.cat = cat

    # scalars ---------------------------------------------------------------

    def scalar(self, node):
        """Bind a value expression. May return a _Date, _Interval or _Str."""
        if isinstance(node, exp.Paren):
            return self.scalar(node.this)
        if isinstance(node, exp.Column):
            if node.table and node.table != self.cat.table:
                raise UnsupportedSQL(f"unknown table {node.table!r}")
            try:
                col = self.cat.column(node.name)
            except KeyError as err:
                raise UnsupportedSQL(err.args[0]) from None
            return Col(col.name, col.scale)
        if isinstance(node, exp.Literal):
            if node.is_string:
                return _Str(node.this)
            sign, digits, exponent = Decimal(node.this).as_tuple()
            value = int("".join(map(str, digits))) * (-1 if sign else 1)
            if exponent >= 0:
                return Const(value * 10**exponent, 0)
            return Const(value, -exponent)
        if isinstance(node, exp.Neg):
            inner = self.value(node.this)
            if isinstance(inner, Const):
                return Const(-inner.value, inner.scale)
            return Arith("-", Const(0, inner.scale), inner, inner.scale)
        if isinstance(node, exp.Cast):
            inner = self.scalar(node.this)
            if node.to.is_type("date") and isinstance(inner, _Str):
                return _Date(_parse_date(inner.value))
            raise UnsupportedSQL(f"cast: {node.sql()}")
        if isinstance(node, exp.Interval):
            text = node.this.name if isinstance(node.this, exp.Literal) else node.this.sql()
            unit = node.unit.name.upper() if node.unit is not None else ""
            parts = text.split()
            if not unit and len(parts) == 2:
                text, unit = parts[0], parts[1].upper().rstrip("S")
            try:
                return _Interval(int(text), unit)
            except ValueError:
                raise UnsupportedSQL(f"interval: {node.sql()}") from None
        for cls, op in _ARITH_NODES.items():
            if isinstance(node, cls):
                return self.arith(op, self.scalar(node.this), self.scalar(node.expression), node)
        raise UnsupportedSQL(f"expression: {node.sql()}")

    def value(self, node):
        """Bind a value expression that must end up as an integer expression."""
        return self.lower(self.scalar(node), node)

    @staticmethod
    def lower(e, node):
        if isinstance(e, _Date):
            return Const(date_to_days(e.value), 0)
        if isinstance(e, (_Str, _Interval)):
            raise UnsupportedSQL(f"cannot use {node.sql()} as a number")
        return e

    def arith(self, op, left, right, node):
        if isinstance(left, _Date) and isinstance(right, _Interval) and op in "+-":
            return _Date(_add_interval(left.value, right, 1 if op == "+" else -1))
        if isinstance(left, _Interval) and isinstance(right, _Date) and op == "+":
            return _Date(_add_interval(right.value, left, 1))
        left, right = self.lower(left, node), self.lower(right, node)
        if op == "*":
            if isinstance(left, Const) and isinstance(right, Const):
                return Const(left.value * right.value, left.scale + right.scale)
            return Arith("*", left, right, left.scale + right.scale)
        left, right = _align(left, right)
        if isinstance(left, Const) and isinstance(right, Const):
            value = left.value + right.value if op == "+" else left.value - right.value
            return Const(value, left.scale)
        return Arith(op, left, right, left.scale)

    # booleans --------------------------------------------------------------

    def boolean(self, node):
        if isinstance(node, exp.Paren):
            return self.boolean(node.this)
        if isinstance(node, exp.And):
            return self.logic("and", [self.boolean(node.this), self.boolean(node.expression)])
        if isinstance(node, exp.Or):
            return self.logic("or", [self.boolean(node.this), self.boolean(node.expression)])
        if isinstance(node, exp.Not):
            return self.negate(self.boolean(node.this))
        if isinstance(node, exp.Boolean):
            return BoolConst(bool(node.this))
        if isinstance(node, exp.Between):
            low = self.compare(">=", node.this, node.args["low"])
            high = self.compare("<=", node.this, node.args["high"])
            return self.logic("and", [low, high])
        if isinstance(node, exp.In):
            if not node.expressions:
                raise UnsupportedSQL(f"IN without a value list: {node.sql()}")
            return self.logic("or", [self.compare("==", node.this, v) for v in node.expressions])
        for cls, op in _CMP_NODES.items():
            if isinstance(node, cls):
                return self.compare(op, node.this, node.expression)
        raise UnsupportedSQL(f"condition: {node.sql()}")

    @staticmethod
    def negate(e):
        return BoolConst(not e.value) if isinstance(e, BoolConst) else Not(e)

    @staticmethod
    def logic(op, args):
        absorbing = op == "or"  # "or" is decided by a True, "and" by a False
        flat = []
        for a in args:
            if isinstance(a, BoolConst):
                if a.value == absorbing:
                    return BoolConst(absorbing)
                continue
            flat.extend(a.args if isinstance(a, Logic) and a.op == op else [a])
        if not flat:
            return BoolConst(not absorbing)
        return flat[0] if len(flat) == 1 else Logic(op, tuple(flat))

    def compare(self, op, left_node, right_node):
        left, right = self.scalar(left_node), self.scalar(right_node)
        if isinstance(left, _Str) and not isinstance(right, _Str):
            left, right, op = right, left, _FLIP[op]
            left_node, right_node = right_node, left_node
        if isinstance(right, _Str):
            if not isinstance(left, Col):
                raise UnsupportedSQL(f"string comparison: {left_node.sql()} with {right_node.sql()}")
            col = self.cat.column(left.name)
            if col.kind == "dict":
                return self.compare_code(op, left, col.dictionary, right.value)
            if col.kind == "date":
                right = _Date(_parse_date(right.value))
            else:
                raise UnsupportedSQL(f"column {col.name} is not a string column")
        for side in (left, right):
            # Codes from different dictionaries are not comparable.
            if isinstance(side, Col) and self.cat.column(side.name).kind == "dict":
                raise UnsupportedSQL(f"column {side.name} can only be compared with a string")
        left, right = self.lower(left, left_node), self.lower(right, right_node)
        left, right = _align(left, right)
        if isinstance(left, Const) and isinstance(right, Const):
            return BoolConst(_COMPARE[op](left.value, right.value))
        if isinstance(left, Const):
            left, right, op = right, left, _FLIP[op]
        return Cmp(op, left, right)

    @staticmethod
    def compare_code(op, col: Col, dictionary: list[str], text: str):
        """Rewrite ``column <op> 'text'`` as a comparison of dictionary codes.

        The dictionary is sorted, so codes compare the way the strings do.
        """
        lo = bisect.bisect_left(dictionary, text)
        hi = bisect.bisect_right(dictionary, text)
        if op == "==":
            return Cmp("==", col, Const(lo)) if hi > lo else BoolConst(False)
        if op == "!=":
            return Cmp("!=", col, Const(lo)) if hi > lo else BoolConst(True)
        if op == "<":
            return Cmp("<", col, Const(lo))
        if op == "<=":
            return Cmp("<", col, Const(hi))
        if op == ">":
            return Cmp(">=", col, Const(hi))
        return Cmp(">=", col, Const(lo))

    # the whole query -------------------------------------------------------

    def value_kind(self, e) -> tuple[str, str | None]:
        if isinstance(e, Col):
            kind = self.cat.column(e.name).kind
            if kind == "date":
                return "date", None
            if kind == "dict":
                return "dict", e.name
        return "num", None

    def query(self, sql: str) -> BoundQuery:
        try:
            tree = sqlglot.parse_one(sql, read="duckdb")
        except sqlglot.errors.ParseError as err:
            raise UnsupportedSQL(f"cannot parse query: {err}") from None
        if not isinstance(tree, exp.Select):
            raise UnsupportedSQL("only SELECT statements are supported")
        for clause in ("joins", "having", "limit", "offset", "distinct", "with", "with_",
                       "qualify", "windows", "laterals"):
            if tree.args.get(clause):
                raise UnsupportedSQL(f"{clause.rstrip('_').upper()} is not supported")
        from_ = tree.args.get("from_") or tree.args.get("from")
        if from_ is None or not isinstance(from_.this, exp.Table) or from_.this.name != self.cat.table:
            raise UnsupportedSQL(f"the query must read FROM {self.cat.table} only")

        where_node = tree.args.get("where")
        where = self.boolean(where_node.this) if where_node is not None else None
        if where == BoolConst(True):
            where = None

        groups: list[GroupKey] = []
        group_node = tree.args.get("group")
        for g in group_node.expressions if group_node is not None else []:
            e = self.scalar(g)
            if not isinstance(e, Col):
                raise UnsupportedSQL(f"GROUP BY needs plain columns, got {g.sql()}")
            col = self.cat.column(e.name)
            if all(k.col != col.name for k in groups):
                groups.append(GroupKey(col.name, col.min, col.cardinality_bound))
        ngroups = 1
        for k in groups:
            ngroups *= k.card
        if ngroups > MAX_GROUPS:
            raise UnsupportedSQL(f"GROUP BY could produce {ngroups} groups, limit is {MAX_GROUPS}")

        slots: list[Slot] = [Slot("count")]

        def slot(func, e) -> int:
            s = Slot(func, e)
            if s not in slots:
                slots.append(s)
            return slots.index(s)

        outputs: list[Output] = []
        texts: list[str] = []  # the SQL text of each output, for ORDER BY
        for item in tree.expressions:
            node = item.this if isinstance(item, exp.Alias) else item
            name = item.alias if isinstance(item, exp.Alias) else node.sql()
            texts.append(node.sql())
            while isinstance(node, exp.Paren):
                node = node.this
            if isinstance(node, exp.AggFunc) and (
                node.args.get("distinct") or isinstance(node.this, exp.Distinct)
            ):
                raise UnsupportedSQL("DISTINCT aggregates are not supported")
            if isinstance(node, exp.Column):
                e = self.scalar(node)
                keys = [k.col for k in groups]
                if e.name not in keys:
                    raise UnsupportedSQL(f"column {e.name} must appear in GROUP BY")
                kind, dict_col = self.value_kind(e)
                outputs.append(Output(name, "group", keys.index(e.name), e.scale, kind, dict_col))
            elif isinstance(node, exp.Count):
                outputs.append(Output(name, "count", 0))
            elif isinstance(node, (exp.Sum, exp.Avg)):
                e = self.value(node.this)
                kind = "sum" if isinstance(node, exp.Sum) else "avg"
                outputs.append(Output(name, kind, slot("sum", e), e.scale))
            elif isinstance(node, (exp.Min, exp.Max)):
                e = self.value(node.this)
                func = "min" if isinstance(node, exp.Min) else "max"
                kind, dict_col = self.value_kind(e)
                outputs.append(Output(name, func, slot(func, e), e.scale, kind, dict_col))
            else:
                raise UnsupportedSQL(f"select item: {node.sql()}")

        order: list[tuple[int, bool]] = []
        order_node = tree.args.get("order")
        for o in order_node.expressions if order_node is not None else []:
            key, desc = o.this, bool(o.args.get("desc"))
            names = [out.name for out in outputs]
            if isinstance(key, exp.Literal) and not key.is_string:
                index = int(key.this) - 1
                if not 0 <= index < len(outputs):
                    raise UnsupportedSQL(f"ORDER BY position {key.this} is out of range")
            elif isinstance(key, exp.Column) and key.name in names:
                index = names.index(key.name)
            elif key.sql() in texts:
                index = texts.index(key.sql())
            else:
                raise UnsupportedSQL(f"ORDER BY {key.sql()} is not an output column")
            order.append((index, desc))

        return BoundQuery(sql, self.cat.table, where, tuple(groups), tuple(slots),
                          tuple(outputs), tuple(order))


def value_range(e, cat: Catalog) -> tuple[int, int]:
    """Smallest and largest value an expression can take, from column min/max."""
    if isinstance(e, Col):
        col = cat.column(e.name)
        return col.min, col.max
    if isinstance(e, Const):
        return e.value, e.value
    if isinstance(e, Arith):
        a, b = value_range(e.left, cat), value_range(e.right, cat)
        if e.op == "+":
            return a[0] + b[0], a[1] + b[1]
        if e.op == "-":
            return a[0] - b[1], a[1] - b[0]
        products = [x * y for x in a for y in b]
        return min(products), max(products)
    raise TypeError(f"not a value expression: {e!r}")


def _arith_nodes(e):
    if isinstance(e, Arith):
        yield e
        yield from _arith_nodes(e.left)
        yield from _arith_nodes(e.right)
    elif isinstance(e, Cmp):
        yield from _arith_nodes(e.left)
        yield from _arith_nodes(e.right)
    elif isinstance(e, Logic):
        for a in e.args:
            yield from _arith_nodes(a)
    elif isinstance(e, Not):
        yield from _arith_nodes(e.arg)


def check_overflow(bound: BoundQuery, cat: Catalog) -> None:
    """Refuse a query whose arithmetic or sums could leave 64-bit range."""
    exprs = [bound.where] + [s.expr for s in bound.slots]
    for e in exprs:
        for node in _arith_nodes(e):
            lo, hi = value_range(node, cat)
            if max(-lo, hi) > INT64_MAX:
                raise OverflowRisk("an expression could exceed 64-bit integers on this data")
    for s in bound.slots:
        if s.func == "sum":
            lo, hi = value_range(s.expr, cat)
            if max(-lo, hi) * max(cat.n, 1) > INT64_MAX:
                raise OverflowRisk(f"a SUM over {cat.n:,} rows could exceed 64-bit integers on this data")


def bind(sql: str, cat: Catalog) -> BoundQuery:
    """Parse and bind a query against a catalog."""
    bound = _Binder(cat).query(sql)
    check_overflow(bound, cat)
    return bound
