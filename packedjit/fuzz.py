"""Random-query tester.

Generates queries inside the supported subset and checks every backend
configuration against DuckDB. Seeded, so a failure can be replayed.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from decimal import Decimal

import duckdb

from . import codegen, data, engine, result, sqlfront
from .catalog import Catalog
from .sqlfront import days_to_date

MAX_GROUP_CARD = 64

# Every level, with each flag on and off somewhere, and both layouts for A.
CONFIGS: list[tuple[codegen.Options, str | None]] = [
    (codegen.Options("P"), None),
    (codegen.Options("P", late_unpack=True, const_args=True), None),
    (codegen.Options("A"), "uniform"),
    (codegen.Options("A", late_unpack=True), "chunked"),
    (codegen.Options("A", const_args=True, local_limit=0), "chunked"),
    (codegen.Options("C"), None),
    (codegen.Options("C", encoded_predicates=True), None),
    (codegen.Options("C", late_unpack=True), None),
    (codegen.Options("C", encoded_predicates=True, late_unpack=True, const_args=True), None),
    (codegen.Options("C", encoded_predicates=True, local_limit=0), None),
    # The planner: staged filters in every order, merged range tests, block
    # skipping and unpack counting, with and without constants as arguments.
    (codegen.Options("P", plan="sql", merge_ranges=True), None),
    (codegen.Options("A", late_unpack=True, plan="rank", zone_skip=True), "chunked"),
    (codegen.Options("C", plan="selectivity", merge_ranges=True, zone_skip=True), None),
    (codegen.Options("C", True, True, plan="warp", merge_ranges=True, zone_skip=True,
                     count_unpacks=True), None),
    (codegen.Options("C", True, True, True, plan="warp", merge_ranges=True, zone_skip=True), None),
    # Grouped tests (split="warp"), 32-bit kernels, and GROUP BY totals indexed by group.
    (codegen.Options("C", True, True, plan="warp", merge_ranges=True, zone_skip=True, split="warp",
                     narrow=True), None),
    (codegen.Options("P", late_unpack=True, plan="sql", split="warp", narrow=True), None),
    (codegen.Options("A", late_unpack=True, plan="rank", split="warp", narrow=True), "chunked"),
    (codegen.Options("C", True, False, True, narrow=True, acc="index"), None),
    (codegen.Options("C", True, True, plan="sql", zone_skip=True, zone_check="row"), None),
]


class QueryGenerator:
    def __init__(self, cat: Catalog, seed: int):
        self.cat = cat
        self.rng = random.Random(seed)
        cols = list(cat.columns.values())
        self.numbers = [c for c in cols if c.kind in ("int", "decimal")]
        self.dates = [c for c in cols if c.kind == "date"]
        self.dicts = [c for c in cols if c.kind == "dict"]
        self.small = [c for c in cols if c.cardinality_bound <= MAX_GROUP_CARD]

    # literals -------------------------------------------------------------

    def literal(self, col, value: int) -> str:
        if col.kind == "date":
            return f"date '{days_to_date(value).isoformat()}'"
        if col.kind == "decimal" and self.rng.random() < 0.2:
            # One digit finer than the column's scale.
            return str(Decimal(value * 10 + self.rng.randrange(10)).scaleb(-col.scale - 1))
        return str(Decimal(value).scaleb(-col.scale)) if col.scale else str(value)

    def value_near(self, col) -> int:
        span = max(col.max - col.min, 1)
        if self.rng.random() < 0.1:  # sometimes just outside the column's range
            return self.rng.choice([col.min - 1 - self.rng.randrange(3), col.max + 1 + self.rng.randrange(3)])
        return col.min + self.rng.randrange(span + 1)

    def string(self, col) -> str:
        if self.rng.random() < 0.15:
            return self.rng.choice(["", "B", "MZZ", "ZZZ"])  # mostly absent from the dictionary
        return self.rng.choice(col.dictionary)

    # predicates -----------------------------------------------------------

    def comparison(self) -> str:
        r = self.rng
        op = r.choice(["<", "<=", ">", ">=", "=", "<>"])
        roll = r.random()
        if roll < 0.2 and self.dicts:
            col = r.choice(self.dicts)
            if r.random() < 0.3:
                values = ", ".join(f"'{self.string(col)}'" for _ in range(r.randint(1, 3)))
                return f"{col.name} in ({values})"
            return f"{col.name} {op} '{self.string(col)}'"
        if roll < 0.3 and len(self.dates) >= 2:
            a, b = r.sample(self.dates, 2)
            return f"{a.name} {op} {b.name}"
        col = r.choice(self.numbers + self.dates)
        if roll < 0.45:
            lo, hi = sorted([self.value_near(col), self.value_near(col)])
            return f"{col.name} between {self.literal(col, lo)} and {self.literal(col, hi)}"
        if roll < 0.55:
            values = ", ".join(self.literal(col, self.value_near(col)) for _ in range(r.randint(1, 4)))
            return f"{col.name} in ({values})"
        if roll < 0.62:
            return f"{self.literal(col, self.value_near(col))} {op} {col.name}"
        return f"{col.name} {op} {self.literal(col, self.value_near(col))}"

    def predicate(self, depth: int = 0) -> str:
        r = self.rng
        if depth >= 2 or r.random() < 0.4:
            return self.comparison()
        if r.random() < 0.15:
            return f"not ({self.predicate(depth + 1)})"
        joiner = r.choice([" and ", " and ", " or "])
        return "(" + joiner.join(self.predicate(depth + 1) for _ in range(r.randint(2, 3))) + ")"

    # aggregates -----------------------------------------------------------

    def measure(self) -> str:
        r = self.rng
        a = r.choice(self.numbers).name
        roll = r.random()
        if roll < 0.4:
            return a
        b = r.choice(self.numbers).name
        if roll < 0.6:
            return f"{a} * {b}"
        if roll < 0.75:
            return f"{a} * (1 - {b})"
        if roll < 0.9:
            return f"{a} + {b}"
        return f"{a} - 2 * {b}"

    def aggregate(self) -> str:
        r = self.rng
        roll = r.random()
        if roll < 0.15:
            return "count(*)"
        if roll < 0.55:
            return f"sum({self.measure()})"
        if roll < 0.7:
            return f"avg({r.choice(self.numbers).name})"
        func = r.choice(["min", "max"])
        if r.random() < 0.5:
            return f"{func}({r.choice(self.numbers + self.dates + self.dicts).name})"
        return f"{func}({self.measure()})"

    def query(self) -> str:
        r = self.rng
        groups = [c.name for c in r.sample(self.small, r.choice([0, 0, 1, 1, 2]))]
        items = groups + [self.aggregate() for _ in range(r.randint(1, 4))]
        sql = f"select {', '.join(items)} from {self.cat.table}"
        if r.random() < 0.9:
            sql += f" where {self.predicate()}"
        if groups:
            sql += f" group by {', '.join(groups)}"
            if r.random() < 0.5:
                direction = r.choice(["", " desc"])
                sql += " order by " + ", ".join(f"{i + 1}{direction}" for i in range(len(groups)))
        return sql


@dataclass
class Failure:
    sql: str
    config: str
    detail: str


def check_query(sql: str, cat: Catalog, con, backend: str = "twin") -> list[Failure]:
    """Compare one query on every configuration with DuckDB."""
    try:
        expected = con.execute(sql).fetchall()
    except duckdb.Error:
        return []  # DuckDB rejects it (for example an overflow); nothing to compare
    failures = []
    bound, rows = engine.run_query(sql, cat, "numpy")
    if not result.rows_match(bound, rows, expected):
        failures.append(Failure(sql, "numpy", f"got {rows[:3]}, expected {expected[:3]}"))
    if backend == "numpy":
        return failures
    for options, layout in CONFIGS:
        label = options.label + (f"/{layout}" if layout else "")
        if options.local_limit == 0:
            label += "/atomic"
        try:
            _, rows = engine.run_query(sql, cat, backend, options, layout)
        except Exception as err:  # report, and keep testing the other configurations
            failures.append(Failure(sql, label, f"{type(err).__name__}: {err}"))
            continue
        if not result.rows_match(bound, rows, expected):
            failures.append(Failure(sql, label, f"got {rows[:3]}, expected {expected[:3]}"))
    return failures


def run(cat: Catalog, count: int, seed: int = 0, backend: str = "twin") -> tuple[int, list[Failure]]:
    """Check ``count`` random queries. Returns ``(queries checked, failures)``."""
    gen = QueryGenerator(cat, seed)
    con = data.connect_source(cat)
    failures: list[Failure] = []
    checked = 0
    try:
        while checked < count:
            sql = gen.query()
            try:
                sqlfront.bind(sql, cat)
            except sqlfront.OverflowRisk:
                continue  # refused on purpose: 64-bit sums cannot hold it; draw another
            except sqlfront.UnsupportedSQL as err:
                failures.append(Failure(sql, "bind", str(err)))
            else:
                failures += check_query(sql, cat, con, backend)
            checked += 1
    finally:
        con.close()
    return checked, failures
