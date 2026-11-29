"""TPC-H generation and column export through DuckDB.

``prepare`` writes a directory holding the encoded columns (see catalog.py)
and ``source.duckdb``, the same rows in DuckDB, used for reference answers.
"""

from __future__ import annotations

import re
from pathlib import Path

import duckdb
import numpy as np

from . import catalog as catalog_mod
from . import encoder

SOURCE_DB = "source.duckdb"
MAX_DICTIONARY = 4096  # string columns with more distinct values are skipped
_DECIMAL = re.compile(r"DECIMAL\((\d+),\s*(\d+)\)")
_INTEGERS = {"TINYINT", "SMALLINT", "INTEGER", "BIGINT", "UTINYINT", "USMALLINT", "UINTEGER"}


def generate_tpch(db_path, sf: float) -> duckdb.DuckDBPyConnection:
    """Create a DuckDB file holding TPC-H at the given scale factor."""
    db_path = Path(db_path)
    if db_path.exists():
        db_path.unlink()
    con = duckdb.connect(str(db_path))
    con.execute("INSTALL tpch")
    con.execute("LOAD tpch")
    con.execute(f"CALL dbgen(sf={float(sf)})")
    return con


def _fetch_ints(con, table: str, expr: str) -> np.ndarray:
    # ORDER BY rowid pins the row order, so separately fetched columns line up.
    sql = f"SELECT CAST({expr} AS BIGINT) AS v FROM {table} ORDER BY rowid"
    return con.execute(sql).fetchnumpy()["v"].astype(np.int64)


def export_table(con, table: str) -> tuple[dict, dict[str, str]]:
    """Read every supported column of a table as integers.

    Returns ``(raw_columns, skipped)`` in the form catalog.build expects.
    """
    raw: dict = {}
    skipped: dict[str, str] = {}
    for name, sqltype, *_ in con.execute(f"DESCRIBE {table}").fetchall():
        decimal = _DECIMAL.fullmatch(sqltype)
        if sqltype in _INTEGERS:
            kind, scale, values, dictionary = "int", 0, _fetch_ints(con, table, name), None
        elif decimal:
            scale = int(decimal.group(2))
            values = _fetch_ints(con, table, f"{name} * {10 ** scale}")
            values, scale = encoder.reduce_scale(values, scale)
            kind, dictionary = "decimal", None
        elif sqltype == "DATE":
            values = _fetch_ints(con, table, f"datediff('day', DATE '1970-01-01', {name})")
            kind, scale, dictionary = "date", 0, None
        elif sqltype == "VARCHAR":
            distinct = con.execute(f"SELECT DISTINCT {name} FROM {table}").fetchall()
            if len(distinct) > MAX_DICTIONARY:
                skipped[name] = f"{len(distinct)} distinct strings, limit is {MAX_DICTIONARY}"
                continue
            dictionary = sorted(row[0] for row in distinct)
            con.execute("SET VARIABLE packedjit_dict = ?", [dictionary])
            values = _fetch_ints(con, table, f"list_position(getvariable('packedjit_dict'), {name}) - 1")
            kind, scale = "dict", 0
        else:
            skipped[name] = f"unsupported type {sqltype}"
            continue
        if np.any(values < 0) and kind == "dict":
            raise RuntimeError(f"dictionary lookup failed for column {name}")
        try:
            encoder.choose_base_width(values)
        except ValueError as err:
            skipped[name] = str(err)
            continue
        raw[name] = (kind, scale, values, dictionary)
    return raw, skipped


def prepare(out_dir, sf: float, table: str = "lineitem",
            chunk_shift: int = catalog_mod.DEFAULT_CHUNK_SHIFT) -> catalog_mod.Catalog:
    """Generate TPC-H, then export and encode one table into ``out_dir``."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    con = generate_tpch(out_dir / SOURCE_DB, sf)
    try:
        raw, skipped = export_table(con, table)
    finally:
        con.close()
    return catalog_mod.build(out_dir, table, raw, chunk_shift, skipped)


def connect_source(cat: catalog_mod.Catalog) -> duckdb.DuckDBPyConnection:
    """Open the DuckDB copy of the data, read-only."""
    return duckdb.connect(str(cat.path / SOURCE_DB), read_only=True)
