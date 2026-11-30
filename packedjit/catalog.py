"""Per-column encoding metadata, saved as ``catalog.json`` plus ``.npy`` files.

Every column is stored three ways so that all experiments read the same rows:

- ``<col>.plain.npy``         uncompressed int32 or int64 values
- ``<col>.uniform.npy``       packed words, one base and width for the column
- ``<col>.chunked.npy``       packed words, base and width per chunk
- ``<col>.chunked.meta.npy``  the per-chunk ``[word offset, base, width]``
- ``<col>.zone.npy``          the per-chunk ``[min, max]`` (a zone map), used by
                              the planner to estimate costs and to skip blocks

Catalogs written before zone maps existed still load: the zone map is then
computed from the plain values on first use.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from . import encoder

CATALOG_FILE = "catalog.json"
DEFAULT_CHUNK_SHIFT = 10  # 1024 rows per chunk
KINDS = ("int", "decimal", "date", "dict")
LAYOUTS = ("plain", "uniform", "chunked")
_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class Column:
    name: str
    kind: str  # one of KINDS
    scale: int  # decimal digits after the point; 0 unless kind is "decimal"
    n: int
    min: int
    max: int
    base: int  # uniform layout
    width: int  # uniform layout
    plain_dtype: str  # "int32" or "int64"
    dictionary: list[str] | None = None

    @property
    def cardinality_bound(self) -> int:
        """Number of distinct values the column could hold (max - min + 1)."""
        return self.max - self.min + 1


@dataclass
class Catalog:
    path: Path
    table: str
    n: int
    chunk_shift: int
    columns: dict[str, Column]
    skipped: dict[str, str] = field(default_factory=dict)  # column -> reason
    order: str = "tpch"  # row order: "tpch", "sorted:<column>" or "shuffled:<seed>"
    _cache: dict = field(default_factory=dict, repr=False, compare=False)

    # -- loading -----------------------------------------------------------

    @classmethod
    def load(cls, path) -> "Catalog":
        path = Path(path)
        doc = json.loads((path / CATALOG_FILE).read_text())
        columns = {c["name"]: Column(**c) for c in doc["columns"]}
        return cls(path, doc["table"], doc["n"], doc["chunk_shift"], columns,
                   doc.get("skipped", {}), doc.get("order", "tpch"))

    def save(self) -> None:
        doc = {
            "table": self.table,
            "n": self.n,
            "chunk_shift": self.chunk_shift,
            "columns": [asdict(c) for c in self.columns.values()],
            "skipped": self.skipped,
            "order": self.order,
        }
        (self.path / CATALOG_FILE).write_text(json.dumps(doc, indent=2) + "\n")

    def column(self, name: str) -> Column:
        try:
            return self.columns[name]
        except KeyError:
            reason = self.skipped.get(name)
            hint = f" (not exported: {reason})" if reason else ""
            raise KeyError(f"unknown column {name!r} in table {self.table!r}{hint}") from None

    def _load(self, filename: str) -> np.ndarray:
        if filename not in self._cache:
            self._cache[filename] = np.load(self.path / filename)
        return self._cache[filename]

    # -- column data -------------------------------------------------------

    def plain(self, name: str) -> np.ndarray:
        return self._load(f"{self.column(name).name}.plain.npy")

    def uniform(self, name: str) -> np.ndarray:
        return self._load(f"{self.column(name).name}.uniform.npy")

    def chunked(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        col = self.column(name).name
        return self._load(f"{col}.chunked.npy"), self._load(f"{col}.chunked.meta.npy")

    def uniform_meta(self, name: str) -> np.ndarray:
        """Chunk metadata describing the uniform buffer (see encoder)."""
        key = ("uniform_meta", name)
        if key not in self._cache:
            col = self.column(name)
            self._cache[key] = encoder.uniform_as_chunks(col.n, col.base, col.width, self.chunk_shift)
        return self._cache[key]

    def zone(self, name: str) -> np.ndarray:
        """Per-chunk ``[min, max]`` of a column, int64 of shape ``(nchunks, 2)``."""
        key = ("zone", name)
        if key not in self._cache:
            col = self.column(name).name
            path = self.path / f"{col}.zone.npy"
            if path.exists():
                self._cache[key] = np.load(path)
            else:
                self._cache[key] = zone_map(self.plain(col), self.chunk_shift)
        return self._cache[key]

    def zone_bounds(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Per-chunk minimum and maximum as two arrays, of length 1 if every chunk has the same."""
        key = ("zone_bounds", name)
        if key not in self._cache:
            zone = self.zone(name)
            if (zone == zone[0]).all():
                zone = zone[:1]
            self._cache[key] = (zone[:, 0].copy(), zone[:, 1].copy())
        return self._cache[key]

    @property
    def nchunks(self) -> int:
        rows = 1 << self.chunk_shift
        return max((self.n + rows - 1) // rows, 1)

    def decode(self, name: str, layout: str = "uniform") -> np.ndarray:
        """Logical int64 values of a column, read through the given layout."""
        col = self.column(name)
        if layout == "plain":
            return self.plain(name).astype(np.int64)
        if layout == "uniform":
            return encoder.decode_uniform(self.uniform(name), col.base, col.width, col.n)
        if layout == "chunked":
            words, meta = self.chunked(name)
            return encoder.decode_chunked(words, meta, col.n, self.chunk_shift)
        raise ValueError(f"unknown layout {layout!r}")

    def nbytes(self, name: str, layout: str) -> int:
        """Bytes a kernel needs on the device for this column and layout."""
        if layout == "plain":
            return self.plain(name).nbytes
        if layout == "uniform":
            return self.uniform(name).nbytes
        if layout == "chunked":
            words, meta = self.chunked(name)
            return words.nbytes + meta.nbytes
        raise ValueError(f"unknown layout {layout!r}")


def zone_map(values: np.ndarray, chunk_shift: int) -> np.ndarray:
    """Minimum and maximum of every chunk of ``2**chunk_shift`` rows."""
    rows = 1 << chunk_shift
    n = values.size
    nchunks = max((n + rows - 1) // rows, 1)
    out = np.zeros((nchunks, 2), dtype=np.int64)
    if n == 0:
        return out
    starts = np.arange(0, n, rows)
    v = values.astype(np.int64, copy=False)
    out[: starts.size, 0] = np.minimum.reduceat(v, starts)
    out[: starts.size, 1] = np.maximum.reduceat(v, starts)
    return out


def build(path, table: str, raw_columns: dict, chunk_shift: int = DEFAULT_CHUNK_SHIFT,
          skipped: dict[str, str] | None = None, order: str = "tpch") -> Catalog:
    """Encode columns and write a catalog directory.

    ``raw_columns`` maps a column name to ``(kind, scale, int64 values,
    dictionary or None)``.
    """
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    columns: dict[str, Column] = {}
    n = None
    for name, (kind, scale, values, dictionary) in raw_columns.items():
        if not _NAME.match(name):
            raise ValueError(f"column name {name!r} is not a plain identifier")
        if kind not in KINDS:
            raise ValueError(f"unknown column kind {kind!r}")
        values = np.ascontiguousarray(values, dtype=np.int64)
        if n is None:
            n = values.size
        elif values.size != n:
            raise ValueError("columns have different lengths")

        words, base, width = encoder.encode_uniform(values)
        cwords, cmeta = encoder.encode_chunked(values, chunk_shift)
        lo = int(values.min()) if values.size else 0
        hi = int(values.max()) if values.size else 0
        dtype = "int32" if -(2**31) <= lo and hi < 2**31 else "int64"

        np.save(path / f"{name}.plain.npy", values.astype(dtype))
        np.save(path / f"{name}.uniform.npy", words)
        np.save(path / f"{name}.chunked.npy", cwords)
        np.save(path / f"{name}.chunked.meta.npy", cmeta)
        np.save(path / f"{name}.zone.npy", zone_map(values, chunk_shift))
        columns[name] = Column(name, kind, scale, values.size, lo, hi, base, width, dtype, dictionary)

    cat = Catalog(path, table, n or 0, chunk_shift, columns, skipped or {}, order)
    cat.save()
    return cat
