"""Command line: prepare / info / query / show-code / fuzz / bench."""

from __future__ import annotations

import argparse
import sys

from . import bench, codegen, data, engine, fuzz, queries, result, sqlfront
from .catalog import DEFAULT_CHUNK_SHIFT, Catalog


def _sql(args) -> str:
    if args.tpch:
        return queries.TPCH[args.tpch]
    if args.sql:
        return args.sql
    raise SystemExit("give a query with --tpch q6, --tpch q1 or --sql '...'")


def _options(args) -> codegen.Options:
    return codegen.Options(args.level, args.encoded, args.late, args.const_args)


def _add_query_args(p) -> None:
    p.add_argument("--data", required=True, help="directory written by 'prepare'")
    p.add_argument("--tpch", choices=sorted(queries.TPCH), help="a built-in TPC-H query")
    p.add_argument("--sql", help="a query in the supported subset")
    p.add_argument("--level", choices=codegen.LEVELS, default="C",
                   help="P plain, A run-time metadata, C encoding written into the kernel")
    p.add_argument("--encoded", action="store_true", help="encoded-domain predicates (level C)")
    p.add_argument("--late", action="store_true", help="late unpacking")
    p.add_argument("--const-args", action="store_true", help="pass WHERE constants as arguments")
    p.add_argument("--layout", choices=("uniform", "chunked"), help="level A only")


def cmd_prepare(args) -> int:
    cat = data.prepare(args.out, args.sf, chunk_shift=args.chunk_shift)
    print(f"wrote {cat.n} rows of {cat.table} to {cat.path}")
    return cmd_info(argparse.Namespace(data=args.out))


def cmd_info(args) -> int:
    cat = Catalog.load(args.data)
    print(f"{cat.table}: {cat.n} rows, {1 << cat.chunk_shift} rows per chunk")
    print(f"{'column':<18}{'kind':<9}{'scale':>5}{'width':>6}{'base':>10}{'plain KiB':>11}{'uniform':>9}{'chunked':>9}")
    totals = [0, 0, 0]
    for col in cat.columns.values():
        sizes = [cat.nbytes(col.name, layout) for layout in ("plain", "uniform", "chunked")]
        totals = [t + s for t, s in zip(totals, sizes)]
        print(f"{col.name:<18}{col.kind:<9}{col.scale:>5}{col.width:>6}{col.base:>10}"
              + "".join(f"{s / 1024:>{w}.1f}" for s, w in zip(sizes, (11, 9, 9))))
    print(f"{'total':<48}" + "".join(f"{s / 1024:>{w}.1f}" for s, w in zip(totals, (11, 9, 9))))
    for name, reason in cat.skipped.items():
        print(f"skipped {name}: {reason}")
    return 0


def cmd_query(args) -> int:
    cat = Catalog.load(args.data)
    sql = _sql(args)
    bound, rows = engine.run_query(sql, cat, args.backend, _options(args), args.layout)
    print("\t".join(out.name for out in bound.outputs))
    for row in rows:
        print("\t".join(str(v) for v in row))
    if args.check:
        ok = result.rows_match(bound, rows, engine.reference_rows(sql, cat))
        print("matches DuckDB" if ok else "DOES NOT MATCH DuckDB", file=sys.stderr)
        return 0 if ok else 1
    return 0


def cmd_show_code(args) -> int:
    cat = Catalog.load(args.data)
    kernel = codegen.generate(sqlfront.bind(_sql(args), cat), cat, _options(args))
    print(kernel.source, end="")
    return 0


def cmd_fuzz(args) -> int:
    cat = Catalog.load(args.data)
    checked, failures = fuzz.run(cat, args.count, args.seed, args.backend)
    for f in failures:
        print(f"FAIL [{f.config}] {f.sql}\n     {f.detail}")
    print(f"{checked} queries checked on backend {args.backend}, {len(failures)} failures (seed {args.seed})")
    return 1 if failures else 0


def cmd_bench(args) -> int:
    cat = Catalog.load(args.data)
    if args.backend == "cuda":
        print(engine.gpu_runtime().describe())
    records = bench.run_matrix(cat, args.backend, args.queries, repeats=args.repeats)
    print(bench.format_table(records))
    if args.backend == "twin":
        print("note: twin timings come from a sequential CPU loop and are not results")
    if args.out:
        bench.write_csv(records, args.out)
        print(f"wrote {args.out}")
    return 0 if all(r["correct"] for r in records) else 1


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="packedjit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="generate TPC-H lineitem and encode it")
    p.add_argument("--sf", type=float, default=0.01, help="TPC-H scale factor")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--chunk-shift", type=int, default=DEFAULT_CHUNK_SHIFT,
                   help="log2 of rows per chunk in the chunked layout")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("info", help="show column encodings and sizes")
    p.add_argument("--data", required=True)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("query", help="run a query")
    _add_query_args(p)
    p.add_argument("--backend", choices=engine.BACKENDS, default="twin")
    p.add_argument("--check", action="store_true", help="compare the answer with DuckDB")
    p.set_defaults(func=cmd_query)

    p = sub.add_parser("show-code", help="print the generated kernel source")
    _add_query_args(p)
    p.set_defaults(func=cmd_show_code)

    p = sub.add_parser("fuzz", help="check random queries against DuckDB")
    p.add_argument("--data", required=True)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", choices=engine.BACKENDS, default="twin")
    p.set_defaults(func=cmd_fuzz)

    p = sub.add_parser("bench", help="run the experiment matrix")
    p.add_argument("--data", required=True)
    p.add_argument("--backend", choices=("twin", "cuda"), default="twin")
    p.add_argument("--queries", nargs="+", choices=sorted(queries.TPCH))
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", help="CSV file to write")
    p.set_defaults(func=cmd_bench)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (sqlfront.UnsupportedSQL, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
