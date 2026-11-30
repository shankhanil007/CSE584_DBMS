"""Command line: prepare / info / query / show-code / plan / variants / fuzz / bench / report."""

from __future__ import annotations

import argparse
import sys

import numpy as np

from . import baselines, bench, codegen, report, data, engine, fuzz, planner, queries, result, sqlfront, variants
from .catalog import DEFAULT_CHUNK_SHIFT, Catalog


def _sql(args) -> str:
    if args.tpch:
        return queries.TPCH[args.tpch]
    if args.sql:
        return args.sql
    raise SystemExit("give a query with --tpch q6, --tpch q1 or --sql '...'")


def _options(args) -> codegen.Options:
    return codegen.Options(args.level, args.encoded, args.late, args.const_args,
                           plan=args.plan, merge_ranges=args.merge, zone_skip=args.zone,
                           count_unpacks=getattr(args, "count", False), reduce=args.reduce,
                           split=args.split, acc=args.acc, narrow=args.narrow,
                           zone_check=args.zone_check)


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
    p.add_argument("--plan", choices=codegen.PLANS, default="off",
                   help="planner filter order (rule 1); 'off' tests the whole WHERE at once")
    p.add_argument("--merge", action="store_true", help="one unsigned test per range (rule 2)")
    p.add_argument("--zone", action="store_true", help="skip chunks by their min/max (rule 5)")
    p.add_argument("--split", choices=planner.SPLITS, default="each",
                   help="each: one test per filter stage; warp: test stages together unless "
                        "a separate test drops at least half of the warps")
    p.add_argument("--zone-check", choices=codegen.ZONE_CHECKS, default="chunk",
                   help="with --zone: test each chunk once and skip it whole (chunk), or test on every row "
                        "(row, as in the first two GPU runs)")
    p.add_argument("--narrow", action="store_true",
                   help="32-bit row index and packed reads where the catalog shows they fit")
    p.add_argument("--acc", choices=codegen.ACC_MODES, default="switch",
                   help="GROUP BY totals: switch on the group (registers) or index by it (local memory)")
    p.add_argument("--reduce", choices=codegen.REDUCTIONS, default="block",
                   help="how thread totals reach the result: an atomic per thread, per warp "
                        "or per block (default)")


def cmd_prepare(args) -> int:
    cat = data.prepare(args.out, args.sf, chunk_shift=args.chunk_shift, order=args.order)
    print(f"wrote {cat.n} rows of {cat.table} to {cat.path} in {cat.order} order")
    return cmd_info(argparse.Namespace(data=args.out))


def cmd_info(args) -> int:
    cat = Catalog.load(args.data)
    print(f"{cat.table}: {cat.n} rows in {cat.order} order, {1 << cat.chunk_shift} rows per chunk")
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
    options = _options(args)
    if options.count_unpacks:
        if args.backend == "numpy":
            raise ValueError("--count needs a generated kernel: use --backend twin or cuda")
        bound = sqlfront.bind(sql, cat)
        kernel = codegen.generate(bound, cat, options, args.layout)
        counts = np.zeros(len(kernel.columns), dtype=np.uint64)
        raw = engine.run_kernel(kernel, bound, cat, args.backend, args.layout, counts)
        rows = result.finalize(bound, raw, cat)
    else:
        bound, rows = engine.run_query(sql, cat, args.backend, options, args.layout)
    print("\t".join(out.name for out in bound.outputs))
    for row in rows:
        print("\t".join(str(v) for v in row))
    if options.count_unpacks:
        print("values unpacked per column (counted by the kernel):", file=sys.stderr)
        for name, c in zip(kernel.columns, counts.tolist()):
            print(f"  {name:<18}{c:>12,d}  ({c / cat.n:.4f} per row)", file=sys.stderr)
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


def cmd_plan(args) -> int:
    """Show the plan for each order and exactly what its kernel would read."""
    cat = Catalog.load(args.data)
    sql = _sql(args)
    bound = sqlfront.bind(sql, cat)
    level, layout = args.level, codegen.layout_for(codegen.Options(args.level), args.layout)
    print(f"{cat.table}: {cat.n:,} rows in {cat.order} order, level {level}, layout {layout}")
    chosen = planner.make_plan(bound, cat, args.order, level, layout, zone_skip=args.zone, split=args.split)
    print(planner.describe(chosen))
    values = {s.col: cat.decode(s.col, "plain") for s in chosen.stages}
    alive = np.ones(cat.n, dtype=bool)
    print(f"\n{'stage':<7}{'column':<18}{'est. pass':>10}{'actual':>9}{'rows tested':>14}{'rows passed':>14}")
    for i, s in enumerate(chosen.stages, 1):
        v = values[s.col]
        ok = np.ones(cat.n, dtype=bool)
        if s.lo is not None:
            ok &= v >= s.lo
        if s.hi is not None:
            ok &= v <= s.hi
        tested = int(alive.sum())
        alive &= ok
        print(f"{i:<7}{s.col:<18}{s.est_sel:>10.2%}{ok.mean():>9.2%}{tested:>14,d}{int(alive.sum()):>14,d}")
    late = args.late
    print(f"\nwhat each kernel reads ({'late' if late else 'eager'} unpacking of other columns"
          f"{', block skip' if args.zone else ''}), counted exactly:")
    print(f"{'plan':<14}{'stage order':<44}{'vals/row':>9}{'bits/row thread':>16}{'bits/row warp':>14}"
          f"{'chunks skipped':>15}")
    rows = [("off (naive)", None)] + [(o, planner.make_plan(bound, cat, o, level, layout, zone_skip=args.zone))
                                       for o in planner.ORDERS]
    rows.append(("warp, grouped", planner.make_plan(bound, cat, "warp", level, layout, zone_skip=args.zone,
                                                    split="warp")))
    for name, plan in rows:
        zone = args.zone and plan is not None
        work = planner.simulate(bound, cat, plan, late if plan is not None else False, zone, level, layout)
        order = (" > ".join(" + ".join(s.col for s in g) for g in plan.stage_groups())
                 if plan is not None else "all columns, then filter")
        print(f"{name:<14}{order:<44}{work.values_per_row:>9.2f}{work.thread_bits_per_row:>16.2f}"
              f"{work.warp_bits_per_row:>14.2f}{work.chunks_skipped:>9,d}/{work.nchunks:,d}")
    return 0


def cmd_variants(args) -> int:
    cat = Catalog.load(args.data)
    for v in variants.q6_variants(cat, seed=args.seed):
        print(f"{v.name}\t{v.sql}")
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
    print(f"data: {cat.n:,} rows in {cat.order} order; suite {args.suite}")
    if args.suite == "cache":
        records = bench.run_cache(cat, args.backend, args.count, args.seed)
    elif args.suite in baselines.SYSTEMS:
        queries_ = bench.query_set(cat, args.queries, args.variants, args.seed)
        if args.suite == "duckdb":
            records = baselines.run_duckdb(cat, queries_, args.repeats, workdir=args.workdir)
        elif args.suite == "sirius":
            try:
                records = baselines.run_sirius(cat, queries_, args.repeats, args.workdir)
            except baselines.SiriusUnavailable as err:
                print(f"Sirius is not available: {err}\nNothing timed (see NEXT_STEPS.md).")
                return 1
        elif args.suite == "endtoend":
            records = baselines.run_endtoend(cat, queries_, bench.PLANNER_CHOICE, args.backend, args.repeats)
        else:
            cudf = baselines.import_cudf()
            if cudf is None:
                print("cudf is not installed (or cannot load); see NEXT_STEPS.md. Skipped.")
                return 0
            records = baselines.run_frames(cat, queries_, cudf, "cudf", args.repeats)
    else:
        configs = {"planner": bench.planner_configs, "reduce": bench.reduce_configs,
                   "levels": bench.default_configs, "core": bench.core_configs}[args.suite]()
        queries_ = args.queries or (["q6"] if args.suite == "planner" else None)
        records = bench.run_matrix(cat, args.backend, queries_, configs, args.repeats,
                                   with_variants=args.variants, seed=args.seed)
    print(bench.format_table(records))
    if args.backend == "twin" and args.suite not in ("duckdb", "cudf", "sirius"):
        print("note: twin timings come from a CPU emulation and are not results")
    if args.out:
        bench.write_csv(records, args.out)
        print(f"wrote {args.out}")
    return 0 if all(r["correct"] for r in records) else 1


def cmd_report(args) -> int:
    print(report.report(args.folder), end="")
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(prog="packedjit", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("prepare", help="generate TPC-H lineitem and encode it")
    p.add_argument("--sf", type=float, default=0.01, help="TPC-H scale factor")
    p.add_argument("--out", required=True, help="output directory")
    p.add_argument("--chunk-shift", type=int, default=DEFAULT_CHUNK_SHIFT,
                   help="log2 of rows per chunk (chunked layout and zone maps)")
    p.add_argument("--order", default="tpch",
                   help="row order: tpch (default), sorted:<column> or shuffled[:seed]")
    p.set_defaults(func=cmd_prepare)

    p = sub.add_parser("info", help="show column encodings and sizes")
    p.add_argument("--data", required=True)
    p.set_defaults(func=cmd_info)

    p = sub.add_parser("query", help="run a query")
    _add_query_args(p)
    p.add_argument("--backend", choices=engine.BACKENDS, default="twin")
    p.add_argument("--check", action="store_true", help="compare the answer with DuckDB")
    p.set_defaults(func=cmd_query)

    p.add_argument("--count", action="store_true",
                   help="count the values the kernel unpacks, per column")
    p = sub.add_parser("show-code", help="print the generated kernel source")
    _add_query_args(p)
    p.set_defaults(func=cmd_show_code)

    p = sub.add_parser("plan", help="show the planner's choices and what each order reads")
    p.add_argument("--data", required=True)
    p.add_argument("--tpch", choices=sorted(queries.TPCH))
    p.add_argument("--sql")
    p.add_argument("--level", choices=codegen.LEVELS, default="C")
    p.add_argument("--layout", choices=("uniform", "chunked"), help="level A only")
    p.add_argument("--order", choices=planner.ORDERS, default="warp", help="order to describe in full")
    p.add_argument("--eager", dest="late", action="store_false",
                   help="unpack non-filter columns before the filters (default: late)")
    p.add_argument("--zone", action="store_true", help="include block skipping")
    p.add_argument("--split", choices=planner.SPLITS, default="each",
                   help="which stages share one test (for the plan described in full)")
    p.set_defaults(func=cmd_plan)

    p = sub.add_parser("variants", help="print the Q6 variants used by 'bench --variants'")
    p.add_argument("--data", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.set_defaults(func=cmd_variants)

    p = sub.add_parser("fuzz", help="check random queries against DuckDB")
    p.add_argument("--data", required=True)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--backend", choices=engine.BACKENDS, default="twin")
    p.set_defaults(func=cmd_fuzz)

    p = sub.add_parser("bench", help="run an experiment suite")
    p.add_argument("--data", required=True)
    p.add_argument("--backend", choices=("twin", "cuda"), default="twin")
    p.add_argument("--suite", choices=bench.SUITES, default="levels",
                   help="levels (Oct matrix), planner (E1 ablation), reduce (atomics), cache (E3), "
                        "duckdb, cudf and sirius (E2 baselines), endtoend (ours, SQL in, rows out)")
    p.add_argument("--queries", nargs="+", choices=sorted(queries.TPCH))
    p.add_argument("--variants", action="store_true", help="add the Q6 variants (E1)")
    p.add_argument("--count", type=int, default=20, help="queries in the cache stream")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--out", help="CSV file to write")
    p.add_argument("--workdir", help="duckdb, sirius: where to write their DuckDB file and Sirius's config "
                                       "(deleted afterwards; default: a temp dir)")
    p.set_defaults(func=cmd_bench)

    p = sub.add_parser("report", help="analyse a results folder written by scripts/run_gpu.sh")
    p.add_argument("folder")
    p.set_defaults(func=cmd_report)

    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (sqlfront.UnsupportedSQL, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
