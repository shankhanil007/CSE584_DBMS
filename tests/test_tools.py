"""Random-query tester, benchmark harness and command line."""

import csv

from packedjit import bench, cli, codegen, fuzz, result, sqlfront, variants


def test_random_queries_match_duckdb(cat):
    checked, failures = fuzz.run(cat, 15, seed=2026)
    assert checked == 15
    assert not failures, "\n".join(f"[{f.config}] {f.sql}\n  {f.detail}" for f in failures)


def test_generator_is_repeatable(cat):
    a = fuzz.QueryGenerator(cat, 3)
    b = fuzz.QueryGenerator(cat, 3)
    assert [a.query() for _ in range(5)] == [b.query() for _ in range(5)]


def test_bench_matrix_on_twin(cat, tmp_path):
    records = bench.run_matrix(cat, "twin", ["q6"], repeats=2)
    assert len(records) == len(bench.default_configs())
    assert all(r["correct"] for r in records)
    by_config = {r["config"]: r for r in records}
    assert by_config["C/uniform"]["data_bytes"] < by_config["P/plain"]["data_bytes"]
    # Level A compiles to one kernel whatever the layout.
    assert by_config["A/uniform"]["signature"] == by_config["A/chunked"]["signature"]
    out = tmp_path / "bench.csv"
    bench.write_csv(records, out)
    with open(out) as f:
        assert len(list(csv.DictReader(f))) == len(records)
    assert "C+enc+late/uniform" in bench.format_table(records)


def test_break_even():
    assert bench.break_even_runs(100, 1.0, 20, 1.5) == 160  # 80 ms extra, 0.5 ms saved per run
    assert bench.break_even_runs(100, 2.0, 20, 1.5) is None  # slower per run: never
    assert bench.break_even_runs(10, 1.0, 20, 1.5) == 0


def test_cli(cat, capsys):
    data_dir = str(cat.path)
    assert cli.main(["query", "--data", data_dir, "--tpch", "q6", "--check", "--encoded", "--late"]) == 0
    assert "1193053.2253" in capsys.readouterr().out
    assert cli.main(["query", "--data", data_dir, "--backend", "numpy", "--check",
                     "--sql", "select l_linestatus, count(*) from lineitem group by l_linestatus"]) == 0
    assert cli.main(["show-code", "--data", data_dir, "--tpch", "q1", "--level", "A"]) == 0
    assert "unpack_generic" in capsys.readouterr().out
    assert cli.main(["info", "--data", data_dir]) == 0
    assert "l_extendedprice" in capsys.readouterr().out
    assert cli.main(["query", "--data", data_dir, "--sql", "select * from lineitem"]) == 2
    assert cli.main(["query", "--data", data_dir, "--tpch", "q6", "--level", "A", "--encoded"]) == 2


def test_planner_suite_on_twin(cat):
    records = bench.run_matrix(cat, "twin", ["q6"], bench.planner_configs(), repeats=1)
    assert len(records) == len(bench.planner_configs()) and all(r["correct"] for r in records)
    by = {r["config"]: r for r in records}
    assert by["C/uniform"]["values_per_row"] == 4.0  # naive: every column, every row
    assert by["C+late+plan:warp/uniform"]["values_per_row"] < 1.5
    assert by["C+late+plan:rank/uniform"]["stage_order"].startswith("l_discount")
    assert by["P/plain"]["thread_bits_per_row"] == 128.0
    assert {r["pass_rate"] for r in records} == {records[0]["pass_rate"]}


def test_reduce_suite_on_twin(cat, capsys):
    configs = bench.reduce_configs()
    records = bench.run_matrix(cat, "twin", ["q6"], configs, repeats=1)
    assert all(r["correct"] for r in records)
    assert [r["reduce"] for r in records] == [c.options.reduce for c in configs]
    assert {r["reduce"] for r in records} == set(codegen.REDUCTIONS)
    assert cli.main(["query", "--data", str(cat.path), "--tpch", "q1", "--check", "--reduce", "warp"]) == 0
    assert "matches DuckDB" in capsys.readouterr().err


def test_cache_suite_on_twin(cat):
    records = bench.run_cache(cat, "twin", count=6, seed=1)
    assert all(r["correct"] for r in records)
    hits = {m: sum(r["hit"] for r in records if r["mode"] == m) for m in ("no cache", "cache", "cache + const args")}
    assert hits["no cache"] == 0
    assert hits["cache + const args"] > hits["cache"]
    assert "cache + const args" in bench.format_table(records)


def test_q6_variants(cat, duck):
    vs = variants.q6_variants(cat)
    assert len(vs) == len(variants.FILTER_COUNTS) * len(variants.PASS_RATES)
    assert vs == variants.q6_variants(cat)  # reproducible
    for v in vs:
        bound = sqlfront.bind(v.sql, cat)
        assert bound.where is not None
    # A sample runs through the planner and matches DuckDB.
    records = bench.run_matrix(cat, "twin", [], bench.planner_configs()[-2:], 1, with_variants=True)
    assert all(r["correct"] for r in records)
    one_filter_1pct = next(r for r in records if r["query"] == "q6v_1f_1pct")
    assert one_filter_1pct["pass_rate"] < 0.03


def test_cli_planner_commands(cat, sorted_cat, capsys):
    d = str(cat.path)
    assert cli.main(["plan", "--data", d, "--tpch", "q6"]) == 0
    out = capsys.readouterr().out
    assert "stage 1" in out and "rank" in out and "bits/row warp" in out
    assert cli.main(["plan", "--data", str(sorted_cat.path), "--tpch", "q6", "--zone"]) == 0
    assert "zone maps can skip chunks on: l_shipdate" in capsys.readouterr().out
    assert cli.main(["query", "--data", d, "--tpch", "q6", "--check", "--encoded", "--late",
                     "--plan", "warp", "--merge", "--zone", "--count"]) == 0
    captured = capsys.readouterr()
    assert "1193053.2253" in captured.out and "l_extendedprice" in captured.err
    assert cli.main(["show-code", "--data", d, "--tpch", "q6", "--plan", "rank", "--merge"]) == 0
    assert "unsigned long long" in capsys.readouterr().out
    assert cli.main(["variants", "--data", d]) == 0
    assert "q6v_5f_90pct" in capsys.readouterr().out
    assert cli.main(["query", "--data", d, "--tpch", "q6", "--merge"]) == 2  # needs --plan


def test_baselines_answer_like_duckdb(cat):
    import pandas

    from packedjit import baselines, fuzz
    queries_ = bench.query_set(cat, None, True)[::4]
    gen = fuzz.QueryGenerator(cat, 11)
    extra = []
    while len(extra) < 25:
        sql = gen.query()
        try:
            sqlfront.bind(sql, cat)
        except Exception:
            continue
        extra.append((f"random{len(extra)}", sql))
    duck = baselines.run_duckdb(cat, queries_, repeats=1)
    frames = baselines.run_frames(cat, queries_ + extra, pandas, "pandas", repeats=1)
    assert len(duck) == len(queries_) and all(r["correct"] for r in duck)
    assert all(r["correct"] for r in frames), [r["query"] for r in frames if not r["correct"]]
    assert frames[0]["data_bytes"] > 0 and duck[0]["data_order"] == "tpch"


def test_report_reads_a_results_folder(cat, tmp_path, capsys):
    import pandas

    from packedjit import baselines, report
    qs = ["q6"]
    for name, configs in (("planner_tpch", bench.planner_configs()), ("reduce_tpch", bench.reduce_configs()),
                          ("levels", bench.default_configs())):
        bench.write_csv(bench.run_matrix(cat, "twin", qs if name != "levels" else None, configs, repeats=1),
                        tmp_path / f"{name}.csv")
    bench.write_csv(bench.run_cache(cat, "twin", 3), tmp_path / "cache.csv")
    q = bench.query_set(cat, qs)
    bench.write_csv(baselines.run_duckdb(cat, q, repeats=1), tmp_path / "duckdb.csv")
    bench.write_csv(baselines.run_frames(cat, q, pandas, "cudf", repeats=1), tmp_path / "cudf.csv")
    text = report.report(tmp_path)
    for title, _ in report.SECTIONS:
        assert title in text
    assert "no planner" not in text and "C+enc+late+plan:warp+merge+zone+split:warp" in text
    assert "| q6 |" in text.split("## 9. E2 baselines")[1]
    assert cli.main(["report", str(tmp_path)]) == 0
    assert "## 5. Planner regret" in capsys.readouterr().out
    assert cli.main(["bench", "--data", str(cat.path), "--suite", "duckdb", "--repeats", "1"]) == 0
