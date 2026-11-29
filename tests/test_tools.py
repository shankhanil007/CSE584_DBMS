"""Random-query tester, benchmark harness and command line."""

import csv

from packedjit import bench, cli, fuzz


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
