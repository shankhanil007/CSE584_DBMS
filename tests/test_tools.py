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
    assert len(duck) == 2 * len(queries_) and all(r["correct"] for r in duck)
    assert [r["system"] for r in duck] == ["duckdb-file"] * len(queries_) + ["duckdb"] * len(queries_)
    # The two storages really differ: compressed on file, uncompressed in memory.
    assert "BitPacking" in duck[0]["detail"] and "Uncompressed" not in duck[0]["detail"].split(",")[3]
    assert "Uncompressed 100%" in duck[-1]["detail"]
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


def test_baseline_copies_follow_the_catalog_row_order(cat, sorted_cat):
    import duckdb

    from packedjit import baselines
    for c, ordered in ((cat, False), (sorted_cat, True)):
        con = duckdb.connect()
        baselines._copy_lineitem(con, c)
        dates = [r[0] for r in con.execute("select l_shipdate from lineitem").fetchall()]
        assert len(dates) == c.n
        assert (dates == sorted(dates)) == ordered
        con.close()


def test_sirius_harness_without_sirius(cat, tmp_path, monkeypatch):
    # Sirius only loads on Linux with an NVIDIA GPU. With the extension
    # statements removed, the same code path runs on plain DuckDB: copy,
    # checkpoint, both pin modes, the CPU pass, and a query that fails.
    from packedjit import baselines
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", [])
    monkeypatch.delenv("SIRIUS_CONFIG_FILE", raising=False)
    queries_ = bench.query_set(cat, ["q6", "q1"]) + [("bad", "select nosuchcolumn from lineitem")]
    recs = baselines.run_sirius(cat, queries_, repeats=1, workdir=tmp_path)
    systems = {}
    for r in recs:
        systems.setdefault(r["system"], []).append(r)
    assert set(systems) == {"sirius", "sirius-raw", "sirius-cpu"}
    for name in ("sirius", "sirius-raw"):
        by_q = {r["query"]: r for r in systems[name]}
        assert by_q["q6"]["correct"] and by_q["q1"]["correct"]
        assert not by_q["bad"]["correct"] and by_q["bad"]["run_ms_median"] == ""
        assert "failed on GPU" in by_q["bad"]["detail"]
    assert "usage_limit_fraction" in (tmp_path / "sirius.yaml").read_text()
    assert not list(tmp_path.glob("*.duckdb"))  # the pinned copy is deleted
    cols = baselines.query_columns(cat, bench.query_set(cat, None, True))
    assert len(cols) == 8 and "l_comment" not in cols and "l_orderkey" not in cols
    assert "q6" in baselines.format_table(recs)


def test_sirius_unavailable_is_reported(cat, tmp_path, monkeypatch):
    from packedjit import baselines
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", ["load no_such_extension_here"])
    with __import__("pytest").raises(baselines.SiriusUnavailable):
        baselines.run_sirius(cat, bench.query_set(cat, ["q6"]), repeats=1, workdir=tmp_path)
    assert cli.main(["bench", "--data", str(cat.path), "--suite", "sirius", "--queries", "q6",
                     "--repeats", "1", "--workdir", str(tmp_path)]) == 1
    assert not list(tmp_path.glob("*.duckdb"))


def _fake_status(loaded, reason):
    return [f"create or replace macro sirius_status() as table select true driver_found, '13.0' "
            f"cuda_driver_version, 'sirius_cuda13' backend, {loaded} backend_loaded, {loaded} gpu_execution, "
            f"{reason} fallback_reason"]


def test_sirius_without_its_gpu_backend_is_unavailable(cat, tmp_path, monkeypatch, capsys):
    # LOAD sirius succeeds even when the GPU backend did not install (2026-11-30
    # run); sirius_status() is what tells. A macro plays its part here.
    import pytest

    from packedjit import baselines
    monkeypatch.delenv("SIRIUS_CONFIG_FILE", raising=False)
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", _fake_status("false", "'download timed out'"))
    with pytest.raises(baselines.SiriusUnavailable, match="download timed out"):
        baselines.run_sirius(cat, bench.query_set(cat, ["q6"]), repeats=1, workdir=tmp_path)
    assert baselines.check_sirius(tmp_path) == 1
    assert "download timed out" in capsys.readouterr().out
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", _fake_status("true", "null"))
    assert baselines.check_sirius(tmp_path) == 0
    assert "Sirius GPU backend loaded" in capsys.readouterr().out
    assert "usage_limit_fraction" in (tmp_path / "sirius.yaml").read_text()  # caps apply to the check too
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", ["select 1"])  # no sirius_status at all
    assert baselines.check_sirius(tmp_path) == 1


def test_sirius_download_setup():
    # Plain SET reaches only this connection (http_timeout is session-scoped).
    import duckdb

    from packedjit import baselines
    # Without httpfs DuckDB's HTTP client rejects responses over 100 MiB; the backend is 727 MB.
    assert baselines.SIRIUS_SETUP.index("load httpfs") < baselines.SIRIUS_SETUP.index("install sirius")
    # http_timeout is how long a transfer may stall, on each of 8 tries: keep it short.
    if "PACKEDJIT_SIRIUS_HTTP_TIMEOUT" not in __import__("os").environ:
        assert baselines.SIRIUS_HTTP_TIMEOUT == 60
    sets = [s for s in baselines.SIRIUS_SETUP if "http_timeout" in s]
    assert baselines.SIRIUS_SETUP.index(sets[-1]) < baselines.SIRIUS_SETUP.index("install sirius")
    con = duckdb.connect()
    try:
        con.execute("load httpfs")
    except duckdb.Error:
        __import__("pytest").skip("httpfs is not installed")
    for s in sets:
        con.execute(s)
    for c in (con, con.cursor()):  # this connection, and a new one on the same database
        assert int(c.execute("select current_setting('http_timeout')").fetchone()[0]) == baselines.SIRIUS_HTTP_TIMEOUT


def _logged(tmp_path, code):
    """Run check_sirius_logged on a stand-in child; (exit code, saved log)."""
    import sys

    from packedjit import baselines
    got = baselines.check_sirius_logged(tmp_path / "work", tmp_path / "log.txt", [sys.executable, "-u", "-c", code])
    return got, (tmp_path / "log.txt").read_text()


def test_sirius_check_saves_everything_it_prints(tmp_path, capsys):
    # The second run's reason for skipping Sirius was never saved (2026-11-30).
    code, log = _logged(tmp_path, "import os, pathlib, sys; os.write(2, b'from C++ stderr\\n');"
                                  "print('status in', pathlib.Path.home() / 'x'); sys.exit(1)")
    assert code == 1
    assert log.startswith("== Sirius check")  # run_sirius.sh looks for this line
    for text in ("from C++ stderr", "status in ~/x", "libnvidia-ml.so.1", "extensions before:", "extensions after:",
                 "the check failed (exit code 1)"):
        assert text in log
    assert log in capsys.readouterr().out
    code, log = _logged(tmp_path, "print('fine')")
    assert code == 0 and "the check passed" in log


def test_sirius_check_records_a_crash(tmp_path):
    code, log = _logged(tmp_path, "import os, signal; print('loading', flush=True); os.kill(os.getpid(), signal.SIGABRT)")
    assert code == 1
    assert "loading" in log and "killed by signal 6: SIGABRT" in log and "extensions after:" in log


def test_sirius_check_records_an_interrupt(tmp_path):
    # Ctrl-C during a stalled download.
    import signal
    import subprocess
    import sys
    import time

    log = tmp_path / "log.txt"
    parent = subprocess.Popen(
        [sys.executable, "-c", "import sys; from packedjit import baselines; sys.exit(baselines.check_sirius_logged("
         "sys.argv[1], sys.argv[2], [sys.executable, '-u', '-c', 'import time; print(\"installing\"); time.sleep(60)']))",
         str(tmp_path), str(log)], stdout=subprocess.DEVNULL)
    try:
        for _ in range(300):
            if log.exists() and "installing\n" in log.read_text():
                break
            time.sleep(0.1)
        parent.send_signal(signal.SIGINT)
        assert parent.wait(timeout=20) == 130
    finally:
        parent.kill()
    assert "interrupted with Ctrl-C after" in log.read_text()


def test_report_on_the_core_suite_does_not_claim_regret(cat, tmp_path):
    from packedjit import report
    recs = bench.run_matrix(cat, "twin", ["q6"], bench.core_configs(), repeats=1, with_variants=False)
    bench.write_csv(recs, tmp_path / "planner_tpch.csv")
    text = report.report(tmp_path)
    regret = text.split("## 5. Planner regret")[1].split("## 6.")[0]
    assert "| n/a | n/a | n/a |" in regret and "0/1" not in regret
    planning = text.split("## 10. Planning overhead")[1]
    assert "| tpch | q6 | 1 |" in planning and "| tpch | all | 1 |" in planning
    row = [x.strip() for x in next(l for l in planning.splitlines() if "| tpch | q6 |" in l).strip("|").split("|")]
    by = {r["config"]: r for r in recs}
    a, b = by[report.GROUPED_NARROW], by[report.NAIVE]
    assert abs(float(row[5]) - (a["codegen_ms"] - b["codegen_ms"])) < 2e-3
    assert abs(float(row[6]) - (b["run_ms_median"] - a["run_ms_median"])) < 2e-3


def test_report_separates_wrong_from_not_run(tmp_path):
    from packedjit import report
    (tmp_path / "sirius_tpch.csv").write_text(
        "query,system,run_ms_median,correct\nq1,sirius,,0\nq6,sirius,1.5,0\nq7,sirius,1.5,1\n")
    assert "| sirius_tpch.csv | 3 | 1 | 1 |" in report.correctness(tmp_path)


def test_endtoend_and_per_order_report(cat, sorted_cat, tmp_path, monkeypatch):
    from packedjit import baselines, report
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", [])
    for c, order in ((cat, "tpch"), (sorted_cat, "sorted")):
        q = bench.query_set(c, ["q6"])
        e2e = baselines.run_endtoend(c, q, bench.PLANNER_CHOICE, "twin", repeats=1)
        assert e2e[0]["correct"] and e2e[0]["system"] == "endtoend" and e2e[0]["data_bytes"] > 0
        bench.write_csv(e2e, tmp_path / f"endtoend_{order}.csv")
        bench.write_csv(baselines.run_duckdb(c, q, repeats=1), tmp_path / f"duckdb_{order}.csv")
        bench.write_csv(baselines.run_sirius(c, q, repeats=1, workdir=tmp_path / order),
                        tmp_path / f"sirius_{order}.csv")
        bench.write_csv(bench.run_matrix(c, "twin", ["q6"], [bench.Config(bench.PLANNER_CHOICE),
                                                             bench.Config(codegen.Options("C"))], repeats=1),
                        tmp_path / f"planner_{order}.csv")
    text = report.report(tmp_path).split("## 9. E2 baselines")[1]
    assert "### tpch" in text and "### sorted" in text
    for name in ("ours (end to end)", "duckdb", "sirius", "sirius-raw", "sirius-cpu"):
        assert name in text
    assert "x the time of our planner kernel" in text
    assert "- duckdb-file: " in text and "x the time of ours end to end" in text
    assert "| ours (end to end) | duckdb-file | duckdb |" in text


def test_sirius_failed_pin_is_recorded(cat, tmp_path, monkeypatch):
    from packedjit import baselines
    monkeypatch.setattr(baselines, "SIRIUS_SETUP", [])
    monkeypatch.setattr(baselines, "PIN_FAILS_FOR_TESTS", ["select * from no_such_table"])
    recs = baselines.run_sirius(cat, bench.query_set(cat, ["q6"]), repeats=1, workdir=tmp_path)
    pinned = [r for r in recs if r["system"] in ("sirius", "sirius-raw")]
    assert len(pinned) == 2 and all("pin_table failed" in r["detail"] and not r["correct"] for r in pinned)
    assert [r["correct"] for r in recs if r["system"] == "sirius-cpu"] == [1]
