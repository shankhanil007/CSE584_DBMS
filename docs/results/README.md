# CPU results (no GPU)

`cpu_sf1_planner_<order>.csv`: `packedjit bench --suite planner --variants --repeats 1`
on TPC-H SF 1 (6,001,215 rows) in TPC-H, sorted-by-`l_shipdate` and shuffled
(seed 42) row order, run on the CPU twin on 2026-11-29. 31 queries (Q6 and 30
variants) × 12 configurations each; every answer matched DuckDB.

Use these columns: `pass_rate`, `values_per_row`, `thread_bits_per_row`,
`warp_bits_per_row`, `chunks_skipped_pct`, `stage_order`, `data_bytes`,
`correct`. They are exact counts of what each kernel reads and do not depend
on the hardware. **Ignore `compile_ms` and `run_ms_*`**: they are the CPU
twin's (C++ compiler, sequential loop), not GPU numbers.

`regret_sf1_<data>.csv`: `packedjit regret --variants --zone` at SF 1 on TPC-H,
sorted, shuffled and skewed data, plus two runs with wrong statistics
(`stale_zonemaps`: planned with the sorted data's zone maps, `drift50`: min/max
made 50% wider). Exact read counts, see PROJECT_CONTEXT.md section 9.9.
