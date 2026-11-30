# Results: sirius-sf10-20261130-152732

## 1. Correctness

| file | records | wrong | not run |
|---|---|---|---|
| duckdb_shuffled.csv | 64 | 0 | 0 |
| duckdb_sorted.csv | 64 | 0 | 0 |
| duckdb_tpch.csv | 64 | 0 | 0 |
| endtoend_shuffled.csv | 32 | 0 | 0 |
| endtoend_sorted.csv | 32 | 0 | 0 |
| endtoend_tpch.csv | 32 | 0 | 0 |
| planner_shuffled.csv | 96 | 0 | 0 |
| planner_sorted.csv | 96 | 0 | 0 |
| planner_tpch.csv | 96 | 0 | 0 |

## 2. Clocks

gpu_trace.csv while busy (utilization >= 50%): SM clock median 1777 MHz, 10th-90th percentile 1617-2022 MHz (5 samples)

## 3. Reduction

no reduce_*.csv

## 4. E1 ablation

Time / naive packed (C/uniform), geometric mean over queries; below 1 is faster.

| config | tpch | sorted | shuffled |
|---|---|---|---|
| P/plain | 2.135 | 2.207 | 2.096 |
| C/uniform | 1.000 | 1.000 | 1.000 |
| C+enc+late+plan:warp+merge+zone+split:warp+narrow/uniform | 0.972 | 0.603 | 0.935 |

## 5. Planner regret

Planner's choice / best level-C configuration of the same query with the same arithmetic width (1.0 = it picked the best; n/a = no other such configuration was run, as in the core suite).

| order | planner configuration | regret (gm) | regret (worst) | not slower than naive |
|---|---|---|---|---|
| tpch | C+enc+late+plan:warp+merge+zone+split:warp+narrow | n/a | n/a | n/a |
| sorted | C+enc+late+plan:warp+merge+zone+split:warp+narrow | n/a | n/a | n/a |
| shuffled | C+enc+late+plan:warp+merge+zone+split:warp+narrow | n/a | n/a | n/a |

## 6. What time follows

R^2 of a straight line: kernel time against MB read per warp, per thread, and pass rate (level C).

| order | runs | warp bits | thread bits | pass rate |
|---|---|---|---|---|
| tpch | 64 | 0.382 | 0.337 | 0.120 |
| sorted | 64 | 0.537 | 0.500 | 0.265 |
| shuffled | 64 | 0.330 | 0.313 | 0.116 |

## 7. Levels, 32-bit, group totals

no levels.csv

## 8. E3 kernel cache

no cache.csv

## 9. E2 baselines

Median ms. Ours (kernel): kernel time only, columns on the GPU, compile excluded. Ours (end to end): SQL in, rows out, kernel cached; compare this one with the other systems. DuckDB: all CPU threads, same row order; duckdb-file = checkpointed file (compressed, the fair baseline), duckdb = in-memory copy (uncompressed). Sirius: lineitem pinned on the GPU, CPU fallback off (sirius = its compression on, sirius-raw = off); sirius-cpu: same process, gpu_execution off (not a plain DuckDB: Sirius disables some optimizers). cuDF: default allocator, generic DataFrame operations (not tuned).

### tpch

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb-file | duckdb |
|---|---|---|---|---|---|
| q1 | 4.150 | 2.600 | 4.420 | 34.697 | 87.659 |
| q6 | 0.904 | 0.597 | 1.621 | 9.779 | 15.007 |
| q6v_1f_10pct | 0.907 | 0.626 | 1.626 | 6.983 | 10.872 |
| q6v_1f_1pct | 0.646 | 0.452 | 1.448 | 6.769 | 7.856 |
| q6v_1f_25pct | 1.652 | 0.751 | 1.592 | 7.545 | 18.537 |
| q6v_1f_50pct | 1.694 | 0.840 | 1.620 | 7.705 | 18.453 |
| q6v_1f_5pct | 0.779 | 0.558 | 1.589 | 6.989 | 10.110 |
| q6v_1f_90pct | 1.294 | 0.535 | 1.381 | 6.696 | 12.778 |
| q6v_2f_10pct | 1.924 | 0.962 | 1.871 | 9.482 | 23.427 |
| q6v_2f_1pct | 1.215 | 0.719 | 1.725 | 15.154 | 12.236 |
| q6v_2f_25pct | 1.993 | 0.954 | 1.827 | 10.684 | 21.291 |
| q6v_2f_50pct | 1.696 | 0.753 | 1.548 | 8.104 | 18.735 |
| q6v_2f_5pct | 1.314 | 0.654 | 1.556 | 8.047 | 13.398 |
| q6v_2f_90pct | 2.260 | 1.035 | 1.786 | 10.106 | 19.068 |
| q6v_3f_10pct | 2.069 | 0.972 | 1.855 | 11.103 | 24.110 |
| q6v_3f_1pct | 1.785 | 0.827 | 2.014 | 11.424 | 17.278 |
| q6v_3f_25pct | 2.619 | 1.220 | 2.024 | 14.010 | 27.668 |
| q6v_3f_50pct | 2.788 | 0.991 | 1.757 | 13.539 | 27.855 |
| q6v_3f_5pct | 2.156 | 1.028 | 2.178 | 11.548 | 23.572 |
| q6v_3f_90pct | 2.258 | 0.763 | 1.335 | 8.957 | 18.670 |
| q6v_4f_10pct | 2.608 | 1.118 | 2.093 | 14.388 | 27.454 |
| q6v_4f_1pct | 2.315 | 0.877 | 1.905 | 13.305 | 21.265 |
| q6v_4f_25pct | 3.263 | 1.309 | 2.314 | 17.975 | 34.854 |
| q6v_4f_50pct | 3.365 | 1.325 | 2.321 | 19.149 | 34.389 |
| q6v_4f_5pct | 2.459 | 1.034 | 2.044 | 14.477 | 25.387 |
| q6v_4f_90pct | 2.821 | 1.147 | 1.821 | 14.588 | 22.453 |
| q6v_5f_10pct | 3.194 | 1.244 | 2.595 | 18.030 | 33.593 |
| q6v_5f_1pct | 2.881 | 0.960 | 2.135 | 15.684 | 25.259 |
| q6v_5f_25pct | 3.331 | 1.312 | 2.170 | 18.471 | 34.314 |
| q6v_5f_50pct | 3.379 | 1.249 | 1.996 | 18.907 | 28.868 |
| q6v_5f_5pct | 3.064 | 1.149 | 2.112 | 16.280 | 31.685 |
| q6v_5f_90pct | 3.385 | 1.146 | 1.721 | 14.664 | 22.614 |

- endtoend: 2.0x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 12.9x the time of our planner kernel (gm over 32 queries)
- duckdb: 23.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 6.38x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- duckdb: 11.45x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32

GPU memory (ours: each query's columns):
- q6 GPU data: ours plain 915 MiB, packed 329 MiB
- q1 GPU data: ours plain 1602 MiB, packed 379 MiB

### sorted

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb-file | duckdb |
|---|---|---|---|---|---|
| q1 | 4.096 | 2.495 | 4.388 | 24.723 | 80.574 |
| q6 | 0.837 | 0.205 | 1.580 | 3.719 | 4.828 |
| q6v_1f_10pct | 0.682 | 0.081 | 0.887 | 1.349 | 3.048 |
| q6v_1f_1pct | 0.582 | 0.052 | 0.836 | 0.972 | 1.544 |
| q6v_1f_25pct | 1.650 | 0.747 | 1.413 | 7.929 | 22.913 |
| q6v_1f_50pct | 1.694 | 0.747 | 1.654 | 7.915 | 26.269 |
| q6v_1f_5pct | 0.626 | 0.067 | 0.834 | 1.102 | 2.114 |
| q6v_1f_90pct | 1.135 | 0.535 | 1.369 | 5.243 | 16.367 |
| q6v_2f_10pct | 1.926 | 0.962 | 2.055 | 15.619 | 26.273 |
| q6v_2f_1pct | 1.198 | 0.176 | 1.228 | 2.958 | 4.274 |
| q6v_2f_25pct | 1.695 | 0.496 | 1.514 | 5.893 | 12.263 |
| q6v_2f_50pct | 1.695 | 0.754 | 1.361 | 8.905 | 21.882 |
| q6v_2f_5pct | 1.249 | 0.255 | 1.199 | 3.999 | 4.771 |
| q6v_2f_90pct | 2.257 | 0.948 | 1.695 | 11.426 | 22.616 |
| q6v_3f_10pct | 2.067 | 0.971 | 1.719 | 12.675 | 29.209 |
| q6v_3f_1pct | 1.775 | 0.275 | 1.444 | 3.667 | 5.733 |
| q6v_3f_25pct | 2.393 | 0.792 | 1.885 | 9.441 | 19.629 |
| q6v_3f_50pct | 2.587 | 0.794 | 1.997 | 9.832 | 23.190 |
| q6v_3f_5pct | 2.044 | 0.469 | 1.615 | 5.755 | 10.565 |
| q6v_3f_90pct | 2.257 | 0.766 | 1.526 | 9.695 | 21.552 |
| q6v_4f_10pct | 2.541 | 0.688 | 2.085 | 7.918 | 16.707 |
| q6v_4f_1pct | 2.308 | 0.349 | 2.088 | 5.053 | 9.920 |
| q6v_4f_25pct | 3.052 | 0.938 | 2.236 | 12.220 | 26.033 |
| q6v_4f_50pct | 3.209 | 1.107 | 2.384 | 15.456 | 30.635 |
| q6v_4f_5pct | 2.432 | 0.573 | 1.957 | 7.130 | 16.305 |
| q6v_4f_90pct | 2.806 | 1.105 | 2.176 | 12.099 | 23.004 |
| q6v_5f_10pct | 3.132 | 0.823 | 1.940 | 11.333 | 24.532 |
| q6v_5f_1pct | 2.877 | 0.440 | 1.665 | 6.744 | 15.774 |
| q6v_5f_25pct | 3.239 | 0.992 | 2.309 | 12.851 | 28.229 |
| q6v_5f_50pct | 3.314 | 1.075 | 2.209 | 14.445 | 27.339 |
| q6v_5f_5pct | 3.033 | 0.694 | 2.303 | 9.071 | 19.632 |
| q6v_5f_90pct | 3.370 | 1.113 | 2.198 | 11.498 | 22.539 |

- endtoend: 3.2x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 13.1x the time of our planner kernel (gm over 32 queries)
- duckdb: 27.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 4.10x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- duckdb: 8.48x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32

### shuffled

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb-file | duckdb |
|---|---|---|---|---|---|
| q1 | 4.179 | 3.041 | 4.552 | 34.552 | 88.338 |
| q6 | 1.607 | 0.614 | 1.711 | 10.248 | 17.917 |
| q6v_1f_10pct | 1.215 | 0.742 | 1.631 | 7.714 | 13.846 |
| q6v_1f_1pct | 0.666 | 0.484 | 1.222 | 7.546 | 9.217 |
| q6v_1f_25pct | 1.653 | 0.748 | 1.304 | 8.422 | 19.096 |
| q6v_1f_50pct | 1.693 | 0.747 | 1.553 | 7.911 | 19.851 |
| q6v_1f_5pct | 0.953 | 0.670 | 1.321 | 7.782 | 11.939 |
| q6v_1f_90pct | 1.134 | 0.534 | 1.055 | 5.735 | 12.909 |
| q6v_2f_10pct | 1.927 | 0.957 | 2.204 | 10.549 | 23.671 |
| q6v_2f_1pct | 1.223 | 0.724 | 1.950 | 10.297 | 14.547 |
| q6v_2f_25pct | 2.156 | 0.919 | 1.931 | 12.121 | 22.244 |
| q6v_2f_50pct | 1.696 | 0.751 | 1.587 | 10.887 | 19.569 |
| q6v_2f_5pct | 1.359 | 0.717 | 1.817 | 8.908 | 15.012 |
| q6v_2f_90pct | 2.259 | 0.949 | 1.861 | 11.700 | 19.142 |
| q6v_3f_10pct | 2.067 | 0.970 | 2.097 | 12.770 | 24.751 |
| q6v_3f_1pct | 1.788 | 0.831 | 2.193 | 12.997 | 18.246 |
| q6v_3f_25pct | 2.721 | 1.242 | 2.712 | 15.827 | 28.403 |
| q6v_3f_50pct | 2.819 | 0.997 | 2.041 | 15.133 | 30.110 |
| q6v_3f_5pct | 2.222 | 1.062 | 2.484 | 13.488 | 25.039 |
| q6v_3f_90pct | 2.258 | 0.767 | 1.470 | 9.814 | 19.959 |
| q6v_4f_10pct | 2.646 | 1.143 | 2.429 | 14.557 | 28.247 |
| q6v_4f_1pct | 2.320 | 0.880 | 2.234 | 14.432 | 22.468 |
| q6v_4f_25pct | 3.339 | 1.321 | 2.827 | 17.213 | 36.599 |
| q6v_4f_50pct | 3.384 | 1.325 | 2.659 | 19.041 | 35.057 |
| q6v_4f_5pct | 2.480 | 1.052 | 2.403 | 15.069 | 26.067 |
| q6v_4f_90pct | 2.821 | 1.148 | 2.119 | 14.819 | 22.998 |
| q6v_5f_10pct | 3.227 | 1.264 | 2.409 | 20.585 | 34.660 |
| q6v_5f_1pct | 2.882 | 0.960 | 2.345 | 15.710 | 26.292 |
| q6v_5f_25pct | 3.360 | 1.317 | 2.818 | 22.071 | 35.257 |
| q6v_5f_50pct | 3.388 | 1.249 | 2.179 | 20.401 | 29.536 |
| q6v_5f_5pct | 3.082 | 1.164 | 2.482 | 16.702 | 32.479 |
| q6v_5f_90pct | 3.382 | 1.148 | 1.974 | 17.191 | 23.044 |

- endtoend: 2.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 13.5x the time of our planner kernel (gm over 32 queries)
- duckdb: 24.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 6.35x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- duckdb: 11.32x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32

## 10. Planning overhead

Medians in ms. Generation = bind, plan and generate the source on the CPU, every time a query runs (compilation excluded; it is cached). Added = the planner's generation minus the naive packed kernel's; saved = naive kernel time minus the planner's. Pays off = queries where saved > added.

| order | queries | n | generation, planner | generation, naive | added (CPU) | saved (GPU) | pays off |
|---|---|---|---|---|---|---|---|
| tpch | q1 | 1 | 1.043 | 0.875 | 0.168 | 0.263 | 1/1 |
| tpch | q6 | 1 | 0.953 | 0.423 | 0.530 | 0.029 | 0/1 |
| tpch | 1 filters | 6 | 0.359 | 0.259 | 0.101 | -0.080 | 0/6 |
| tpch | 2 filters | 6 | 0.454 | 0.307 | 0.147 | -0.073 | 0/6 |
| tpch | 3 filters | 6 | 0.635 | 0.368 | 0.255 | 0.097 | 1/6 |
| tpch | 4 filters | 6 | 0.745 | 0.429 | 0.308 | 0.139 | 1/6 |
| tpch | 5 filters | 6 | 0.975 | 0.465 | 0.527 | 0.141 | 1/6 |
| tpch | all | 32 | 0.640 | 0.377 | 0.220 | 0.083 | 4/32 |
| sorted | q1 | 1 | 1.121 | 0.890 | 0.231 | 0.215 | 0/1 |
| sorted | q6 | 1 | 0.741 | 0.396 | 0.345 | 0.348 | 1/1 |
| sorted | 1 filters | 6 | 0.367 | 0.254 | 0.074 | 0.125 | 1/6 |
| sorted | 2 filters | 6 | 0.522 | 0.386 | 0.161 | 0.172 | 4/6 |
| sorted | 3 filters | 6 | 0.739 | 0.363 | 0.304 | 0.300 | 3/6 |
| sorted | 4 filters | 6 | 0.868 | 0.380 | 0.488 | 0.430 | 2/6 |
| sorted | 5 filters | 6 | 1.116 | 0.417 | 0.696 | 0.415 | 0/6 |
| sorted | all | 32 | 0.762 | 0.384 | 0.350 | 0.291 | 11/32 |
| shuffled | q1 | 1 | 1.052 | 0.899 | 0.153 | -0.153 | 0/1 |
| shuffled | q6 | 1 | 0.627 | 0.434 | 0.193 | 0.033 | 0/1 |
| shuffled | 1 filters | 6 | 0.475 | 0.272 | 0.143 | -0.071 | 0/6 |
| shuffled | 2 filters | 6 | 0.518 | 0.322 | 0.194 | 0.040 | 0/6 |
| shuffled | 3 filters | 6 | 0.657 | 0.351 | 0.294 | 0.104 | 1/6 |
| shuffled | 4 filters | 6 | 0.763 | 0.415 | 0.357 | 0.207 | 0/6 |
| shuffled | 5 filters | 6 | 1.050 | 0.441 | 0.600 | 0.237 | 1/6 |
| shuffled | all | 32 | 0.659 | 0.365 | 0.293 | 0.100 | 2/32 |
