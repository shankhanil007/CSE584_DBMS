# Results: sirius-sf10-20261130-130602

## 1. Correctness

| file | records | wrong |
|---|---|---|
| duckdb_shuffled.csv | 32 | 0 |
| duckdb_sorted.csv | 32 | 0 |
| duckdb_tpch.csv | 32 | 0 |
| endtoend_shuffled.csv | 32 | 0 |
| endtoend_sorted.csv | 32 | 0 |
| endtoend_tpch.csv | 32 | 0 |
| planner_shuffled.csv | 96 | 0 |
| planner_sorted.csv | 96 | 0 |
| planner_tpch.csv | 96 | 0 |
| sirius_shuffled.csv | 96 | 64 |
| sirius_sorted.csv | 96 | 64 |
| sirius_tpch.csv | 96 | 64 |

## 2. Clocks

gpu_trace.csv while busy (utilization >= 50%): SM clock median 1612 MHz, 10th-90th percentile 1608-2119 MHz (5 samples)

## 3. Reduction

no reduce_*.csv

## 4. E1 ablation

Time / naive packed (C/uniform), geometric mean over queries; below 1 is faster.

| config | tpch | sorted | shuffled |
|---|---|---|---|
| P/plain | 2.142 | 2.278 | 2.120 |
| C/uniform | 1.000 | 1.000 | 1.000 |
| C+enc+late+plan:warp+merge+zone+split:warp+narrow/uniform | 0.960 | 0.618 | 0.943 |

## 5. Planner regret

Planner's choice / best level-C configuration of the same query (1.0 = it picked the best).

| order | planner configuration | regret (gm) | regret (worst) | not slower than naive |
|---|---|---|---|---|
| tpch | C+enc+late+plan:warp+merge+zone+split:warp+narrow | 1.000 | 1.000 | 0/32 |
| sorted | C+enc+late+plan:warp+merge+zone+split:warp+narrow | 1.000 | 1.000 | 0/32 |
| shuffled | C+enc+late+plan:warp+merge+zone+split:warp+narrow | 1.000 | 1.000 | 0/32 |

## 6. What time follows

R^2 of a straight line: kernel time against MB read per warp, per thread, and pass rate (level C).

| order | runs | warp bits | thread bits | pass rate |
|---|---|---|---|---|
| tpch | 64 | 0.338 | 0.312 | 0.127 |
| sorted | 64 | 0.496 | 0.461 | 0.254 |
| shuffled | 64 | 0.390 | 0.356 | 0.111 |

## 7. Levels, 32-bit, group totals

no levels.csv

## 8. E3 kernel cache

no cache.csv

## 9. E2 baselines

Median ms. Ours (kernel): kernel time only, columns on the GPU, compile excluded. Ours (end to end): SQL in, rows out, kernel cached. DuckDB: all CPU threads, in-memory copy in the same row order. Sirius: lineitem pinned on the GPU, CPU fallback off (sirius = its compression on, sirius-raw = off); sirius-cpu: same process, gpu_execution off. cuDF: default allocator, generic DataFrame operations (not tuned).

### tpch

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb | sirius | sirius-raw | sirius-cpu |
|---|---|---|---|---|---|---|---|
| q1 | 4.143 | 3.005 | 5.541 | 85.232 | failed | failed | 35.893 |
| q6 | 1.544 | 0.595 | 18.415 | 18.765 | failed | failed | 10.018 |
| q6v_1f_10pct | 0.905 | 0.626 | 2.177 | 10.637 | failed | failed | 7.002 |
| q6v_1f_1pct | 0.646 | 0.449 | 2.380 | 8.424 | failed | failed | 6.693 |
| q6v_1f_25pct | 1.650 | 0.747 | 2.151 | 18.208 | failed | failed | 7.636 |
| q6v_1f_50pct | 1.695 | 0.852 | 2.138 | 18.236 | failed | failed | 7.141 |
| q6v_1f_5pct | 0.778 | 0.557 | 2.097 | 9.933 | failed | failed | 7.061 |
| q6v_1f_90pct | 1.293 | 0.535 | 0.925 | 12.774 | failed | failed | 4.651 |
| q6v_2f_10pct | 1.923 | 0.957 | 7.757 | 23.449 | failed | failed | 9.433 |
| q6v_2f_1pct | 1.214 | 0.715 | 7.083 | 12.070 | failed | failed | 9.249 |
| q6v_2f_25pct | 1.992 | 0.877 | 7.958 | 21.278 | failed | failed | 11.018 |
| q6v_2f_50pct | 1.696 | 0.840 | 7.833 | 18.485 | failed | failed | 8.326 |
| q6v_2f_5pct | 1.311 | 0.651 | 6.691 | 13.356 | failed | failed | 7.983 |
| q6v_2f_90pct | 2.257 | 0.946 | 2.508 | 18.571 | failed | failed | 9.822 |
| q6v_3f_10pct | 2.068 | 0.970 | 17.442 | 24.104 | failed | failed | 11.492 |
| q6v_3f_1pct | 1.784 | 0.823 | 18.216 | 16.770 | failed | failed | 11.738 |
| q6v_3f_25pct | 2.620 | 1.219 | 17.973 | 29.364 | failed | failed | 14.305 |
| q6v_3f_50pct | 2.787 | 0.988 | 18.584 | 27.505 | failed | failed | 13.066 |
| q6v_3f_5pct | 2.153 | 1.023 | 16.562 | 23.317 | failed | failed | 12.044 |
| q6v_3f_90pct | 2.257 | 0.765 | 2.770 | 18.435 | failed | failed | 8.786 |
| q6v_4f_10pct | 2.607 | 1.114 | 58.518 | 27.309 | failed | failed | 13.245 |
| q6v_4f_1pct | 2.315 | 0.873 | 65.852 | 21.089 | failed | failed | 12.927 |
| q6v_4f_25pct | 3.263 | 1.307 | 57.536 | 33.696 | failed | failed | 16.813 |
| q6v_4f_50pct | 3.366 | 1.321 | 58.433 | 34.463 | failed | failed | 18.085 |
| q6v_4f_5pct | 2.461 | 1.030 | 58.982 | 25.151 | failed | failed | 13.725 |
| q6v_4f_90pct | 2.822 | 1.145 | 7.247 | 22.371 | failed | failed | 14.345 |
| q6v_5f_10pct | 3.194 | 1.240 | 305.666 | 33.628 | failed | failed | 17.171 |
| q6v_5f_1pct | 2.880 | 0.959 | 316.310 | 25.122 | failed | failed | 14.128 |
| q6v_5f_25pct | 3.329 | 1.305 | 302.067 | 34.249 | failed | failed | 18.233 |
| q6v_5f_50pct | 3.383 | 1.244 | 58.982 | 28.763 | failed | failed | 17.417 |
| q6v_5f_5pct | 3.062 | 1.144 | 319.592 | 31.332 | failed | failed | 15.508 |
| q6v_5f_90pct | 3.384 | 1.145 | 8.016 | 22.331 | failed | failed | 13.879 |

- endtoend: 15.9x the time of our planner kernel (gm over 32 queries)
- duckdb: 23.1x the time of our planner kernel (gm over 32 queries)
- sirius-cpu: 12.3x the time of our planner kernel (gm over 32 queries)

GPU memory (Sirius: change in nvidia-smi memory.used when the 8 lineitem columns the 32 queries read are pinned; ours: each query's columns):
- q6 GPU data: ours plain 915 MiB, packed 329 MiB
- q1 GPU data: ours plain 1602 MiB, packed 379 MiB

### sorted

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb | sirius | sirius-raw | sirius-cpu |
|---|---|---|---|---|---|---|---|
| q1 | 4.078 | 2.944 | 5.608 | 68.924 | failed | failed | 24.122 |
| q6 | 1.467 | 0.205 | 16.894 | 4.509 | failed | failed | 2.738 |
| q6v_1f_10pct | 0.686 | 0.079 | 1.906 | 2.188 | failed | failed | 1.205 |
| q6v_1f_1pct | 0.583 | 0.055 | 3.045 | 0.898 | failed | failed | 0.873 |
| q6v_1f_25pct | 1.653 | 0.754 | 3.194 | 18.538 | failed | failed | 7.593 |
| q6v_1f_50pct | 1.695 | 0.838 | 3.155 | 19.162 | failed | failed | 7.161 |
| q6v_1f_5pct | 0.629 | 0.070 | 1.837 | 1.557 | failed | failed | 0.952 |
| q6v_1f_90pct | 1.287 | 0.534 | 1.432 | 15.480 | failed | failed | 4.563 |
| q6v_2f_10pct | 1.924 | 0.957 | 8.124 | 23.454 | failed | failed | 9.449 |
| q6v_2f_1pct | 1.199 | 0.177 | 7.199 | 3.154 | failed | failed | 1.786 |
| q6v_2f_25pct | 1.695 | 0.499 | 7.547 | 10.569 | failed | failed | 5.180 |
| q6v_2f_50pct | 1.696 | 0.755 | 6.911 | 19.098 | failed | failed | 8.442 |
| q6v_2f_5pct | 1.252 | 0.257 | 7.086 | 4.066 | failed | failed | 2.455 |
| q6v_2f_90pct | 2.258 | 1.032 | 2.552 | 18.920 | failed | failed | 10.216 |
| q6v_3f_10pct | 2.068 | 0.970 | 16.102 | 25.576 | failed | failed | 11.315 |
| q6v_3f_1pct | 1.775 | 0.275 | 17.511 | 5.342 | failed | failed | 3.175 |
| q6v_3f_25pct | 2.395 | 0.795 | 16.788 | 16.736 | failed | failed | 8.484 |
| q6v_3f_50pct | 2.589 | 0.798 | 15.269 | 20.506 | failed | failed | 9.565 |
| q6v_3f_5pct | 2.044 | 0.478 | 16.145 | 10.124 | failed | failed | 4.765 |
| q6v_3f_90pct | 2.257 | 0.765 | 2.760 | 19.632 | failed | failed | 9.319 |
| q6v_4f_10pct | 2.543 | 0.688 | 56.197 | 15.147 | failed | failed | 7.126 |
| q6v_4f_1pct | 2.311 | 0.348 | 56.930 | 8.346 | failed | failed | 4.910 |
| q6v_4f_25pct | 3.051 | 0.934 | 56.208 | 23.295 | failed | failed | 10.803 |
| q6v_4f_50pct | 3.208 | 1.106 | 56.866 | 27.058 | failed | failed | 13.088 |
| q6v_4f_5pct | 2.435 | 0.574 | 61.479 | 12.833 | failed | failed | 7.187 |
| q6v_4f_90pct | 2.808 | 1.105 | 6.985 | 19.300 | failed | failed | 10.087 |
| q6v_5f_10pct | 3.134 | 0.824 | 330.431 | 21.284 | failed | failed | 10.084 |
| q6v_5f_1pct | 2.876 | 0.441 | 304.045 | 11.762 | failed | failed | 5.819 |
| q6v_5f_25pct | 3.240 | 0.993 | 303.804 | 24.934 | failed | failed | 11.626 |
| q6v_5f_50pct | 3.318 | 1.079 | 57.619 | 23.982 | failed | failed | 12.761 |
| q6v_5f_5pct | 3.033 | 0.695 | 332.700 | 18.988 | failed | failed | 8.564 |
| q6v_5f_90pct | 3.372 | 1.114 | 6.844 | 19.669 | failed | failed | 10.246 |

- endtoend: 27.7x the time of our planner kernel (gm over 32 queries)
- duckdb: 22.6x the time of our planner kernel (gm over 32 queries)
- sirius-cpu: 11.2x the time of our planner kernel (gm over 32 queries)

### shuffled

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb | sirius | sirius-raw | sirius-cpu |
|---|---|---|---|---|---|---|---|
| q1 | 4.154 | 2.655 | 5.691 | 86.024 | failed | failed | 34.283 |
| q6 | 1.587 | 0.616 | 19.079 | 16.504 | failed | failed | 9.773 |
| q6v_1f_10pct | 1.211 | 0.743 | 2.706 | 13.483 | failed | failed | 7.085 |
| q6v_1f_1pct | 0.665 | 0.484 | 2.213 | 8.063 | failed | failed | 6.864 |
| q6v_1f_25pct | 1.651 | 0.748 | 2.575 | 19.749 | failed | failed | 7.819 |
| q6v_1f_50pct | 1.695 | 0.748 | 2.474 | 18.818 | failed | failed | 7.209 |
| q6v_1f_5pct | 0.956 | 0.669 | 2.481 | 11.013 | failed | failed | 6.990 |
| q6v_1f_90pct | 1.132 | 0.536 | 0.946 | 12.846 | failed | failed | 4.686 |
| q6v_2f_10pct | 1.925 | 0.959 | 8.720 | 23.499 | failed | failed | 9.696 |
| q6v_2f_1pct | 1.224 | 0.725 | 8.206 | 13.055 | failed | failed | 9.319 |
| q6v_2f_25pct | 2.155 | 0.915 | 8.506 | 21.946 | failed | failed | 11.259 |
| q6v_2f_50pct | 1.696 | 0.755 | 7.975 | 18.799 | failed | failed | 8.441 |
| q6v_2f_5pct | 1.358 | 0.694 | 8.243 | 15.060 | failed | failed | 8.070 |
| q6v_2f_90pct | 2.260 | 0.948 | 2.987 | 19.134 | failed | failed | 9.958 |
| q6v_3f_10pct | 2.069 | 0.973 | 17.685 | 24.413 | failed | failed | 12.482 |
| q6v_3f_1pct | 1.788 | 0.835 | 15.427 | 19.028 | failed | failed | 12.623 |
| q6v_3f_25pct | 2.722 | 1.244 | 15.462 | 28.318 | failed | failed | 14.602 |
| q6v_3f_50pct | 2.819 | 0.995 | 16.400 | 28.350 | failed | failed | 13.569 |
| q6v_3f_5pct | 2.230 | 1.062 | 17.708 | 24.506 | failed | failed | 12.967 |
| q6v_3f_90pct | 2.257 | 0.765 | 2.419 | 20.666 | failed | failed | 8.790 |
| q6v_4f_10pct | 2.647 | 1.147 | 64.517 | 28.075 | failed | failed | 14.835 |
| q6v_4f_1pct | 2.320 | 0.882 | 63.530 | 22.785 | failed | failed | 13.036 |
| q6v_4f_25pct | 3.338 | 1.325 | 65.622 | 34.711 | failed | failed | 17.128 |
| q6v_4f_50pct | 3.387 | 1.329 | 67.732 | 34.816 | failed | failed | 18.102 |
| q6v_4f_5pct | 2.479 | 1.051 | 64.966 | 26.261 | failed | failed | 13.882 |
| q6v_4f_90pct | 2.821 | 1.148 | 8.137 | 22.879 | failed | failed | 13.918 |
| q6v_5f_10pct | 3.227 | 1.268 | 308.522 | 34.534 | failed | failed | 17.556 |
| q6v_5f_1pct | 2.882 | 0.965 | 309.070 | 28.282 | failed | failed | 15.424 |
| q6v_5f_25pct | 3.358 | 1.321 | 316.390 | 34.970 | failed | failed | 17.683 |
| q6v_5f_50pct | 3.389 | 1.249 | 58.323 | 29.434 | failed | failed | 17.192 |
| q6v_5f_5pct | 3.081 | 1.167 | 322.850 | 32.435 | failed | failed | 15.818 |
| q6v_5f_90pct | 3.382 | 1.148 | 7.683 | 22.776 | failed | failed | 14.564 |

- endtoend: 16.4x the time of our planner kernel (gm over 32 queries)
- duckdb: 23.8x the time of our planner kernel (gm over 32 queries)
- sirius-cpu: 12.4x the time of our planner kernel (gm over 32 queries)
