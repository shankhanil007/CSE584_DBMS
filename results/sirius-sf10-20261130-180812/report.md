# Results: sirius-sf10-20261130-180812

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
| sirius_shuffled.csv | 96 | 0 | 0 |
| sirius_sorted.csv | 96 | 0 | 0 |
| sirius_tpch.csv | 96 | 0 | 0 |

## 2. Clocks

gpu_trace.csv while busy (utilization >= 50%): SM clock median 2280 MHz, 10th-90th percentile 2140-2379 MHz (159 samples)

## 3. Reduction

no reduce_*.csv

## 4. E1 ablation

Time / naive packed (C/uniform), geometric mean over queries; below 1 is faster.

| config | tpch | sorted | shuffled |
|---|---|---|---|
| P/plain | 2.072 | 2.228 | 2.067 |
| C/uniform | 1.000 | 1.000 | 1.000 |
| C+enc+late+plan:warp+merge+zone+split:warp+narrow/uniform | 0.940 | 0.613 | 0.932 |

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
| tpch | 64 | 0.396 | 0.365 | 0.129 |
| sorted | 64 | 0.530 | 0.485 | 0.251 |
| shuffled | 64 | 0.384 | 0.358 | 0.105 |

## 7. Levels, 32-bit, group totals

no levels.csv

## 8. E3 kernel cache

no cache.csv

## 9. E2 baselines

Median ms. Ours (kernel): kernel time only, columns on the GPU, compile excluded. Ours (end to end): SQL in, rows out, kernel cached; compare this one with the other systems. DuckDB: all CPU threads, same row order; duckdb-file = checkpointed file (compressed, the fair baseline), duckdb = in-memory copy (uncompressed). Sirius: lineitem pinned on the GPU, CPU fallback off (sirius = its compression on, sirius-raw = off); sirius-cpu: same process, gpu_execution off (not a plain DuckDB: Sirius disables some optimizers). cuDF: default allocator, generic DataFrame operations (not tuned).

### tpch

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb-file | duckdb | sirius | sirius-raw | sirius-cpu |
|---|---|---|---|---|---|---|---|---|
| q1 | 4.149 | 2.567 | 4.508 | 34.971 | 93.727 | 58.233 | 53.322 | 53.980 |
| q6 | 0.911 | 0.593 | 2.220 | 10.367 | 17.133 | 24.280 | 24.029 | 11.172 |
| q6v_1f_10pct | 0.905 | 0.627 | 1.808 | 7.794 | 10.765 | 19.806 | 19.260 | 8.219 |
| q6v_1f_1pct | 0.646 | 0.449 | 1.280 | 6.810 | 8.417 | 19.605 | 19.230 | 7.978 |
| q6v_1f_25pct | 1.662 | 0.755 | 1.242 | 8.633 | 18.623 | 20.583 | 19.826 | 8.908 |
| q6v_1f_50pct | 1.695 | 0.841 | 1.255 | 10.728 | 18.564 | 20.283 | 19.178 | 8.334 |
| q6v_1f_5pct | 0.778 | 0.556 | 1.232 | 7.082 | 9.286 | 19.546 | 19.015 | 8.158 |
| q6v_1f_90pct | 1.288 | 0.543 | 1.200 | 5.121 | 13.443 | 19.625 | 20.097 | 5.585 |
| q6v_2f_10pct | 1.925 | 0.957 | 1.541 | 9.853 | 23.427 | 21.255 | 20.950 | 11.066 |
| q6v_2f_1pct | 1.216 | 0.714 | 1.844 | 10.195 | 12.485 | 23.992 | 23.309 | 10.942 |
| q6v_2f_25pct | 1.992 | 0.878 | 1.604 | 11.396 | 21.620 | 22.504 | 22.039 | 12.748 |
| q6v_2f_50pct | 1.695 | 0.840 | 1.296 | 8.524 | 18.996 | 21.186 | 21.252 | 9.643 |
| q6v_2f_5pct | 1.315 | 0.652 | 1.839 | 8.840 | 13.585 | 23.322 | 21.569 | 9.109 |
| q6v_2f_90pct | 2.259 | 0.944 | 1.377 | 9.984 | 19.120 | 24.110 | 23.323 | 11.218 |
| q6v_3f_10pct | 2.071 | 0.970 | 1.583 | 11.732 | 24.479 | 23.727 | 22.959 | 13.055 |
| q6v_3f_1pct | 1.786 | 0.826 | 1.621 | 11.893 | 17.721 | 25.466 | 24.260 | 13.222 |
| q6v_3f_25pct | 2.622 | 1.222 | 2.185 | 15.817 | 28.075 | 25.590 | 24.892 | 15.643 |
| q6v_3f_50pct | 2.788 | 0.993 | 1.996 | 13.435 | 28.174 | 24.585 | 23.447 | 14.848 |
| q6v_3f_5pct | 2.155 | 1.026 | 1.817 | 12.217 | 23.802 | 25.533 | 24.276 | 13.304 |
| q6v_3f_90pct | 2.258 | 0.764 | 1.312 | 8.895 | 18.811 | 22.084 | 20.770 | 10.686 |
| q6v_4f_10pct | 2.611 | 1.117 | 2.000 | 13.572 | 27.843 | 26.085 | 25.879 | 16.631 |
| q6v_4f_1pct | 2.320 | 0.874 | 1.923 | 13.146 | 21.921 | 27.514 | 27.218 | 15.724 |
| q6v_4f_25pct | 3.263 | 1.311 | 2.138 | 16.836 | 34.363 | 27.698 | 26.262 | 21.960 |
| q6v_4f_50pct | 3.369 | 1.328 | 2.155 | 19.168 | 34.567 | 30.568 | 28.099 | 24.654 |
| q6v_4f_5pct | 2.471 | 1.034 | 2.272 | 13.813 | 25.635 | 27.321 | 27.424 | 16.397 |
| q6v_4f_90pct | 2.821 | 1.149 | 1.825 | 13.986 | 22.835 | 27.953 | 28.020 | 18.727 |
| q6v_5f_10pct | 3.195 | 1.244 | 2.863 | 17.175 | 34.043 | 34.495 | 31.541 | 22.116 |
| q6v_5f_1pct | 2.884 | 0.960 | 1.980 | 14.843 | 25.706 | 30.088 | 29.004 | 18.380 |
| q6v_5f_25pct | 3.330 | 1.310 | 2.189 | 17.131 | 34.962 | 30.015 | 28.135 | 22.412 |
| q6v_5f_50pct | 3.385 | 1.248 | 2.005 | 17.123 | 29.313 | 31.103 | 28.117 | 22.157 |
| q6v_5f_5pct | 3.064 | 1.147 | 2.479 | 15.510 | 31.835 | 30.568 | 29.418 | 20.091 |
| q6v_5f_90pct | 3.384 | 1.148 | 1.757 | 13.706 | 23.809 | 28.366 | 27.012 | 18.157 |

- endtoend: 1.9x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 12.9x the time of our planner kernel (gm over 32 queries)
- duckdb: 23.6x the time of our planner kernel (gm over 32 queries)
- sirius: 27.4x the time of our planner kernel (gm over 32 queries)
- sirius-raw: 26.4x the time of our planner kernel (gm over 32 queries)
- sirius-cpu: 14.9x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 6.62x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- duckdb: 12.15x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius: 14.10x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius-raw: 13.57x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius-cpu: 7.68x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32

GPU memory (Sirius: change in nvidia-smi memory.used when the 8 lineitem columns the 32 queries read are pinned; ours: each query's columns):
- q6 GPU data: ours plain 915 MiB, packed 329 MiB, sirius 10 MiB, sirius-raw 0 MiB
- q1 GPU data: ours plain 1602 MiB, packed 379 MiB, sirius 10 MiB, sirius-raw 0 MiB

### sorted

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb-file | duckdb | sirius | sirius-raw | sirius-cpu |
|---|---|---|---|---|---|---|---|---|
| q1 | 4.088 | 2.533 | 4.740 | 32.099 | 76.574 | 49.518 | 44.940 | 42.594 |
| q6 | 0.832 | 0.206 | 1.677 | 3.624 | 4.504 | 12.279 | 12.014 | 3.357 |
| q6v_1f_10pct | 0.683 | 0.080 | 1.003 | 1.636 | 2.682 | 11.925 | 12.543 | 1.644 |
| q6v_1f_1pct | 0.585 | 0.056 | 1.148 | 1.071 | 0.990 | 12.250 | 11.655 | 1.285 |
| q6v_1f_25pct | 1.651 | 0.845 | 1.437 | 8.561 | 19.529 | 21.488 | 21.145 | 9.362 |
| q6v_1f_50pct | 1.956 | 0.752 | 1.450 | 8.098 | 19.524 | 20.501 | 20.150 | 9.067 |
| q6v_1f_5pct | 0.628 | 0.066 | 1.379 | 1.101 | 1.960 | 12.566 | 11.820 | 1.361 |
| q6v_1f_90pct | 1.134 | 0.535 | 1.148 | 5.347 | 12.797 | 19.874 | 20.199 | 5.816 |
| q6v_2f_10pct | 1.925 | 1.065 | 1.853 | 10.697 | 25.013 | 22.954 | 21.028 | 11.632 |
| q6v_2f_1pct | 1.199 | 0.176 | 1.622 | 2.290 | 3.071 | 12.029 | 12.314 | 2.463 |
| q6v_2f_25pct | 1.696 | 0.497 | 1.508 | 5.815 | 10.749 | 13.482 | 13.259 | 6.525 |
| q6v_2f_50pct | 1.696 | 0.756 | 1.571 | 9.269 | 18.938 | 21.562 | 21.182 | 10.275 |
| q6v_2f_5pct | 1.251 | 0.256 | 1.232 | 3.001 | 4.357 | 12.120 | 12.338 | 3.110 |
| q6v_2f_90pct | 2.260 | 0.950 | 1.830 | 11.117 | 19.880 | 24.642 | 23.826 | 11.995 |
| q6v_3f_10pct | 2.068 | 0.972 | 1.932 | 12.840 | 24.527 | 24.046 | 23.972 | 14.001 |
| q6v_3f_1pct | 1.775 | 0.285 | 1.982 | 3.779 | 5.947 | 12.559 | 12.053 | 4.080 |
| q6v_3f_25pct | 2.396 | 0.792 | 1.777 | 9.445 | 18.177 | 25.392 | 25.147 | 10.532 |
| q6v_3f_50pct | 2.590 | 0.798 | 1.696 | 9.633 | 21.832 | 23.987 | 24.001 | 11.036 |
| q6v_3f_5pct | 2.043 | 0.470 | 1.686 | 5.767 | 10.448 | 13.024 | 12.785 | 5.974 |
| q6v_3f_90pct | 2.259 | 0.765 | 1.361 | 9.370 | 19.183 | 21.977 | 22.442 | 10.731 |
| q6v_4f_10pct | 2.544 | 0.689 | 1.883 | 7.571 | 15.606 | 25.538 | 25.261 | 8.773 |
| q6v_4f_1pct | 2.311 | 0.350 | 1.538 | 4.809 | 8.570 | 13.563 | 13.443 | 5.715 |
| q6v_4f_25pct | 3.056 | 0.934 | 2.063 | 11.249 | 23.556 | 26.885 | 26.398 | 13.166 |
| q6v_4f_50pct | 3.212 | 1.108 | 2.377 | 14.832 | 27.613 | 28.856 | 28.009 | 16.223 |
| q6v_4f_5pct | 2.435 | 0.574 | 1.786 | 7.518 | 14.102 | 16.793 | 18.297 | 8.112 |
| q6v_4f_90pct | 2.808 | 1.109 | 2.097 | 11.474 | 19.989 | 28.493 | 27.941 | 12.631 |
| q6v_5f_10pct | 3.134 | 0.824 | 1.964 | 11.404 | 22.192 | 29.330 | 29.714 | 12.466 |
| q6v_5f_1pct | 2.877 | 0.439 | 1.680 | 6.697 | 12.277 | 15.917 | 15.573 | 7.308 |
| q6v_5f_25pct | 3.243 | 0.993 | 2.059 | 13.268 | 25.293 | 29.023 | 27.911 | 14.992 |
| q6v_5f_50pct | 3.316 | 1.081 | 2.033 | 14.161 | 23.836 | 28.940 | 28.022 | 15.743 |
| q6v_5f_5pct | 3.035 | 0.698 | 1.849 | 9.407 | 18.499 | 28.183 | 28.555 | 10.072 |
| q6v_5f_90pct | 3.374 | 1.117 | 1.940 | 11.088 | 19.875 | 28.305 | 27.692 | 12.481 |

- endtoend: 3.2x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 12.8x the time of our planner kernel (gm over 32 queries)
- duckdb: 23.5x the time of our planner kernel (gm over 32 queries)
- sirius: 37.2x the time of our planner kernel (gm over 32 queries)
- sirius-raw: 36.7x the time of our planner kernel (gm over 32 queries)
- sirius-cpu: 14.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 4.01x the time of ours end to end (gm over 32 queries); ours faster on 30 of 32
- duckdb: 7.38x the time of ours end to end (gm over 32 queries); ours faster on 31 of 32
- sirius: 11.69x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius-raw: 11.52x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius-cpu: 4.45x the time of ours end to end (gm over 32 queries); ours faster on 31 of 32

### shuffled

| query | ours plain (kernel) | ours planner (kernel) | ours (end to end) | duckdb-file | duckdb | sirius | sirius-raw | sirius-cpu |
|---|---|---|---|---|---|---|---|---|
| q1 | 4.157 | 2.708 | 4.734 | 39.325 | 115.442 | 57.705 | 53.897 | 63.942 |
| q6 | 1.180 | 0.614 | 1.672 | 10.619 | 17.124 | 24.273 | 23.767 | 12.053 |
| q6v_1f_10pct | 1.215 | 0.743 | 1.895 | 11.297 | 13.878 | 20.547 | 19.669 | 10.131 |
| q6v_1f_1pct | 0.665 | 0.483 | 1.333 | 7.815 | 13.677 | 19.593 | 18.941 | 9.681 |
| q6v_1f_25pct | 1.653 | 0.751 | 1.445 | 11.283 | 19.035 | 20.380 | 19.967 | 10.534 |
| q6v_1f_50pct | 1.694 | 0.845 | 1.445 | 8.064 | 20.224 | 19.528 | 18.896 | 9.589 |
| q6v_1f_5pct | 0.954 | 0.671 | 1.497 | 7.961 | 14.511 | 19.572 | 18.920 | 9.699 |
| q6v_1f_90pct | 1.136 | 0.534 | 1.381 | 5.331 | 13.665 | 20.478 | 19.305 | 6.216 |
| q6v_2f_10pct | 1.925 | 0.960 | 1.928 | 10.887 | 25.318 | 21.591 | 20.033 | 12.676 |
| q6v_2f_1pct | 1.224 | 0.729 | 1.919 | 10.762 | 14.771 | 22.389 | 22.121 | 12.392 |
| q6v_2f_25pct | 2.158 | 0.917 | 1.970 | 12.120 | 22.622 | 22.022 | 22.001 | 14.548 |
| q6v_2f_50pct | 1.697 | 0.752 | 1.663 | 8.998 | 19.464 | 21.083 | 20.884 | 11.014 |
| q6v_2f_5pct | 1.357 | 0.694 | 1.600 | 9.255 | 14.692 | 21.273 | 21.512 | 10.692 |
| q6v_2f_90pct | 2.259 | 0.948 | 2.002 | 10.566 | 20.648 | 24.628 | 22.997 | 13.021 |
| q6v_3f_10pct | 2.068 | 0.973 | 1.817 | 17.341 | 25.729 | 23.869 | 22.665 | 15.065 |
| q6v_3f_1pct | 1.791 | 0.834 | 2.332 | 12.738 | 18.881 | 24.444 | 23.772 | 15.334 |
| q6v_3f_25pct | 2.723 | 1.245 | 2.334 | 21.376 | 28.905 | 25.572 | 24.667 | 18.905 |
| q6v_3f_50pct | 2.818 | 0.995 | 1.986 | 20.160 | 28.981 | 24.556 | 23.419 | 17.634 |
| q6v_3f_5pct | 2.225 | 1.063 | 2.272 | 15.610 | 25.253 | 24.774 | 23.989 | 15.722 |
| q6v_3f_90pct | 2.258 | 0.769 | 1.342 | 12.443 | 19.255 | 23.274 | 20.824 | 11.716 |
| q6v_4f_10pct | 2.648 | 1.149 | 2.366 | 20.288 | 29.240 | 26.198 | 26.212 | 17.651 |
| q6v_4f_1pct | 2.322 | 0.886 | 2.081 | 19.430 | 23.490 | 27.485 | 27.020 | 17.009 |
| q6v_4f_25pct | 3.341 | 1.329 | 2.476 | 24.125 | 35.744 | 27.990 | 26.894 | 22.090 |
| q6v_4f_50pct | 3.390 | 1.329 | 2.741 | 25.563 | 35.582 | 29.443 | 28.099 | 23.633 |
| q6v_4f_5pct | 2.482 | 1.055 | 2.622 | 19.119 | 28.294 | 28.477 | 27.337 | 18.139 |
| q6v_4f_90pct | 2.825 | 1.151 | 1.913 | 19.392 | 23.361 | 28.510 | 26.883 | 18.039 |
| q6v_5f_10pct | 3.228 | 1.270 | 2.251 | 24.323 | 35.146 | 33.221 | 31.908 | 22.461 |
| q6v_5f_1pct | 2.884 | 0.969 | 2.113 | 18.554 | 26.800 | 30.868 | 28.801 | 18.504 |
| q6v_5f_25pct | 3.359 | 1.326 | 2.576 | 24.805 | 35.757 | 30.268 | 28.245 | 22.960 |
| q6v_5f_50pct | 3.391 | 1.252 | 2.350 | 22.595 | 30.089 | 30.074 | 28.471 | 22.824 |
| q6v_5f_5pct | 3.083 | 1.170 | 2.148 | 20.219 | 33.035 | 30.688 | 29.260 | 20.976 |
| q6v_5f_90pct | 3.381 | 1.149 | 1.766 | 19.210 | 23.347 | 28.187 | 27.002 | 18.000 |

- endtoend: 2.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 15.6x the time of our planner kernel (gm over 32 queries)
- duckdb: 25.1x the time of our planner kernel (gm over 32 queries)
- sirius: 26.6x the time of our planner kernel (gm over 32 queries)
- sirius-raw: 25.6x the time of our planner kernel (gm over 32 queries)
- sirius-cpu: 16.1x the time of our planner kernel (gm over 32 queries)
- duckdb-file: 7.44x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- duckdb: 12.01x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius: 12.75x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius-raw: 12.24x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32
- sirius-cpu: 7.73x the time of ours end to end (gm over 32 queries); ours faster on 32 of 32

## 10. Planning overhead

Medians in ms. Generation = bind, plan and generate the source on the CPU, every time a query runs (compilation excluded; it is cached). Added = the planner's generation minus the naive packed kernel's; saved = naive kernel time minus the planner's. Pays off = queries where saved > added.

| order | queries | n | generation, planner | generation, naive | added (CPU) | saved (GPU) | pays off |
|---|---|---|---|---|---|---|---|
| tpch | q1 | 1 | 1.048 | 0.968 | 0.080 | 0.231 | 1/1 |
| tpch | q6 | 1 | 0.658 | 0.424 | 0.234 | 0.048 | 0/1 |
| tpch | 1 filters | 6 | 0.370 | 0.280 | 0.117 | -0.082 | 0/6 |
| tpch | 2 filters | 6 | 0.482 | 0.317 | 0.171 | 0.080 | 1/6 |
| tpch | 3 filters | 6 | 0.654 | 0.364 | 0.287 | 0.108 | 1/6 |
| tpch | 4 filters | 6 | 0.778 | 0.383 | 0.386 | 0.210 | 1/6 |
| tpch | 5 filters | 6 | 1.001 | 0.463 | 0.418 | 0.145 | 2/6 |
| tpch | all | 32 | 0.654 | 0.375 | 0.245 | 0.108 | 6/32 |
| sorted | q1 | 1 | 1.446 | 1.101 | 0.345 | 0.195 | 0/1 |
| sorted | q6 | 1 | 0.686 | 0.425 | 0.261 | 0.354 | 1/1 |
| sorted | 1 filters | 6 | 0.427 | 0.251 | 0.136 | 0.126 | 4/6 |
| sorted | 2 filters | 6 | 0.548 | 0.348 | 0.221 | 0.055 | 0/6 |
| sorted | 3 filters | 6 | 0.722 | 0.380 | 0.319 | 0.329 | 4/6 |
| sorted | 4 filters | 6 | 0.876 | 0.405 | 0.442 | 0.449 | 2/6 |
| sorted | 5 filters | 6 | 1.020 | 0.411 | 0.592 | 0.453 | 1/6 |
| sorted | all | 32 | 0.755 | 0.378 | 0.341 | 0.288 | 12/32 |
| shuffled | q1 | 1 | 1.020 | 0.913 | 0.108 | 0.072 | 0/1 |
| shuffled | q6 | 1 | 0.619 | 0.720 | -0.101 | 0.042 | 1/1 |
| shuffled | 1 filters | 6 | 0.534 | 0.300 | 0.182 | -0.076 | 0/6 |
| shuffled | 2 filters | 6 | 0.498 | 0.339 | 0.144 | 0.013 | 1/6 |
| shuffled | 3 filters | 6 | 0.661 | 0.380 | 0.300 | 0.152 | 2/6 |
| shuffled | 4 filters | 6 | 0.750 | 0.439 | 0.303 | 0.203 | 1/6 |
| shuffled | 5 filters | 6 | 1.067 | 0.440 | 0.632 | 0.188 | 0/6 |
| shuffled | all | 32 | 0.694 | 0.404 | 0.275 | 0.129 | 5/32 |
