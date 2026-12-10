# Grid-DBSCAN top-k runtime (s) per Indexicon index

| Index | 1K | 10K | 100K | 1M | 6.6M |
|---|---:|---:|---:|---:|---:|
| rtree | 0.049 | 0.068 | 0.076 | 0.355 | 0.482 |
| kdtree | 0.049 | 0.067 | 0.075 | 0.343 | 0.486 |
| kdtree:adaptive | 0.048 | 0.064 | 0.076 | 0.332 | 0.480 |
| kdtree:round_robin | 0.048 | 0.066 | 0.078 | 0.338 | 0.482 |
| quadtree | 0.048 | 0.062 | **0.073** | 0.335 | 0.465 |
| quadtree:pseudo_median | **0.048** | 0.064 | 0.075 | 0.322 | **0.464** |
| quadtree:longest_axis | 0.048 | **0.062** | 0.074 | **0.319** | 0.465 |

<!-- # Index-only: microseconds per eps box query


| Index | 1K | 10K | 100K | 1M | 6.6M |
|---|---:|---:|---:|---:|---:|
| rtree | 3.3 | 3.5 | 3.7 | 4.3 | 4.8 |
| kdtree | 3.4 | 2.9 | 2.8 | 3.4 | 3.7 |
| kdtree:adaptive | 3.1 | 3.0 | 2.9 | 3.3 | 3.7 |
| kdtree:round_robin | 3.1 | 2.8 | 2.9 | 3.4 | 3.8 |
| quadtree | 2.7 | 2.6 | 2.8 | 3.7 | 4.0 |
| quadtree:pseudo_median | 2.6 | 2.6 | 2.8 | **3.1** | **3.4** |
| quadtree:longest_axis | **2.5** | **2.4** | **2.5** | 3.1 | 3.5 | -->

# Index build time (s)

| Index | 1K | 10K | 100K | 1M | 6.6M |
|---|---:|---:|---:|---:|---:|
| rtree | 0.000 | **0.001** | 0.011 | 0.175 | 1.365 |
| kdtree | 0.000 | 0.001 | **0.011** | **0.134** | **1.090** |
| kdtree:adaptive | 0.000 | 0.001 | 0.013 | 0.163 | 1.341 |
| kdtree:round_robin | **0.000** | 0.001 | 0.012 | 0.143 | 1.165 |
| quadtree | 0.000 | 0.001 | 0.012 | 0.181 | 1.642 |
| quadtree:pseudo_median | 0.000 | 0.001 | 0.017 | 0.222 | 1.946 |
| quadtree:longest_axis | 0.000 | 0.001 | 0.018 | 0.190 | 1.699 |

Fastest per column in bold.
