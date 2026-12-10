# Grid-DBSCAN top-k runtime (s) per Indexicon index

| Index | 1K | 10K | 100K | 1M | 6.6M |
|---|---:|---:|---:|---:|---:|
| rtree | 0.002 | 0.063 | 0.075 | 0.340 | 0.479 |
| kdtree | 0.003 | 0.060 | 0.070 | 0.312 | 0.472 |
| kdtree:adaptive | **0.002** | 0.062 | 0.071 | 0.322 | 0.440 |
| kdtree:round_robin | 0.002 | **0.059** | 0.070 | 0.314 | 0.455 |
| quadtree | 0.003 | 0.059 | 0.072 | 0.317 | 0.440 |
| quadtree:pseudo_median | 0.005 | 0.063 | **0.069** | 0.313 | 0.446 |
| quadtree:longest_axis | 0.004 | 0.062 | 0.070 | **0.307** | **0.436** |

# Index-only: microseconds per eps box query

| Index | 1K | 10K | 100K | 1M | 6.6M |
|---|---:|---:|---:|---:|---:|
| rtree | 2.0 | 3.4 | 3.5 | 4.0 | 4.6 |
| kdtree | 2.3 | 2.7 | 2.6 | 3.1 | 3.3 |
| kdtree:adaptive | 2.0 | 2.6 | 2.6 | 3.1 | 3.4 |
| kdtree:round_robin | 1.8 | **2.4** | 2.6 | 3.0 | 3.4 |
| quadtree | 5.5 | 2.6 | 2.8 | 3.6 | 3.9 |
| quadtree:pseudo_median | 1.9 | 2.6 | **2.5** | **3.0** | **3.3** |
| quadtree:longest_axis | **1.7** | 2.5 | 2.5 | 3.0 | 3.4 |

# Index build time (s)

| Index | 1K | 10K | 100K | 1M | 6.6M |
|---|---:|---:|---:|---:|---:|
| rtree | 0.000 | **0.001** | **0.011** | 0.173 | 1.363 |
| kdtree | 0.002 | 0.001 | 0.012 | **0.134** | **1.069** |
| kdtree:adaptive | 0.000 | 0.001 | 0.013 | 0.161 | 1.335 |
| kdtree:round_robin | **0.000** | 0.001 | 0.012 | 0.143 | 1.152 |
| quadtree | 0.000 | 0.001 | 0.011 | 0.178 | 1.595 |
| quadtree:pseudo_median | 0.000 | 0.001 | 0.016 | 0.222 | 1.942 |
| quadtree:longest_axis | 0.000 | 0.001 | 0.012 | 0.192 | 1.663 |

Fastest per column in bold.
