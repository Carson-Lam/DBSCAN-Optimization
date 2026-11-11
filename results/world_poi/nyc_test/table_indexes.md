# Grid-DBSCAN top-k runtime (s) per Indexicon index

| Index | 1K | 10K | 57K |
|---|---:|---:|---:|
| rtree | 0.000 | 0.301 | 0.193 |
| kdtree | **0.000** | **0.293** | 0.184 |
| kdtree:adaptive | 0.000 | 0.308 | 0.193 |
| kdtree:round_robin | 0.000 | 0.297 | 0.183 |
| quadtree | 0.000 | 0.311 | **0.180** |
| quadtree:pseudo_median | 0.000 | 0.308 | 0.182 |
| quadtree:longest_axis | 0.000 | 0.318 | 0.181 |

# Index-only: microseconds per eps box query

| Index | 1K | 10K | 57K |
|---|---:|---:|---:|
| rtree | 2.0 | 2.7 | 3.9 |
| kdtree | 1.8 | 2.0 | 3.1 |
| kdtree:adaptive | 1.9 | 2.3 | 3.1 |
| kdtree:round_robin | 1.9 | **2.0** | 3.0 |
| quadtree | **1.6** | 2.1 | 2.9 |
| quadtree:pseudo_median | 1.6 | 2.2 | **2.9** |
| quadtree:longest_axis | 1.7 | 2.1 | 2.9 |

# Index build time (s)

| Index | 1K | 10K | 57K |
|---|---:|---:|---:|
| rtree | 0.000 | 0.001 | 0.007 |
| kdtree | 0.000 | **0.001** | 0.006 |
| kdtree:adaptive | 0.000 | 0.001 | 0.008 |
| kdtree:round_robin | **0.000** | 0.001 | 0.007 |
| quadtree | 0.000 | 0.001 | **0.006** |
| quadtree:pseudo_median | 0.000 | 0.001 | 0.010 |
| quadtree:longest_axis | 0.000 | 0.001 | 0.008 |

Fastest per column in bold.
