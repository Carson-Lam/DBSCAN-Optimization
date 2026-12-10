# Grid-DBSCAN top-k runtime (s) per Indexicon index

| Index | 1K | 10K | 57K |
|---|---:|---:|---:|
| rtree | 0.042 | 0.366 | 0.266 |
| kdtree | 0.040 | 0.389 | 0.267 |
| kdtree:adaptive | 0.039 | 0.379 | 0.266 |
| kdtree:round_robin | 0.038 | **0.359** | 0.264 |
| quadtree | **0.038** | 0.376 | 0.257 |
| quadtree:pseudo_median | 0.041 | 0.387 | **0.255** |
| quadtree:longest_axis | 0.040 | 0.360 | 0.257 |

# Index-only: microseconds per eps box query

| Index | 1K | 10K | 57K |
|---|---:|---:|---:|
| rtree | 3.6 | 4.2 | 4.7 |
| kdtree | 3.1 | 3.6 | 3.7 |
| kdtree:adaptive | 3.4 | 3.2 | 3.7 |
| kdtree:round_robin | 3.1 | 3.6 | 3.7 |
| quadtree | 3.2 | 3.2 | 3.5 |
| quadtree:pseudo_median | **2.9** | 3.3 | **3.4** |
| quadtree:longest_axis | 2.9 | **3.2** | 3.5 |

# Index build time (s)

| Index | 1K | 10K | 57K |
|---|---:|---:|---:|
| rtree | 0.000 | 0.001 | 0.006 |
| kdtree | 0.000 | **0.001** | 0.006 |
| kdtree:adaptive | 0.000 | 0.001 | 0.007 |
| kdtree:round_robin | **0.000** | 0.001 | **0.006** |
| quadtree | 0.000 | 0.001 | 0.006 |
| quadtree:pseudo_median | 0.000 | 0.001 | 0.010 |
| quadtree:longest_axis | 0.000 | 0.001 | 0.007 |

Fastest per column in bold.
