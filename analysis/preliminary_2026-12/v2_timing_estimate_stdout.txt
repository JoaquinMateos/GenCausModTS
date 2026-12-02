# Preliminary full-run cost estimate

Parallel workers: **4** (visual cells: **1**); measured pilot efficiency: **0.66** (visual: **0.97**); HPO included: **True** (20 trials x 3 seeds x 500 updates per method--suite pair).

| Cell | Full tasks | Pilot tasks | Training (GPU-min) | HPO (GPU-min) | Build (GPU-min) | Eval (GPU-min) | Serial (GPU-min) | Wall with jobs (min) | Imputed pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1-obs | 720 | 7 | 7079.4 | 5309.6 | 87.1 | 44.5 | 12520.6 | 4724.8 | 65 |
| C1-hid | 1440 | 8 | 7901.7 | 5926.3 | 16.8 | 80.4 | 13925.3 | 5254.8 | 136 |
| C2 | 40 | 9 | 55.8 | 41.8 | 0.0 | 6.0 | 103.6 | 39.1 | 0 |
| C3 | 720 | 6 | 2039.2 | 1529.4 | 0.1 | 1.0 | 3569.7 | 1347.1 | 66 |
| C4 | 120 | 6 | 680.3 | 102.0 | 0.0 | 3.0 | 785.3 | 296.3 | 0 |
| C5 | 320 | 4 | 1291.1 | 484.1 | 0.2 | 44.6 | 1819.9 | 1884.0 | 12 |
| C6 | 400 | 5 | 2710.2 | 1016.3 | 4.2 | 57.8 | 3788.5 | 3921.8 | 15 |
| C7-obs | 770 | 14 | 714.4 | 1071.6 | 0.1 | 2.1 | 1788.1 | 674.8 | 63 |
| C7-graph | 160 | 6 | 126.2 | 94.6 | 0.0 | 0.3 | 221.1 | 83.4 | 2 |
| C8 | 40 | 2 | 102.2 | 15.3 | 0.0 | 0.1 | 117.5 | 44.4 | 0 |

**Total:** 4730 full tasks, 38639.7 serial GPU-minutes, 18270.5 wall-minutes with 4 workers at the measured efficiency.

The estimate is a pilot-scale extrapolation. It charges HPO builds and training separately; official LEAP/CITRIS build overhead is included and often dominates. Re-measure with a medium-budget run before freezing the final schedule.
