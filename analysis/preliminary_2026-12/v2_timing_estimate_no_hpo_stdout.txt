# Preliminary full-run cost estimate

Parallel workers: **4** (visual cells: **1**); measured pilot efficiency: **0.66** (visual: **0.97**); HPO included: **False** (20 trials x 3 seeds x 500 updates per method--suite pair).

| Cell | Full tasks | Pilot tasks | Training (GPU-min) | HPO (GPU-min) | Build (GPU-min) | Eval (GPU-min) | Serial (GPU-min) | Wall with jobs (min) | Imputed pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1-obs | 720 | 7 | 7079.4 | 0.0 | 12.4 | 44.5 | 7136.4 | 2693.0 | 65 |
| C1-hid | 1440 | 8 | 7901.7 | 0.0 | 2.4 | 80.4 | 7984.6 | 3013.0 | 136 |
| C2 | 40 | 9 | 55.8 | 0.0 | 0.0 | 6.0 | 61.8 | 23.3 | 0 |
| C3 | 720 | 6 | 2039.2 | 0.0 | 0.0 | 1.0 | 2040.2 | 769.9 | 66 |
| C4 | 120 | 6 | 680.3 | 0.0 | 0.0 | 3.0 | 683.2 | 257.8 | 0 |
| C5 | 320 | 4 | 1291.1 | 0.0 | 0.0 | 44.6 | 1335.7 | 1382.7 | 12 |
| C6 | 400 | 5 | 2710.2 | 0.0 | 1.1 | 57.8 | 2769.0 | 2866.5 | 15 |
| C7-obs | 770 | 14 | 714.4 | 0.0 | 0.0 | 2.1 | 716.5 | 270.4 | 63 |
| C7-graph | 160 | 6 | 126.2 | 0.0 | 0.0 | 0.3 | 126.5 | 47.7 | 2 |
| C8 | 40 | 2 | 102.2 | 0.0 | 0.0 | 0.1 | 102.2 | 38.6 | 0 |

**Total:** 4730 full tasks, 22956.1 serial GPU-minutes, 11362.9 wall-minutes with 4 workers at the measured efficiency.

The estimate is a pilot-scale extrapolation. It charges HPO builds and training separately; official LEAP/CITRIS build overhead is included and often dominates. Re-measure with a medium-budget run before freezing the final schedule.
