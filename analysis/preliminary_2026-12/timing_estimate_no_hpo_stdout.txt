# Preliminary full-run cost estimate

Parallel workers: **4**; measured pilot efficiency: **0.59**; HPO included: **False** (20 trials x 3 seeds x 500 updates per method--suite pair).

| Cell | Full tasks | Pilot tasks | Training (GPU-min) | HPO (GPU-min) | Build (GPU-min) | Eval (GPU-min) | Serial (GPU-min) | Wall with jobs (min) | Imputed pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1-obs | 720 | 7 | 35265.9 | 0.0 | 11.6 | 154.6 | 35432.2 | 14976.1 | 65 |
| C1-hid | 1440 | 8 | 32387.2 | 0.0 | 2.3 | 174.2 | 32563.7 | 13763.6 | 136 |
| C2 | 40 | 9 | 65.3 | 0.0 | 0.0 | 5.9 | 71.2 | 30.1 | 0 |
| C3 | 720 | 6 | 2404.2 | 0.0 | 0.0 | 1.1 | 2405.3 | 1016.6 | 66 |
| C4 | 120 | 6 | 780.9 | 0.0 | 0.0 | 3.0 | 784.0 | 331.4 | 0 |
| C5 | 320 | 4 | 1484.7 | 0.0 | 0.0 | 46.9 | 1531.6 | 647.4 | 12 |
| C6 | 400 | 5 | 10936.5 | 0.0 | 1.1 | 94.0 | 11031.5 | 4662.7 | 15 |
| C7-obs | 770 | 14 | 744.6 | 0.0 | 0.0 | 2.3 | 746.9 | 315.7 | 63 |
| C7-graph | 160 | 6 | 101.5 | 0.0 | 0.0 | 0.3 | 101.8 | 43.0 | 2 |
| C8 | 40 | 2 | 119.6 | 0.0 | 0.0 | 0.0 | 119.6 | 50.6 | 0 |

**Total:** 4730 full tasks, 84787.7 serial GPU-minutes, 35837.1 wall-minutes with 4 workers at the measured efficiency.

The estimate is a pilot-scale extrapolation. It charges HPO builds and training separately; official LEAP/CITRIS build overhead is included and often dominates. Re-measure with a medium-budget run before freezing the final schedule.
