# Preliminary full-run cost estimate

Parallel workers: **4**; measured pilot efficiency: **0.59**; HPO included: **True** (20 trials x 3 seeds x 500 updates per method--suite pair).

| Cell | Full tasks | Pilot tasks | Training (GPU-min) | HPO (GPU-min) | Build (GPU-min) | Eval (GPU-min) | Serial (GPU-min) | Wall with jobs (min) | Imputed pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C1-obs | 720 | 7 | 35265.9 | 26449.4 | 81.5 | 154.6 | 61951.4 | 26184.9 | 65 |
| C1-hid | 1440 | 8 | 32387.2 | 24290.4 | 16.0 | 174.2 | 56867.8 | 24036.2 | 136 |
| C2 | 40 | 9 | 65.3 | 48.9 | 0.0 | 5.9 | 120.1 | 50.8 | 0 |
| C3 | 720 | 6 | 2404.2 | 1803.1 | 0.1 | 1.1 | 4208.5 | 1778.8 | 66 |
| C4 | 120 | 6 | 780.9 | 117.1 | 0.0 | 3.0 | 901.1 | 380.9 | 0 |
| C5 | 320 | 4 | 1484.7 | 556.8 | 0.2 | 46.9 | 2088.5 | 882.8 | 12 |
| C6 | 400 | 5 | 10936.5 | 4101.2 | 4.3 | 94.0 | 15136.0 | 6397.5 | 15 |
| C7-obs | 770 | 14 | 744.6 | 1117.0 | 0.1 | 2.3 | 1864.0 | 787.8 | 63 |
| C7-graph | 160 | 6 | 101.5 | 76.2 | 0.0 | 0.3 | 178.0 | 75.2 | 2 |
| C8 | 40 | 2 | 119.6 | 17.9 | 0.0 | 0.0 | 137.5 | 58.1 | 0 |

**Total:** 4730 full tasks, 143452.9 serial GPU-minutes, 60633.0 wall-minutes with 4 workers at the measured efficiency.

The estimate is a pilot-scale extrapolation. It charges HPO builds and training separately; official LEAP/CITRIS build overhead is included and often dominates. Re-measure with a medium-budget run before freezing the final schedule.
