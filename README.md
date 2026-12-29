# MIMO OTA Probe Weighting

This repository contains the open-source core code for the paper "Efficient and Robust Probe Weighting for MIMO OTA Testing via Support-Set Optimization," which was submitted to the IEEE AP-S conference.

## Files

| File | Description |
| --- | --- |
| `Proposed.m` | Proposed support-set optimization method. |
| `DRPW.m` | Douglas–Rachford probe weighting. |
| `CF.m` | Closed-form probe weighting. |
| `DAU_ALM_60_60.m` | DAU-ALM with an initial penalty of 60 and a residual balancing ratio of 60. |
| `DAU_ALM_40_50.m` | DAU-ALM with an initial penalty of 40 and a residual balancing ratio of 50. |
| `ADMM.m` | Probe weighting using the alternating direction method of multipliers. |
| `MD.m` | Probe weighting using mirror descent. |
| `CVX_SDPT3.m` | Probe weighting using CVX with the SDPT3 solver. |
