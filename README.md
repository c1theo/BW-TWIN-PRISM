# BW-TWIN-PRISM: Square-Root Unscented Filtering with Huber-IRLS Fusion, Whitened GLR/CUSUM Fault Isolation, and Causal Conformal Uncertainty Tubes

**Author:** Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))  
**License:** Apache-2.0 (Code) / CC-BY-4.0 (Paper & Figures)

## Overview

`BW-TWIN-PRISM` is a clean-room physics-constrained nonlinear digital-twin state estimation, outlier-robust sensor fusion, and conformal fault-isolation framework evaluated across **6 coupled nonlinear physics domains x 3 disturbance regimes x 20 unseen episodes = `360` episodes/estimator x `7` estimators = `2,520` verified closed-loop filtering runs** plus `90` strictly disjoint calibration episodes.

## Verified 6-Domain Results (`360` Unseen Episodes/Estimator, `2,520` Runs)

| Estimator | Macro RMSE | P95 Out/Flt | Cov 90% | Width 90% | Fault AUROC | Det. Delay | Nom. FAR | 360-Ep Paired Wilcoxon |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`BW_TWIN_PRISM`** | **`0.06423`** | **`0.10178`** | **`90.89%`** | `0.18620` | **`0.99509`** | `1.183` | **`0.000%`** | Baseline (`#1` All 6 Domains) |
| `Abl_NoRobustHuber` | `0.07879` | `0.14837` | `81.77%` | `0.17313` | `0.99500` | `1.250` | `0.000%` | `276W-0T-84L (p=5.84e-34)` |
| `Abl_NoFaultIsolation` | `0.08040` | `0.21961` | `85.05%` | `0.17170` | `0.96231` | `1.183` | `0.000%` | `152W-140T-68L (p=6.28e-14)` |
| `ParticleFilter_SIR` | `0.12385` | `0.33095` | `65.25%` | `0.14170` | `0.90302` | `0.000` | `0.139%` | `326W-0T-34L (p=5.23e-51)` |
| `MovingHorizon_MHE_L2` | `0.13710` | `0.42903` | `68.16%` | `0.15393` | `0.88482` | `0.000` | `3.403%` | `330W-0T-30L (p=5.00e-53)` |
| `EKF` | `0.14637` | `0.50687` | `72.36%` | `0.16913` | `0.85875` | `0.000` | `0.046%` | `297W-0T-63L (p=1.09e-44)` |
| `Standard_UKF` | `0.14646` | `0.51805` | `72.35%` | `0.16926` | `0.89886` | `1.250` | `0.000%` | `293W-0T-67L (p=1.43e-43)` |

## Quick Verification

```bash
pip install numpy scipy scikit-learn matplotlib pytest
pytest -v test_twin_op16.py
```

## Dashboard

![BW-TWIN-PRISM 6-Panel Dashboard](results/bw_twin_prism_dashboard.png)
