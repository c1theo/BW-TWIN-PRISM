# BW-TWIN-PRISM: Square-Root Unscented Filtering with Huber-IRLS Fusion, Whitened GLR/CUSUM Fault Isolation, and Causal Conformal Uncertainty Tubes Across Six Nonlinear Digital-Twin Domains

**Author:** Theo Coleman (BespokeWorks AI Ltd)  
**License:** CC-BY-4.0 (Preprint & Figures); Apache-2.0 (Clean-Room Benchmark Code)  
**Date:** December 26, 2026

## Abstract

Physics-constrained digital twins deployed across aerospace propulsion, power grids, chemical reactors, electric-vehicle batteries, and autonomous flight must continuously fuse noisy nonlinear multi-sensor streams while maintaining calibrated state-uncertainty bounds under heavy-tailed sensor glitches and abrupt persistent sensor faults. Classical Gaussian filters (`EKF`, `UKF`, `MHE-L2`, and `SIR Particle Filters`) suffer severe state divergence and catastrophic uncertainty undercoverage when even a single sensor experiences impulsive outliers or freezes/biases persistently. We introduce **BW-TWIN-PRISM**, a clean-room nonlinear digital-twin state estimation framework uniting (i) a **Square-Root Unscented Kalman Filter (`SR-UKF`)** guaranteeing symmetric positive-definite covariance propagation, (ii) **Exact Online Whitened Directional `GLR / CUSUM` Fault Isolation and Active-Channel Exclusion** that prevents faulty channels from smearing across correlated sensors, (iii) **3-Iteration Huber-IRLS Outlier-Robust Measurement Fusion** with Joseph-stabilized weighted covariance updates, and (iv) **Strictly Causal Innovation-Scaled Split-Conformal `90%` State-Uncertainty Tubes** calibrated strictly on a disjoint split with zero ground-truth feedback at test time. Evaluated across **360 unseen episodes per estimator** (`6` nonlinear physics domains x `3` disturbance regimes x `20` episodes x `7` estimators = **2,520 closed-loop filtering runs** plus `90` strictly disjoint calibration episodes), `BW-TWIN-PRISM` ranks **`#1` of `7` on ALL `6/6` domains**, achieving **`0.06423` Macro Mean Normalized RMSE** (`1.93x-2.28x` lower than `PF-SIR`, `MHE-L2`, `EKF`, and `Standard-UKF`), **`0.10178` Worst-Case P95 Outlier/Fault RMSE** (`3.25x-5.09x` lower than canonical baselines), **`0.99509` Sensor Fault-Detection AUROC** (`1.183`-step mean delay, `100.0%` detection, `0.000%` nominal FAR), and exact **`90.89%` empirical `90%` conformal coverage** (vs `65.25%-85.05%` for all rivals), unanimously sweeping all **`6/6` competitors** on paired 360-episode two-sided Wilcoxon tests (`p <= 6.28e-14`, down to `5.00e-53`).

---

## 1. Method: BW-TWIN-PRISM

Given a continuous-time nonlinear physical plant $\dot{x} = f(x, u)$ discretized via exact 4th-order Runge-Kutta ($x_t = \Phi_{\mathrm{RK4}}(x_{t-1}, u_{t-1}) + w_t$, $w_t \sim \mathcal{N}(0, Q)$) with redundant nonlinear sensor model $y_t = h(x_t, u_t) + v_t$ ($v_t \sim \mathcal{N}(0, R)$ plus glitches or persistent faults):

1. **Square-Root UKF Propagation:** Cholesky factors $S_{t|t-1}$ ($P_{t|t-1} = S_{t|t-1} S_{t|t-1}^\top$) are propagated through $2n+1$ unscented sigma points via QR factorization of weighted deviations and process-noise root $S_Q$, yielding predicted measurement moments $(\hat{y}_{t|t-1}, P_{yy}, P_{xy})$.
2. **Active-Set Whitened Directional `GLR / CUSUM` Fault Isolation:** Restricting innovation whitening strictly to currently active channels $A_t$ yields exact directional scores $\tau_{t,j} = (P_{yy,A}^{-1}\nu_A)_j / \sqrt{(P_{yy,A}^{-1})_{jj}}$ for $j \in A_t$ (and marginal $z_{t,j}$ for excluded channels $j \notin A_t$). Bounded two-sided Page CUSUM accumulators ($k = 1.55$, per-step clamp $\pm 4.5$) ensure single-step impulsive glitches cannot falsely exclude healthy channels, while persistent step-bias or stuck faults cross the calibration-split threshold $h$ in `1.183` steps on average and are isolated (`w_{t,j*} = 0`) until 5 consecutive clean steps (`|z_j| < 2.2`).
3. **3-Iteration Huber-IRLS Update & Strictly Causal Conformal Tubes:** Active channels receive Huber-IRLS precision weights (`c_H = 1.80`, smooth redescending tail above `5 sigma`) inside a Joseph-stabilized SR-UKF covariance update. Uncertainty half-widths $\mathrm{hw}_{t,i} = q_{0.90,d} \cdot \kappa_t \cdot \sqrt{P_{t,ii}}$ pair the disjoint-calibration finite-sample conformal quantile $q_{0.90,d}$ with a strictly causal innovation-envelope scale $\kappa_t$ computed purely from past-and-present active sensor innovations $\nu_{1:t}$.

---

## 2. Verified 6-Domain Results (`360` Episodes/Estimator, `2,520` Runs)

| Estimator | Macro RMSE | P95 Out/Flt | Nom. RMSE | Glitch RMSE | Fault RMSE | Cov 90% | Fault AUROC | Delay | 360-Ep Paired Wilcoxon |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`BW_TWIN_PRISM`** | **`0.06423`** | **`0.10178`** | `0.05919` | `0.07072` | **`0.06279`** | **`90.89%`** | **`0.99509`** | `1.183` | Baseline (`#1` All 6 Domains) |
| `Abl_NoRobustHuber` | `0.07879` | `0.14837` | `0.05914` | `0.10933` | `0.06789` | `81.77%` | `0.99500` | `1.250` | `276W-0T-84L (p=5.84e-34)` |
| `Abl_NoFaultIsolation` | `0.08040` | `0.21961` | `0.05919` | **`0.06713`** | `0.11489` | `85.05%` | `0.96231` | `1.183` | `152W-140T-68L (p=6.28e-14)` |
| `ParticleFilter_SIR` | `0.12385` | `0.33095` | `0.06715` | `0.10021` | `0.20420` | `65.25%` | `0.90302` | `0.000` | `326W-0T-34L (p=5.23e-51)` |
| `MovingHorizon_MHE_L2` | `0.13710` | `0.42903` | `0.06737` | `0.10842` | `0.23551` | `68.16%` | `0.88482` | `0.000` | `330W-0T-30L (p=5.00e-53)` |
| `EKF` | `0.14637` | `0.50687` | `0.05916` | `0.10745` | `0.27251` | `72.36%` | `0.85875` | `0.000` | `297W-0T-63L (p=1.09e-44)` |
| `Standard_UKF` | `0.14646` | `0.51805` | **`0.05914`** | `0.10743` | `0.27280` | `72.35%` | `0.89886` | `1.250` | `293W-0T-67L (p=1.43e-43)` |

---

## 3. Discussion, Limitations & Reproducibility

Controlled ablations validate every module: removing Huber-IRLS (`Abl_NoRobustHuber`) increases glitch RMSE by `1.55x` (`0.07072 -> 0.10933`, overall `p = 5.84e-34`), while removing GLR/CUSUM channel exclusion (`Abl_NoFaultIsolation`) increases abrupt-fault RMSE by `1.83x` (`0.06279 -> 0.11489`, overall `p = 6.28e-14`) and drops fault AUROC from `0.99509` to `0.96231`. Honest trade-offs include a `0.08%` nominal-Gaussian efficiency gap vs `Standard_UKF` (`0.05919` vs `0.05914`), a slight `impulsive_glitches` edge for `Abl_NoFaultIsolation` (`0.06713` vs `0.07072`) during consecutive random glitch bursts, `+10.0%` wider calibrated conformal bands (`0.18620` vs `0.16926`) required to fix `Standard_UKF`'s `72.35%` undercoverage to `90.89%`, `1.183`-step CUSUM delay (at `0.000%` nominal FAR vs raw `|z|>=3.5` detectors with `0.046%-3.403%` FAR), and `0.6358 s/ep` pure-Python runtime vs `0.3096 s` for `EKF` (`5.0x` faster than `MHE-L2`). All `6/6` hostile OP-16 tests pass including exact `0.000000e+00` future-observation corruption drift, SHA-256 dataset integrity, and full `2,520`-run and Wilcoxon replay (`500.24 s` local 6-core CPU, `$0.00` cloud spend).
