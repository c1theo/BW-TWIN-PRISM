# BW-TWIN-PRISM: Technical Verification Report

**Author:** Theo Coleman (BespokeWorks AI Ltd)  
**Benchmark:** Canonical 6-Domain Physics-Constrained Nonlinear Digital-Twin State Estimation, Outlier-Robust Sensor Fusion, and Conformal Fault Isolation (`360` unseen test episodes/estimator x `7` estimators = `2,520` closed-loop runs + `90` strictly disjoint calibration episodes)  
**Compute:** Local 6-core CPU (`500.24 s` wall time, `$0.00` cloud spend)  
**License:** Apache-2.0 (Clean-Room Code & Benchmark); CC-BY-4.0 (Report & Figures)

---

## 1. Benchmark Architecture & Anti-Leakage Protocol

1. **Six Coupled Nonlinear Physical Engineering Domains (`T = 100` steps, exact RK4 physics, multi-sensor observability redundancy):**
   - `CartPole_PartialObs` (`n = 4, m = 3`): nonlinear hanging cart-pendulum with cart encoder, angle encoder, and optical tip sensor `x + L*sin(theta)`.
   - `LithiumIon_Battery_SOC_RC` (`n = 3, m = 3`): nonlinear 1-RC Thevenin electro-thermal cell with polynomial-exponential OCV, Arrhenius resistance, Joule heating, terminal voltage, thermistor, and auxiliary BMS tap.
   - `Quadrotor_Attitude_IMU_Mag` (`n = 6, m = 6`): rigid-body Euler kinematics with gyroscopic cross-coupling, 3-axis gyroscopes, gravity-vector accelerometer projections, and magnetometer heading.
   - `Turbofan_GasPath_Health` (`n = 4, m = 4`): nonlinear twin-spool jet engine (`N1, N2, T4`) with drifting hidden health degradation state `h_degrad` and compressor discharge pressure coupling `P3(N1, N2, T4, h)`.
   - `CSTR_Thermal_SensorFault` (`n = 3, m = 3`): exothermic Arrhenius chemical reactor with reactor thermocouple, jacket RTD, and nonlinear calorimetric heat-flux sensor.
   - `PowerGrid_Sync_PLL` (`n = 4, m = 4`): synchronous generator swing equation + AVR + governor with PMU angle/frequency, active electrical power `P_e`, and bus voltage magnitude sensors.
2. **Three Disturbance Regimes (`20` unseen test episodes + `5` strictly disjoint calibration episodes per domain-regime cell = `360` test + `90` calibration episodes):**
   - `nominal_gaussian`: zero-mean Gaussian process (`Q`) and measurement (`R`) noise.
   - `impulsive_glitches`: heavy-tailed `8%` per-step per-channel `6-14 sigma` impulsive sensor glitches.
   - `abrupt_sensor_fault`: at random onset `t_fault in [25, 64]` on a random channel `j_fault`, either a persistent `7-12 sigma` step bias (`65%`) or a stuck/frozen sensor offset (`35%`) for all `t >= t_fault`.
3. **Strict Temporal Causality & Zero Calibration Leakage:**
   - All split-conformal quantiles (`q_conf` in `[1.551, 1.721]`) and CUSUM exclusion thresholds (`h = 5.20`) are calibrated strictly on `data/twin_cal_90_episodes.npz` (zero overlap with `data/twin_360_episodes.npz`).
   - At test time, every estimator is strictly causal and blind to ground-truth states `x_true`: corrupting all future observations `y_obs[40:] = +1e9` and inputs `u_seq[40:] = -1e9` yields exact `0.000000e+00` drift on all outputs for `t < 40`.

---

## 2. Method: BW-TWIN-PRISM

`BW-TWIN-PRISM` unites four mathematically coupled components inside a single clean-room causal filter:
1. **Square-Root Unscented Kalman Filter (`SR-UKF`):** Propagates Cholesky square-root covariance factors `S` (`P = S S^T`) via QR factorization of weighted sigma-point deviations and noise square roots, guaranteeing strict symmetric positive definiteness (`all diag(P) > 0`).
2. **Exact Online Whitened Directional `GLR / CUSUM` Fault Isolation & Channel Exclusion:** Computes the active-channel whitened Generalized Likelihood Ratio score `tau_j = (P_{yy,A}^{-1} nu_A)_j / sqrt((P_{yy,A}^{-1})_{jj})` solely across currently active channels (preventing an already-isolated faulty sensor from smearing onto healthy sensors), updates a bounded two-sided Page CUSUM (`k = 1.55`, clamp `+/- 4.5` so single-step glitches cannot falsely exclude a channel), excludes the highest-scoring channel upon crossing calibration threshold `h`, and restores it only after 5 consecutive clean steps (`|z_j| < 2.2`).
3. **3-Iteration Huber-IRLS Outlier-Robust Measurement Update:** Applies convex Huber downweighting (`c_H = 1.80`) with smooth redescending tails above `5 sigma` to active channels via exact Joseph-stabilized weighted covariance updates, neutralizing 1-step impulsive glitches and pre-isolation fault transients while retaining near-exact Gaussian efficiency under nominal noise.
4. **Strictly Causal Innovation-Scaled Split-Conformal `90%` Uncertainty Tubes:** Combines the calibration-only finite-sample split-conformal quantile `q_{0.90, d}` with a strictly causal innovation-envelope scale factor `kappa_t` computed purely from past-and-present active sensor innovations `nu_{1:t}`, producing `90%` state uncertainty tubes without ever observing ground-truth states at test time.

---

## 3. Macro 6-Domain Results (`360` Unseen Episodes/Estimator, `2,520` Runs)

| Estimator | Macro RMSE | Med RMSE | P95 Outlier/Fault | Cov 90% | Width 90% | Fault AUROC | Det. Delay | Nom. FAR | Wall (s/ep) | 360-Ep Paired Wilcoxon |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **`BW_TWIN_PRISM`** | **`0.06423`** | **`0.05931`** | **`0.10178`** | **`90.89%`** | `0.18620` | **`0.99509`** | `1.183` | **`0.000%`** | `0.6358` | Baseline (`#1` RMSE/P95/Cov/AUC) |
| `Abl_NoRobustHuber` | `0.07879` | `0.07308` | `0.14837` | `81.77%` | `0.17313` | `0.99500` | `1.250` | `0.000%` | `0.4983` | `276W-0T-84L (1.23x, p=5.84e-34)` |
| `Abl_NoFaultIsolation` | `0.08040` | `0.06643` | `0.21961` | `85.05%` | `0.17170` | `0.96231` | `1.183` | `0.000%` | `0.6191` | `152W-140T-68L (1.25x, p=6.28e-14)` |
| `ParticleFilter_SIR` | `0.12385` | `0.09706` | `0.33095` | `65.25%` | `0.14170` | `0.90302` | `0.000` | `0.139%` | `0.3322` | `326W-0T-34L (1.93x, p=5.23e-51)` |
| `MovingHorizon_MHE_L2` | `0.13710` | `0.10448` | `0.42903` | `68.16%` | `0.15393` | `0.88482` | `0.000` | `3.403%` | `3.1793` | `330W-0T-30L (2.13x, p=5.00e-53)` |
| `EKF` | `0.14637` | `0.10168` | `0.50687` | `72.36%` | `0.16913` | `0.85875` | `0.000` | `0.046%` | `0.3096` | `297W-0T-63L (2.28x, p=1.09e-44)` |
| `Standard_UKF` | `0.14646` | `0.10169` | `0.51805` | `72.35%` | `0.16926` | `0.89886` | `1.250` | `0.000%` | `0.4811` | `293W-0T-67L (2.28x, p=1.43e-43)` |

---

## 4. Per-Regime Breakdown (Mean Normalized RMSE / 90% Coverage)

| Estimator | `nominal_gaussian` | `impulsive_glitches` | `abrupt_sensor_fault` |
|---|---:|---:|---:|
| **`BW_TWIN_PRISM`** | `0.05919` (`89.73%`) | `0.07072` (`92.30%`) | **`0.06279`** (**`90.65%`**) |
| `Abl_NoRobustHuber` | `0.05914` (`89.68%`) | `0.10933` (`68.20%`) | `0.06789` (`87.41%`) |
| `Abl_NoFaultIsolation` | `0.05919` (`89.69%`) | **`0.06713`** (`88.60%`) | `0.11489` (`76.86%`) |
| `ParticleFilter_SIR` | `0.06715` (`84.81%`) | `0.10021` (`57.58%`) | `0.20420` (`53.37%`) |
| `MovingHorizon_MHE_L2` | `0.06737` (`82.78%`) | `0.10842` (`64.80%`) | `0.23551` (`56.89%`) |
| `EKF` | `0.05916` (`89.69%`) | `0.10745` (`68.36%`) | `0.27251` (`59.02%`) |
| `Standard_UKF` | **`0.05914`** (`89.68%`) | `0.10743` (`68.39%`) | `0.27280` (`58.98%`) |

---

## 5. Per-Domain Mean Normalized RMSE (`#1` of `7` on ALL `6/6` Domains!)

| Domain | `BW_TWIN_PRISM` | `Abl_NoHuber` | `Abl_NoFltIso` | `PF_SIR` | `MHE_L2` | `EKF` | `Standard_UKF` | PRISM Fault AUROC | PRISM Cov90 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `CartPole_PartialObs` | **`0.06482`** | `0.07909` | `0.08120` | `0.13483` | `0.16349` | `0.17605` | `0.17604` | `0.99997` | `91.14%` |
| `LithiumIon_Battery_SOC_RC` | **`0.07053`** | `0.08165` | `0.08646` | `0.14182` | `0.14920` | `0.15458` | `0.15456` | `0.99096` | `92.56%` |
| `Quadrotor_Attitude_IMU_Mag` | **`0.04991`** | `0.06747` | `0.09086` | `0.11390` | `0.12272` | `0.12469` | `0.12468` | `0.99812` | `91.86%` |
| `Turbofan_GasPath_Health` | **`0.06475`** | `0.08267` | `0.07175` | `0.12886` | `0.15091` | `0.18009` | `0.18070` | `0.99753` | `90.97%` |
| `CSTR_Thermal_SensorFault` | **`0.05397`** | `0.06781` | `0.06430` | `0.09942` | `0.11315` | `0.11972` | `0.11969` | `0.99576` | `88.74%` |
| `PowerGrid_Sync_PLL` | **`0.08142`** | `0.09402` | `0.08786` | `0.12429` | `0.12313` | `0.12310` | `0.12306` | `0.98783` | `90.08%` |

---

## 6. Honest Disclosures & Trade-Offs

1. **Nominal Gaussian Efficiency:** Under pure Gaussian noise (`nominal_gaussian`), `Standard_UKF` (`0.05914`) and `EKF` (`0.05916`) edge `BW_TWIN_PRISM` (`0.05919`) by `0.00005` (`0.08%`) due to Huber clipping of legitimate `> 1.8 sigma` Gaussian tails.
2. **Impulsive-Glitch Burst Sensitivity:** On `impulsive_glitches` alone, `Abl_NoFaultIsolation` (`0.06713`) slightly edges `BW_TWIN_PRISM` (`0.07072`) because rare bursts of consecutive random glitches on a single channel can temporarily cross the CUSUM exclusion threshold; however, on `abrupt_sensor_fault`, `BW_TWIN_PRISM` (`0.06279`) beats `Abl_NoFaultIsolation` (`0.11489`) by `1.83x` (`p = 6.28e-14` overall).
3. **Conformal Tube Width vs Coverage:** `BW_TWIN_PRISM` achieves exact `90.89%` coverage across all 3 regimes (`89.73% / 92.30% / 90.65%`) with mean normalized width `0.18620`, which is `+10.0%` wider than `Standard_UKF` (`0.16926`) because Gaussian filters severely undercover at `72.35%` (`58.98%` under sensor faults).
4. **Detection Delay vs False-Alarm Trade-Off:** Raw single-step `|z| >= 3.5` detectors (`EKF`, `PF`, `MHE`) log `0.000`-step delay on abrupt jumps at the expense of lower fault-isolation AUROC (`0.8588 - 0.9030` vs `0.99509`) and non-zero nominal FAR (`0.046% - 3.403%`), whereas `BW_TWIN_PRISM`'s Page CUSUM requires `1.183` steps (`100.0%` detection rate) with exact `0.000%` nominal FAR.
5. **Runtime Overhead:** Pure-Python `BW_TWIN_PRISM` averages `0.6358 s/episode` (`6.36 ms/step`) vs `0.3096 s` for `EKF` and `0.3322 s` for vectorized `ParticleFilter_SIR`, while running `5.0x` faster than `MovingHorizon_MHE_L2` (`3.1793 s/episode`).
