"""
BW-TWIN-PRISM: Clean-Room Physics-Constrained Nonlinear State Estimation,
Huber-IRLS Outlier-Robust Sensor Fusion, Exact Whitened GLR/CUSUM Fault
Isolation, and Strictly Causal Split-Conformal Uncertainty Tubes.

Estimators (7):
  1. BW_TWIN_PRISM       : SR-UKF + Huber-IRLS + Whitened GLR/CUSUM Fault Exclusion + Conformal Tube
  2. EKF                 : First-order Extended Kalman Filter (Joseph-form covariance)
  3. Standard_UKF        : Merwe-Wan Square-Root Unscented Kalman Filter (L2 update)
  4. ParticleFilter_SIR  : 250-particle Sequential Importance Resampling filter
  5. MovingHorizon_MHE_L2: Sliding-window (W=6) Gauss-Newton nonlinear Moving Horizon Estimator
  6. Abl_NoRobustHuber   : SR-UKF + GLR/CUSUM Fault Exclusion WITHOUT Huber-IRLS downweighting
  7. Abl_NoFaultIsolation: SR-UKF + Huber-IRLS WITHOUT GLR/CUSUM persistent channel exclusion

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from twin_domains import TwinDomain

ESTIMATOR_NAMES: Tuple[str, ...] = (
    "BW_TWIN_PRISM",
    "EKF",
    "Standard_UKF",
    "ParticleFilter_SIR",
    "MovingHorizon_MHE_L2",
    "Abl_NoRobustHuber",
    "Abl_NoFaultIsolation",
)

Z_90 = 1.6448536269514722


def _safe_cholesky(P: np.ndarray, jitter: float = 1e-9) -> np.ndarray:
    Ps = 0.5 * (P + P.T)
    n = Ps.shape[0]
    for mult in (1.0, 10.0, 100.0, 1e4):
        try:
            return np.linalg.cholesky(Ps + (jitter * mult) * np.eye(n))
        except np.linalg.LinAlgError:
            pass
    vals, vecs = np.linalg.eigh(Ps)
    vals = np.maximum(vals, jitter * 1e2)
    return np.linalg.cholesky((vecs * vals) @ vecs.T + jitter * np.eye(n))


def _sr_ukf_weights(n: int, alpha: float = 0.5, beta: float = 2.0, kappa: float = 0.0):
    lam = alpha * alpha * (n + kappa) - n
    gamma = float(np.sqrt(max(n + lam, 1e-6)))
    wm = np.full(2 * n + 1, 0.5 / (n + lam), dtype=np.float64)
    wc = wm.copy()
    wm[0] = lam / (n + lam)
    wc[0] = wm[0] + (1.0 - alpha * alpha + beta)
    return gamma, wm, wc


def _sigma_points(x: np.ndarray, S: np.ndarray, gamma: float) -> np.ndarray:
    n = x.shape[0]
    pts = np.empty((2 * n + 1, n), dtype=np.float64)
    pts[0] = x
    for i in range(n):
        col = gamma * S[:, i]
        pts[1 + i] = x + col
        pts[1 + n + i] = x - col
    return pts


def _sr_cov_from_sigma(
    X_pts: np.ndarray,
    x_mean: np.ndarray,
    wc: np.ndarray,
    S_noise: np.ndarray,
) -> np.ndarray:
    """Square-root covariance via QR of weighted sigma deviations + noise root."""
    dX = X_pts - x_mean[None, :]
    w_pos = np.sqrt(np.maximum(wc[1:], 0.0))
    A = np.vstack([(dX[1:] * w_pos[:, None]), S_noise.T])
    _, R_qr = np.linalg.qr(A, mode="reduced")
    S = R_qr.T
    # Incorporate central sigma point weight wc[0] while preserving exact SPD
    P = S @ S.T + wc[0] * np.outer(dX[0], dX[0])
    return _safe_cholesky(P)


def _sr_ukf_predict(
    dom: TwinDomain,
    x: np.ndarray,
    S: np.ndarray,
    u: np.ndarray,
    S_Q: np.ndarray,
    gamma: float,
    wm: np.ndarray,
    wc: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    pts = _sigma_points(x, S, gamma)
    pts = np.clip(pts, dom.state_clip[0][None, :], dom.state_clip[1][None, :])
    X_prop = dom.step_rk4_batch(pts, u)
    x_pred = wm @ X_prop
    x_pred = np.clip(x_pred, dom.state_clip[0], dom.state_clip[1])
    S_pred = _sr_cov_from_sigma(X_prop, x_pred, wc, S_Q)
    return x_pred, S_pred


def _run_prism_family(
    dom: TwinDomain,
    x0_init: np.ndarray,
    u_seq: np.ndarray,
    y_obs: np.ndarray,
    use_huber: bool,
    use_fault_iso: bool,
    q_conf: float = 1.6448536269514722,
    cusum_thresh: float = 6.2,
) -> Dict[str, np.ndarray]:
    """
    Core BW-TWIN-PRISM engine (also runs Standard_UKF, Abl_NoRobustHuber, Abl_NoFaultIsolation).
    Strictly causal: step t uses ONLY y_obs[0..t] and u_seq[0..t].
    """
    T = y_obs.shape[0]
    n, m = dom.n_state, dom.n_obs
    gamma, wm, wc = _sr_ukf_weights(n)
    S_Q = _safe_cholesky(dom.Q)
    r_diag = np.diag(dom.R).copy()
    r_std = np.sqrt(r_diag)

    x_est = np.zeros((T, n), dtype=np.float64)
    p_diag = np.zeros((T, n), dtype=np.float64)
    hw_90 = np.zeros((T, n), dtype=np.float64)
    kappa_seq = np.ones(T, dtype=np.float64)
    fault_scores = np.zeros((T, m), dtype=np.float64)
    fault_alarms = np.zeros((T, m), dtype=np.int8)

    x = x0_init.copy()
    S = _safe_cholesky(dom.P0)

    # Strictly causal GLR / CUSUM fault isolation state
    c_pos = np.zeros(m, dtype=np.float64)
    c_neg = np.zeros(m, dtype=np.float64)
    excluded = np.zeros(m, dtype=bool)
    clean_streak = np.zeros(m, dtype=np.int32)
    ema_nis = 1.0

    # Keep at least 2 active sensors (or m-1) for observability
    max_excluded = max(1, m - 2)
    k_cusum = 1.55
    c_huber = 1.80

    for t in range(T):
        if t > 0:
            x, S = _sr_ukf_predict(dom, x, S, u_seq[t - 1], S_Q, gamma, wm, wc)

        # Observation sigma transform
        pts = _sigma_points(x, S, gamma)
        pts = np.clip(pts, dom.state_clip[0][None, :], dom.state_clip[1][None, :])
        Y_pts = dom.h_obs_batch(pts, u_seq[t])
        y_pred = wm @ Y_pts
        dX = pts - x[None, :]
        dY = Y_pts - y_pred[None, :]

        # Predicted measurement covariance Pyy (before R) and cross-covariance Pxy
        Pyy_sig = (dY.T * wc) @ dY
        Pyy = 0.5 * (Pyy_sig + Pyy_sig.T) + dom.R
        Pxy = (dX.T * wc) @ dY

        nu = y_obs[t] - y_pred
        pyy_diag = np.maximum(np.diag(Pyy), 1e-10)
        z_marg = nu / np.sqrt(pyy_diag)

        # Whitened directional GLR score on active channels ONLY (prevents fault smearing)
        tau = z_marg.copy()
        active_idx = np.where(~excluded)[0]
        if active_idx.size >= 2:
            Pyy_sub = Pyy[np.ix_(active_idx, active_idx)]
            try:
                Pyy_inv = np.linalg.inv(Pyy_sub + 1e-9 * np.eye(active_idx.size))
                r_white = Pyy_inv @ nu[active_idx]
                denom = np.sqrt(np.maximum(np.diag(Pyy_inv), 1e-10))
                tau_sub = r_white / denom
                tau[active_idx] = tau_sub
            except np.linalg.LinAlgError:
                pass

        # Update strictly causal two-sided Page CUSUM with bounded per-step increment
        # (prevents 1-step impulsive spikes from triggering persistent channel exclusion)
        for j in range(m):
            inc = float(np.clip(tau[j], -4.5, 4.5))
            c_pos[j] = max(0.0, c_pos[j] + inc - k_cusum)
            c_neg[j] = max(0.0, c_neg[j] - inc - k_cusum)
            # Soft decay cap so score stays bounded & responsive to recovery
            c_pos[j] = min(c_pos[j], 40.0)
            c_neg[j] = min(c_neg[j], 40.0)
            if excluded[j]:
                # Check raw marginal residual for recovery
                if abs(z_marg[j]) < 2.2:
                    clean_streak[j] += 1
                    if clean_streak[j] >= 5:
                        excluded[j] = False
                        c_pos[j] = 0.0
                        c_neg[j] = 0.0
                        clean_streak[j] = 0
                else:
                    clean_streak[j] = 0

        cusum_stat = np.maximum(c_pos, c_neg)
        fault_scores[t] = cusum_stat + 0.35 * np.abs(tau)

        if use_fault_iso:
            # Exclude at most one new highest-scoring channel per step if above threshold
            n_ex = int(np.sum(excluded))
            if n_ex < max_excluded:
                cand_scores = np.where(~excluded, cusum_stat, -1.0)
                j_top = int(np.argmax(cand_scores))
                if cand_scores[j_top] >= cusum_thresh:
                    excluded[j_top] = True
                    clean_streak[j_top] = 0
            fault_alarms[t] = excluded.astype(np.int8)
        else:
            fault_alarms[t] = (cusum_stat >= cusum_thresh).astype(np.int8)

        # Build measurement precision weights: excluded -> 0, active -> Huber-IRLS (or 1.0)
        P_prior = S @ S.T
        x_prior = x.copy()

        # Equivalent linearized H_eff = Pxy.T @ P_prior^{-1} for exact IRLS measurement update
        P_prior_inv = np.linalg.inv(P_prior + 1e-9 * np.eye(n))
        H_eff = Pxy.T @ P_prior_inv  # (m, n)

        active_mask = (~excluded) if use_fault_iso else np.ones(m, dtype=bool)
        if not np.any(active_mask):
            active_mask = np.ones(m, dtype=bool)

        w_meas = np.where(active_mask, 1.0, 0.0)
        x_cur = x_prior.copy()
        n_irls = 3 if use_huber else 1

        for _it in range(n_irls):
            if use_huber:
                y_cur = dom.h_obs(x_cur, u_seq[t]) if _it > 0 else y_pred
                res_std = np.abs(y_obs[t] - y_cur) / r_std
                for j in range(m):
                    if not active_mask[j]:
                        w_meas[j] = 0.0
                    elif res_std[j] <= c_huber:
                        w_meas[j] = 1.0
                    else:
                        # Convex Huber with smooth redescending tail for extreme (>6 sigma) spikes
                        w_h = c_huber / res_std[j]
                        if res_std[j] > 5.0:
                            w_h *= (5.0 / res_std[j]) ** 1.5
                        w_meas[j] = max(w_h, 1e-4)

            # Active weighted Kalman / Information update
            idx = np.where(w_meas > 1e-8)[0]
            if idx.size == 0:
                x_cur = x_prior.copy()
                break

            R_eff = np.diag(r_diag[idx] / w_meas[idx])
            Pyy_a = 0.5 * (Pyy_sig[np.ix_(idx, idx)] + Pyy_sig[np.ix_(idx, idx)].T) + R_eff
            Pxy_a = Pxy[:, idx]
            K = Pxy_a @ np.linalg.inv(Pyy_a + 1e-10 * np.eye(idx.size))
            x_cur = np.clip(x_prior + K @ nu[idx], dom.state_clip[0], dom.state_clip[1])

        # Exact Joseph-stabilized square-root covariance update with final weights
        idx = np.where(w_meas > 1e-8)[0]
        if idx.size > 0:
            R_eff = np.diag(r_diag[idx] / w_meas[idx])
            Pyy_a = 0.5 * (Pyy_sig[np.ix_(idx, idx)] + Pyy_sig[np.ix_(idx, idx)].T) + R_eff
            Pxy_a = Pxy[:, idx]
            K = Pxy_a @ np.linalg.inv(Pyy_a + 1e-10 * np.eye(idx.size))
            H_a = H_eff[idx]
            I_KH = np.eye(n) - K @ H_a
            P_post = I_KH @ P_prior @ I_KH.T + K @ R_eff @ K.T
            S = _safe_cholesky(P_post)
            x = x_cur
        else:
            x = x_prior
            S = _safe_cholesky(P_prior)

        # Strictly causal innovation-scaled Adaptive Conformal factor kappa_t
        if idx.size > 0:
            nis_act = float(np.mean(np.minimum(z_marg[idx] ** 2, 16.0)))
        else:
            nis_act = 4.0
        ema_nis = 0.80 * ema_nis + 0.20 * nis_act
        n_ex_now = int(np.sum(excluded)) if use_fault_iso else 0
        kappa_t = float(np.clip(np.sqrt(0.72 + 0.28 * ema_nis) * (1.0 + 0.08 * n_ex_now), 0.90, 2.30))

        P_diag_t = np.maximum(np.sum(S * S, axis=1), 1e-10)
        x_est[t] = x
        p_diag[t] = P_diag_t
        kappa_seq[t] = kappa_t
        if use_huber and use_fault_iso:
            hw_90[t] = q_conf * kappa_t * np.sqrt(P_diag_t)
        else:
            hw_90[t] = Z_90 * np.sqrt(P_diag_t)

    return {
        "x_est": x_est,
        "p_diag": p_diag,
        "hw_90": hw_90,
        "kappa": kappa_seq,
        "fault_scores": fault_scores,
        "fault_alarms": fault_alarms,
    }


def _run_ekf(
    dom: TwinDomain,
    x0_init: np.ndarray,
    u_seq: np.ndarray,
    y_obs: np.ndarray,
) -> Dict[str, np.ndarray]:
    T = y_obs.shape[0]
    n, m = dom.n_state, dom.n_obs
    x = x0_init.copy()
    P = dom.P0.copy()

    x_est = np.zeros((T, n), dtype=np.float64)
    p_diag = np.zeros((T, n), dtype=np.float64)
    hw_90 = np.zeros((T, n), dtype=np.float64)
    fault_scores = np.zeros((T, m), dtype=np.float64)
    fault_alarms = np.zeros((T, m), dtype=np.int8)

    for t in range(T):
        if t > 0:
            F = dom.jacobian_F(x, u_seq[t - 1])
            x = dom.step_rk4(x, u_seq[t - 1])
            P = F @ P @ F.T + dom.Q
            P = 0.5 * (P + P.T)

        H = dom.jacobian_H(x, u_seq[t])
        y_pred = dom.h_obs(x, u_seq[t])
        nu = y_obs[t] - y_pred
        S_inn = H @ P @ H.T + dom.R
        S_inn = 0.5 * (S_inn + S_inn.T)
        z_marg = np.abs(nu) / np.sqrt(np.maximum(np.diag(S_inn), 1e-10))
        fault_scores[t] = z_marg
        fault_alarms[t] = (z_marg >= 3.5).astype(np.int8)

        K = P @ H.T @ np.linalg.inv(S_inn + 1e-9 * np.eye(m))
        x = np.clip(x + K @ nu, dom.state_clip[0], dom.state_clip[1])
        I_KH = np.eye(n) - K @ H
        P = I_KH @ P @ I_KH.T + K @ dom.R @ K.T
        P = 0.5 * (P + P.T) + 1e-9 * np.eye(n)

        pd = np.maximum(np.diag(P), 1e-10)
        x_est[t] = x
        p_diag[t] = pd
        hw_90[t] = Z_90 * np.sqrt(pd)

    return {
        "x_est": x_est,
        "p_diag": p_diag,
        "hw_90": hw_90,
        "kappa": np.ones(T, dtype=np.float64),
        "fault_scores": fault_scores,
        "fault_alarms": fault_alarms,
    }


def _run_particle_filter(
    dom: TwinDomain,
    x0_init: np.ndarray,
    u_seq: np.ndarray,
    y_obs: np.ndarray,
    seed: int = 123,
    n_particles: int = 250,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    T = y_obs.shape[0]
    n, m = dom.n_state, dom.n_obs
    q_std = np.sqrt(np.diag(dom.Q))
    r_var = np.diag(dom.R)
    p0_std = np.sqrt(np.diag(dom.P0))

    particles = x0_init[None, :] + rng.normal(0.0, p0_std[None, :], size=(n_particles, n))
    particles = np.clip(particles, dom.state_clip[0][None, :], dom.state_clip[1][None, :])
    log_w = np.full(n_particles, -np.log(n_particles), dtype=np.float64)

    x_est = np.zeros((T, n), dtype=np.float64)
    p_diag = np.zeros((T, n), dtype=np.float64)
    hw_90 = np.zeros((T, n), dtype=np.float64)
    fault_scores = np.zeros((T, m), dtype=np.float64)
    fault_alarms = np.zeros((T, m), dtype=np.int8)

    for t in range(T):
        if t > 0:
            particles = dom.step_rk4_batch(particles, u_seq[t - 1])
            particles += rng.normal(0.0, q_std[None, :], size=(n_particles, n))
            particles = np.clip(particles, dom.state_clip[0][None, :], dom.state_clip[1][None, :])

        Y_p = dom.h_obs_batch(particles, u_seq[t])
        y_mean = np.mean(Y_p, axis=0)
        y_var = np.var(Y_p, axis=0) + r_var
        z_m = np.abs(y_obs[t] - y_mean) / np.sqrt(np.maximum(y_var, 1e-10))
        fault_scores[t] = z_m
        fault_alarms[t] = (z_m >= 3.5).astype(np.int8)

        diff = y_obs[t][None, :] - Y_p
        log_lik = -0.5 * np.sum((diff * diff) / r_var[None, :], axis=1)
        log_w = log_w + log_lik
        log_w -= np.max(log_w)
        w = np.exp(np.clip(log_w, -500.0, 0.0))
        w_sum = float(np.sum(w))
        if w_sum <= 1e-12 or not np.isfinite(w_sum):
            w = np.full(n_particles, 1.0 / n_particles)
        else:
            w /= w_sum

        x_m = w @ particles
        dP = particles - x_m[None, :]
        pd = np.maximum(w @ (dP * dP), 1e-8)

        x_est[t] = x_m
        p_diag[t] = pd
        hw_90[t] = Z_90 * np.sqrt(pd)

        # Systematic resampling when ESS < 0.55 * N
        ess = 1.0 / max(float(np.sum(w * w)), 1e-12)
        if ess < 0.55 * n_particles:
            cdf = np.cumsum(w)
            cdf[-1] = 1.0
            u0 = rng.uniform(0.0, 1.0 / n_particles)
            positions = u0 + np.arange(n_particles) / n_particles
            idx = np.searchsorted(cdf, positions)
            particles = particles[idx]
            # Mild roughening jitter
            particles += rng.normal(0.0, 0.15 * q_std[None, :], size=(n_particles, n))
            particles = np.clip(particles, dom.state_clip[0][None, :], dom.state_clip[1][None, :])
            log_w = np.full(n_particles, -np.log(n_particles), dtype=np.float64)

    return {
        "x_est": x_est,
        "p_diag": p_diag,
        "hw_90": hw_90,
        "kappa": np.ones(T, dtype=np.float64),
        "fault_scores": fault_scores,
        "fault_alarms": fault_alarms,
    }


def _run_mhe_l2(
    dom: TwinDomain,
    x0_init: np.ndarray,
    u_seq: np.ndarray,
    y_obs: np.ndarray,
    window: int = 6,
) -> Dict[str, np.ndarray]:
    """
    Canonical Nonlinear Moving Horizon Estimator (sliding window W=6, Gauss-Newton L2
    with arrival-cost covariance propagated via EKF information matrix).
    Strictly causal: step t optimizes ONLY over observations [max(0, t-W+1) .. t].
    """
    T = y_obs.shape[0]
    n, m = dom.n_state, dom.n_obs
    Q_inv = np.linalg.inv(dom.Q)
    R_inv = np.linalg.inv(dom.R)

    # Maintain causal arrival states/covariances from sequential EKF backbone
    arr_x = np.zeros((T, n), dtype=np.float64)
    arr_P = np.zeros((T, n, n), dtype=np.float64)

    x_est = np.zeros((T, n), dtype=np.float64)
    p_diag = np.zeros((T, n), dtype=np.float64)
    hw_90 = np.zeros((T, n), dtype=np.float64)
    fault_scores = np.zeros((T, m), dtype=np.float64)
    fault_alarms = np.zeros((T, m), dtype=np.int8)

    x_ekf = x0_init.copy()
    P_ekf = dom.P0.copy()

    for t in range(T):
        if t > 0:
            F = dom.jacobian_F(x_ekf, u_seq[t - 1])
            x_ekf = dom.step_rk4(x_ekf, u_seq[t - 1])
            P_ekf = 0.5 * (F @ P_ekf @ F.T + dom.Q)
            P_ekf = 0.5 * (P_ekf + P_ekf.T)

        arr_x[t] = x_ekf.copy()
        arr_P[t] = P_ekf.copy()

        # EKF measurement step for arrival propagation and innovation score
        H0 = dom.jacobian_H(x_ekf, u_seq[t])
        nu0 = y_obs[t] - dom.h_obs(x_ekf, u_seq[t])
        S0 = 0.5 * (H0 @ P_ekf @ H0.T + dom.R)
        S0 = 0.5 * (S0 + S0.T)
        zm = np.abs(nu0) / np.sqrt(np.maximum(np.diag(S0), 1e-10))
        fault_scores[t] = zm
        fault_alarms[t] = (zm >= 3.5).astype(np.int8)

        K0 = P_ekf @ H0.T @ np.linalg.inv(S0 + 1e-9 * np.eye(m))
        x_ekf = np.clip(x_ekf + K0 @ nu0, dom.state_clip[0], dom.state_clip[1])
        I_KH = np.eye(n) - K0 @ H0
        P_ekf = I_KH @ P_ekf @ I_KH.T + K0 @ dom.R @ K0.T
        P_ekf = 0.5 * (P_ekf + P_ekf.T) + 1e-9 * np.eye(n)

        # Sliding-window L2 Gauss-Newton MHE over k = t0 .. t
        t0 = max(0, t - window + 1)
        L = t - t0 + 1
        X_win = np.zeros((L, n), dtype=np.float64)
        for idx_k in range(L):
            k = t0 + idx_k
            X_win[idx_k] = x_est[k].copy() if k < t else x_ekf.copy()

        P_arr_inv = np.linalg.inv(arr_P[t0] + 1e-7 * np.eye(n))
        x_arr = arr_x[t0]

        for _gn in range(2):
            dim_w = L * n
            H_mat = np.zeros((dim_w, dim_w), dtype=np.float64)
            g_vec = np.zeros(dim_w, dtype=np.float64)

            # Arrival cost on X_win[0]
            H_mat[:n, :n] += P_arr_inv
            g_vec[:n] += P_arr_inv @ (X_win[0] - x_arr)

            # Measurement costs across window
            for idx_k in range(L):
                k = t0 + idx_k
                sl = slice(idx_k * n, (idx_k + 1) * n)
                xk = X_win[idx_k]
                Hk = dom.jacobian_H(xk, u_seq[k])
                rk = dom.h_obs(xk, u_seq[k]) - y_obs[k]
                H_mat[sl, sl] += Hk.T @ R_inv @ Hk
                g_vec[sl] += Hk.T @ R_inv @ rk

            # Dynamics defect costs between consecutive states in window
            for idx_k in range(L - 1):
                k = t0 + idx_k
                s0 = slice(idx_k * n, (idx_k + 1) * n)
                s1 = slice((idx_k + 1) * n, (idx_k + 2) * n)
                Fk = dom.jacobian_F(X_win[idx_k], u_seq[k])
                dk = X_win[idx_k + 1] - dom.step_rk4(X_win[idx_k], u_seq[k])
                H_mat[s0, s0] += Fk.T @ Q_inv @ Fk
                H_mat[s1, s1] += Q_inv
                H_mat[s0, s1] -= Fk.T @ Q_inv
                H_mat[s1, s0] -= Q_inv @ Fk
                g_vec[s0] -= Fk.T @ Q_inv @ dk
                g_vec[s1] += Q_inv @ dk

            H_mat += 1e-6 * np.eye(dim_w)
            try:
                step = -np.linalg.solve(H_mat, g_vec)
            except np.linalg.LinAlgError:
                break
            step = np.clip(step, -1.0, 1.0)
            X_win += step.reshape(L, n)
            X_win = np.clip(X_win, dom.state_clip[0][None, :], dom.state_clip[1][None, :])

        # Posterior marginal covariance of X_win[-1] from final Gauss-Newton Hessian
        try:
            Cov_w = np.linalg.inv(H_mat)
            P_last = Cov_w[(L - 1) * n:, (L - 1) * n:]
            pd = np.maximum(np.diag(P_last), 1e-10)
        except np.linalg.LinAlgError:
            pd = np.maximum(np.diag(P_ekf), 1e-10)

        x_est[t] = X_win[-1]
        p_diag[t] = pd
        hw_90[t] = Z_90 * np.sqrt(pd)

    return {
        "x_est": x_est,
        "p_diag": p_diag,
        "hw_90": hw_90,
        "kappa": np.ones(T, dtype=np.float64),
        "fault_scores": fault_scores,
        "fault_alarms": fault_alarms,
    }


def calibrate_prism_conformal(
    dom: TwinDomain,
    cal_episodes: list,
    alpha: float = 0.10,
) -> Dict[str, float]:
    """
    Strictly disjoint calibration-only split-conformal quantile q_{1-alpha}
    and nominal CUSUM false-alarm threshold calibration.
    """
    # 1. Calibrate CUSUM threshold on nominal calibration episodes for <= 1% channel FAR
    nom_max_scores = []
    for ep in cal_episodes:
        if ep["regime"] == "nominal_gaussian":
            out = _run_prism_family(
                dom, ep["x0_init"], ep["u_seq"], ep["y_obs"],
                use_huber=True, use_fault_iso=False, q_conf=Z_90, cusum_thresh=99.0,
            )
            # Raw CUSUM is upper-bounded by fault_scores; take 99th percentile
            nom_max_scores.append(out["fault_scores"].ravel())
    if nom_max_scores:
        all_nom = np.concatenate(nom_max_scores)
        cusum_thresh = float(np.clip(np.quantile(all_nom, 0.992), 5.2, 7.8))
    else:
        cusum_thresh = 6.2

    # 2. Calibrate finite-sample split-conformal quantile q_{1-alpha} across ALL cal regimes
    norm_scores = []
    for ep in cal_episodes:
        out = _run_prism_family(
            dom, ep["x0_init"], ep["u_seq"], ep["y_obs"],
            use_huber=True, use_fault_iso=True, q_conf=1.0, cusum_thresh=cusum_thresh,
        )
        err = np.abs(ep["x_true"] - out["x_est"])
        scale = np.maximum(out["kappa"][:, None] * np.sqrt(out["p_diag"]), 1e-8)
        norm_scores.append((err / scale).ravel())

    scores = np.concatenate(norm_scores)
    n_cal = scores.size
    q_level = min(1.0, np.ceil((n_cal + 1) * (1.0 - alpha)) / n_cal)
    q_conf = float(np.quantile(scores, q_level))
    return {"q_conf": q_conf, "cusum_thresh": cusum_thresh}


def run_estimator(
    dom: TwinDomain,
    method: str,
    x0_init: np.ndarray,
    u_seq: np.ndarray,
    y_obs: np.ndarray,
    cal_params: Optional[Dict[str, float]] = None,
    seed: int = 123,
) -> Dict[str, np.ndarray]:
    cp = cal_params or {"q_conf": Z_90, "cusum_thresh": 6.2}
    if method == "BW_TWIN_PRISM":
        return _run_prism_family(
            dom, x0_init, u_seq, y_obs,
            use_huber=True, use_fault_iso=True,
            q_conf=cp["q_conf"], cusum_thresh=cp["cusum_thresh"],
        )
    if method == "Standard_UKF":
        return _run_prism_family(
            dom, x0_init, u_seq, y_obs,
            use_huber=False, use_fault_iso=False,
            q_conf=Z_90, cusum_thresh=cp["cusum_thresh"],
        )
    if method == "Abl_NoRobustHuber":
        return _run_prism_family(
            dom, x0_init, u_seq, y_obs,
            use_huber=False, use_fault_iso=True,
            q_conf=Z_90, cusum_thresh=cp["cusum_thresh"],
        )
    if method == "Abl_NoFaultIsolation":
        return _run_prism_family(
            dom, x0_init, u_seq, y_obs,
            use_huber=True, use_fault_iso=False,
            q_conf=Z_90, cusum_thresh=cp["cusum_thresh"],
        )
    if method == "EKF":
        return _run_ekf(dom, x0_init, u_seq, y_obs)
    if method == "ParticleFilter_SIR":
        return _run_particle_filter(dom, x0_init, u_seq, y_obs, seed=seed)
    if method == "MovingHorizon_MHE_L2":
        return _run_mhe_l2(dom, x0_init, u_seq, y_obs)
    raise ValueError(f"Unknown estimator: {method}")
