"""
Canonical 6-Domain Physics-Constrained Nonlinear Digital-Twin State Estimation
and Sensor-Fault Benchmark (BW-TWIN-PRISM).

Domains (6):
  1. CartPole_PartialObs       (n=4, m=3)
  2. LithiumIon_Battery_SOC_RC (n=3, m=3)
  3. Quadrotor_Attitude_IMU_Mag(n=6, m=6)
  4. Turbofan_GasPath_Health   (n=4, m=4)
  5. CSTR_Thermal_SensorFault  (n=3, m=3)
  6. PowerGrid_Sync_PLL        (n=4, m=4)

Disturbance Regimes (3):
  - nominal_gaussian    : Gaussian process + sensor noise
  - impulsive_glitches  : 8% per-step per-channel heavy-tailed 6-14 sigma glitches
  - abrupt_sensor_fault : abrupt persistent bias (7-12 sigma) or stuck/frozen channel at t >= t_f

Splits:
  - Test split        : 6 domains x 3 regimes x 20 unseen episodes = 360 episodes
  - Calibration split : 6 domains x 3 regimes x 5 strictly disjoint episodes = 90 episodes

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from typing import Callable, Dict, Tuple

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RES_DIR = os.path.join(ROOT, "results")

DOMAIN_NAMES: Tuple[str, ...] = (
    "CartPole_PartialObs",
    "LithiumIon_Battery_SOC_RC",
    "Quadrotor_Attitude_IMU_Mag",
    "Turbofan_GasPath_Health",
    "CSTR_Thermal_SensorFault",
    "PowerGrid_Sync_PLL",
)

REGIME_NAMES: Tuple[str, ...] = (
    "nominal_gaussian",
    "impulsive_glitches",
    "abrupt_sensor_fault",
)

T_STEPS = 100
N_TEST_PER_CELL = 20   # 6 * 3 * 20 = 360 test episodes
N_CAL_PER_CELL = 5     # 6 * 3 * 5  = 90 disjoint calibration episodes


@dataclass(frozen=True)
class TwinDomain:
    name: str
    n_state: int
    n_obs: int
    dt: float
    x0_mean: np.ndarray
    x0_std: np.ndarray
    state_scale: np.ndarray
    Q: np.ndarray
    R: np.ndarray
    P0: np.ndarray
    f_batch: Callable[[np.ndarray, np.ndarray], np.ndarray]
    h_batch: Callable[[np.ndarray, np.ndarray], np.ndarray]
    u_gen: Callable[[np.random.Generator, int], np.ndarray]
    state_clip: Tuple[np.ndarray, np.ndarray]

    def f_cont(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.f_batch(x[None, :], u)[0]

    def h_obs(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.h_batch(x[None, :], u)[0]

    def step_rk4_batch(self, X: np.ndarray, u: np.ndarray) -> np.ndarray:
        """Vectorized exact 4th-order Runge-Kutta over batch X of shape (K, n_state)."""
        dt = self.dt
        k1 = self.f_batch(X, u)
        k2 = self.f_batch(X + 0.5 * dt * k1, u)
        k3 = self.f_batch(X + 0.5 * dt * k2, u)
        k4 = self.f_batch(X + dt * k3, u)
        Xn = X + (dt / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
        return np.clip(Xn, self.state_clip[0][None, :], self.state_clip[1][None, :])

    def step_rk4(self, x: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.step_rk4_batch(x[None, :], u)[0]

    def h_obs_batch(self, X: np.ndarray, u: np.ndarray) -> np.ndarray:
        return self.h_batch(X, u)

    def jacobian_F(self, x: np.ndarray, u: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        n = self.n_state
        eye = np.eye(n, dtype=np.float64) * eps
        Xp = np.vstack([x[None, :] + eye, x[None, :] - eye])
        Yp = self.step_rk4_batch(Xp, u)
        return ((Yp[:n] - Yp[n:]) / (2.0 * eps)).T

    def jacobian_H(self, x: np.ndarray, u: np.ndarray, eps: float = 1e-6) -> np.ndarray:
        n = self.n_state
        eye = np.eye(n, dtype=np.float64) * eps
        Xp = np.vstack([x[None, :] + eye, x[None, :] - eye])
        Yp = self.h_obs_batch(Xp, u)
        return ((Yp[:n] - Yp[n:]) / (2.0 * eps)).T


# ---------------------------------------------------------------------------
# 1. CartPole_PartialObs (n=4, m=3)
# ---------------------------------------------------------------------------
def _cartpole_fb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    px, vx, th, om = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    mc, mp, L, g = 1.2, 0.35, 0.75, 9.81
    force = float(u[0]) - 0.9 * px - 0.7 * vx
    s, c = np.sin(th), np.cos(th)
    denom = mc + mp * (1.0 - c * c)
    ax = (force + mp * s * (L * om * om + g * c)) / denom
    ath = (-force * c - mp * L * om * om * s * c - (mc + mp) * g * s) / (L * denom) - 0.25 * om
    return np.column_stack([vx, ax, om, ath])


def _cartpole_hb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    px, th = X[:, 0], X[:, 2]
    return np.column_stack([px, th, px + 0.75 * np.sin(th)])


def _cartpole_u(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T, dtype=np.float64) * 0.04
    w1 = rng.uniform(1.5, 2.3)
    w2 = rng.uniform(3.0, 4.2)
    ph1, ph2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    a1, a2 = rng.uniform(4.5, 7.0), rng.uniform(2.5, 4.5)
    return (a1 * np.sin(w1 * t + ph1) + a2 * np.cos(w2 * t + ph2))[:, None]


# ---------------------------------------------------------------------------
# 2. LithiumIon_Battery_SOC_RC (n=3, m=3)
# ---------------------------------------------------------------------------
def _ocv_b(soc: np.ndarray) -> np.ndarray:
    s = np.clip(soc, 0.02, 0.99)
    return 3.15 + 0.95 * s - 0.25 * s * s + 0.18 * (s ** 3) - 0.08 * np.exp(-12.0 * s)


def _battery_fb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    soc, vrc, tc = X[:, 0], X[:, 1], X[:, 2]
    curr = float(u[0])
    q_cap = 360.0
    r1, c1 = 0.045, 280.0
    r0 = np.clip(0.055 * (1.0 + 0.012 * (25.0 - tc)), 0.025, 0.11)
    dsoc = np.full_like(soc, -curr / q_cap)
    dvrc = -vrc / (r1 * c1) + curr / c1
    dtc = (r0 * curr * curr + (vrc * vrc) / r1) * 0.085 - 0.018 * (tc - 25.0)
    return np.column_stack([dsoc, dvrc, dtc])


def _battery_hb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    soc, vrc, tc = X[:, 0], X[:, 1], X[:, 2]
    curr = float(u[0])
    r0 = np.clip(0.055 * (1.0 + 0.012 * (25.0 - tc)), 0.025, 0.11)
    voc = _ocv_b(soc)
    v_term = voc - vrc - r0 * curr
    t_surf = tc + 0.12 * (25.0 - tc)
    v_aux = 0.85 * voc - 0.55 * vrc + 0.014 * (tc - 25.0)
    return np.column_stack([v_term, t_surf, v_aux])


def _battery_u(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T, dtype=np.float64)
    u = np.zeros(T, dtype=np.float64)
    val = rng.uniform(0.8, 2.2)
    for k in range(T):
        if k % 12 == 0:
            val = rng.uniform(-2.4, 3.0)
        u[k] = val + 0.4 * np.sin(0.25 * t[k])
    return u[:, None]


# ---------------------------------------------------------------------------
# 3. Quadrotor_Attitude_IMU_Mag (n=6, m=6)
# ---------------------------------------------------------------------------
def _quad_fb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    phi, th, psi, p, q, r = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5]
    phi_c = np.clip(phi, -1.1, 1.1)
    th_c = np.clip(th, -1.1, 1.1)
    sp, cp = np.sin(phi_c), np.cos(phi_c)
    st, ct = np.sin(th_c), np.cos(th_c)
    ct_safe = np.maximum(ct, 0.25)
    tt = st / ct_safe

    dphi = p + sp * tt * q + cp * tt * r
    dth = cp * q - sp * r
    dpsi = (sp / ct_safe) * q + (cp / ct_safe) * r

    Jx, Jy, Jz = 0.022, 0.025, 0.042
    tx = float(u[0]) - 0.08 * phi_c - 0.035 * p
    ty = float(u[1]) - 0.08 * th_c - 0.035 * q
    tz = float(u[2]) - 0.05 * psi - 0.045 * r
    dp = (tx + (Jy - Jz) * q * r) / Jx
    dq = (ty + (Jz - Jx) * r * p) / Jy
    dr = (tz + (Jx - Jy) * p * q) / Jz
    return np.column_stack([dphi, dth, dpsi, dp, dq, dr])


def _quad_hb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    phi, th, psi, p, q, r = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5]
    ax = -np.sin(th)
    ay = np.cos(th) * np.sin(phi)
    mag_h = psi + 0.22 * np.sin(th) * np.cos(phi)
    return np.column_stack([ax, ay, mag_h, p, q, r])


def _quad_u(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T, dtype=np.float64) * 0.05
    u = np.zeros((T, 3), dtype=np.float64)
    for k in range(3):
        w = rng.uniform(1.2, 2.8)
        ph = rng.uniform(0.0, 2.0 * np.pi)
        amp = rng.uniform(0.035, 0.065) if k < 2 else rng.uniform(0.04, 0.07)
        u[:, k] = amp * np.sin(w * t + ph) + 0.5 * amp * np.cos(1.7 * w * t)
    return u


# ---------------------------------------------------------------------------
# 4. Turbofan_GasPath_Health (n=4, m=4)
# ---------------------------------------------------------------------------
def _turbofan_fb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    n1, n2, t4, h = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    thr = float(u[0])
    dn1 = (-1.15 * n1 + 0.72 * n2 + 0.62 * thr - 0.28 * h * n1) / 1.4
    dn2 = (-1.30 * n2 + 0.42 * n1 * n1 + 0.95 * thr - 0.32 * h * n2) / 1.1
    dt4 = (-1.45 * t4 + 0.85 * thr + 0.38 * n2 * n2 + 0.72 * h * (1.0 + 0.45 * n2)) / 0.95
    dh = np.full_like(h, 0.0022 * (1.0 + 0.4 * thr * thr))
    return np.column_stack([dn1, dn2, dt4, dh])


def _turbofan_hb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    n1, n2, t4, h = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    p3 = 0.68 * n1 * n2 + 0.48 * t4 - 0.55 * h
    return np.column_stack([n1, n2, t4, p3])


def _turbofan_u(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T, dtype=np.float64) * 0.5
    w1 = rng.uniform(0.14, 0.24)
    ph = rng.uniform(0.0, 2.0 * np.pi)
    base = rng.uniform(0.75, 0.95)
    u = base + 0.28 * np.sin(w1 * t + ph) + 0.14 * np.cos(0.42 * t)
    return np.clip(u, 0.35, 1.35)[:, None]


# ---------------------------------------------------------------------------
# 5. CSTR_Thermal_SensorFault (n=3, m=3)
# ---------------------------------------------------------------------------
def _cstr_fb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    ca, tr, tj = X[:, 0], X[:, 1], X[:, 2]
    uc = float(u[0])
    tr_s = np.clip(tr, -1.5, 2.5)
    arrh = 0.55 * np.exp(1.65 * tr_s / (1.0 + 0.35 * np.abs(tr_s)))
    rate = arrh * np.maximum(ca, 0.02)
    dca = (1.0 - ca) - rate
    dtr = -tr + 1.35 * rate - 1.15 * (tr - tj)
    dtj = 1.25 * (uc - tj) + 0.95 * (tr - tj)
    return np.column_stack([dca, dtr, dtj])


def _cstr_hb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    ca, tr, tj = X[:, 0], X[:, 1], X[:, 2]
    tr_s = np.clip(tr, -1.5, 2.5)
    arrh = 0.55 * np.exp(1.65 * tr_s / (1.0 + 0.35 * np.abs(tr_s)))
    q_cal = 0.85 * ca * arrh + 0.55 * (tr - tj)
    return np.column_stack([tr, tj, q_cal])


def _cstr_u(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T, dtype=np.float64) * 0.08
    w = rng.uniform(0.8, 1.5)
    ph = rng.uniform(0.0, 2.0 * np.pi)
    return (-0.15 + 0.55 * np.sin(w * t + ph) + 0.25 * np.cos(1.9 * w * t))[:, None]


# ---------------------------------------------------------------------------
# 6. PowerGrid_Sync_PLL (n=4, m=4)
# ---------------------------------------------------------------------------
def _grid_fb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    delta, om, eq, pm = X[:, 0], X[:, 1], X[:, 2], X[:, 3]
    pload = float(u[0])
    pe = 1.35 * eq * np.sin(delta)
    ddelta = om
    dom = (pm - pe - 0.55 * om - pload) / 0.85
    deq = (1.15 - eq - 0.25 * (1.0 - np.cos(delta)) - 0.35 * (eq - 1.05)) / 0.75
    dpm = (0.65 - pm - 0.65 * om) / 0.90
    return np.column_stack([ddelta, dom, deq, dpm])


def _grid_hb(X: np.ndarray, u: np.ndarray) -> np.ndarray:
    delta, om, eq = X[:, 0], X[:, 1], X[:, 2]
    pe = 1.35 * eq * np.sin(delta)
    vbus = 0.72 * eq + 0.28 * np.cos(delta)
    return np.column_stack([delta, om, pe, vbus])


def _grid_u(rng: np.random.Generator, T: int) -> np.ndarray:
    t = np.arange(T, dtype=np.float64) * 0.06
    w = rng.uniform(1.1, 2.0)
    ph = rng.uniform(0.0, 2.0 * np.pi)
    u = 0.22 * np.sin(w * t + ph) + 0.16 * np.where(t > 2.2, 1.0, 0.0) - 0.14 * np.where(t > 4.0, 1.0, 0.0)
    return u[:, None]


def build_domains() -> Dict[str, TwinDomain]:
    return {
        "CartPole_PartialObs": TwinDomain(
            name="CartPole_PartialObs",
            n_state=4, n_obs=3, dt=0.04,
            x0_mean=np.array([0.0, 0.0, 0.25, 0.0]),
            x0_std=np.array([0.15, 0.20, 0.20, 0.25]),
            state_scale=np.array([0.60, 1.20, 0.55, 1.40]),
            Q=np.diag([0.008, 0.030, 0.008, 0.035]) ** 2,
            R=np.diag([0.035, 0.035, 0.045]) ** 2,
            P0=np.diag([0.15, 0.22, 0.20, 0.28]) ** 2,
            f_batch=_cartpole_fb, h_batch=_cartpole_hb, u_gen=_cartpole_u,
            state_clip=(np.array([-5.0, -8.0, -3.0, -10.0]), np.array([5.0, 8.0, 3.0, 10.0])),
        ),
        "LithiumIon_Battery_SOC_RC": TwinDomain(
            name="LithiumIon_Battery_SOC_RC",
            n_state=3, n_obs=3, dt=2.0,
            x0_mean=np.array([0.65, 0.02, 27.0]),
            x0_std=np.array([0.08, 0.015, 1.5]),
            state_scale=np.array([0.15, 0.06, 3.0]),
            Q=np.diag([0.003, 0.0025, 0.08]) ** 2,
            R=np.diag([0.015, 0.18, 0.016]) ** 2,
            P0=np.diag([0.08, 0.02, 1.6]) ** 2,
            f_batch=_battery_fb, h_batch=_battery_hb, u_gen=_battery_u,
            state_clip=(np.array([0.02, -0.5, 10.0]), np.array([0.99, 0.5, 65.0])),
        ),
        "Quadrotor_Attitude_IMU_Mag": TwinDomain(
            name="Quadrotor_Attitude_IMU_Mag",
            n_state=6, n_obs=6, dt=0.05,
            x0_mean=np.array([0.05, -0.05, 0.10, 0.0, 0.0, 0.0]),
            x0_std=np.array([0.12, 0.12, 0.15, 0.18, 0.18, 0.18]),
            state_scale=np.array([0.35, 0.35, 0.45, 0.85, 0.85, 0.85]),
            Q=np.diag([0.008, 0.008, 0.010, 0.025, 0.025, 0.025]) ** 2,
            R=np.diag([0.030, 0.030, 0.035, 0.040, 0.040, 0.040]) ** 2,
            P0=np.diag([0.14, 0.14, 0.18, 0.22, 0.22, 0.22]) ** 2,
            f_batch=_quad_fb, h_batch=_quad_hb, u_gen=_quad_u,
            state_clip=(np.array([-1.2, -1.2, -4.0, -6.0, -6.0, -6.0]), np.array([1.2, 1.2, 4.0, 6.0, 6.0, 6.0])),
        ),
        "Turbofan_GasPath_Health": TwinDomain(
            name="Turbofan_GasPath_Health",
            n_state=4, n_obs=4, dt=0.5,
            x0_mean=np.array([0.85, 0.90, 0.80, 0.12]),
            x0_std=np.array([0.06, 0.06, 0.06, 0.04]),
            state_scale=np.array([0.22, 0.24, 0.25, 0.12]),
            Q=np.diag([0.006, 0.006, 0.008, 0.004]) ** 2,
            R=np.diag([0.020, 0.020, 0.024, 0.024]) ** 2,
            P0=np.diag([0.07, 0.07, 0.07, 0.05]) ** 2,
            f_batch=_turbofan_fb, h_batch=_turbofan_hb, u_gen=_turbofan_u,
            state_clip=(np.array([0.1, 0.1, 0.1, 0.0]), np.array([2.5, 2.5, 3.0, 1.2])),
        ),
        "CSTR_Thermal_SensorFault": TwinDomain(
            name="CSTR_Thermal_SensorFault",
            n_state=3, n_obs=3, dt=0.08,
            x0_mean=np.array([0.55, 0.25, 0.05]),
            x0_std=np.array([0.08, 0.10, 0.10]),
            state_scale=np.array([0.20, 0.35, 0.35]),
            Q=np.diag([0.006, 0.010, 0.010]) ** 2,
            R=np.diag([0.025, 0.025, 0.030]) ** 2,
            P0=np.diag([0.10, 0.12, 0.12]) ** 2,
            f_batch=_cstr_fb, h_batch=_cstr_hb, u_gen=_cstr_u,
            state_clip=(np.array([0.01, -2.0, -2.5]), np.array([1.5, 3.0, 2.5])),
        ),
        "PowerGrid_Sync_PLL": TwinDomain(
            name="PowerGrid_Sync_PLL",
            n_state=4, n_obs=4, dt=0.06,
            x0_mean=np.array([0.48, 0.0, 1.05, 0.65]),
            x0_std=np.array([0.09, 0.12, 0.06, 0.08]),
            state_scale=np.array([0.28, 0.35, 0.16, 0.22]),
            Q=np.diag([0.006, 0.012, 0.005, 0.008]) ** 2,
            R=np.diag([0.022, 0.028, 0.030, 0.018]) ** 2,
            P0=np.diag([0.10, 0.14, 0.07, 0.09]) ** 2,
            f_batch=_grid_fb, h_batch=_grid_hb, u_gen=_grid_u,
            state_clip=(np.array([-1.5, -4.0, 0.3, -0.5]), np.array([2.2, 4.0, 2.0, 2.0])),
        ),
    }


def simulate_episode(
    dom: TwinDomain,
    regime: str,
    seed: int,
    T: int = T_STEPS,
) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n, m = dom.n_state, dom.n_obs
    q_std = np.sqrt(np.diag(dom.Q))
    r_std = np.sqrt(np.diag(dom.R))

    u_seq = dom.u_gen(rng, T)
    x_true = np.zeros((T, n), dtype=np.float64)
    y_obs = np.zeros((T, m), dtype=np.float64)
    fault_mask = np.zeros((T, m), dtype=np.int8)

    x_cur = dom.x0_mean + rng.normal(0.0, dom.x0_std)
    x_cur = np.clip(x_cur, dom.state_clip[0], dom.state_clip[1])
    x0_init = dom.x0_mean + rng.normal(0.0, 0.55 * dom.x0_std)
    x0_init = np.clip(x0_init, dom.state_clip[0], dom.state_clip[1])

    t_fault = int(rng.integers(25, 65)) if regime == "abrupt_sensor_fault" else -1
    j_fault = int(rng.integers(0, m)) if regime == "abrupt_sensor_fault" else -1
    is_stuck = bool(rng.random() < 0.35) if regime == "abrupt_sensor_fault" else False
    bias_sign = 1.0 if rng.random() < 0.5 else -1.0
    bias_mag = float(rng.uniform(7.0, 12.0)) * r_std[j_fault] if j_fault >= 0 else 0.0
    stuck_val = 0.0

    for t in range(T):
        if t > 0:
            w = rng.normal(0.0, q_std)
            x_cur = dom.step_rk4(x_cur, u_seq[t - 1]) + w
            x_cur = np.clip(x_cur, dom.state_clip[0], dom.state_clip[1])
        x_true[t] = x_cur
        y_clean = dom.h_obs(x_cur, u_seq[t])
        y = y_clean + rng.normal(0.0, r_std)

        if regime == "impulsive_glitches":
            for j in range(m):
                if rng.random() < 0.08:
                    sgn = 1.0 if rng.random() < 0.5 else -1.0
                    y[j] += sgn * rng.uniform(6.0, 14.0) * r_std[j]
                    fault_mask[t, j] = 1
        elif regime == "abrupt_sensor_fault" and t >= t_fault:
            if is_stuck:
                if t == t_fault:
                    stuck_val = y_clean[j_fault] + bias_sign * float(rng.uniform(5.5, 9.0)) * r_std[j_fault]
                y[j_fault] = stuck_val + rng.normal(0.0, 0.05 * r_std[j_fault])
            else:
                y[j_fault] += bias_sign * bias_mag
            fault_mask[t, j_fault] = 1

        y_obs[t] = y

    return {
        "x0_init": x0_init,
        "u_seq": u_seq,
        "x_true": x_true,
        "y_obs": y_obs,
        "fault_mask": fault_mask,
        "t_fault": np.array(t_fault, dtype=np.int32),
        "j_fault": np.array(j_fault, dtype=np.int32),
        "is_stuck": np.array(int(is_stuck), dtype=np.int32),
    }


def generate_and_pin_datasets(force: bool = False) -> Dict[str, object]:
    os.makedirs(DATA_DIR, exist_ok=True)
    test_path = os.path.join(DATA_DIR, "twin_360_episodes.npz")
    cal_path = os.path.join(DATA_DIR, "twin_cal_90_episodes.npz")
    man_path = os.path.join(DATA_DIR, "manifest_twin_sha256.json")

    if (not force) and os.path.exists(test_path) and os.path.exists(cal_path) and os.path.exists(man_path):
        return json.load(open(man_path, "r", encoding="utf-8"))

    domains = build_domains()

    def _pack(n_per_cell: int, base_seed: int) -> Dict[str, np.ndarray]:
        arrays: Dict[str, np.ndarray] = {}
        for di, dname in enumerate(DOMAIN_NAMES):
            dom = domains[dname]
            for ri, rname in enumerate(REGIME_NAMES):
                for ei in range(n_per_cell):
                    ep_seed = base_seed + di * 10000 + ri * 1000 + ei * 17 + 13
                    ep = simulate_episode(dom, rname, ep_seed, T=T_STEPS)
                    pfx = f"{dname}__{rname}__ep{ei:02d}"
                    for k, v in ep.items():
                        arrays[f"{pfx}__{k}"] = v
        return arrays

    test_arrays = _pack(N_TEST_PER_CELL, base_seed=2026000)
    cal_arrays = _pack(N_CAL_PER_CELL, base_seed=9026000)
    np.savez_compressed(test_path, **test_arrays)
    np.savez_compressed(cal_path, **cal_arrays)

    manifest = {"files": {}}
    for rel, fp in [("data/twin_360_episodes.npz", test_path), ("data/twin_cal_90_episodes.npz", cal_path)]:
        raw = open(fp, "rb").read()
        manifest["files"][rel] = {
            "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
        }
    manifest["n_domains"] = len(DOMAIN_NAMES)
    manifest["n_regimes"] = len(REGIME_NAMES)
    manifest["n_test_episodes"] = len(DOMAIN_NAMES) * len(REGIME_NAMES) * N_TEST_PER_CELL
    manifest["n_cal_episodes"] = len(DOMAIN_NAMES) * len(REGIME_NAMES) * N_CAL_PER_CELL
    manifest["T_steps"] = T_STEPS
    with open(man_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)
    return manifest


if __name__ == "__main__":
    man = generate_and_pin_datasets(force=True)
    print(json.dumps(man, indent=2))
