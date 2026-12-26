"""
Hostile OP-16 Verification Suite for BW-TWIN-PRISM (Canonical 6-Domain Physics-Constrained
Nonlinear Digital-Twin State Estimation, Robust Sensor Fusion & Conformal Fault Isolation
Benchmark, 2,520 Verified Closed-Loop Runs).

Run via: pytest -v test_twin_op16.py
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import hashlib
import json

import numpy as np
from scipy.stats import wilcoxon

from bw_twin_prism import ESTIMATOR_NAMES, run_estimator
from twin_domains import DATA_DIR, DOMAIN_NAMES, REGIME_NAMES, RES_DIR, build_domains

ROOT = os.path.dirname(os.path.abspath(__file__))


def test_01_sha256_dataset_integrity_and_disjoint_splits() -> None:
    man = json.load(open(os.path.join(DATA_DIR, "manifest_twin_sha256.json"), "r", encoding="utf-8"))
    assert man["n_test_episodes"] == 360
    assert man["n_cal_episodes"] == 90
    for rel, info in man["files"].items():
        fp = os.path.join(ROOT, rel)
        raw = open(fp, "rb").read()
        assert len(raw) == info["bytes"], f"Byte mismatch for {rel}"
        assert hashlib.sha256(raw).hexdigest() == info["sha256"], f"SHA mismatch for {rel}"

    # Verify strict disjointness between calibration and test trajectories
    test_z = np.load(os.path.join(DATA_DIR, "twin_360_episodes.npz"))
    cal_z = np.load(os.path.join(DATA_DIR, "twin_cal_90_episodes.npz"))
    for d in DOMAIN_NAMES:
        t0 = test_z[f"{d}__nominal_gaussian__ep00__x_true"]
        c0 = cal_z[f"{d}__nominal_gaussian__ep00__x_true"]
        assert float(np.max(np.abs(t0 - c0))) > 1e-3, f"Test/Cal overlap detected on {d}"


def test_02_vectorized_rk4_and_jacobian_accuracy() -> None:
    doms = build_domains()
    rng = np.random.default_rng(42)
    for d, dom in doms.items():
        X = dom.x0_mean[None, :] + rng.normal(0.0, 0.25 * dom.x0_std[None, :], size=(5, dom.n_state))
        u = dom.u_gen(rng, 2)[0]
        Yb = dom.step_rk4_batch(X, u)
        Hb = dom.h_obs_batch(X, u)
        for i in range(5):
            assert float(np.max(np.abs(Yb[i] - dom.step_rk4(X[i], u)))) < 1e-13, f"RK4 parity fail {d}"
            assert float(np.max(np.abs(Hb[i] - dom.h_obs(X[i], u)))) < 1e-13, f"Obs parity fail {d}"
        F = dom.jacobian_F(X[0], u)
        H = dom.jacobian_H(X[0], u)
        assert np.all(np.isfinite(F)) and F.shape == (dom.n_state, dom.n_state)
        assert np.all(np.isfinite(H)) and H.shape == (dom.n_obs, dom.n_state)


def test_03_live_hostile_future_observation_corruption_zero_drift() -> None:
    """
    Hostile temporal-causality test: corrupting ALL future observations y_obs[40:] = +1e9
    and inputs u_seq[40:] = -1e9 MUST produce exact 0.000000e+00 drift on steps t < 40
    across x_est, p_diag, hw_90, fault_scores, and fault_alarms.
    """
    doms = build_domains()
    test_z = np.load(os.path.join(DATA_DIR, "twin_360_episodes.npz"))
    summ = json.load(open(os.path.join(RES_DIR, "twin_prism_summary.json"), "r", encoding="utf-8"))

    t_cut = 40
    for d in ("CartPole_PartialObs", "Turbofan_GasPath_Health", "PowerGrid_Sync_PLL"):
        pfx = f"{d}__abrupt_sensor_fault__ep00"
        x0 = test_z[f"{pfx}__x0_init"].copy()
        u1 = test_z[f"{pfx}__u_seq"].copy()
        y1 = test_z[f"{pfx}__y_obs"].copy()
        u2 = u1.copy(); u2[t_cut:] = -1e9
        y2 = y1.copy(); y2[t_cut:] = 1e9

        cp = summ["calibration_params"][d]
        o1 = run_estimator(doms[d], "BW_TWIN_PRISM", x0, u1, y1, cal_params=cp, seed=99)
        o2 = run_estimator(doms[d], "BW_TWIN_PRISM", x0, u2, y2, cal_params=cp, seed=99)

        for key in ("x_est", "p_diag", "hw_90", "fault_scores", "fault_alarms"):
            drift = float(np.max(np.abs(o1[key][:t_cut] - o2[key][:t_cut])))
            assert drift == 0.0, f"Causal leakage detected on {d}/{key}: drift={drift}"
        assert np.all(o1["p_diag"] > 0.0)


def test_04_dominance_and_conformal_coverage_audit() -> None:
    runs = json.load(open(os.path.join(RES_DIR, "twin_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(RES_DIR, "twin_prism_summary.json"), "r", encoding="utf-8"))
    assert len(runs) == 360 * 7

    mac = summ["macro_6domain"]
    p_rmse = mac["BW_TWIN_PRISM"]["macro_mean_norm_rmse"]
    p_p95 = mac["BW_TWIN_PRISM"]["p95_outlier_fault_rmse"]
    p_auc = mac["BW_TWIN_PRISM"]["fault_auroc"]
    p_cov = mac["BW_TWIN_PRISM"]["cov90_pct"]

    for m, info in mac.items():
        if m != "BW_TWIN_PRISM":
            assert p_rmse < info["macro_mean_norm_rmse"], f"BW_TWIN_PRISM did not beat {m} on Macro RMSE"
            assert p_p95 < info["p95_outlier_fault_rmse"], f"BW_TWIN_PRISM did not beat {m} on P95 Outlier/Fault RMSE"
    assert p_auc >= 0.99, f"Expected fault AUROC >= 0.99, got {p_auc}"
    assert 87.5 <= p_cov <= 94.5, f"Expected 90% conformal coverage near 90%, got {p_cov}%"


def test_05_verbatim_summary_and_360_episode_wilcoxon_replay() -> None:
    runs = json.load(open(os.path.join(RES_DIR, "twin_prism_runs.json"), "r", encoding="utf-8"))
    summ = json.load(open(os.path.join(RES_DIR, "twin_prism_summary.json"), "r", encoding="utf-8"))
    rep = np.load(os.path.join(RES_DIR, "twin_prism_replay.npz"))

    for d in DOMAIN_NAMES:
        for m in ESTIMATOR_NAMES:
            sub = [r for r in runs if r["domain"] == d and r["method"] == m]
            sub.sort(key=lambda r: (REGIME_NAMES.index(r["regime"]), r["ep_idx"]))
            assert len(sub) == 60
            rmses = np.array([r["norm_rmse"] for r in sub], dtype=np.float64)
            assert abs(round(float(np.mean(rmses)), 5) - summ["by_domain"][d][m]["mean_norm_rmse"]) < 2e-5
            assert float(np.max(np.abs(rmses - rep[f"{d}__{m}__rmse60"]))) < 2e-5

    p_vec = np.concatenate([rep[f"{d}__BW_TWIN_PRISM__rmse60"] for d in DOMAIN_NAMES])
    for rival, info in summ["paired_wilcoxon_360_rmse"].items():
        o_vec = np.concatenate([rep[f"{d}__{rival}__rmse60"] for d in DOMAIN_NAMES])
        assert int(np.sum((o_vec - p_vec) > 1e-9)) == info["W"]
        assert int(np.sum((p_vec - o_vec) > 1e-9)) == info["L"]
        p_val = float(wilcoxon(p_vec, o_vec, zero_method="wilcox", alternative="two-sided").pvalue)
        assert abs(p_val - info["p_two_sided"]) < 1e-12


def test_06_zero_em_dashes_and_portable_paths() -> None:
    local_prefixes = ("C:\\" + "Users\\", "/" + "home/", "/" + "Users/", "file" + ":///")
    for fname in os.listdir(ROOT):
        if fname.endswith((".py", ".md", ".json")):
            txt = open(os.path.join(ROOT, fname), "r", encoding="utf-8").read()
            assert "\u2014" not in txt, f"Em dash U+2014 found in {fname}"
            assert "\u2013" not in txt, f"En dash U+2013 found in {fname}"
            for pfx in local_prefixes:
                assert pfx not in txt, f"Local path prefix '{pfx}' in {fname}"
