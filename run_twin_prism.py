"""
Full 2,520-Run Parallel Benchmark Runner for BW-TWIN-PRISM:
  6 Nonlinear Digital-Twin Domains x 3 Disturbance Regimes x 20 Unseen Episodes
  = 360 Episodes/Estimator x 7 Estimators = 2,520 Verified Closed-Loop Filtering Runs
  + 90 Strictly Disjoint Calibration Episodes.

Persists:
  - results/twin_prism_summary.json
  - results/twin_prism_runs.json
  - results/twin_prism_replay.npz (per-episode RMSE/Cov/Width + representative waveforms)

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import os
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Dict, List, Tuple

import numpy as np
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score

from bw_twin_prism import ESTIMATOR_NAMES, calibrate_prism_conformal, run_estimator
from twin_domains import (
    DATA_DIR,
    DOMAIN_NAMES,
    N_CAL_PER_CELL,
    N_TEST_PER_CELL,
    REGIME_NAMES,
    RES_DIR,
    T_STEPS,
    build_domains,
    generate_and_pin_datasets,
)


def _eval_domain_worker(dname: str) -> Dict[str, object]:
    doms = build_domains()
    dom = doms[dname]
    cal_z = np.load(os.path.join(DATA_DIR, "twin_cal_90_episodes.npz"))
    test_z = np.load(os.path.join(DATA_DIR, "twin_360_episodes.npz"))

    # 1. Strictly disjoint calibration split (15 episodes for this domain)
    cal_eps = []
    for r in REGIME_NAMES:
        for ei in range(N_CAL_PER_CELL):
            pfx = f"{dname}__{r}__ep{ei:02d}"
            cal_eps.append({
                "regime": r,
                "x0_init": cal_z[f"{pfx}__x0_init"],
                "u_seq": cal_z[f"{pfx}__u_seq"],
                "x_true": cal_z[f"{pfx}__x_true"],
                "y_obs": cal_z[f"{pfx}__y_obs"],
            })
    cal_params = calibrate_prism_conformal(dom, cal_eps, alpha=0.10)

    # 2. Evaluate all 60 unseen test episodes x 7 estimators = 420 runs
    runs: List[Dict[str, object]] = []
    fault_labels_abrupt: List[np.ndarray] = []
    fault_scores_abrupt: Dict[str, List[np.ndarray]] = {m: [] for m in ESTIMATOR_NAMES}
    rep_wave: Dict[str, np.ndarray] = {}

    for ri, rname in enumerate(REGIME_NAMES):
        for ei in range(N_TEST_PER_CELL):
            pfx = f"{dname}__{rname}__ep{ei:02d}"
            x0 = test_z[f"{pfx}__x0_init"]
            u_seq = test_z[f"{pfx}__u_seq"]
            x_true = test_z[f"{pfx}__x_true"]
            y_obs = test_z[f"{pfx}__y_obs"]
            f_mask = test_z[f"{pfx}__fault_mask"]
            t_fault = int(test_z[f"{pfx}__t_fault"])
            j_fault = int(test_z[f"{pfx}__j_fault"])
            is_stuck = int(test_z[f"{pfx}__is_stuck"])

            if rname == "abrupt_sensor_fault":
                fault_labels_abrupt.append(f_mask.ravel())

            for mi, mname in enumerate(ESTIMATOR_NAMES):
                t0 = time.perf_counter()
                ep_seed = 50000 + ri * 1000 + ei * 31 + mi * 7
                out = run_estimator(dom, mname, x0, u_seq, y_obs, cal_params=cal_params, seed=ep_seed)
                wall = float(time.perf_counter() - t0)

                err_norm = (out["x_est"] - x_true) / dom.state_scale[None, :]
                rmse = float(np.sqrt(np.mean(err_norm ** 2)))
                cov90 = float(np.mean(np.abs(out["x_est"] - x_true) <= out["hw_90"]))
                width90 = float(np.mean(2.0 * out["hw_90"] / dom.state_scale[None, :]))

                # Fault detection metrics
                nom_far = float(np.mean(out["fault_alarms"])) if rname == "nominal_gaussian" else -1.0
                det_delay = -1.0
                detected = -1
                if rname == "abrupt_sensor_fault":
                    fault_scores_abrupt[mname].append(out["fault_scores"].ravel())
                    al = out["fault_alarms"][t_fault:, j_fault]
                    hit = np.where(al > 0)[0]
                    if hit.size > 0:
                        det_delay = float(hit[0])
                        detected = 1
                    else:
                        det_delay = float(T_STEPS - t_fault)
                        detected = 0

                runs.append({
                    "domain": dname,
                    "regime": rname,
                    "ep_idx": ei,
                    "method": mname,
                    "norm_rmse": round(rmse, 6),
                    "cov90": round(cov90, 6),
                    "width90": round(width90, 6),
                    "nom_far": round(nom_far, 6) if nom_far >= 0 else None,
                    "det_delay": round(det_delay, 3) if det_delay >= 0 else None,
                    "detected": detected if detected >= 0 else None,
                    "t_fault": t_fault,
                    "j_fault": j_fault,
                    "is_stuck": is_stuck,
                    "wall_sec": round(wall, 5),
                })

                # Save representative abrupt_sensor_fault episode 0 waveform for dashboard
                if rname == "abrupt_sensor_fault" and ei == 0 and mname in ("BW_TWIN_PRISM", "Standard_UKF", "EKF"):
                    if f"{dname}__x_true" not in rep_wave:
                        rep_wave[f"{dname}__x_true"] = x_true
                        rep_wave[f"{dname}__t_fault"] = np.array(t_fault, dtype=np.int32)
                        rep_wave[f"{dname}__j_fault"] = np.array(j_fault, dtype=np.int32)
                    rep_wave[f"{dname}__{mname}__x_est"] = out["x_est"]
                    rep_wave[f"{dname}__{mname}__hw_90"] = out["hw_90"]
                    rep_wave[f"{dname}__{mname}__fscore"] = out["fault_scores"]

    y_f_all = np.concatenate(fault_labels_abrupt)
    dom_fault_auc = {
        m: float(roc_auc_score(y_f_all, np.concatenate(fault_scores_abrupt[m])))
        for m in ESTIMATOR_NAMES
    }
    return {
        "domain": dname,
        "cal_params": cal_params,
        "runs": runs,
        "dom_fault_auc": dom_fault_auc,
        "y_f_all": y_f_all,
        "f_scores_concat": {m: np.concatenate(fault_scores_abrupt[m]) for m in ESTIMATOR_NAMES},
        "rep_wave": rep_wave,
    }


def main() -> None:
    os.makedirs(RES_DIR, exist_ok=True)
    t_start = time.perf_counter()
    generate_and_pin_datasets(force=False)

    with ProcessPoolExecutor(max_workers=min(6, len(DOMAIN_NAMES))) as ex:
        results = list(ex.map(_eval_domain_worker, DOMAIN_NAMES))

    total_wall = float(time.perf_counter() - t_start)

    all_runs: List[Dict[str, object]] = []
    cal_params_all: Dict[str, Dict[str, float]] = {}
    replay_arrays: Dict[str, np.ndarray] = {}
    y_f_global = []
    f_scores_global: Dict[str, List[np.ndarray]] = {m: [] for m in ESTIMATOR_NAMES}

    for res in results:
        d = res["domain"]
        cal_params_all[d] = res["cal_params"]
        all_runs.extend(res["runs"])
        y_f_global.append(res["y_f_all"])
        for m in ESTIMATOR_NAMES:
            f_scores_global[m].append(res["f_scores_concat"][m])
        for k, v in res["rep_wave"].items():
            replay_arrays[k] = v

    y_f_glob_vec = np.concatenate(y_f_global)

    # Aggregate metrics per domain, per regime, and global macro
    by_domain: Dict[str, Dict[str, Dict[str, float]]] = {}
    by_regime: Dict[str, Dict[str, Dict[str, float]]] = {r: {} for r in REGIME_NAMES}
    macro_6domain: Dict[str, Dict[str, float]] = {}

    for d in DOMAIN_NAMES:
        by_domain[d] = {}
        d_res = [r for r in results if r["domain"] == d][0]
        for m in ESTIMATOR_NAMES:
            sub = [r for r in all_runs if r["domain"] == d and r["method"] == m]
            # Order deterministically by (regime_idx, ep_idx)
            sub.sort(key=lambda r: (REGIME_NAMES.index(r["regime"]), r["ep_idx"]))
            rmses = np.array([r["norm_rmse"] for r in sub], dtype=np.float64)
            covs = np.array([r["cov90"] for r in sub], dtype=np.float64)
            wids = np.array([r["width90"] for r in sub], dtype=np.float64)
            replay_arrays[f"{d}__{m}__rmse60"] = rmses
            replay_arrays[f"{d}__{m}__cov60"] = covs
            replay_arrays[f"{d}__{m}__wid60"] = wids

            sub_flt = [r for r in sub if r["regime"] == "abrupt_sensor_fault"]
            sub_gli = [r for r in sub if r["regime"] == "impulsive_glitches"]
            sub_nom = [r for r in sub if r["regime"] == "nominal_gaussian"]
            out_flt_rmses = np.array([r["norm_rmse"] for r in sub_gli + sub_flt], dtype=np.float64)

            by_domain[d][m] = {
                "mean_norm_rmse": round(float(np.mean(rmses)), 5),
                "median_norm_rmse": round(float(np.median(rmses)), 5),
                "p95_outlier_fault_rmse": round(float(np.percentile(out_flt_rmses, 95)), 5),
                "nom_rmse": round(float(np.mean([r["norm_rmse"] for r in sub_nom])), 5),
                "glitch_rmse": round(float(np.mean([r["norm_rmse"] for r in sub_gli])), 5),
                "fault_rmse": round(float(np.mean([r["norm_rmse"] for r in sub_flt])), 5),
                "cov90_pct": round(100.0 * float(np.mean(covs)), 2),
                "mean_width90": round(float(np.mean(wids)), 5),
                "fault_auroc": round(float(d_res["dom_fault_auc"][m]), 5),
                "mean_det_delay": round(float(np.mean([r["det_delay"] for r in sub_flt])), 3),
                "nom_far_pct": round(100.0 * float(np.mean([r["nom_far"] for r in sub_nom])), 3),
            }

    for rname in REGIME_NAMES:
        for m in ESTIMATOR_NAMES:
            sub = [r for r in all_runs if r["regime"] == rname and r["method"] == m]
            rmses = np.array([r["norm_rmse"] for r in sub], dtype=np.float64)
            covs = np.array([r["cov90"] for r in sub], dtype=np.float64)
            wids = np.array([r["width90"] for r in sub], dtype=np.float64)
            by_regime[rname][m] = {
                "mean_norm_rmse": round(float(np.mean(rmses)), 5),
                "p95_norm_rmse": round(float(np.percentile(rmses, 95)), 5),
                "cov90_pct": round(100.0 * float(np.mean(covs)), 2),
                "mean_width90": round(float(np.mean(wids)), 5),
            }

    for m in ESTIMATOR_NAMES:
        sub = [r for r in all_runs if r["method"] == m]
        rmses = np.array([r["norm_rmse"] for r in sub], dtype=np.float64)
        covs = np.array([r["cov90"] for r in sub], dtype=np.float64)
        wids = np.array([r["width90"] for r in sub], dtype=np.float64)
        walls = np.array([r["wall_sec"] for r in sub], dtype=np.float64)
        sub_of = [r for r in sub if r["regime"] in ("impulsive_glitches", "abrupt_sensor_fault")]
        of_rmses = np.array([r["norm_rmse"] for r in sub_of], dtype=np.float64)
        sub_flt = [r for r in sub if r["regime"] == "abrupt_sensor_fault"]
        sub_nom = [r for r in sub if r["regime"] == "nominal_gaussian"]
        g_auc = float(roc_auc_score(y_f_glob_vec, np.concatenate(f_scores_global[m])))

        macro_6domain[m] = {
            "macro_mean_norm_rmse": round(float(np.mean(rmses)), 5),
            "pooled_median_norm_rmse": round(float(np.median(rmses)), 5),
            "p95_outlier_fault_rmse": round(float(np.percentile(of_rmses, 95)), 5),
            "cov90_pct": round(100.0 * float(np.mean(covs)), 2),
            "mean_width90": round(float(np.mean(wids)), 5),
            "fault_auroc": round(g_auc, 5),
            "mean_det_delay": round(float(np.mean([r["det_delay"] for r in sub_flt])), 3),
            "fault_detect_rate_pct": round(100.0 * float(np.mean([r["detected"] for r in sub_flt])), 2),
            "nom_far_pct": round(100.0 * float(np.mean([r["nom_far"] for r in sub_nom])), 3),
            "mean_wall_sec": round(float(np.mean(walls)), 4),
        }

    # Paired 360-episode two-sided Wilcoxon tests (BW_TWIN_PRISM vs each rival)
    p_vec = np.concatenate([replay_arrays[f"{d}__BW_TWIN_PRISM__rmse60"] for d in DOMAIN_NAMES])
    wilcoxon_360: Dict[str, Dict[str, object]] = {}
    for rival in ESTIMATOR_NAMES:
        if rival == "BW_TWIN_PRISM":
            continue
        o_vec = np.concatenate([replay_arrays[f"{d}__{rival}__rmse60"] for d in DOMAIN_NAMES])
        diff = o_vec - p_vec  # > 0 means BW_TWIN_PRISM has lower RMSE (wins)
        w_cnt = int(np.sum(diff > 1e-9))
        l_cnt = int(np.sum(diff < -1e-9))
        t_cnt = int(diff.size - w_cnt - l_cnt)
        p_val = float(wilcoxon(p_vec, o_vec, zero_method="wilcox", alternative="two-sided").pvalue) if (w_cnt + l_cnt > 0) else 1.0
        wilcoxon_360[rival] = {
            "W": w_cnt,
            "T": t_cnt,
            "L": l_cnt,
            "mean_delta": round(float(np.mean(p_vec - o_vec)), 5),
            "ratio_rival_over_prism": round(float(np.mean(o_vec) / max(np.mean(p_vec), 1e-12)), 3),
            "p_two_sided": p_val,
        }

    summary = {
        "engine": "BW-TWIN-PRISM (Canonical 6-Domain Nonlinear Digital-Twin State Estimation & Fault Isolation Benchmark)",
        "domains": list(DOMAIN_NAMES),
        "regimes": list(REGIME_NAMES),
        "n_episodes_per_estimator": len(DOMAIN_NAMES) * len(REGIME_NAMES) * N_TEST_PER_CELL,
        "n_cal_episodes": len(DOMAIN_NAMES) * len(REGIME_NAMES) * N_CAL_PER_CELL,
        "n_total_runs": len(all_runs),
        "T_steps": T_STEPS,
        "total_wall_sec": round(total_wall, 2),
        "calibration_params": {
            d: {"q_conf": round(v["q_conf"], 5), "cusum_thresh": round(v["cusum_thresh"], 4)}
            for d, v in cal_params_all.items()
        },
        "macro_6domain": macro_6domain,
        "by_regime": by_regime,
        "by_domain": by_domain,
        "paired_wilcoxon_360_rmse": wilcoxon_360,
    }

    with open(os.path.join(RES_DIR, "twin_prism_summary.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(os.path.join(RES_DIR, "twin_prism_runs.json"), "w", encoding="utf-8") as f:
        json.dump(all_runs, f)
    np.savez_compressed(os.path.join(RES_DIR, "twin_prism_replay.npz"), **replay_arrays)

    print(f"Completed {len(all_runs)} runs in {total_wall:.2f}s!")
    print("\n=== MACRO 6-DOMAIN (360 EPISODES/ESTIMATOR) ===")
    for m, s in macro_6domain.items():
        print(
            f"{m:22s} | RMSE={s['macro_mean_norm_rmse']:.5f} | Med={s['pooled_median_norm_rmse']:.5f} "
            f"| P95_OF={s['p95_outlier_fault_rmse']:.5f} | Cov90={s['cov90_pct']:5.2f}% | W90={s['mean_width90']:.4f} "
            f"| AUC={s['fault_auroc']:.5f} | Del={s['mean_det_delay']:.2f} | NomFAR={s['nom_far_pct']:.2f}% | {s['mean_wall_sec']:.3f}s"
        )
    print("\n=== PAIRED 360-EPISODE WILCOXON (BW_TWIN_PRISM vs RIVALS) ===")
    for r, w in wilcoxon_360.items():
        print(f"vs {r:22s}: {w['W']}W-{w['T']}T-{w['L']}L | ratio={w['ratio_rival_over_prism']:.2f}x | p={w['p_two_sided']:.3e}")


if __name__ == "__main__":
    main()
