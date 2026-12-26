"""
300-DPI 6-Panel Publication Dashboard for BW-TWIN-PRISM (Canonical 6-Domain
Nonlinear Digital-Twin State Estimation, Robust Sensor Fusion & Conformal
Fault Isolation Benchmark, 2,520 Verified Closed-Loop Runs).

Author: Theo Coleman, BespokeWorks AI Ltd
License: Apache-2.0
"""

from __future__ import annotations

import json
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
RES_DIR = os.path.join(ROOT, "results")


def main() -> None:
    s = json.load(open(os.path.join(RES_DIR, "twin_prism_summary.json"), "r", encoding="utf-8"))
    z = np.load(os.path.join(RES_DIR, "twin_prism_replay.npz"))

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
    })

    fig = plt.figure(figsize=(15.5, 9.2), dpi=300)
    gs = fig.add_gridspec(2, 3, hspace=0.40, wspace=0.33, left=0.095, right=0.975, top=0.895, bottom=0.08)

    fig.suptitle(
        "BW-TWIN-PRISM: SR-UKF, Huber-IRLS, Whitened GLR/CUSUM Fault Isolation & Conformal Tubes Across 6 Digital-Twin Domains",
        fontsize=11.6, fontweight="bold", color="#0F172A", y=0.962,
    )
    fig.text(
        0.5, 0.928,
        "6 Nonlinear Physics Domains x 3 Disturbance Regimes x 20 Unseen Episodes = 360 Episodes/Estimator (2,520 Runs + 90 Disjoint Cal)",
        ha="center", fontsize=8.9, color="#475569",
    )

    doms = s["domains"]
    dom_lbls = ["CartPole", "Battery", "Quadrotor", "Turbofan", "CSTR", "PowerGrid"]
    regimes = s["regimes"]
    reg_lbls = ["Nominal\nGaussian", "Impulsive\nGlitches", "Abrupt Sensor\nFault"]
    methods = list(s["macro_6domain"].keys())
    short = {
        "BW_TWIN_PRISM": "BW-TWIN-PRISM",
        "Abl_NoRobustHuber": "Abl: No Huber",
        "Abl_NoFaultIsolation": "Abl: No FaultIso",
        "ParticleFilter_SIR": "ParticleFilter (SIR)",
        "MovingHorizon_MHE_L2": "MHE (L2, W=6)",
        "Standard_UKF": "Standard UKF",
        "EKF": "EKF",
    }
    col_map = {
        "BW_TWIN_PRISM": "#059669",
        "Abl_NoRobustHuber": "#14B8A6",
        "Abl_NoFaultIsolation": "#0284C7",
        "ParticleFilter_SIR": "#7C3AED",
        "MovingHorizon_MHE_L2": "#D97706",
        "Standard_UKF": "#2563EB",
        "EKF": "#DC2626",
    }

    # Panel A: Disturbance Regime Breakdown (5 Core Estimators)
    ax1 = fig.add_subplot(gs[0, 0])
    m_sub = ["BW_TWIN_PRISM", "Abl_NoRobustHuber", "Abl_NoFaultIsolation", "MovingHorizon_MHE_L2", "Standard_UKF"]
    xr = np.arange(len(regimes))
    w = 0.155
    max_a = 0.0
    for idx, m in enumerate(m_sub):
        vals = [s["by_regime"][r][m]["mean_norm_rmse"] for r in regimes]
        max_a = max(max_a, max(vals))
        ax1.bar(xr + (idx - 2) * w, vals, width=w, label=short[m], color=col_map[m], alpha=0.92, edgecolor="white", linewidth=0.4)
    ax1.set_xticks(xr)
    ax1.set_xticklabels(reg_lbls, fontsize=8.0)
    ax1.set_ylim(0.0, max_a * 1.32)
    ax1.set_ylabel("Mean Normalized State RMSE (lower better)", fontsize=8.0, fontweight="bold")
    ax1.set_title("(A) Regime Breakdown: Nominal vs Glitches vs Fault", fontsize=9.3, fontweight="bold", color="#0F172A", pad=7)
    ax1.legend(fontsize=6.2, ncol=2, loc="upper left", frameon=True, framealpha=0.95)

    # Panel B: Per-Domain Mean Normalized RMSE Across 6 Physics Domains
    ax2 = fig.add_subplot(gs[0, 1])
    xd = np.arange(len(doms))
    max_b = 0.0
    for idx, m in enumerate(m_sub):
        vals = [s["by_domain"][d][m]["mean_norm_rmse"] for d in doms]
        max_b = max(max_b, max(vals))
        ax2.bar(xd + (idx - 2) * w, vals, width=w, label=short[m], color=col_map[m], alpha=0.92, edgecolor="white", linewidth=0.4)
    ax2.set_xticks(xd)
    ax2.set_xticklabels(dom_lbls, fontsize=7.8, rotation=18, ha="right")
    ax2.set_ylim(0.0, max_b * 1.32)
    ax2.set_ylabel("Mean Normalized State RMSE (lower better)", fontsize=8.0, fontweight="bold")
    ax2.set_title("(B) Per-Domain RMSE Across 6 Digital-Twin Systems", fontsize=9.3, fontweight="bold", color="#0F172A", pad=7)
    ax2.legend(fontsize=6.0, ncol=3, loc="upper center", frameon=True, framealpha=0.95)

    # Panel C: 6-Domain Macro Ranking (All 7 Estimators, ordered by Macro RMSE)
    ax3 = fig.add_subplot(gs[0, 2])
    m_ord = sorted(methods, key=lambda m: s["macro_6domain"][m]["macro_mean_norm_rmse"])
    yp = np.arange(len(m_ord))
    vals_c = [s["macro_6domain"][m]["macro_mean_norm_rmse"] for m in m_ord]
    bars = ax3.barh(yp, vals_c, color=[col_map[m] for m in m_ord], alpha=0.92, edgecolor="white")
    xmax_c = max(vals_c)
    for b, val, m in zip(bars, vals_c, m_ord):
        p95 = s["macro_6domain"][m]["p95_outlier_fault_rmse"]
        ax3.text(val + 0.025 * xmax_c, b.get_y() + b.get_height() / 2.0,
                 f"{val:.4f} (P95 {p95:.3f})", va="center", ha="left",
                 fontsize=6.9, fontweight="bold" if m == "BW_TWIN_PRISM" else "normal")
    ax3.set_yticks(yp)
    ax3.set_yticklabels([short[m] for m in m_ord], fontsize=7.8)
    ax3.invert_yaxis()
    ax3.set_xlim(0.0, xmax_c * 1.62)
    ax3.set_xlabel("Macro Mean Normalized RMSE (P95 Outlier/Fault)", fontsize=8.0, fontweight="bold")
    ax3.set_title("(C) 6-Domain Macro Ranking (All 7 Estimators)", fontsize=9.3, fontweight="bold", color="#0F172A", pad=7)

    # Panel D: Conformal 90% State Coverage vs Fault AUROC (All 7 Estimators)
    ax4 = fig.add_subplot(gs[1, 0])
    cov_vals = [s["macro_6domain"][m]["cov90_pct"] for m in m_ord]
    auc_vals = [100.0 * s["macro_6domain"][m]["fault_auroc"] for m in m_ord]
    y4 = np.arange(len(m_ord))
    h4 = 0.36
    ax4.barh(y4 - h4 / 2, cov_vals, height=h4, color="#059669", alpha=0.88, label="90% Tube Coverage (%)")
    ax4.barh(y4 + h4 / 2, auc_vals, height=h4, color="#2563EB", alpha=0.85, label="Fault Det. AUROC (%)")
    ax4.axvline(90.0, color="#0F172A", linestyle="--", linewidth=1.1, label="90% Target")
    ax4.set_yticks(y4)
    ax4.set_yticklabels([short[m] for m in m_ord], fontsize=7.6)
    ax4.set_ylim(7.7, -0.6)
    ax4.set_xlim(50.0, 106.0)
    ax4.set_xlabel("Percentage (%)", fontsize=8.0, fontweight="bold")
    ax4.set_title("(D) 90% Conformal Coverage & Fault AUROC", fontsize=9.3, fontweight="bold", color="#0F172A", pad=7)
    ax4.legend(fontsize=6.1, ncol=2, loc="lower left", frameon=True, framealpha=0.95)

    # Panel E: Live Abrupt Sensor-Fault Tracking Waveform (Turbofan Hidden Health State h_degrad)
    ax5 = fig.add_subplot(gs[1, 1])
    d5 = "Turbofan_GasPath_Health"
    t_ax = np.arange(z[f"{d5}__x_true"].shape[0])
    tf5 = int(z[f"{d5}__t_fault"])
    xt5 = z[f"{d5}__x_true"][:, 3]
    xp5 = z[f"{d5}__BW_TWIN_PRISM__x_est"][:, 3]
    hw5 = z[f"{d5}__BW_TWIN_PRISM__hw_90"][:, 3]
    xu5 = z[f"{d5}__Standard_UKF__x_est"][:, 3]
    ax5.fill_between(t_ax, xp5 - hw5, xp5 + hw5, color="#059669", alpha=0.20, label="PRISM 90% Tube")
    ax5.plot(t_ax, xt5, color="#0F172A", linewidth=1.9, label="True Health h(t)")
    ax5.plot(t_ax, xp5, color="#059669", linewidth=1.8, linestyle="-", label="BW-TWIN-PRISM")
    ax5.plot(t_ax, xu5, color="#DC2626", linewidth=1.4, linestyle="--", label="Standard UKF")
    ax5.axvline(tf5, color="#D97706", linestyle=":", linewidth=1.5, label=f"Sensor Fault t={tf5}")
    ax5.set_xlabel("Time Step t", fontsize=8.0, fontweight="bold")
    ax5.set_ylabel("Hidden Health State h_degrad", fontsize=8.0, fontweight="bold")
    ax5.set_title("(E) Turbofan Hidden Health Under Abrupt Fault", fontsize=9.3, fontweight="bold", color="#0F172A", pad=7)
    ax5.legend(fontsize=6.2, loc="upper left", frameon=True, framealpha=0.95)

    # Panel F: Live Abrupt Sensor-Fault Tracking Waveform (PowerGrid Rotor Angle delta)
    ax6 = fig.add_subplot(gs[1, 2])
    d6 = "PowerGrid_Sync_PLL"
    tf6 = int(z[f"{d6}__t_fault"])
    xt6 = z[f"{d6}__x_true"][:, 0]
    xp6 = z[f"{d6}__BW_TWIN_PRISM__x_est"][:, 0]
    hw6 = z[f"{d6}__BW_TWIN_PRISM__hw_90"][:, 0]
    xu6 = z[f"{d6}__Standard_UKF__x_est"][:, 0]
    ax6.fill_between(t_ax, xp6 - hw6, xp6 + hw6, color="#059669", alpha=0.20, label="PRISM 90% Tube")
    ax6.plot(t_ax, xt6, color="#0F172A", linewidth=1.9, label="True Rotor Angle")
    ax6.plot(t_ax, xp6, color="#059669", linewidth=1.8, linestyle="-", label="BW-TWIN-PRISM")
    ax6.plot(t_ax, xu6, color="#DC2626", linewidth=1.4, linestyle="--", label="Standard UKF")
    ax6.axvline(tf6, color="#D97706", linestyle=":", linewidth=1.5, label=f"PMU Fault t={tf6}")
    ax6.set_xlabel("Time Step t", fontsize=8.0, fontweight="bold")
    ax6.set_ylabel("Generator Rotor Angle delta (rad)", fontsize=8.0, fontweight="bold")
    ax6.set_title("(F) PowerGrid PMU Fault Isolation & 90% Tube", fontsize=9.3, fontweight="bold", color="#0F172A", pad=7)
    ax6.legend(fontsize=6.2, loc="lower left", frameon=True, framealpha=0.95)

    out_path = os.path.join(RES_DIR, "bw_twin_prism_dashboard.png")
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(f"Saved 300-DPI dashboard -> {out_path} ({os.path.getsize(out_path):,} B)")


if __name__ == "__main__":
    main()
