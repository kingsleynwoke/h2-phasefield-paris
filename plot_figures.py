"""
plot_figures.py
Generates publication-grade 300 DPI PDF + PNG figures sized for Elsevier
two-column journals (single-column width = 3.5 in, double-column = 7.2 in).
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from postprocess_paris import (
    extract_paris_curve,
    sigmoid_paris,
    fit_modified_paris_law,
    decompose_hede_help,
    asme_b3112_upper_bound_dadN,
)

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 8.5,
    "axes.labelsize": 9,
    "axes.titlesize": 9.5,
    "legend.fontsize": 7.5,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "lines.linewidth": 1.4,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})


def plot_fig1_convergence(mesh_csvs: dict, out_prefix: str = "figures/fig1_convergence"):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    for label, path in mesh_csvs.items():
        df = pd.read_csv(path)
        ax.plot(df["cycle"], df["a_mm"], marker="o", markersize=3, label=label)
    ax.set_xlabel("Cycle number, $N$")
    ax.set_ylabel("Effective crack length, $a$ [mm]")
    ax.grid(True, linestyle="--", alpha=0.4)
    ax.legend(frameon=False)
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png")
    plt.close(fig)


def plot_fig3_nist_validation(
    sim_csvs: dict,
    nist_csv: str = None,
    R_ratio: float = 0.5,
    out_prefix: str = "figures/fig3_validation",
):
    """
    sim_csvs: dict like {"Air (cal.)": "path", "5.5 MPa, 1 Hz (cal.)": "path",
                         "5.5 MPa, 0.1 Hz (blind)": "path", ...}
    """
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    fig, ax = plt.subplots(figsize=(4.2, 3.3))

    for label, path in sim_csvs.items():
        res = extract_paris_curve(path)
        ls = "--" if "blind" in label.lower() else "-"
        ax.loglog(res["dK"], res["da_dN"], linestyle=ls, marker="o", markersize=3, label=label)

    if nist_csv and os.path.exists(nist_csv):
        exp_df = pd.read_csv(nist_csv)
        for grp, sub in exp_df.groupby("condition"):
            ax.loglog(sub["dK"], sub["da_dN"], linestyle="none", marker="s",
                      markersize=4, alpha=0.75, label=f"NIST {grp}")

    dK_ref = np.logspace(np.log10(6.0), np.log10(35.0), 80)
    ax.loglog(dK_ref, asme_b3112_upper_bound_dadN(dK_ref, R_ratio),
              "k:", linewidth=1.8, label="ASME B31.12 Master Curve")

    ax.set_xlabel(r"Stress intensity factor range, $\Delta K$ [$\mathrm{MPa}\sqrt{\mathrm{m}}$]")
    ax.set_ylabel(r"Fatigue crack growth rate, $da/dN$ [mm/cycle]")
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="lower right")
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png")
    plt.close(fig)


def plot_fig4_regime_map(
    sweep_csvs: list,
    air_csv: str,
    dK_eval: float = 15.0,
    out_prefix: str = "figures/fig4_regime_map",
):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    air_res = extract_paris_curve(air_csv)
    rate_air = air_res["C"] * (dK_eval ** air_res["m"])

    sweep_res = [extract_paris_curve(p) for p in sweep_csvs]
    Pis = np.array([r["Pi"] for r in sweep_res])
    accels = np.array([(r["C"] * (dK_eval ** r["m"])) / rate_air for r in sweep_res])

    fig, ax = plt.subplots(figsize=(4.2, 3.0))
    ax.axvspan(1e-4, 0.1, color="#e8f1fa", alpha=0.6, label=r"Diffusion-starved ($\Pi \ll 1$)")
    ax.axvspan(0.1, 10.0, color="#fff3cd", alpha=0.6, label=r"Transition ($\Pi \sim 1$)")
    ax.axvspan(10.0, 1e4, color="#f8d7da", alpha=0.5, label=r"Saturated ($\Pi \gg 1$)")
    ax.semilogx(Pis, accels, "ko-", markersize=5, label=rf"Phase-field ($\Delta K={dK_eval}$)")

    ax.set_xlabel(r"Dimensionless Damköhler number, $\Pi = D_L / (f r_p^2)$")
    ax.set_ylabel(r"Normalized acceleration, $(da/dN)_{\mathrm{H}_2} / (da/dN)_{\mathrm{air}}$")
    ax.set_xlim(min(Pis) * 0.5, max(Pis) * 2.0)
    ax.grid(True, which="both", linestyle="--", alpha=0.35)
    ax.legend(frameon=False, loc="upper left")
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png")
    plt.close(fig)


def plot_fig5_hede_help(
    air_csv: str,
    ep_hede_csv: str,
    ep_hede_help_csv: str,
    dK_list=(10.0, 15.0, 20.0, 25.0),
    out_prefix: str = "figures/fig5_hede_help",
):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    air_r = extract_paris_curve(air_csv)
    hede_r = extract_paris_curve(ep_hede_csv)
    tot_r = extract_paris_curve(ep_hede_help_csv)

    hede_pcts, help_pcts = [], []
    for dK in dK_list:
        d = decompose_hede_help(air_r, hede_r, tot_r, dK)
        hede_pcts.append(d["HEDE_percent"])
        help_pcts.append(d["HELP_percent"])

    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    x = np.arange(len(dK_list))
    ax.bar(x, hede_pcts, width=0.55, color="#1f4e79", label="HEDE contribution")
    ax.bar(x, help_pcts, width=0.55, bottom=hede_pcts, color="#d95f02", label="HELP contribution")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{k:.0f}" for k in dK_list])
    ax.set_xlabel(r"$\Delta K$ [$\mathrm{MPa}\sqrt{\mathrm{m}}$]")
    ax.set_ylabel("Share of H$_2$ acceleration [%]")
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, loc="upper right")
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png")
    plt.close(fig)


def plot_fig6_modified_paris(
    sweep_csvs: list,
    air_csv: str,
    out_prefix: str = "figures/fig6_modified_paris",
):
    os.makedirs(os.path.dirname(out_prefix) or ".", exist_ok=True)
    air_r = extract_paris_curve(air_csv)
    sweep_r = [extract_paris_curve(p) for p in sweep_csvs]
    fit = fit_modified_paris_law(sweep_r, air_r["C"], air_r["m"])

    Pis = np.array([r["Pi"] for r in sweep_r])
    Pi_grid = np.logspace(np.log10(min(Pis) * 0.5), np.log10(max(Pis) * 2.0), 200)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax1.semilogx(Pis, [np.log10(r["C"]) for r in sweep_r], "ko", label="FEM")
    ax1.semilogx(Pi_grid, sigmoid_paris(Pi_grid, fit["log10_C_air"], *fit["C_sigmoid_params"]),
                 "r-", label="Modified Paris fit")
    ax1.set_xlabel(r"$\Pi = D_L / (f r_p^2)$")
    ax1.set_ylabel(r"$\log_{10} C_{\mathrm{eff}}(\Pi)$")
    ax1.grid(True, which="both", linestyle="--", alpha=0.35)
    ax1.legend(frameon=False)

    ax2.semilogx(Pis, [r["m"] for r in sweep_r], "ko", label="FEM")
    ax2.semilogx(Pi_grid, sigmoid_paris(Pi_grid, fit["m_air"], *fit["m_sigmoid_params"]),
                 "b-", label="Modified Paris fit")
    ax2.set_xlabel(r"$\Pi = D_L / (f r_p^2)$")
    ax2.set_ylabel(r"Paris exponent, $m_{\mathrm{eff}}(\Pi)$")
    ax2.grid(True, which="both", linestyle="--", alpha=0.35)
    ax2.legend(frameon=False)

    fig.tight_layout()
    fig.savefig(f"{out_prefix}.pdf")
    fig.savefig(f"{out_prefix}.png")
    plt.close(fig)
    return fit
