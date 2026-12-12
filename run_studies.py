"""
run_studies.py
Master driver script for all 6 Q1 publication figures in Engineering Fracture Mechanics.
Writes ParaView-compatible .xdmf + .h5 files, incremental CSV logs, per-step
auto-resume checkpoints, and 600 DPI publication figures (PNG + PDF) into `out_dir`.
"""
import importlib
import json
import os
import pandas as pd

import config
import constitutive
import mesh_ct_sent
import solver
import postprocess_paris
import plot_figures

for _mod in (config, constitutive, mesh_ct_sent, solver, postprocess_paris, plot_figures):
    importlib.reload(_mod)

from config import get_steel_preset
from mesh_ct_sent import build_sent_mesh, build_ct_mesh
from solver import run_h2_fatigue


def _show_images(*png_paths, width: int = 1350):
    """Display generated PNGs inline when running inside Jupyter/Colab."""
    try:
        from IPython.display import Image, display
        for p in png_paths:
            if os.path.exists(p):
                display(Image(filename=p, width=width))
    except Exception:
        pass


def _sanitize_sent_load(u_max: float, alpha_T_val: float):
    """Auto-scale legacy 25 mm or 2 mm SENT loads to the [0, 20] x [-5, 5] mm V-notch strip."""
    if u_max >= 0.03 or u_max <= 0.005:
        u_scaled = 0.018
        a_scaled = 0.25
        print(
            f"Note: Scaled legacy SENT load (u_max={u_max}, alpha_T={alpha_T_val}) "
            f"-> (u_max={u_scaled} mm, alpha_T={a_scaled}) for [0, 20] x [-5, 5] mm strip.",
            flush=True,
        )
        return u_scaled, a_scaled
    return u_max, alpha_T_val


def run_calibration(
    out_dir: str = "outputs",
    freq_Hz: float = 0.01,
    u_max: float = 0.018,
    alpha_T_val: float = 0.25,
    n_cycles: int = 15,
    xlim=None,
    ylim=None,
    resume: bool = True,
):
    """15-cycle SENT calibration at f=0.01 Hz on the [0, 20] x [-5, 5] mm V-notch strip."""
    u_max, alpha_T_val = _sanitize_sent_load(u_max, alpha_T_val)
    os.makedirs(out_dir, exist_ok=True)
    cfg = get_steel_preset("X52", mode="ep_hede_help")
    domain = build_sent_mesh(lc_fine=cfg.ell / 2.0, band_half_y=0.16)
    tag = f"calib_X52_5.5MPa_{freq_Hz}Hz"
    csv_path = os.path.join(out_dir, f"{tag}.csv")
    xdmf_path = os.path.join(out_dir, f"{tag}.xdmf")

    run_h2_fatigue(
        domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=freq_Hz,
        u_max=u_max, R_ratio=0.5, n_cycles=n_cycles, steps_per_cycle=16,
        csv_out=csv_path, xdmf_out=xdmf_path, save_every_cycles=3,
        alpha_T_val=alpha_T_val, resume=resume,
    )
    df = pd.read_csv(csv_path)
    print(df.to_string(index=False))

    fig_evol = os.path.join(out_dir, "figures", f"{tag}_evolution")
    plot_figures.plot_fig2_temporal_evolution(xdmf_path, xlim=xlim, ylim=ylim, out_prefix=fig_evol)
    _show_images(f"{fig_evol}.png", width=1400)
    return df


def run_fig1_verification(out_dir: str = "outputs", resume: bool = True, u_max: float = 0.018, alpha_T_val: float = 0.25):
    """Study 1 (Fig. 1): Mesh convergence (h/ell = 1/2, 1/4, 1/6) on SENT + 600 DPI figure."""
    u_max, alpha_T_val = _sanitize_sent_load(u_max, alpha_T_val)
    os.makedirs(out_dir, exist_ok=True)
    for ratio in [2.0, 4.0, 6.0]:
        cfg = get_steel_preset("X52", mode="elastic_hede")
        domain = build_sent_mesh(lc_fine=cfg.ell / ratio, band_half_y=0.11, x_fine_max=10.0)
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=1.0,
            u_max=u_max, n_cycles=5,
            csv_out=os.path.join(out_dir, f"fig1_mesh_ell_over_{int(ratio)}.csv"),
            xdmf_out=os.path.join(out_dir, f"fig1_mesh_ell_over_{int(ratio)}.xdmf"),
            resume=resume, alpha_T_val=alpha_T_val,
        )

    mesh_csvs = {
        r"$h = \ell/2$": os.path.join(out_dir, "fig1_mesh_ell_over_2.csv"),
        r"$h = \ell/4$": os.path.join(out_dir, "fig1_mesh_ell_over_4.csv"),
        r"$h = \ell/6$": os.path.join(out_dir, "fig1_mesh_ell_over_6.csv"),
    }
    fig_prefix = os.path.join(out_dir, "figures", "fig1_convergence")
    plot_figures.plot_fig1_convergence(
        mesh_csvs,
        mesh_xdmf=os.path.join(out_dir, "fig1_mesh_ell_over_4.xdmf"),
        tip_xy=(1.0, 0.0),
        tip_half_win=0.8,
        out_prefix=fig_prefix,
    )
    _show_images(f"{fig_prefix}.png", width=1300)


def run_fig3_nist_validation(
    grade: str = "X52",
    out_dir: str = "outputs",
    W: float = 25.4,
    a0: float = 6.35,
    u_max: float = None,
    u_max_air: float = None,
    alpha_T_val: float = 0.30,
    n_cycles: int = 20,
    n_cycles_air: int = 45,
    steps_per_cycle: int = 16,
    freqs=None,
    nist_csv: str = None,
    resume: bool = True,
):
    """
    Study 2 (Fig. 3): ASTM E647 C(T) validation against NIST API 5L X52/X70 data
    (W = 25.4 mm, a0/W = 0.25, R = 0.5 — matching manuscript Section 3) + 600 DPI figure.
    Air uses a ~22% higher applied load u_max_air (standard ASTM E647 practice since Air has a
    higher fatigue threshold than 5.5 MPa H2) while keeping all H2 loads u_max unchanged.
    """
    if u_max is None:
        u_max = {"X52": 0.0210, "X65": 0.0200, "X70": 0.0190}.get(grade.upper(), 0.0210)
    if u_max_air is None:
        u_max_air = round(1.22 * u_max, 4)
    if freqs is None:
        freqs = [1.0, 0.1, 0.01]
    if alpha_T_val >= 1.5:
        print(
            f"Note: Calibrated C(T) fatigue threshold alpha_T_val={alpha_T_val} -> 0.30 for ASTM E647 Paris sweep.",
            flush=True,
        )
        alpha_T_val = 0.30
    os.makedirs(out_dir, exist_ok=True)
    cfg = get_steel_preset(grade, mode="ep_hede_help")
    H = 1.2 * W
    domain = build_ct_mesh(W=W, a0=a0, lc_fine=cfg.ell / 2.0, band_half_y=0.16)
    run_h2_fatigue(
        domain, cfg, specimen="CT", p_H2_MPa=0.0, freq_Hz=1.0,
        u_max=u_max_air, R_ratio=0.5, n_cycles=max(n_cycles, n_cycles_air), steps_per_cycle=steps_per_cycle,
        W=W, H=H, a0=a0,
        csv_out=os.path.join(out_dir, f"fig3_{grade}_air.csv"),
        xdmf_out=os.path.join(out_dir, f"fig3_{grade}_air.xdmf"),
        save_every_cycles=3,
        resume=resume, alpha_T_val=alpha_T_val,
    )
    for f in freqs:
        run_h2_fatigue(
            domain, cfg, specimen="CT", p_H2_MPa=5.5, freq_Hz=f,
            u_max=u_max, R_ratio=0.5, n_cycles=n_cycles, steps_per_cycle=steps_per_cycle,
            W=W, H=H, a0=a0,
            csv_out=os.path.join(out_dir, f"fig3_{grade}_5.5MPa_{f}Hz.csv"),
            xdmf_out=os.path.join(out_dir, f"fig3_{grade}_5.5MPa_{f}Hz.xdmf"),
            save_every_cycles=3,
            resume=resume, alpha_T_val=alpha_T_val,
        )

    if nist_csv is None:
        repo_dir = os.path.dirname(os.path.abspath(__file__))
        candidate_nist = os.path.join(repo_dir, "data", f"nist_{grade.lower()}_5.5MPa_R05.csv")
        if os.path.exists(candidate_nist):
            nist_csv = candidate_nist

    sim_csvs = {"Air (cal.)": os.path.join(out_dir, f"fig3_{grade}_air.csv")}
    for f in freqs:
        tag = "cal." if abs(f - 1.0) < 1e-9 else "blind"
        sim_csvs[f"5.5 MPa, {f} Hz ({tag})"] = os.path.join(out_dir, f"fig3_{grade}_5.5MPa_{f}Hz.csv")
    fig_prefix = os.path.join(out_dir, "figures", f"fig3_{grade}_validation")
    plot_figures.plot_fig3_nist_validation(
        sim_csvs, nist_csv=nist_csv, R_ratio=0.5, grade_label=f"API 5L {grade}", out_prefix=fig_prefix
    )
    _show_images(f"{fig_prefix}.png", width=850)


def run_fig4_pi_sweep(
    out_dir: str = "outputs",
    resume: bool = True,
    W: float = 25.4,
    a0: float = 6.35,
    u_max: float = 0.0210,
    u_max_air: float = None,
    alpha_T_val: float = 0.30,
    n_cycles: int = 20,
    n_cycles_air: int = 45,
    steps_per_cycle: int = 16,
    dK_eval: float = 18.0,
    xlim=(5.2, 14.2),
    ylim=(-2.5, 2.5),
):
    """
    Study 3 (Figs. 2, 4 & 6): 7-frequency ASTM E647 C(T) constant-Delta-P sweep
    spanning 5 decades of Pi(Delta K_0=18) in [0.036, 3600] + 600 DPI figures.
    Reuses finished Study 2a X52 checkpoints (Air, 1.0, 0.1, 0.01 Hz) automatically,
    running only 4 new frequencies (100, 10, 3, 0.001 Hz), and overlays finished
    Study 2b X70 data on Fig. 4(a) to demonstrate multi-grade Pi collapse.
    """
    if u_max_air is None:
        u_max_air = round(1.22 * u_max, 4)
    os.makedirs(out_dir, exist_ok=True)
    H = 1.2 * W
    cfg = get_steel_preset("X52", mode="ep_hede_help")
    domain = build_ct_mesh(W=W, a0=a0, lc_fine=cfg.ell / 2.0, band_half_y=0.16)

    # Air baseline (auto-skips in <1s when Study 2a X52 checkpoint exists)
    air_csv = os.path.join(out_dir, "fig3_X52_air.csv")
    run_h2_fatigue(
        domain, cfg, specimen="CT", p_H2_MPa=0.0, freq_Hz=1.0,
        u_max=u_max_air, R_ratio=0.5, n_cycles=max(n_cycles, n_cycles_air), steps_per_cycle=steps_per_cycle,
        W=W, H=H, a0=a0,
        csv_out=air_csv,
        xdmf_out=os.path.join(out_dir, "fig3_X52_air.xdmf"),
        save_every_cycles=3,
        resume=resume, alpha_T_val=alpha_T_val,
    )

    # 7-frequency C(T) sweep: 1.0, 0.1, 0.01 Hz auto-skip from Study 2a; only 100, 10, 3, 0.001 Hz run
    freqs = [100.0, 10.0, 3.0, 1.0, 0.1, 0.01, 0.001]
    for freq in freqs:
        run_h2_fatigue(
            domain, cfg, specimen="CT", p_H2_MPa=5.5, freq_Hz=freq,
            u_max=u_max, R_ratio=0.5, n_cycles=n_cycles, steps_per_cycle=steps_per_cycle,
            W=W, H=H, a0=a0,
            csv_out=os.path.join(out_dir, f"fig3_X52_5.5MPa_{freq}Hz.csv"),
            xdmf_out=os.path.join(out_dir, f"fig3_X52_5.5MPa_{freq}Hz.xdmf"),
            save_every_cycles=3,
            resume=resume, alpha_T_val=alpha_T_val,
        )

    sweep_csvs = [os.path.join(out_dir, f"fig3_X52_5.5MPa_{f}Hz.csv") for f in freqs]
    sweep_labels = [rf"$f = {f:g}$ Hz" for f in freqs]

    # Overlay finished Study 2b X70 C(T) runs automatically if present on Drive
    extra_grades = {}
    x70_air = os.path.join(out_dir, "fig3_X70_air.csv")
    x70_csvs = [os.path.join(out_dir, f"fig3_X70_5.5MPa_{f}Hz.csv") for f in [1.0, 0.1, 0.01]]
    if os.path.exists(x70_air) and all(os.path.exists(p) for p in x70_csvs):
        extra_grades[rf"API 5L X70 (blind, $\Delta K={dK_eval:g}$)"] = (x70_air, x70_csvs)

    # Fig. 2: Matched Cycle 12 (snapshot index 3 at save_every_cycles=3) on constant-Delta-P C(T)
    regime_xdmfs = {
        r"Diffusion-starved ($\Pi \ll 1$)": os.path.join(out_dir, "fig3_X52_5.5MPa_100.0Hz.xdmf"),
        r"Transition ($\Pi \sim 1$)":       os.path.join(out_dir, "fig3_X52_5.5MPa_3.0Hz.xdmf"),
        r"Saturated ($\Pi \gg 1$)":         os.path.join(out_dir, "fig3_X52_5.5MPa_0.01Hz.xdmf"),
    }
    fig2_p = os.path.join(out_dir, "figures", "fig2_multifield_regimes")
    fig4_p = os.path.join(out_dir, "figures", "fig4_regime_map")
    fig6_p = os.path.join(out_dir, "figures", "fig6_modified_paris")

    plot_figures.plot_fig2_multifield_contours(
        regime_xdmfs, xlim=xlim, ylim=ylim, time_index=3, out_prefix=fig2_p
    )
    plot_figures.plot_fig4_regime_map(
        sweep_csvs, air_csv, dK_eval=dK_eval, sweep_labels=sweep_labels,
        primary_label=rf"API 5L X52 ($\Delta K={dK_eval:g}$)",
        extra_grade_sweeps=extra_grades or None,
        out_prefix=fig4_p,
    )
    fit = plot_figures.plot_fig6_modified_paris(
        sweep_csvs, air_csv, dK_pivot=dK_eval, anchor_to_air=True, out_prefix=fig6_p
    )
    print("Modified Paris fit:", json.dumps(fit, indent=2))
    df_rul = postprocess_paris.compute_rul_comparison_table(
        fit, D_L_mm2_s=cfg.D_L, sigma_y0_MPa=cfg.sigma_y0
    )
    rul_csv = os.path.join(out_dir, "rul_comparison_table.csv")
    df_rul.to_csv(rul_csv, index=False)
    print("\n--- Pipeline RUL Comparison (36-in API 5L X52, D=914 mm, t=11 mm, p=5.5 MPa, R=0.5, a: 2.5 -> 4.0 mm) ---")
    print(df_rul.to_string(index=False))
    _show_images(f"{fig2_p}.png", f"{fig4_p}.png", f"{fig6_p}.png", width=1400)
    return fit


def run_fig5_hede_help_ablation(
    out_dir: str = "outputs",
    resume: bool = True,
    W: float = 25.4,
    a0: float = 6.35,
    u_max: float = 0.0210,
    u_max_air: float = None,
    alpha_T_val: float = 0.30,
    n_cycles: int = 20,
    n_cycles_air: int = 45,
    steps_per_cycle: int = 16,
    freq_Hz: float = 0.01,
    dK_list=(15.0, 17.5, 20.0, 22.5),
):
    """
    Study 4 (Fig. 5): Quantitative HEDE vs. HELP mechanism ablation on the constant-Delta-P
    ASTM E647 C(T) specimen (unified with Study 2, strict Clausius-Duhem dissipation) + 600 DPI figure.
    Automatically reuses completed Study 2a checkpoints for Air and EP+HEDE+HELP (0.01 Hz).
    """
    if u_max_air is None:
        u_max_air = round(1.22 * u_max, 4)
    os.makedirs(out_dir, exist_ok=True)
    H = 1.2 * W
    cfg_base = get_steel_preset("X52", mode="ep_hede_help")
    domain = build_ct_mesh(W=W, a0=a0, lc_fine=cfg_base.ell / 2.0, band_half_y=0.16)

    # Air baseline & full EP+HEDE+HELP (auto-skips in <1s if Study 2a checkpoints exist)
    air_csv = os.path.join(out_dir, "fig3_X52_air.csv")
    run_h2_fatigue(
        domain, cfg_base, specimen="CT", p_H2_MPa=0.0, freq_Hz=1.0,
        u_max=u_max_air, R_ratio=0.5, n_cycles=max(n_cycles, n_cycles_air), steps_per_cycle=steps_per_cycle,
        W=W, H=H, a0=a0,
        csv_out=air_csv,
        xdmf_out=os.path.join(out_dir, "fig3_X52_air.xdmf"),
        save_every_cycles=3,
        resume=resume, alpha_T_val=alpha_T_val,
    )

    tot_csv = os.path.join(out_dir, f"fig3_X52_5.5MPa_{freq_Hz}Hz.csv")
    run_h2_fatigue(
        domain, cfg_base, specimen="CT", p_H2_MPa=5.5, freq_Hz=freq_Hz,
        u_max=u_max, R_ratio=0.5, n_cycles=n_cycles, steps_per_cycle=steps_per_cycle,
        W=W, H=H, a0=a0,
        csv_out=tot_csv,
        xdmf_out=os.path.join(out_dir, f"fig3_X52_5.5MPa_{freq_Hz}Hz.xdmf"),
        save_every_cycles=3,
        resume=resume, alpha_T_val=alpha_T_val,
    )

    # Ablated mechanism runs on identical ASTM C(T) geometry & load
    for mode in ["elastic_hede", "ep_hede"]:
        cfg = get_steel_preset("X52", mode=mode)
        run_h2_fatigue(
            domain, cfg, specimen="CT", p_H2_MPa=5.5, freq_Hz=freq_Hz,
            u_max=u_max, R_ratio=0.5, n_cycles=n_cycles, steps_per_cycle=steps_per_cycle,
            W=W, H=H, a0=a0,
            csv_out=os.path.join(out_dir, f"fig5_X52_{mode}_{freq_Hz}Hz.csv"),
            xdmf_out=os.path.join(out_dir, f"fig5_X52_{mode}_{freq_Hz}Hz.xdmf"),
            save_every_cycles=3,
            resume=resume, alpha_T_val=alpha_T_val,
        )

    el_csv = os.path.join(out_dir, f"fig5_X52_elastic_hede_{freq_Hz}Hz.csv")
    hede_csv = os.path.join(out_dir, f"fig5_X52_ep_hede_{freq_Hz}Hz.csv")

    fig5_p = os.path.join(out_dir, "figures", "fig5_hede_help")
    plot_figures.plot_fig5_hede_help(air_csv, hede_csv, tot_csv, elastic_hede_csv=el_csv, dK_list=dK_list, out_prefix=fig5_p)

    air_r = postprocess_paris.extract_paris_curve(air_csv)
    hede_r = postprocess_paris.extract_paris_curve(hede_csv)
    tot_r = postprocess_paris.extract_paris_curve(tot_csv)
    df_decomp = pd.DataFrame([postprocess_paris.decompose_hede_help(air_r, hede_r, tot_r, k) for k in dK_list])
    print(df_decomp.to_string(index=False))
    _show_images(f"{fig5_p}.png")
    return df_decomp


if __name__ == "__main__":
    print("Running Study 1 (Verification) by default...")
    run_fig1_verification()
