"""
run_studies.py
Master driver script for all 6 Q1 publication figures in Engineering Fracture Mechanics.
Writes ParaView-compatible .xdmf + .h5 files, incremental CSV logs, and per-step
auto-resume checkpoints into `out_dir` (pass DRIVE_OUT on Google Colab).
"""
import os
from config import get_steel_preset
from mesh_ct_sent import build_sent_mesh, build_ct_mesh
from solver import run_h2_fatigue


def run_fig1_verification(out_dir: str = "outputs", resume: bool = True, u_max: float = 0.04, alpha_T_val: float = None):
    """Study 1 (Fig. 1): Mesh convergence (h/ell = 1/2, 1/4, 1/6) on SENT."""
    os.makedirs(out_dir, exist_ok=True)
    for ratio in [2.0, 4.0, 6.0]:
        cfg = get_steel_preset("X52", mode="elastic_hede")
        domain = build_sent_mesh(lc_fine=cfg.ell / ratio)
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=1.0,
            u_max=u_max, n_cycles=5,
            csv_out=os.path.join(out_dir, f"fig1_mesh_ell_over_{int(ratio)}.csv"),
            xdmf_out=os.path.join(out_dir, f"fig1_mesh_ell_over_{int(ratio)}.xdmf"),
            resume=resume, alpha_T_val=alpha_T_val,
        )


def run_fig3_nist_validation(
    grade: str = "X52",
    out_dir: str = "outputs",
    W: float = 25.4,
    a0: float = 6.35,
    u_max: float = 0.08,
    alpha_T_val: float = None,
    resume: bool = True,
):
    """
    Study 2 (Fig. 3): ASTM E647 C(T) validation against NIST API 5L X52/X70 data
    (W = 25.4 mm, a0/W = 0.25, R = 0.5 — matching manuscript Section 3).
    """
    os.makedirs(out_dir, exist_ok=True)
    cfg = get_steel_preset(grade, mode="ep_hede_help")
    H = 1.2 * W
    domain = build_ct_mesh(W=W, a0=a0, lc_fine=cfg.ell / 4.0)
    run_h2_fatigue(
        domain, cfg, specimen="CT", p_H2_MPa=0.0, freq_Hz=1.0,
        u_max=u_max, R_ratio=0.5, n_cycles=30, W=W, H=H, a0=a0,
        csv_out=os.path.join(out_dir, f"fig3_{grade}_air.csv"),
        xdmf_out=os.path.join(out_dir, f"fig3_{grade}_air.xdmf"),
        save_every_cycles=5,
        resume=resume, alpha_T_val=alpha_T_val,
    )
    for f in [1.0, 0.1, 0.01]:
        run_h2_fatigue(
            domain, cfg, specimen="CT", p_H2_MPa=5.5, freq_Hz=f,
            u_max=u_max, R_ratio=0.5, n_cycles=30, W=W, H=H, a0=a0,
            csv_out=os.path.join(out_dir, f"fig3_{grade}_5.5MPa_{f}Hz.csv"),
            xdmf_out=os.path.join(out_dir, f"fig3_{grade}_5.5MPa_{f}Hz.xdmf"),
            save_every_cycles=5,
            resume=resume, alpha_T_val=alpha_T_val,
        )


def run_fig4_pi_sweep(out_dir: str = "outputs", resume: bool = True, u_max: float = 0.04, alpha_T_val: float = None):
    """Study 3 (Figs. 2, 4 & 6): Frequency sweep spanning Pi in [1e-3, 1e3]."""
    os.makedirs(out_dir, exist_ok=True)
    domain = build_sent_mesh(lc_fine=0.05 / 4.0)
    # Air baseline for normalized acceleration
    cfg_air = get_steel_preset("X52", mode="ep_hede_help")
    run_h2_fatigue(
        domain, cfg_air, specimen="SENT", p_H2_MPa=0.0, freq_Hz=1.0,
        u_max=u_max, n_cycles=25,
        csv_out=os.path.join(out_dir, "fig4_X52_air.csv"),
        xdmf_out=os.path.join(out_dir, "fig2_fields_air.xdmf"),
        save_every_cycles=5,
        resume=resume, alpha_T_val=alpha_T_val,
    )
    for freq in [10.0, 1.0, 0.1, 0.01, 0.001]:
        cfg = get_steel_preset("X52", mode="ep_hede_help")
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=freq,
            u_max=u_max, n_cycles=25,
            csv_out=os.path.join(out_dir, f"fig4_X52_f{freq}Hz.csv"),
            xdmf_out=os.path.join(out_dir, f"fig2_fields_f{freq}Hz.xdmf"),
            save_every_cycles=5,
            resume=resume, alpha_T_val=alpha_T_val,
        )


def run_fig5_hede_help_ablation(out_dir: str = "outputs", resume: bool = True, u_max: float = 0.04, alpha_T_val: float = None):
    """Study 4 (Fig. 5): Quantitative HEDE vs. HELP mechanism ablation."""
    os.makedirs(out_dir, exist_ok=True)
    domain = build_sent_mesh(lc_fine=0.05 / 4.0)
    for mode in ["elastic_hede", "ep_hede", "ep_hede_help"]:
        cfg = get_steel_preset("X52", mode=mode)
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=0.1,
            u_max=u_max, n_cycles=25,
            csv_out=os.path.join(out_dir, f"fig5_X52_{mode}_0.1Hz.csv"),
            xdmf_out=os.path.join(out_dir, f"fig5_X52_{mode}_0.1Hz.xdmf"),
            save_every_cycles=5,
            resume=resume, alpha_T_val=alpha_T_val,
        )


if __name__ == "__main__":
    print("Running Study 1 (Verification) by default...")
    run_fig1_verification()
