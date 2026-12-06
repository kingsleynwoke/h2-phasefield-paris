"""
run_studies.py
Master driver script for all 6 Q1 publication figures.
Automatically writes ParaView-compatible .xdmf + .h5 files and CSV logs.
"""
import os
from config import get_steel_preset
from mesh_ct_sent import build_sent_mesh, build_ct_mesh
from solver import run_h2_fatigue

os.makedirs("outputs", exist_ok=True)


def run_fig1_verification():
    for ratio in [2.0, 4.0, 6.0]:
        cfg = get_steel_preset("X52", mode="elastic_hede")
        domain = build_sent_mesh(lc_fine=cfg.ell / ratio)
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=1.0,
            n_cycles=5,
            csv_out=f"outputs/fig1_mesh_ell_over_{int(ratio)}.csv",
            xdmf_out=f"outputs/fig1_mesh_ell_over_{int(ratio)}.xdmf",
        )


def run_fig3_nist_validation(grade="X52"):
    cfg = get_steel_preset(grade, mode="ep_hede_help")
    domain = build_ct_mesh(lc_fine=cfg.ell / 4.0)
    run_h2_fatigue(
        domain, cfg, specimen="CT", p_H2_MPa=0.0, freq_Hz=1.0,
        u_max=0.12, R_ratio=0.5, n_cycles=30, W=50.8, H=60.96, a0=15.24,
        csv_out=f"outputs/fig3_{grade}_air.csv",
        xdmf_out=f"outputs/fig3_{grade}_air.xdmf",
        save_every_cycles=5,
    )
    for f in [1.0, 0.1, 0.01]:
        run_h2_fatigue(
            domain, cfg, specimen="CT", p_H2_MPa=5.5, freq_Hz=f,
            u_max=0.12, R_ratio=0.5, n_cycles=30, W=50.8, H=60.96, a0=15.24,
            csv_out=f"outputs/fig3_{grade}_5.5MPa_{f}Hz.csv",
            xdmf_out=f"outputs/fig3_{grade}_5.5MPa_{f}Hz.xdmf",
            save_every_cycles=5,
        )


def run_fig4_pi_sweep():
    domain = build_sent_mesh(lc_fine=0.05 / 4.0)
    for freq in [10.0, 1.0, 0.1, 0.01, 0.001]:
        cfg = get_steel_preset("X52", mode="ep_hede_help")
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=freq,
            n_cycles=25,
            csv_out=f"outputs/fig4_X52_f{freq}Hz.csv",
            xdmf_out=f"outputs/fig2_fields_f{freq}Hz.xdmf",
            save_every_cycles=5,
        )


def run_fig5_hede_help_ablation():
    domain = build_sent_mesh(lc_fine=0.05 / 4.0)
    for mode in ["elastic_hede", "ep_hede", "ep_hede_help"]:
        cfg = get_steel_preset("X52", mode=mode)
        run_h2_fatigue(
            domain, cfg, specimen="SENT", p_H2_MPa=5.5, freq_Hz=0.1,
            n_cycles=25,
            csv_out=f"outputs/fig5_X52_{mode}_0.1Hz.csv",
            xdmf_out=f"outputs/fig5_X52_{mode}_0.1Hz.xdmf",
            save_every_cycles=5,
        )


if __name__ == "__main__":
    print("Run Study 1 (Verification) by default...")
    run_fig1_verification()
