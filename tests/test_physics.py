"""
tests/test_physics.py
Pure-NumPy/SciPy unit tests runnable in Google Antigravity or GitHub Actions
without needing FEniCSx installed locally.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import get_steel_preset, sieverts_c_env_sites, N_L_SITES, RT_J
from constitutive import radial_return_j2_plane_strain, cycle_phase_schedule, aitken_relax
from postprocess_paris import (
    _astm_e647_dadN,
    asme_b3112_upper_bound_dadN,
    nist_air_baseline_dadN,
    eval_rate_at_dK,
    m_eff_chain_rule,
    fit_modified_paris_law,
    eval_modified_paris_dadN,
    decompose_hede_help,
    compute_rul_comparison_table,
)


def test_sieverts_monotonic_and_active_oriani_trapping():
    c0 = sieverts_c_env_sites(0.0)
    c5 = sieverts_c_env_sites(5.5)
    c34 = sieverts_c_env_sites(34.0)
    assert c0 == 0.0
    assert 0.0 < c5 < c34
    # Verify Oriani dislocation trapping is genuinely active in the plastic zone (not dead at 1.000)
    cfg = get_steel_preset("X52", mode="ep_hede_help")
    K_T = np.exp(cfg.W_B_trap / RT_J)
    N_T = 10.0 ** (23.26 - 2.33 * np.exp(-5.5 * 0.15))
    theta_L = c5 / N_L_SITES
    trap_cap = 1.0 + (N_T / N_L_SITES) * K_T / ((1.0 + K_T * theta_L) ** 2)
    assert trap_cap > 2.0, f"Expected active Oriani trap_cap > 2.0, got {trap_cap:.4f}"


def test_j2_return_isochoric_and_clausius_duhem():
    cfg = get_steel_preset("X52", mode="ep_hede_help")
    z = np.zeros(2)
    theta_b = np.array([0.5, 0.5])
    nx, ny, nz, nxy, neq, dwp = radial_return_j2_plane_strain(
        np.array([0.01, 0.0005]), np.array([-0.003, -0.00015]), z,
        z, z, z, z, z, theta_b,
        cfg.E, cfg.nu, cfg.sigma_y0, cfg.n_hard, cfg.xi_help
    )
    assert neq[0] > 0.0 and neq[1] == 0.0
    assert np.max(np.abs(nx + ny + nz)) < 1e-12
    # Exact Clausius-Duhem: d_psi_p == sigma_y(eq_p, theta_b) * d_gamma
    sy_expected = cfg.sigma_y0 * (1.0 - cfg.xi_help * theta_b[0]) * ((1.0 + (cfg.E * neq[0]) / cfg.sigma_y0) ** cfg.n_hard)
    assert abs(dwp[0] - sy_expected * neq[0]) < 1e-9


def test_astm_e647_interior_derivative_and_asme_cc2938():
    # Interior-only quadratic derivative must return NaN on boundaries and exact derivative inside
    N = np.arange(1, 15, dtype=float)
    a = 6.35 + 0.08 * N + 0.005 * (N ** 2)
    rates = _astm_e647_dadN(N, a, half_win=2)
    assert np.isnan(rates[0]) and np.isnan(rates[1]) and np.isnan(rates[-1]) and np.isnan(rates[-2])
    exact_inside = 0.08 + 0.010 * N[2:-2]
    assert np.max(np.abs(rates[2:-2] - exact_inside)) < 1e-12

    # ASME Code Case 2938 must strictly exceed Air baseline across Paris regime (10-30 MPa*sqrt(m))
    dK = np.array([10.0, 15.0, 20.0, 30.0])
    air = nist_air_baseline_dadN(dK, R_ratio=0.5)
    asme = asme_b3112_upper_bound_dadN(dK, R_ratio=0.5)
    assert np.all(asme > 10.0 * air)


def test_modified_paris_and_decomposition():
    # Uncharged Air-anchored sweep
    mock_sweep = [
        {"Pi": 1e-3, "C": 1.05e-8, "m": 3.01},
        {"Pi": 1e-1, "C": 2.2e-8, "m": 3.10},
        {"Pi": 1.0,  "C": 1.0e-7, "m": 3.40},
        {"Pi": 1e1,  "C": 2.8e-7, "m": 3.70},
        {"Pi": 1e3,  "C": 3.1e-7, "m": 3.75},
    ]
    fit = fit_modified_paris_law(mock_sweep, 1e-8, 3.0)
    assert fit["C_sigmoid_params"][0] > 1.0 and fit["r2_C"] > 0.99

    # Pre-charged sweep (bulk plateau at ~2x Air rising to ~5x Air at dK_pivot=18)
    dK0 = 18.0
    rate_air_0 = 1e-8 * (dK0 ** 3.0)
    pre_sweep = [
        {"Pi": pi, "C": (mult * rate_air_0) / (dK0 ** m), "m": m}
        for pi, mult, m in [
            (1e-2, 2.00, 2.95),
            (1e-1, 2.15, 2.90),
            (0.5,  2.70, 2.80),
            (1.5,  3.55, 2.68),
            (5.0,  4.45, 2.58),
            (25.0, 4.88, 2.52),
            (200., 4.98, 2.50),
        ]
    ]
    fit_pre = fit_modified_paris_law(pre_sweep, 1e-8, 3.0, dK_pivot=dK0)
    assert fit_pre["r2_C"] > 0.98 and fit_pre["log10_C_piv_lo"] > fit_pre["log10_C_piv_air"]

    d = decompose_hede_help(
        {"C": 1e-8, "m": 3.0}, {"C": 1.8e-7, "m": 3.5}, {"C": 2.5e-7, "m": 3.6}, 15.0
    )
    assert abs(d["HEDE_percent"] + d["HELP_percent"] - 100.0) < 1e-9
    assert d["HELP_rate_change_pct"] > 0.0

    # Signed HELP shielding case (matching C(T) J2 plasticity ablation)
    d_sh = decompose_hede_help(
        {"C": 1e-8, "m": 2.0}, {"C": 1.56e-7, "m": 2.0}, {"C": 1.07e-7, "m": 2.0}, 15.0
    )
    assert d_sh["HEDE_percent"] > 100.0 and d_sh["HELP_percent"] < 0.0
    assert abs(d_sh["HEDE_percent"] + d_sh["HELP_percent"] - 100.0) < 1e-9
    assert d_sh["HELP_rate_change_pct"] < -20.0


def test_narrow_span_chain_rule_and_rul_table():
    # Narrow-span high-frequency run must avoid slope-extrapolation blow-up
    r_narrow = {"C": 1e-10, "m": 5.0, "dK_mid": 15.3, "dK_span": 0.51}
    raw_extrap = r_narrow["C"] * (18.0 ** r_narrow["m"])
    guarded = eval_rate_at_dK(r_narrow, 18.0, fallback_m=1.94, min_dK_span=1.0)
    assert guarded < 0.7 * raw_extrap

    # Chain-rule U-shaped m_eff(Pi) transition trough (real C(T) X52 regime)
    dK0 = 18.0
    m_air = 1.94
    C_piv_air = 7.75e-5
    C_air = C_piv_air / (dK0 ** m_air)
    dC_true, Pic_true, k_true = 1.13, 2.2, 0.45
    dm_true, n_eff_true = 0.21, 1.98
    pis = [0.036, 0.36, 1.20, 3.60, 36.0, 360.0, 3600.0]
    ct_sweep = []
    for i, pi in enumerate(pis):
        s = (pi ** k_true) / (pi ** k_true + Pic_true ** k_true)
        c_piv = 10.0 ** (np.log10(C_piv_air) + dC_true * s)
        m_val = 5.02 if i == 0 else float(m_eff_chain_rule(pi, m_air, dm_true, n_eff_true, dC_true, Pic_true, k_true))
        if i == 0:
            # Narrow span at dK_mid=15.3 with true rate scaled by m_air
            rate_mid = c_piv * ((15.3 / dK0) ** m_air)
            C_i = rate_mid / (15.3 ** m_val)
            ct_sweep.append({"Pi": pi, "C": C_i, "m": m_val, "dK_mid": 15.3, "dK_span": 0.51})
        else:
            ct_sweep.append({"Pi": pi, "C": c_piv / (dK0 ** m_val), "m": m_val, "dK_mid": 18.0, "dK_span": 4.5})

    fit = fit_modified_paris_law(ct_sweep, C_air, m_air, dK_pivot=dK0, anchor_to_air=True)
    assert fit["m_model"] == "chain_rule"
    assert fit["r2_C"] > 0.995
    assert fit["r2_m"] > 0.99
    assert not fit["m_wide_mask"][0] and all(fit["m_wide_mask"][1:])

    # Modified Paris evaluator + 36-inch API 5L X52 Pipeline RUL comparison table
    df_rul = compute_rul_comparison_table(fit)
    assert len(df_rul) == 4
    # Slower frequency (higher Pi) must yield strictly shorter RUL bounded by ASME CC 2938 and Air
    n_mod = df_rul["N_mod_paris_cycles"].values
    n_asme = df_rul["N_ASME_CC2938_cycles"].values
    n_air = df_rul["N_air_cycles"].values
    assert np.all(np.diff(n_mod) < 0), f"Expected monotonically decreasing RUL with lower freq, got {n_mod}"
    assert np.all(n_asme <= n_mod) and np.all(n_mod <= n_air), (
        f"Expected N_ASME ({n_asme}) <= N_mod ({n_mod}) <= N_Air ({n_air})"
    )
    assert df_rul["life_ratio_vs_ASME"].iloc[0] > df_rul["life_ratio_vs_ASME"].iloc[-1]
    assert eval_modified_paris_dadN(18.0, 100.0, fit) > eval_modified_paris_dadN(18.0, 0.1, fit)


def test_nist_experimental_csvs():
    import pandas as pd
    repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    for fname in ("nist_x52_5.5MPa_R05.csv", "nist_x70_5.5MPa_R05.csv"):
        path = os.path.join(repo_root, "data", fname)
        assert os.path.exists(path), f"Missing {path}"
        df = pd.read_csv(path, comment="#")
        assert len(df) >= 20, f"Expected >=20 digitized NIST points in {fname}, got {len(df)}"
        assert {"condition", "dK", "da_dN"}.issubset(df.columns)
        assert (df["dK"] > 10.0).all() and (df["dK"] < 35.0).all()
        assert (df["da_dN"] > 1e-6).all() and (df["da_dN"] < 1e-2).all()
        # H2 data must lie strictly above Air data at matched high dK (~18-22 MPa*sqrt(m))
        air_hi = df[(df["condition"] == "Air") & (df["dK"] >= 17.0) & (df["dK"] <= 23.0)]["da_dN"].median()
        h2_hi = df[(df["condition"] != "Air") & (df["dK"] >= 17.0) & (df["dK"] <= 23.0)]["da_dN"].median()
        assert h2_hi > 10.0 * air_hi, f"Expected H2 > 10x Air in {fname}: {h2_hi:.2e} vs {air_hi:.2e}"


def test_cycle_schedule_and_aitken_acceleration():
    phi = cycle_phase_schedule(16)
    assert len(phi) == 16
    assert abs(phi[-1] - 1.0) < 1e-12
    assert np.min(np.abs(phi - 0.5)) < 1e-12
    dphi = np.diff(np.concatenate([[0.0], phi]))
    assert np.all(dphi > 0.0) and abs(np.sum(dphi) - 1.0) < 1e-12
    # Near-peak loading increment must be finer than unloading increment
    peak_i = int(np.argmin(np.abs(phi - 0.5)))
    assert dphi[peak_i] < dphi[-1]

    # Aitken Delta^2 must accelerate slow linear contraction x_{k+1} = 0.92*x_k + 0.08*1.0
    rho = 0.92
    d_plain = np.zeros(5)
    for it_p in range(1, 200):
        d_new = rho * d_plain + (1.0 - rho)
        if np.linalg.norm(d_new - d_plain) < 5e-4:
            break
        d_plain = d_new

    d_ait = np.zeros(5)
    r_prev, omega = None, 1.0
    for it_a in range(1, 200):
        d_raw = rho * d_ait + (1.0 - rho)
        if np.linalg.norm(d_raw - d_ait) < 5e-4:
            break
        d_ait, r_prev, omega = aitken_relax(d_ait, d_raw, r_prev, omega, np.zeros(5))
    assert it_a < it_p // 2, f"Expected Aitken ({it_a}) to beat plain ({it_p}) by >2x"


if __name__ == "__main__":
    test_sieverts_monotonic_and_active_oriani_trapping()
    test_j2_return_isochoric_and_clausius_duhem()
    test_astm_e647_interior_derivative_and_asme_cc2938()
    test_modified_paris_and_decomposition()
    test_narrow_span_chain_rule_and_rul_table()
    test_nist_experimental_csvs()
    test_cycle_schedule_and_aitken_acceleration()
    print("All physics unit tests PASSED.")
