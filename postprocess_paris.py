"""
postprocess_paris.py
Extracts Paris' Law (C, m), collapses multi-(D_L, f) sweeps onto universal
dimensionless Pi = D_L / (f * r_p^2), fits the Modified Paris' Law for
ASME B31.12 RUL assessments, and computes HEDE vs. HELP % contributions.
"""
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit


def _astm_e647_dadN(N: np.ndarray, a: np.ndarray, half_win: int = 2) -> np.ndarray:
    """
    Strict ASTM E647 Appendix X1 incremental polynomial crack growth rate da/dN:
    fits a local quadratic a(N) over a centered (2*half_win + 1)-point window
    (default 5-point) and evaluates its analytical derivative ONLY at interior
    points (boundary points are marked NaN to prevent one-sided quadratic overshoot).
    """
    n_pts = len(N)
    if n_pts < 2 * half_win + 3:
        return np.gradient(a, N)
    rates = np.full(n_pts, np.nan, dtype=float)
    for i in range(half_win, n_pts - half_win):
        lo = i - half_win
        hi = i + half_win + 1
        N_w = N[lo:hi] - N[i]
        a_w = a[lo:hi]
        coeffs = np.polyfit(N_w, a_w, 2)
        # Derivative of c0*x^2 + c1*x + c2 at x = 0 is c1
        rates[i] = float(coeffs[1])
    return rates


def extract_paris_curve(csv_path: str, dK_pivot: float = 15.0, max_ct_a_mm: float = 13.2, max_ct_dK: float = 32.0):
    df = pd.read_csv(csv_path)
    N = df["cycle"].values.astype(float)
    a = df["a_mm"].values.astype(float)
    dK = df["delta_K_MPa_sqrtm"].values.astype(float)
    Pi_raw = df["Pi"].values.astype(float)
    Pi_med = float(np.median(Pi_raw))
    # Exact analytical Damkohler number evaluated at the common pivot Delta K_0:
    # since r_p ~ Delta K^2 and Pi = D_L / (f * r_p^2), Pi * Delta K^4 is strictly invariant per run.
    pi_ok = np.isfinite(Pi_raw) & (Pi_raw > 0) & np.isfinite(dK) & (dK > 0)
    Pi_pivot = float(np.median(Pi_raw[pi_ok] * (dK[pi_ok] / dK_pivot) ** 4)) if np.any(pi_ok) else Pi_med

    da_dN = _astm_e647_dadN(N, a, half_win=2)
    valid = np.isfinite(da_dN) & (da_dN > 1e-9) & (dK > 0)

    # Enforce ASTM E647 small-scale yielding & fine-mesh validity on 1-inch C(T) (a0 ~ 6.35 mm)
    if a[0] >= 4.0:
        ssy_ok = valid & (a <= max_ct_a_mm) & (dK <= max_ct_dK)
        if np.sum(ssy_ok) >= 4:
            valid = ssy_ok

    # Exclude notch incubation and post-notch wake-settling transient (ASTM E647 precrack
    # exclusion: >= 8*ell = 0.40 mm ahead of initial machined notch when enough points exist)
    da_from_start = a - a[0]
    active_strict = valid & (da_from_start >= 0.40)
    active_med = valid & (da_from_start >= 0.25)
    active_loose = valid & (da_from_start >= 0.04) & (
        da_dN >= 0.05 * float(np.max(da_dN[valid])) if np.any(valid) else False
    )
    if np.sum(active_strict) >= 6:
        idx = np.where(active_strict)[0]
    elif np.sum(active_med) >= 5:
        idx = np.where(active_med)[0]
    elif np.sum(active_loose) >= 3:
        idx = np.where(active_loose)[0]
    else:
        idx = np.where(valid)[0]

    # Trim any leading notch break-in pop-in (local da/dN drop while dK is rising)
    while len(idx) >= 5 and da_dN[idx[0]] > da_dN[idx[1]] * 1.05 and dK[idx[1]] >= dK[idx[0]] * 0.995:
        idx = idx[1:]

    if len(idx) < 2:
        raise ValueError(
            f"Not enough active crack-growth points in {csv_path} to fit Paris' Law "
            f"(found {len(idx)} points with da/dN > 1e-9)."
        )
    log_dK = np.log10(dK[idx])
    log_dadN = np.log10(da_dN[idx])

    m, log_C = np.polyfit(log_dK, log_dadN, 1)
    C = 10.0 ** log_C
    C_piv = float(C * (dK_pivot ** m))
    dK_span = float(np.max(dK[idx]) - np.min(dK[idx]))
    dK_mid = float(np.median(dK[idx]))
    return {
        "dK": dK[idx],
        "da_dN": da_dN[idx],
        "C": float(C),
        "C_piv": C_piv,
        "dK_pivot": float(dK_pivot),
        "dK_span": dK_span,
        "dK_mid": dK_mid,
        "m": float(m),
        "Pi": Pi_pivot,
        "Pi_med": Pi_med,
    }


def eval_rate_at_dK(res: dict, dK_eval: float, fallback_m: float = None, min_dK_span: float = 1.0) -> float:
    """
    Evaluate a Paris-fit dictionary at `dK_eval`.
    When a high-frequency run covers only a very narrow Delta K window (`dK_span < min_dK_span`),
    extrapolating its noisy local slope to `dK_eval` inflates error; instead, scale the well-resolved
    midpoint rate `rate(dK_mid)` to `dK_eval` using the reference baseline slope `fallback_m`.
    """
    if (
        fallback_m is not None
        and "dK_mid" in res
        and res.get("dK_span", np.inf) < min_dK_span
    ):
        dK_mid = float(res["dK_mid"])
        rate_mid = float(res["C"] * (dK_mid ** res["m"]))
        return float(rate_mid * ((dK_eval / dK_mid) ** float(fallback_m)))
    return float(res["C"] * (dK_eval ** res["m"]))


def sigmoid_paris(Pi, val_air, delta_sat, Pi_crit, k):
    Pi_arr = np.asarray(Pi, dtype=float)
    return val_air + delta_sat * (Pi_arr**k) / (Pi_arr**k + Pi_crit**k)


def m_eff_chain_rule(Pi, m_lo, dm_sat, n_eff, dC_sat, Pi_crit, k):
    """
    Analytical chain-rule Paris exponent across the Damkohler transition:
      d ln(da/dN) / d ln(Delta K) = m_base(Pi) - n_eff * d ln(C_piv) / d ln(Pi)
    where Pi(Delta K) ~ Delta K^(-n_eff) and s(Pi) = Pi^k / (Pi^k + Pi_crit^k).
    Naturally captures the Stage IIb hydrogen plateau trough around Pi ~ Pi_crit
    with only two free parameters (dm_sat, n_eff) once (dC_sat, Pi_crit, k) are
    locked from the C_piv(Pi) sigmoid fit.
    """
    Pi_arr = np.asarray(Pi, dtype=float)
    s = (Pi_arr**k) / (Pi_arr**k + Pi_crit**k)
    return m_lo + dm_sat * s - n_eff * np.log(10.0) * dC_sat * k * s * (1.0 - s)


def fit_modified_paris_law(
    sweep_results: list,
    C_air: float,
    m_air: float,
    dK_pivot: float = 15.0,
    anchor_to_air: bool = None,
    min_dK_span: float = 1.0,
):
    """
    Fit smooth transitions to the pivoted Modified Paris' Law:
      da/dN = C_piv(Pi) * (Delta K / Delta K_0)^(m_eff(Pi))
    Using the pivot Delta K_0 decorrelates C_piv and m_eff so both curves vary
    smoothly across the Damkohler transition Pi_crit.
    Pass anchor_to_air=True for in-situ gaseous H2 (c_init = 0.0) so Pi -> 0 strictly
    recovers the Air baseline. Automatically selects the analytical chain-rule trough
    for m_eff(Pi) when it outperforms a monotonic Hill sigmoid across the transition.
    """
    Pis = np.array([r["Pi"] for r in sweep_results], dtype=float)
    ms = np.array([r["m"] for r in sweep_results], dtype=float)
    C_piv_air = float(C_air * (dK_pivot ** m_air))
    log_Cpiv_air = float(np.log10(C_piv_air))
    log_Cpivs = np.array(
        [np.log10(eval_rate_at_dK(r, dK_pivot, fallback_m=m_air, min_dK_span=min_dK_span)) for r in sweep_results],
        dtype=float,
    )

    wide_mask = np.array([r.get("dK_span", np.inf) >= min_dK_span for r in sweep_results], dtype=bool)
    if int(np.sum(wide_mask)) < 4:
        wide_mask = np.ones(len(sweep_results), dtype=bool)
    Pis_m = Pis[wide_mask]
    ms_m = ms[wide_mask]

    Pi_guess = float(np.clip(np.median(Pis), 1e-4, 1e4))
    if anchor_to_air is True:
        precharged_offset = False
    elif anchor_to_air is False:
        precharged_offset = True
    else:
        precharged_offset = (len(Pis) >= 5) and ((float(np.min(log_Cpivs)) - log_Cpiv_air) > 0.08)

    if precharged_offset:
        # Pre-charged pipeline steel: Pi -> 0 approaches bulk-charged (c_L = c_env) plateau >= Air
        lo_C_init = float(np.min(log_Cpivs))
        dC_guess = float(np.clip(float(np.max(log_Cpivs)) - lo_C_init, 0.05, 4.5))
        popt_C4, _ = curve_fit(
            sigmoid_paris,
            Pis, log_Cpivs,
            p0=[lo_C_init, dC_guess, Pi_guess, 1.0],
            bounds=([log_Cpiv_air, 0.0, 1e-5, 0.15], [lo_C_init + 0.05, 5.0, 1e5, 5.0]),
            maxfev=15000,
        )
        log_Cpiv_lo = float(popt_C4[0])
        popt_C = popt_C4[1:]

        m_fast = float(ms_m[int(np.argmin(Pis_m))])
        dm_guess = float(np.clip(ms_m[int(np.argmax(Pis_m))] - m_fast, -3.0, 3.5))
        m_min_b = min(m_air, float(np.min(ms_m))) - 0.5
        m_max_b = max(m_air, float(np.max(ms_m))) + 0.5
        popt_m4, _ = curve_fit(
            sigmoid_paris,
            Pis_m, ms_m,
            p0=[m_fast, dm_guess, Pi_guess, 1.0],
            bounds=([m_min_b, -3.5, 1e-5, 0.15], [m_max_b, 4.0, 1e5, 5.0]),
            maxfev=15000,
        )
        m_lo = float(popt_m4[0])
        popt_m = popt_m4[1:]
    else:
        log_Cpiv_lo = log_Cpiv_air
        m_lo = float(m_air)
        dC_guess = float(np.clip(np.max(log_Cpivs) - log_Cpiv_air, 0.05, 4.5))
        dm_guess = float(np.clip(ms_m[int(np.argmax(Pis_m))] - m_air, -3.0, 3.5))
        popt_C, _ = curve_fit(
            lambda Pi, dC, Pic, k: sigmoid_paris(Pi, log_Cpiv_air, dC, Pic, k),
            Pis, log_Cpivs,
            p0=[dC_guess, Pi_guess, 1.0],
            bounds=([0.0, 1e-5, 0.15], [5.0, 1e5, 5.0]),
            maxfev=10000,
        )
        popt_m, _ = curve_fit(
            lambda Pi, dm, Pic, k: sigmoid_paris(Pi, m_air, dm, Pic, k),
            Pis_m, ms_m,
            p0=[dm_guess, Pi_guess, 1.0],
            bounds=([-3.5, 1e-5, 0.15], [4.0, 1e5, 5.0]),
            maxfev=10000,
        )

    pred_C = sigmoid_paris(Pis, log_Cpiv_lo, *popt_C)
    pred_m_hill = sigmoid_paris(Pis_m, m_lo, *popt_m)
    ss_tot_C = float(np.sum((log_Cpivs - np.mean(log_Cpivs)) ** 2))
    ss_tot_m = float(np.sum((ms_m - np.mean(ms_m)) ** 2))
    r2_C = 1.0 - float(np.sum((log_Cpivs - pred_C) ** 2)) / ss_tot_C if ss_tot_C > 1e-12 else 1.0
    r2_m_hill = 1.0 - float(np.sum((ms_m - pred_m_hill) ** 2)) / ss_tot_m if ss_tot_m > 1e-12 else 1.0

    # Fit analytical chain-rule trough (locks dC_sat, Pi_crit, k from Panel (a))
    dC_fit, Pic_fit, k_fit = float(popt_C[0]), float(popt_C[1]), float(popt_C[2])
    m_model = "sigmoid"
    r2_m = r2_m_hill
    m_chain_params = None
    if len(Pis_m) >= 4 and dC_fit > 0.05:
        try:
            popt_cr, _ = curve_fit(
                lambda Pi, dm_sat, n_eff: m_eff_chain_rule(Pi, m_lo, dm_sat, n_eff, dC_fit, Pic_fit, k_fit),
                Pis_m, ms_m,
                p0=[float(np.clip(ms_m[int(np.argmax(Pis_m))] - m_lo, -1.5, 1.5)), 2.0],
                bounds=([-2.5, 0.0], [2.5, 4.5]),
                maxfev=10000,
            )
            pred_m_cr = m_eff_chain_rule(Pis_m, m_lo, float(popt_cr[0]), float(popt_cr[1]), dC_fit, Pic_fit, k_fit)
            r2_m_cr = 1.0 - float(np.sum((ms_m - pred_m_cr) ** 2)) / ss_tot_m if ss_tot_m > 1e-12 else 1.0
            if r2_m_cr > r2_m_hill + 0.05 and float(popt_cr[1]) > 0.05:
                m_model = "chain_rule"
                r2_m = r2_m_cr
                m_chain_params = [float(popt_cr[0]), float(popt_cr[1])]
        except Exception:
            pass

    return {
        "dK_pivot": float(dK_pivot),
        "log10_C_air": float(np.log10(C_air)),
        "log10_C_piv_air": log_Cpiv_air,
        "log10_C_piv_lo": log_Cpiv_lo,
        "m_air": float(m_air),
        "m_lo": m_lo,
        "C_sigmoid_params": popt_C.tolist(),
        "m_sigmoid_params": popt_m.tolist(),
        "m_model": m_model,
        "m_chain_params": m_chain_params,
        "m_wide_mask": wide_mask.tolist(),
        "r2_C": float(r2_C),
        "r2_m": float(r2_m),
    }


def eval_modified_paris_dadN(dK_MPa_sqrtm, Pi, fit: dict):
    """Evaluate the fitted Modified Paris' Law da/dN(Delta K, Pi) [mm/cycle]."""
    dK = np.asarray(dK_MPa_sqrtm, dtype=float)
    Pi_arr = np.asarray(Pi, dtype=float)
    dK0 = float(fit["dK_pivot"])
    log_Cpiv_lo = float(fit.get("log10_C_piv_lo", fit["log10_C_piv_air"]))
    dC_sat, Pi_c_C, k_C = fit["C_sigmoid_params"]
    C_piv = 10.0 ** sigmoid_paris(Pi_arr, log_Cpiv_lo, dC_sat, Pi_c_C, k_C)
    m_lo = float(fit.get("m_lo", fit["m_air"]))
    if fit.get("m_model") == "chain_rule" and fit.get("m_chain_params"):
        dm_sat, n_eff = fit["m_chain_params"]
        m_val = m_eff_chain_rule(Pi_arr, m_lo, dm_sat, n_eff, dC_sat, Pi_c_C, k_C)
    else:
        m_val = sigmoid_paris(Pi_arr, m_lo, *fit["m_sigmoid_params"])
    return C_piv * ((dK / dK0) ** m_val)


def decompose_hede_help(air_res: dict, ep_hede_res: dict, ep_hede_help_res: dict, dK_eval: float):
    rate_air = air_res["C"] * (dK_eval ** air_res["m"])
    rate_hede = ep_hede_res["C"] * (dK_eval ** ep_hede_res["m"])
    rate_total = ep_hede_help_res["C"] * (dK_eval ** ep_hede_help_res["m"])

    total_acc = max(rate_total - rate_air, 1e-12)
    hede_pct = 100.0 * (rate_hede - rate_air) / total_acc
    help_pct = 100.0 - hede_pct
    help_rel_change = 100.0 * (rate_total - rate_hede) / max(rate_hede, 1e-30)
    return {
        "dK_MPa_sqrtm": dK_eval,
        "accel_factor": float(rate_total / rate_air),
        "HEDE_percent": float(hede_pct),
        "HELP_percent": float(help_pct),
        "HELP_rate_change_pct": float(help_rel_change),
    }


def nist_air_baseline_dadN(dK_MPa_sqrtm: np.ndarray, R_ratio: float = 0.5) -> np.ndarray:
    """
    Reference ferritic API 5L pipeline steel in-air fatigue crack growth curve [mm/cycle]
    (Slifka et al. 2018 / ASME BPVC Sec. XI air baseline scaled for load ratio R).
    """
    f_R = ((2.88 - R_ratio) / (2.88 - 0.1)) ** (-1.0)
    return 1.03e-8 * f_R * (np.asarray(dK_MPa_sqrtm, dtype=float) ** 3.00)


def asme_b3112_upper_bound_dadN(dK_MPa_sqrtm: np.ndarray, R_ratio: float = 0.5) -> np.ndarray:
    """
    Verified ASME BPVC Section VIII Div. 3 Code Case 2938 / ASME B31.12 Code Case 220
    ferritic steel gaseous H2 master fatigue crack growth curve [mm/cycle]
    (San Marchi et al., PVP2019-93907, converted from m/cycle to mm/cycle):
      da/dN = (da/dN)_air + [ (b1)^(-1) + (b2)^(-1) ]^(-1)
      b1 = 3.5e-11 * ((1 + 0.4286*R)/(1 - R)) * dK^6.5   (low-dK branch)
      b2 = 1.5e-8  * ((1 + 2.0*R)/(1 - R))    * dK^3.66  (high-dK branch)
    Gives exact knee dK_c = 10.07 MPa*sqrt(m) at R = 0.5.
    """
    dK = np.asarray(dK_MPa_sqrtm, dtype=float)
    air_rate = nist_air_baseline_dadN(dK, R_ratio)
    fR_low = (1.0 + 0.4286 * R_ratio) / max(1.0 - R_ratio, 1e-6)
    fR_hi = (1.0 + 2.0 * R_ratio) / max(1.0 - R_ratio, 1e-6)
    b1 = 3.5e-11 * fR_low * (dK ** 6.5)
    b2 = 1.5e-8 * fR_hi * (dK ** 3.66)
    return air_rate + 1.0 / (1.0 / np.maximum(b1, 1e-30) + 1.0 / np.maximum(b2, 1e-30))


def compute_rul_comparison_table(
    fit: dict,
    a_i_mm: float = 2.5,
    a_c_mm: float = 4.0,
    pipe_D_mm: float = 914.0,
    pipe_t_mm: float = 11.0,
    p_max_MPa: float = 5.5,
    R_ratio: float = 0.5,
    D_L_mm2_s: float = 1.27e-2,
    sigma_y0_MPa: float = 380.0,
    regimes=(
        ("Compressor pulsation", 1.0),
        ("Fast operational swings", 0.1),
        ("Intraday line-pack", 0.01),
        ("Daily demand swings", 1.1574e-5),
    ),
    n_quad: int = 400,
) -> pd.DataFrame:
    """
    Integrate pipeline Remaining Useful Life (RUL) N = int_{a_i}^{a_c} da / (da/dN)
    for an axial surface flaw (a_i -> a_c) in a 36-inch API 5L X52 transmission pipe
    (D = 914 mm, t = 11.0 mm, p_max = 5.5 MPa => sigma_max = 228.5 MPa = 0.60 SMYS,
    R = 0.5 => delta_sigma = 114.25 MPa) using the finite-thickness ASME FFS-1 /
    Tada axial surface-crack geometry factor Y(a/t), keeping Delta K strictly inside
    the validated C(T) window [14.6, 24.6] MPa*sqrt(m).
    Compares API 5L Air, ASME B31.12 / Code Case 2938, and the Modified Paris' Law.
    """
    sigma_max = p_max_MPa * pipe_D_mm / (2.0 * pipe_t_mm)
    delta_sigma_MPa = (1.0 - R_ratio) * sigma_max

    a_grid = np.linspace(a_i_mm, a_c_mm, n_quad)
    xi = a_grid / pipe_t_mm
    Y_grid = 1.12 - 0.231 * xi + 10.55 * (xi ** 2) - 21.72 * (xi ** 3) + 30.39 * (xi ** 4)
    dK_grid = Y_grid * delta_sigma_MPa * np.sqrt(np.pi * (a_grid * 1e-3))
    r_p_grid = np.maximum(
        (1.0 / (3.0 * np.pi)) * ((dK_grid * np.sqrt(1000.0)) / (2.0 * sigma_y0_MPa)) ** 2,
        1e-6,
    )

    rate_air = nist_air_baseline_dadN(dK_grid, R_ratio=R_ratio)
    rate_asme = asme_b3112_upper_bound_dadN(dK_grid, R_ratio=R_ratio)
    _trapz = getattr(np, "trapezoid", None) or np.trapz
    N_air = float(_trapz(1.0 / rate_air, a_grid))
    N_asme = float(_trapz(1.0 / rate_asme, a_grid))

    rows = []
    for regime_name, f in regimes:
        Pi_grid = D_L_mm2_s / (float(f) * (r_p_grid ** 2))
        rate_mod = eval_modified_paris_dadN(dK_grid, Pi_grid, fit)
        N_mod = float(_trapz(1.0 / rate_mod, a_grid))
        rows.append({
            "regime": regime_name,
            "freq_Hz": float(f),
            "Pi_median": float(np.median(Pi_grid)),
            "dK_range_MPa_sqrtm": f"{dK_grid[0]:.1f}-{dK_grid[-1]:.1f}",
            "N_air_cycles": int(round(N_air)),
            "N_ASME_CC2938_cycles": int(round(N_asme)),
            "N_mod_paris_cycles": int(round(N_mod)),
            "life_ratio_vs_ASME": round(N_mod / max(N_asme, 1.0), 2),
            "knockdown_vs_Air": round(N_air / max(N_mod, 1.0), 2),
        })
    return pd.DataFrame(rows)
