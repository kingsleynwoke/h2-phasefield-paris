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
    ASTM E647 Appendix X1 incremental polynomial crack growth rate da/dN:
    fits a local quadratic a(N) over a (2*half_win + 1)-point window (default 5-point)
    and evaluates its analytical derivative, eliminating discrete element-stepping jitter.
    """
    n_pts = len(N)
    if n_pts < 4:
        return np.gradient(a, N)
    rates = np.empty(n_pts, dtype=float)
    for i in range(n_pts):
        lo = max(0, i - half_win)
        hi = min(n_pts, i + half_win + 1)
        if hi - lo < 3:
            lo = max(0, min(lo, n_pts - 3))
            hi = min(n_pts, lo + 3)
        N_w = N[lo:hi] - N[i]
        a_w = a[lo:hi]
        deg = 2 if len(N_w) >= 3 else 1
        coeffs = np.polyfit(N_w, a_w, deg)
        # Derivative of c0*x^2 + c1*x + c2 at x = 0 is c1 (or c0 for deg=1)
        rates[i] = float(coeffs[-2])
    return rates


def extract_paris_curve(csv_path: str, dK_pivot: float = 15.0, max_ct_a_mm: float = 13.2, max_ct_dK: float = 32.0):
    df = pd.read_csv(csv_path)
    N = df["cycle"].values.astype(float)
    a = df["a_mm"].values.astype(float)
    dK = df["delta_K_MPa_sqrtm"].values.astype(float)
    Pi_med = float(np.median(df["Pi"].values))

    da_dN = _astm_e647_dadN(N, a, half_win=2)
    valid = (da_dN > 1e-9) & (dK > 0)

    # Enforce ASTM E647 small-scale yielding & fine-mesh validity on 1-inch C(T) (a0 ~ 6.35 mm)
    if a[0] >= 4.0:
        ssy_ok = valid & (a <= max_ct_a_mm) & (dK <= max_ct_dK)
        if np.sum(ssy_ok) >= 4:
            valid = ssy_ok

    # Exclude notch incubation and post-notch settling transient (a - a0 < 0.25 mm)
    da_from_start = a - a[0]
    active_strict = valid & (da_from_start >= 0.25)
    active_loose = valid & (da_from_start >= 0.04) & (
        da_dN >= 0.05 * float(np.max(da_dN[valid])) if np.any(valid) else False
    )
    if np.sum(active_strict) >= 5:
        idx = np.where(active_strict)[0]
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
    return {
        "dK": dK[idx],
        "da_dN": da_dN[idx],
        "C": float(C),
        "C_piv": C_piv,
        "dK_pivot": float(dK_pivot),
        "m": float(m),
        "Pi": Pi_med,
    }


def sigmoid_paris(Pi, val_air, delta_sat, Pi_crit, k):
    return val_air + delta_sat * (Pi**k) / (Pi**k + Pi_crit**k)


def fit_modified_paris_law(sweep_results: list, C_air: float, m_air: float, dK_pivot: float = 15.0):
    """
    Fit smooth Hill/sigmoid transitions to the pivoted Modified Paris' Law:
      da/dN = C_piv(Pi) * (Delta K / Delta K_0)^(m_eff(Pi))
    Using the pivot Delta K_0 decorrelates C_piv and m_eff so both curves vary
    monotonically across the Damkohler transition Pi_crit.
    """
    Pis = np.array([r["Pi"] for r in sweep_results], dtype=float)
    ms = np.array([r["m"] for r in sweep_results], dtype=float)
    C_piv_air = float(C_air * (dK_pivot ** m_air))
    log_Cpiv_air = float(np.log10(C_piv_air))
    log_Cpivs = np.array([np.log10(r["C"] * (dK_pivot ** r["m"])) for r in sweep_results], dtype=float)

    dC_guess = float(np.clip(np.max(log_Cpivs) - log_Cpiv_air, 0.05, 4.5))
    dm_guess = float(np.clip(ms[int(np.argmax(Pis))] - m_air, -3.0, 3.5))
    Pi_guess = float(np.clip(np.median(Pis), 1e-4, 1e4))

    popt_C, _ = curve_fit(
        lambda Pi, dC, Pic, k: sigmoid_paris(Pi, log_Cpiv_air, dC, Pic, k),
        Pis, log_Cpivs,
        p0=[dC_guess, Pi_guess, 1.0],
        bounds=([0.0, 1e-5, 0.15], [5.0, 1e5, 5.0]),
        maxfev=10000,
    )
    popt_m, _ = curve_fit(
        lambda Pi, dm, Pic, k: sigmoid_paris(Pi, m_air, dm, Pic, k),
        Pis, ms,
        p0=[dm_guess, Pi_guess, 1.0],
        bounds=([-3.5, 1e-5, 0.15], [4.0, 1e5, 5.0]),
        maxfev=10000,
    )
    pred_C = sigmoid_paris(Pis, log_Cpiv_air, *popt_C)
    pred_m = sigmoid_paris(Pis, m_air, *popt_m)
    ss_tot_C = float(np.sum((log_Cpivs - np.mean(log_Cpivs)) ** 2))
    ss_tot_m = float(np.sum((ms - np.mean(ms)) ** 2))
    r2_C = 1.0 - float(np.sum((log_Cpivs - pred_C) ** 2)) / ss_tot_C if ss_tot_C > 1e-12 else 1.0
    r2_m = 1.0 - float(np.sum((ms - pred_m) ** 2)) / ss_tot_m if ss_tot_m > 1e-12 else 1.0

    return {
        "dK_pivot": float(dK_pivot),
        "log10_C_air": float(np.log10(C_air)),
        "log10_C_piv_air": log_Cpiv_air,
        "m_air": float(m_air),
        "C_sigmoid_params": popt_C.tolist(),
        "m_sigmoid_params": popt_m.tolist(),
        "r2_C": float(r2_C),
        "r2_m": float(r2_m),
    }


def decompose_hede_help(air_res: dict, ep_hede_res: dict, ep_hede_help_res: dict, dK_eval: float):
    rate_air = air_res["C"] * (dK_eval ** air_res["m"])
    rate_hede = ep_hede_res["C"] * (dK_eval ** ep_hede_res["m"])
    rate_total = ep_hede_help_res["C"] * (dK_eval ** ep_hede_help_res["m"])

    total_acc = max(rate_total - rate_air, 1e-12)
    hede_pct = 100.0 * (rate_hede - rate_air) / total_acc
    help_pct = 100.0 - hede_pct
    return {
        "dK_MPa_sqrtm": dK_eval,
        "accel_factor": float(rate_total / rate_air),
        "HEDE_percent": float(hede_pct),
        "HELP_percent": float(help_pct),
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
    Reference ASME B31.12 / ASME BPVC Section VIII Div. 3 Case KD-10 ferritic steel
    gaseous H2 master fatigue crack growth curve [mm/cycle].
    """
    a1, m1 = 4.08e-11, 6.48
    a2, m2 = 3.50e-8, 3.00
    f_R = ((2.88 - R_ratio) / (2.88 - 0.1)) ** (-1.0)
    rate1 = a1 * f_R * (dK_MPa_sqrtm ** m1)
    rate2 = a2 * f_R * (dK_MPa_sqrtm ** m2)
    return np.minimum(rate1, rate2)
