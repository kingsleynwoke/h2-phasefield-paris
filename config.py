"""
config.py
Material presets for API 5L pipeline steels (X52, X65, X70),
Abel-Noble gaseous H2 fugacity & Sieverts' law, and mechanism mode toggles.
Consistent unit system: mm, N, MPa, s.
"""
from dataclasses import dataclass
import numpy as np

R_GAS = 8.314         # J / (mol * K)
T_TEMP = 300.0        # K
RT_J = R_GAS * T_TEMP
RT_NMM = RT_J * 1e3   # N * mm / mol

# Hydrogen & BCC Ferritic Iron physical constants
V_H_MM3 = 2000.0                # mm^3 / mol (2.0e-6 m^3/mol)
VH_OVER_RT = V_H_MM3 / RT_NMM   # 8.0186e-4 MPa^-1
N_L_SITES = 5.1e29              # Lattice sites / m^3 (BCC Fe tetrahedral)
N_A = 6.02214e23                # Avogadro's number
B_ABEL_NOBLE = 1.584e-5         # m^3 / mol (H2 covolume)


def sieverts_c_env_sites(p_H2_MPa: float, S0: float = 140.0, H_s: float = 28600.0) -> float:
    """
    Environmental lattice H concentration c_L_env [atoms / m^3] via Abel-Noble fugacity
    and Sieverts' law for gaseous H2 in pure BCC ferritic iron at p_H2_MPa.
    Calibrated to Sofronis & McMeeking (1989) / San Marchi et al. (2012) pure lattice
    solubility: at p_H2 = 5.5 MPa, c_L_env ~ 3.5e-3 mol H/m^3 (~2.11e21 atoms/m^3,
    theta_L ~ 4.1e-9), ensuring physically active Oriani dislocation trapping
    (trap_cap ~ 1.3-8.7 in the crack-tip plastic zone) alongside realistic Langmuir-McLean
    grain-boundary occupancy (theta_b ~ 0.39 in bulk rising to ~0.57-0.62 ahead of tip).
    """
    if p_H2_MPa <= 0.0:
        return 0.0
    p_Pa = p_H2_MPa * 1e6
    fugacity_MPa = p_H2_MPa * np.exp((p_Pa * B_ABEL_NOBLE) / RT_J)
    c_mol_m3 = S0 * np.exp(-H_s / RT_J) * np.sqrt(fugacity_MPa)
    return float(c_mol_m3 * N_A)


@dataclass
class SteelConfig:
    name: str
    E: float            # MPa
    nu: float
    sigma_y0: float     # MPa (initial yield stress)
    n_hard: float       # Power-law hardening exponent N
    Gc0: float          # N / mm (kJ / m^2)
    ell: float          # mm (phase-field length scale)
    D_L: float          # mm^2 / s (lattice diffusivity)
    chi_hede: float     # Langmuir-McLean HEDE max toughness reduction
    dg_b: float         # J / mol (grain-boundary binding energy)
    W_B_trap: float     # J / mol (dislocation trap binding energy)
    xi_help: float      # HELP yield softening coefficient (0 for pure HEDE)
    beta_p: float       # Fraction of plastic work contributing to fracture driving force
    mode: str = "ep_hede_help"  # "elastic_hede" | "ep_hede" | "ep_hede_help"


def get_steel_preset(grade: str = "X52", mode: str = "ep_hede_help") -> SteelConfig:
    presets = {
        "X52": SteelConfig(
            name="API 5L X52", E=207e3, nu=0.3, sigma_y0=380.0, n_hard=0.14,
            Gc0=30.0, ell=0.05, D_L=1.27e-2, chi_hede=0.89, dg_b=51.5e3,
            W_B_trap=48.0e3, xi_help=0.15, beta_p=0.15, mode=mode
        ),
        "X65": SteelConfig(
            name="API 5L X65", E=208e3, nu=0.3, sigma_y0=450.0, n_hard=0.12,
            Gc0=28.0, ell=0.05, D_L=9.5e-3, chi_hede=0.89, dg_b=51.5e3,
            W_B_trap=49.0e3, xi_help=0.16, beta_p=0.15, mode=mode
        ),
        "X70": SteelConfig(
            name="API 5L X70", E=210e3, nu=0.3, sigma_y0=510.0, n_hard=0.10,
            Gc0=25.0, ell=0.05, D_L=6.4e-3, chi_hede=0.89, dg_b=51.5e3,
            W_B_trap=50.0e3, xi_help=0.18, beta_p=0.15, mode=mode
        ),
    }
    if grade not in presets:
        raise ValueError(f"Unknown grade {grade}. Choose from {list(presets.keys())}.")
    cfg = presets[grade]
    if mode in ("elastic_hede", "ep_hede"):
        cfg.xi_help = 0.0
    return cfg
