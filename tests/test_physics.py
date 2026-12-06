"""
tests/test_physics.py
Pure-NumPy/SciPy unit tests runnable in Google Antigravity or GitHub Actions
without needing FEniCSx installed locally.
"""
import sys
import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from config import get_steel_preset, sieverts_c_env_sites
from constitutive import radial_return_j2_plane_strain
from postprocess_paris import fit_modified_paris_law, decompose_hede_help


def test_sieverts_monotonic():
    c0 = sieverts_c_env_sites(0.0)
    c5 = sieverts_c_env_sites(5.5)
    c34 = sieverts_c_env_sites(34.0)
    assert c0 == 0.0
    assert 0.0 < c5 < c34


def test_j2_return_isochoric():
    cfg = get_steel_preset("X52", mode="ep_hede_help")
    z = np.zeros(2)
    nx, ny, nz, nxy, neq, dwp = radial_return_j2_plane_strain(
        np.array([0.01, 0.0005]), np.array([-0.003, -0.00015]), z,
        z, z, z, z, z, np.array([0.5, 0.5]),
        cfg.E, cfg.nu, cfg.sigma_y0, cfg.n_hard, cfg.xi_help
    )
    assert neq[0] > 0.0 and neq[1] == 0.0
    assert np.max(np.abs(nx + ny + nz)) < 1e-12
    assert dwp[0] > 0.0


def test_modified_paris_and_decomposition():
    mock_sweep = [
        {"Pi": 1e-3, "C": 1.05e-8, "m": 3.01},
        {"Pi": 1e-1, "C": 2.2e-8, "m": 3.10},
        {"Pi": 1.0,  "C": 1.0e-7, "m": 3.40},
        {"Pi": 1e1,  "C": 2.8e-7, "m": 3.70},
        {"Pi": 1e3,  "C": 3.1e-7, "m": 3.75},
    ]
    fit = fit_modified_paris_law(mock_sweep, 1e-8, 3.0)
    assert fit["C_sigmoid_params"][0] > 1.0
    d = decompose_hede_help(
        {"C": 1e-8, "m": 3.0}, {"C": 1.8e-7, "m": 3.5}, {"C": 2.5e-7, "m": 3.6}, 15.0
    )
    assert abs(d["HEDE_percent"] + d["HELP_percent"] - 100.0) < 1e-9


if __name__ == "__main__":
    test_sieverts_monotonic()
    test_j2_return_isochoric()
    test_modified_paris_and_decomposition()
    print("All physics unit tests PASSED.")
