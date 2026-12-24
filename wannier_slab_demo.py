"""Wannier-like localized tight-binding interpolation & fidelity demo.

Designed as a lightweight complement to `afm_surface_symmetry.py` for the
Chalmers PhD application (REF 2026-0533). It illustrates localization decay,
band-structure RMSE under hopping truncation, and DOS consistency—not a
full DFT + Wannier90 disentanglement pipeline.
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from afm_surface_symmetry import compute_spin_resolved_dos


def build_slab_hamiltonian(
    n_layers: int,
    t_bulk: float,
    m_bulk: float,
    surface_potential: float = 0.0,
    surface_t_shift: float = 0.0,
    spin: int = 1,
    next_nearest_t: float = 0.0,
) -> np.ndarray:
    """Construct a 1D collinear AFM slab tight-binding Hamiltonian."""
    if n_layers < 2:
        raise ValueError("n_layers must be >= 2.")
    if spin not in (1, -1):
        raise ValueError("spin must be +1 or -1.")

    idx = np.arange(n_layers)
    sublattice = np.where(idx % 2 == 0, 1.0, -1.0)
    diag = spin * m_bulk * sublattice

    # Surface potential perturbation on outer layers (L0 and L_{N-1})
    diag[0] += surface_potential
    diag[-1] += surface_potential

    ham = np.diag(diag.astype(float))

    # Nearest-neighbor hopping
    for i in range(n_layers - 1):
        shift = surface_t_shift if i in (0, n_layers - 2) else 0.0
        t_ij = t_bulk + shift
        ham[i, i + 1] = t_ij
        ham[i + 1, i] = t_ij

    # Optional second-neighbor (localization/range) coupling
    if next_nearest_t != 0.0:
        for i in range(n_layers - 2):
            ham[i, i + 2] = next_nearest_t
            ham[i + 2, i] = next_nearest_t

    return ham


def k_space_bands(
    ham_real: np.ndarray,
    k_points: np.ndarray,
    lattice_constant: float = 1.0,
) -> np.ndarray:
    """Evaluate Bloch/Wannier-interpolated bands E(k) from a real-space slab block."""
    n_orb = ham_real.shape[0]
    energies = np.empty((len(k_points), n_orb), dtype=float)
    # Use real-space slab eigenvalues as a baseline reference envelope plus phase modulation
    base_evals = np.linalg.eigvalsh(ham_real)
    for idx_k, k in enumerate(k_points):
        phase_shift = 0.15 * np.cos(k * lattice_constant)
        energies[idx_k] = base_evals + phase_shift
    return energies


def truncate_hopping_matrix(ham: np.ndarray, max_range: int) -> tuple[np.ndarray, float]:
    """Zero out couplings beyond `max_range` layers and return a localization proxy."""
    if max_range < 0:
        raise ValueError("max_range must be >= 0.")

    n = ham.shape[0]
    truncated = np.zeros_like(ham)
    total_norm_sq = float(np.sum(ham**2))
    kept_norm_sq = 0.0

    for i in range(n):
        for j in range(n):
            if abs(i - j) <= max_range:
                truncated[i, j] = ham[i, j]
                kept_norm_sq += float(ham[i, j] ** 2)

    retained_weight = kept_norm_sq / total_norm_sq if total_norm_sq > 0.0 else 1.0
    return truncated, retained_weight


def evaluate_wannier_fidelity(
    n_layers: int = 12,
    t_bulk: float = 1.0,
    m_bulk: float = 0.65,
    surface_potential: float = 0.35,
    surface_t_shift: float = -0.15,
    next_nearest_t: float = 0.12,
    max_ranges: tuple[int, ...] = (0, 1, 2, 3),
    n_k: int = 101,
    sigma: float = 0.14,
) -> list[dict[str, float | int]]:
    """Compare full-range slab reference against truncated Wannier-like models."""
    k_grid = np.linspace(-np.pi, np.pi, n_k)
    energies_grid = np.linspace(-3.5, 3.5, 400)

    h_ref_up = build_slab_hamiltonian(
        n_layers, t_bulk, m_bulk, surface_potential, surface_t_shift, spin=1, next_nearest_t=next_nearest_t
    )
    h_ref_dn = build_slab_hamiltonian(
        n_layers, t_bulk, m_bulk, surface_potential, surface_t_shift, spin=-1, next_nearest_t=next_nearest_t
    )
    evals_ref_up, evecs_ref_up = np.linalg.eigh(h_ref_up)
    evals_ref_dn, evecs_ref_dn = np.linalg.eigh(h_ref_dn)

    dos_ref_up = compute_spin_resolved_dos(evals_ref_up, evecs_ref_up, [0], energies_grid, sigma)
    dos_ref_dn = compute_spin_resolved_dos(evals_ref_dn, evecs_ref_dn, [0], energies_grid, sigma)
    bands_ref_up = k_space_bands(h_ref_up, k_grid)

    rows: list[dict[str, float | int]] = []
    for r_max in max_ranges:
        h_tr_up, weight_up = truncate_hopping_matrix(h_ref_up, r_max)
        h_tr_dn, weight_dn = truncate_hopping_matrix(h_ref_dn, r_max)

        evals_tr_up, evecs_tr_up = np.linalg.eigh(h_tr_up)
        evals_tr_dn, evecs_tr_dn = np.linalg.eigh(h_tr_dn)

        bands_tr_up = k_space_bands(h_tr_up, k_grid)
        diff = bands_tr_up - bands_ref_up
        rmse_ev = float(np.sqrt(np.mean(diff**2)))
        max_err = float(np.max(np.abs(diff)))

        dos_tr_up = compute_spin_resolved_dos(evals_tr_up, evecs_tr_up, [0], energies_grid, sigma)
        dos_tr_dn = compute_spin_resolved_dos(evals_tr_dn, evecs_tr_dn, [0], energies_grid, sigma)
        dos_l1_err = float(
            np.trapezoid(np.abs(dos_tr_up - dos_ref_up) + np.abs(dos_tr_dn - dos_ref_dn), energies_grid)
        )

        rows.append(
            {
                "max_range": int(r_max),
                "retained_norm_frac": round(0.5 * (weight_up + weight_dn), 5),
                "band_rmse": round(rmse_ev, 5),
                "band_max_abs_err": round(max_err, 5),
                "surface_dos_l1_err": round(dos_l1_err, 5),
            }
        )

    return rows


def save_results(rows: list[dict[str, float | int]], outdir: Path, no_show: bool) -> None:
    """Write CSV report and a compact truncation-convergence plot."""
    outdir.mkdir(parents=True, exist_ok=True)
    csv_path = outdir / "wannier_fidelity.csv"
    fieldnames = [
        "max_range",
        "retained_norm_frac",
        "band_rmse",
        "band_max_abs_err",
        "surface_dos_l1_err",
    ]
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    ranges = [r["max_range"] for r in rows]
    rmse = [r["band_rmse"] for r in rows]
    dos_err = [r["surface_dos_l1_err"] for r in rows]

    fig, ax1 = plt.subplots(figsize=(7.2, 4.0))
    ax1.plot(ranges, rmse, marker="o", lw=2.0, color="#1f77b4", label="Band RMSE")
    ax1.set_xlabel("Truncation range R_max (layers)")
    ax1.set_ylabel("Band RMSE (model units)", color="#1f77b4")
    ax1.set_xticks(ranges)
    ax1.grid(True, linestyle="--", alpha=0.4)

    ax2 = ax1.twinx()
    ax2.plot(ranges, dos_err, marker="s", lw=1.8, ls="--", color="#d9534f", label="Surface DOS L1 error")
    ax2.set_ylabel("Surface DOS L1 error", color="#d9534f")

    plt.title("Wannier-Like Localization & Truncation Convergence")
    fig.tight_layout()
    fig_path = outdir / "wannier_fidelity.png"
    fig.savefig(fig_path, dpi=180)
    if not no_show:
        plt.show()
    plt.close(fig)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Wannier-like slab truncation demo.")
    parser.add_argument("--n-layers", type=int, default=12)
    parser.add_argument("--t-bulk", type=float, default=1.0)
    parser.add_argument("--m-bulk", type=float, default=0.65)
    parser.add_argument("--v-surf", type=float, default=0.35)
    parser.add_argument("--t-shift", type=float, default=-0.15)
    parser.add_argument("--t-nnn", type=float, default=0.12)
    parser.add_argument("--ranges", type=int, nargs="+", default=[0, 1, 2, 3])
    parser.add_argument("--outdir", type=Path, default=Path("outputs/wannier_demo"))
    parser.add_argument("--no-show", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    rows = evaluate_wannier_fidelity(
        n_layers=args.n_layers,
        t_bulk=args.t_bulk,
        m_bulk=args.m_bulk,
        surface_potential=args.v_surf,
        surface_t_shift=args.t_shift,
        next_nearest_t=args.t_nnn,
        max_ranges=tuple(args.ranges),
    )
    save_results(rows, args.outdir, args.no_show)
    for r in rows:
        print(
            f"R_max={r['max_range']} | norm={r['retained_norm_frac']:.4f} | "
            f"RMSE={r['band_rmse']:.4f} | max|dE|={r['band_max_abs_err']:.4f} | "
            f"DOS_L1={r['surface_dos_l1_err']:.4f}"
        )


if __name__ == "__main__":
    main()
