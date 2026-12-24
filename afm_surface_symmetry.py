import argparse
import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh

try:
    _trapz = np.trapezoid
except AttributeError:  # Fallback for NumPy < 2.0
    _trapz = np.trapz

EXPECTED_CSV_COLUMNS = ["potentials", "mz_surf", "mz_total", "dos_asym_surf"]


def validate_n_layers(n_layers: int) -> None:
    """Ensure slab thickness supports both surface (L0) and inner bulk layers."""
    if n_layers < 4:
        raise ValueError(f"n_layers must be >= 4 to define bulk layers, got {n_layers}.")


def build_afm_slab_hamiltonian(
    n_layers: int = 12,
    t_bulk: float = 1.0,
    m_bulk: float = 0.65,
    surface_potential: float = 0.35,
    surface_t_shift: float = -0.15,
    spin: int = +1,
) -> np.ndarray:
    """
    Build a 1D tight-binding slab Hamiltonian for a collinear antiferromagnet (AFM).
    spin: +1 for spin-up, -1 for spin-down.
    """
    validate_n_layers(n_layers)
    H = np.zeros((n_layers, n_layers), dtype=float)

    for i in range(n_layers):
        staggered_field = ((-1) ** i) * m_bulk
        onsite = spin * staggered_field
        if i == 0:
            onsite += surface_potential
        H[i, i] = onsite

        if i < n_layers - 1:
            t_ij = t_bulk + (surface_t_shift if i == 0 else 0.0)
            H[i, i + 1] = -t_ij
            H[i + 1, i] = -t_ij

    return H


def local_spin_density(
    n_layers: int = 12,
    t_bulk: float = 1.0,
    m_bulk: float = 0.65,
    surface_potential: float = 0.35,
    surface_t_shift: float = -0.15,
    mu: float = 0.0,
):
    """
    Compute layer-resolved occupied spin density (mz = n_up - n_down)
    and eigenvalues/eigenvectors for both spins.
    """
    validate_n_layers(n_layers)
    H_up = build_afm_slab_hamiltonian(
        n_layers=n_layers,
        t_bulk=t_bulk,
        m_bulk=m_bulk,
        surface_potential=surface_potential,
        surface_t_shift=surface_t_shift,
        spin=+1,
    )
    H_dn = build_afm_slab_hamiltonian(
        n_layers=n_layers,
        t_bulk=t_bulk,
        m_bulk=m_bulk,
        surface_potential=surface_potential,
        surface_t_shift=surface_t_shift,
        spin=-1,
    )

    evals_up, evecs_up = eigh(H_up)
    evals_dn, evecs_dn = eigh(H_dn)

    occ_up = (evals_up < mu).astype(float)
    occ_dn = (evals_dn < mu).astype(float)

    n_up = np.sum((evecs_up ** 2) * occ_up[None, :], axis=1)
    n_dn = np.sum((evecs_dn ** 2) * occ_dn[None, :], axis=1)
    mz = n_up - n_dn

    return mz, (evals_up, evecs_up), (evals_dn, evecs_dn)


def compute_spin_resolved_dos(
    evals: np.ndarray,
    evecs: np.ndarray,
    layer_indices: list[int],
    energies: np.ndarray,
    sigma: float = 0.14,
) -> np.ndarray:
    """
    Compute Gaussian-broadened Projected Density of States (PDOS)
    summed over a given set of layers.
    """
    if not layer_indices:
        raise ValueError("layer_indices must not be empty.")
    weights = np.sum(evecs[layer_indices, :] ** 2, axis=0)
    diff = energies[:, None] - evals[None, :]
    gaussian = np.exp(-0.5 * (diff / sigma) ** 2) / (sigma * np.sqrt(2.0 * np.pi))
    return gaussian @ weights


def sweep_surface_potential(
    potentials: np.ndarray,
    n_layers: int = 12,
    t_bulk: float = 1.0,
    m_bulk: float = 0.65,
    surface_t_shift: float = -0.15,
    mu: float = 0.0,
    sigma: float = 0.14,
) -> dict[str, np.ndarray]:
    """
    Sweep surface_potential and track:
      - mz_surf: local magnetization on top surface layer (L0)
      - mz_total: total slab net magnetization
      - dos_asym_surf: integrated spin-resolved DOS asymmetry at L0
    """
    validate_n_layers(n_layers)
    energies = np.linspace(-3.5, 3.5, 600)
    mz_surf = np.zeros_like(potentials, dtype=float)
    mz_total = np.zeros_like(potentials, dtype=float)
    dos_asym_surf = np.zeros_like(potentials, dtype=float)

    for idx, v_surf in enumerate(potentials):
        mz, (evals_up, evecs_up), (evals_dn, evecs_dn) = local_spin_density(
            n_layers=n_layers,
            t_bulk=t_bulk,
            m_bulk=m_bulk,
            surface_potential=float(v_surf),
            surface_t_shift=surface_t_shift,
            mu=mu,
        )
        mz_surf[idx] = mz[0]
        mz_total[idx] = np.sum(mz)

        dos_up = compute_spin_resolved_dos(evals_up, evecs_up, [0], energies, sigma)
        dos_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, [0], energies, sigma)
        dos_asym_surf[idx] = _trapz(dos_up - dos_dn, energies)

    return {
        "potentials": potentials,
        "mz_surf": mz_surf,
        "mz_total": mz_total,
        "dos_asym_surf": dos_asym_surf,
    }


def save_sweep_to_csv(sweep: dict[str, np.ndarray], filepath: Path) -> Path:
    """Save surface potential sweep results to a CSV file."""
    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rows = zip(*(sweep[col] for col in EXPECTED_CSV_COLUMNS))

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(EXPECTED_CSV_COLUMNS)
        for row in rows:
            writer.writerow([f"{val:.8f}" for val in row])

    return out_path


def verify_sweep_csv(csv_path: Path, expected_rows: int) -> None:
    """Verify CSV columns and row count after writing."""
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        rows = list(reader)

    if header != EXPECTED_CSV_COLUMNS:
        raise ValueError(f"Unexpected CSV header: {header}")
    if len(rows) != expected_rows:
        raise ValueError(f"Expected {expected_rows} rows, got {len(rows)}.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Simulate surface symmetry breaking and spin-resolved DOS in an AFM slab."
    )
    parser.add_argument("--n-layers", type=int, default=12, help="Number of layers (>= 4).")
    parser.add_argument("--t-bulk", type=float, default=1.0, help="Bulk nearest-neighbor hopping.")
    parser.add_argument("--m-bulk", type=float, default=0.65, help="Staggered AFM exchange field.")
    parser.add_argument("--v-surf", type=float, default=0.35, help="Reference surface potential.")
    parser.add_argument("--t-shift", type=float, default=-0.15, help="Surface hopping shift.")
    parser.add_argument("--sigma", type=float, default=0.14, help="Gaussian DOS broadening.")
    parser.add_argument("--sweep-points", type=int, default=61, help="Number of sweep points.")
    parser.add_argument("--outdir", type=Path, default=Path("."), help="Output directory.")
    parser.add_argument("--no-show", action="store_true", help="Do not open Matplotlib window.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    validate_n_layers(args.n_layers)

    mz, (evals_up, evecs_up), (evals_dn, evecs_dn) = local_spin_density(
        n_layers=args.n_layers,
        t_bulk=args.t_bulk,
        m_bulk=args.m_bulk,
        surface_potential=args.v_surf,
        surface_t_shift=args.t_shift,
        mu=0.0,
    )

    energies = np.linspace(-3.5, 3.5, 600)
    bulk_layers = list(range(2, args.n_layers - 2))

    dos_surf_up = compute_spin_resolved_dos(evals_up, evecs_up, [0], energies, args.sigma)
    dos_surf_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, [0], energies, args.sigma)
    dos_bulk_up = compute_spin_resolved_dos(evals_up, evecs_up, bulk_layers, energies, args.sigma) / len(bulk_layers)
    dos_bulk_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, bulk_layers, energies, args.sigma) / len(bulk_layers)

    potentials = np.linspace(-1.5, 1.5, args.sweep_points)
    sweep = sweep_surface_potential(
        potentials=potentials,
        n_layers=args.n_layers,
        t_bulk=args.t_bulk,
        m_bulk=args.m_bulk,
        surface_t_shift=args.t_shift,
        mu=0.0,
        sigma=args.sigma,
    )

    csv_path = save_sweep_to_csv(sweep, args.outdir / "afm_surface_sweep.csv")
    verify_sweep_csv(csv_path, expected_rows=len(potentials))

    peak_idx = int(np.argmax(np.abs(sweep["mz_surf"])))
    print("=== AFM Surface Symmetry-Breaking Sweep ===")
    print(f"Reference V_surf = {args.v_surf:+.2f} -> L0 m_z = {mz[0]:+.4f}, Total m_z = {np.sum(mz):+.4f}")
    print(
        f"Max |m_z(L0)| = {abs(sweep['mz_surf'][peak_idx]):.4f} "
        f"at V_surf = {sweep['potentials'][peak_idx]:+.2f}"
    )
    print(f"Verified CSV: {csv_path.resolve()} ({len(potentials)} rows)")

    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))

    layers = np.arange(args.n_layers)
    colors = ["#d9534f" if val > 0 else "#0275d8" for val in mz]
    axes[0].bar(layers, mz, color=colors, edgecolor="black", linewidth=0.7)
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_xticks(layers)
    axes[0].set_xticklabels([f"L{i}" for i in layers], rotation=35)
    axes[0].set_ylabel(r"Local Magnetization $m_z$ ($\mu_B$)")
    axes[0].set_title(f"Layer Profile (V_surf={args.v_surf:+.2f})")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    axes[1].plot(energies, dos_surf_up, color="#d9534f", lw=2.0, label="Surface L0 (↑)")
    axes[1].plot(energies, -dos_surf_dn, color="#0275d8", lw=2.0, label="Surface L0 (↓, -DOS)")
    axes[1].plot(energies, dos_bulk_up, color="#d9534f", lw=1.3, ls="--", alpha=0.8, label="Bulk/layer (↑)")
    axes[1].plot(energies, -dos_bulk_dn, color="#0275d8", lw=1.3, ls="--", alpha=0.8, label="Bulk/layer (↓, -DOS)")
    axes[1].axhline(0, color="black", linewidth=0.9)
    axes[1].axvline(0, color="gray", linestyle=":", linewidth=1.0, label=r"$E_F$")
    axes[1].set_xlabel(r"Energy $E - E_F$ ($t_{\mathrm{bulk}}$)")
    axes[1].set_ylabel("Projected DOS")
    axes[1].set_title("Spin-Resolved DOS: Surface vs. Bulk")
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=7.5, loc="upper right", ncol=2)

    axes[2].plot(sweep["potentials"], sweep["mz_surf"], color="#1f77b4", lw=2.2, label=r"Surface $m_z(L0)$")
    axes[2].plot(sweep["potentials"], sweep["mz_total"], color="#2ca02c", lw=1.8, ls="--", label=r"Slab total $\sum m_z$")
    axes[2].plot(sweep["potentials"], sweep["dos_asym_surf"], color="#ff7f0e", lw=1.6, ls=":", label="DOS asymmetry (L0)")
    axes[2].axvline(0.0, color="gray", linestyle=":", linewidth=1.0)
    axes[2].axhline(0.0, color="black", linewidth=0.9)
    axes[2].set_xlabel(r"Surface Potential $V_{\mathrm{surf}}$ ($t_{\mathrm{bulk}}$)")
    axes[2].set_ylabel("Signal Magnitude")
    axes[2].set_title("Sweep: Surface Signal vs. Potential")
    axes[2].grid(True, linestyle="--", alpha=0.35)
    axes[2].legend(fontsize=8, loc="best")

    plt.tight_layout()
    fig_path = args.outdir / "afm_surface_sweep.png"
    fig_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(fig_path, dpi=160)
    if not args.no_show:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
