import csv
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import eigh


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
        dos_asym_surf[idx] = np.trapezoid(dos_up - dos_dn, energies)

    return {
        "potentials": potentials,
        "mz_surf": mz_surf,
        "mz_total": mz_total,
        "dos_asym_surf": dos_asym_surf,
    }


def save_sweep_to_csv(sweep: dict[str, np.ndarray], filepath: str = "afm_surface_sweep.csv") -> Path:
    """
    Save surface potential sweep results to a CSV file with columns:
    potentials, mz_surf, mz_total, dos_asym_surf
    """
    out_path = Path(filepath)
    columns = ["potentials", "mz_surf", "mz_total", "dos_asym_surf"]
    rows = zip(*(sweep[col] for col in columns))

    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([f"{val:.8f}" for val in row])

    return out_path


def main():
    n_layers = 12
    v_ref = 0.35
    mz, (evals_up, evecs_up), (evals_dn, evecs_dn) = local_spin_density(
        n_layers=n_layers, surface_potential=v_ref, mu=0.0
    )

    # Energy grid and layer groups (Surface L0 vs. inner Bulk layers)
    energies = np.linspace(-3.5, 3.5, 600)
    sigma = 0.14
    bulk_layers = list(range(2, n_layers - 2))

    dos_surf_up = compute_spin_resolved_dos(evals_up, evecs_up, [0], energies, sigma)
    dos_surf_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, [0], energies, sigma)
    dos_bulk_up = compute_spin_resolved_dos(evals_up, evecs_up, bulk_layers, energies, sigma) / len(bulk_layers)
    dos_bulk_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, bulk_layers, energies, sigma) / len(bulk_layers)

    # Parameter sweep over surface_potential + CSV export
    potentials = np.linspace(-1.5, 1.5, 61)
    sweep = sweep_surface_potential(potentials, n_layers=n_layers, mu=0.0, sigma=sigma)
    csv_path = save_sweep_to_csv(sweep, "afm_surface_sweep.csv")

    peak_idx = int(np.argmax(np.abs(sweep["mz_surf"])))
    print("=== AFM Surface Symmetry-Breaking Sweep ===")
    print(f"Reference V_surf = {v_ref:+.2f} -> L0 m_z = {mz[0]:+.4f}, Total m_z = {np.sum(mz):+.4f}")
    print(
        f"Max |m_z(L0)| = {abs(sweep['mz_surf'][peak_idx]):.4f} "
        f"at V_surf = {sweep['potentials'][peak_idx]:+.2f}"
    )
    print(f"Saved sweep table to: {csv_path.resolve()}")

    # Three-panel figure: Layer profile, Spin-resolved DOS, and Surface potential sweep
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))

    # Panel 1: Layer-resolved magnetization
    layers = np.arange(n_layers)
    colors = ["#d9534f" if val > 0 else "#0275d8" for val in mz]
    axes[0].bar(layers, mz, color=colors, edgecolor="black", linewidth=0.7)
    axes[0].axhline(0, color="black", linewidth=0.9)
    axes[0].set_xticks(layers)
    axes[0].set_xticklabels([f"L{i}" for i in layers], rotation=35)
    axes[0].set_ylabel(r"Local Magnetization $m_z$ ($\mu_B$)")
    axes[0].set_title(f"Layer Profile (V_surf={v_ref:+.2f})")
    axes[0].grid(axis="y", linestyle="--", alpha=0.4)

    # Panel 2: Spin-resolved PDOS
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

    # Panel 3: Parameter sweep vs. surface_potential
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
    plt.savefig("afm_surface_sweep.png", dpi=160)
    plt.show()


if __name__ == "__main__":
    main()
