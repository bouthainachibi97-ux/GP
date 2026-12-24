import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from afm_surface_symmetry import (
    local_spin_density,
    compute_spin_resolved_dos,
    sweep_surface_potential,
)

st.set_page_config(page_title="AFM Surface Symmetry-Breaking", layout="wide")
st.title("AFM Surface Symmetry-Breaking Simulator")
st.caption("Tight-binding prototype for Chalmers PhD application (REF 2026-0533)")

# --- Sidebar Controls ---
st.sidebar.header("Parameters")
n_layers = st.sidebar.slider("Number of layers (n_layers)", min_value=4, max_value=30, value=12, step=2)
t_bulk = st.sidebar.slider("Bulk hopping (t_bulk)", 0.5, 2.0, 1.0, 0.05)
m_bulk = st.sidebar.slider("AFM exchange field (m_bulk)", 0.1, 1.5, 0.65, 0.05)
v_surf = st.sidebar.slider("Surface potential (V_surf)", -1.5, 1.5, 0.35, 0.05)
t_shift = st.sidebar.slider("Surface hopping shift (t_shift)", -0.5, 0.5, -0.15, 0.05)
sigma = st.sidebar.slider("DOS broadening (sigma)", 0.05, 0.4, 0.14, 0.01)
sweep_points = st.sidebar.slider("Sweep points", 21, 121, 61, 10)

# --- Calculations ---
mz, (evals_up, evecs_up), (evals_dn, evecs_dn) = local_spin_density(
    n_layers=n_layers,
    t_bulk=t_bulk,
    m_bulk=m_bulk,
    surface_potential=v_surf,
    surface_t_shift=t_shift,
    mu=0.0,
)

energies = np.linspace(-3.5, 3.5, 600)
bulk_layers = list(range(2, n_layers - 2))

dos_surf_up = compute_spin_resolved_dos(evals_up, evecs_up, [0], energies, sigma)
dos_surf_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, [0], energies, sigma)
dos_bulk_up = compute_spin_resolved_dos(evals_up, evecs_up, bulk_layers, energies, sigma) / len(bulk_layers)
dos_bulk_dn = compute_spin_resolved_dos(evals_dn, evecs_dn, bulk_layers, energies, sigma) / len(bulk_layers)

potentials = np.linspace(-1.5, 1.5, sweep_points)
sweep = sweep_surface_potential(
    potentials=potentials,
    n_layers=n_layers,
    t_bulk=t_bulk,
    m_bulk=m_bulk,
    surface_t_shift=t_shift,
    mu=0.0,
    sigma=sigma,
)

# --- Metrics ---
col1, col2, col3 = st.columns(3)
col1.metric("Surface L0 m_z", f"{mz[0]:+.4f}")
col2.metric("Total Slab m_z", f"{np.sum(mz):+.4f}")
peak_idx = int(np.argmax(np.abs(sweep["mz_surf"])))
col3.metric("Max |m_z(L0)| in Sweep", f"{abs(sweep['mz_surf'][peak_idx]):.4f}", f"at V_surf={sweep['potentials'][peak_idx]:+.2f}")

# --- Plots ---
fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.7))

layers = np.arange(n_layers)
colors = ["#d9534f" if val > 0 else "#0275d8" for val in mz]
axes[0].bar(layers, mz, color=colors, edgecolor="black", linewidth=0.7)
axes[0].axhline(0, color="black", linewidth=0.9)
axes[0].set_xticks(layers)
axes[0].set_xticklabels([f"L{i}" for i in layers], rotation=35)
axes[0].set_ylabel(r"Local Magnetization $m_z$ ($\mu_B$)")
axes[0].set_title(f"Layer Profile (V_surf={v_surf:+.2f})")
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
axes[2].axvline(v_surf, color="red", linestyle=":", linewidth=1.2, label="Current V_surf")
axes[2].axhline(0.0, color="black", linewidth=0.9)
axes[2].set_xlabel(r"Surface Potential $V_{\mathrm{surf}}$ ($t_{\mathrm{bulk}}$)")
axes[2].set_ylabel("Signal Magnitude")
axes[2].set_title("Sweep: Surface Signal vs. Potential")
axes[2].grid(True, linestyle="--", alpha=0.35)
axes[2].legend(fontsize=8, loc="best")

plt.tight_layout()
st.pyplot(fig)
plt.close(fig)

# --- Sweep Table & CSV Download ---
df = pd.DataFrame(sweep)
st.subheader("Sweep Data")
st.dataframe(df, use_container_width=True)
st.download_button(
    label="Download afm_surface_sweep.csv",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="afm_surface_sweep.csv",
    mime="text/csv",
)
