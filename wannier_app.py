import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

from wannier_slab_demo import evaluate_wannier_fidelity

st.set_page_config(page_title="Wannier-Like Truncation Demo", layout="wide")
st.title("Wannier-Like Slab Truncation & Fidelity Demo")
st.caption("Lightweight localization & band-RMSE prototype (Chalmers REF 2026-0533)")

# --- Sidebar Parameters ---
st.sidebar.header("Parameters")
n_layers = st.sidebar.slider("Number of layers", 4, 24, 12, 2)
t_bulk = st.sidebar.slider("Bulk hopping (t_bulk)", 0.5, 2.0, 1.0, 0.05)
m_bulk = st.sidebar.slider("AFM exchange field (m_bulk)", 0.1, 1.5, 0.65, 0.05)
v_surf = st.sidebar.slider("Surface potential (V_surf)", -1.5, 1.5, 0.35, 0.05)
t_shift = st.sidebar.slider("Surface hopping shift (t_shift)", -0.5, 0.5, -0.15, 0.05)
t_nnn = st.sidebar.slider("Next-nearest hopping (t_nnn)", 0.0, 0.4, 0.12, 0.02)
max_r = st.sidebar.slider("Max truncation range to test", 1, 5, 3, 1)

ranges = tuple(range(0, max_r + 1))

# --- Run Evaluation ---
rows = evaluate_wannier_fidelity(
    n_layers=n_layers,
    t_bulk=t_bulk,
    m_bulk=m_bulk,
    surface_potential=v_surf,
    surface_t_shift=t_shift,
    next_nearest_t=t_nnn,
    max_ranges=ranges,
)
df = pd.DataFrame(rows)

# --- Metrics ---
best_row = df.iloc[-1]
c1, c2, c3 = st.columns(3)
c1.metric("Max R_max Tested", f"{int(best_row['max_range'])} layers")
c2.metric("Band RMSE (at max R)", f"{best_row['band_rmse']:.5f}")
c3.metric("Surface DOS L1 Error", f"{best_row['surface_dos_l1_err']:.5f}")

# --- Convergence Plot ---
fig, ax1 = plt.subplots(figsize=(8.0, 4.0))
ax1.plot(df["max_range"], df["band_rmse"], marker="o", lw=2.0, color="#1f77b4", label="Band RMSE")
ax1.set_xlabel("Truncation range R_max (layers)")
ax1.set_ylabel("Band RMSE (model units)", color="#1f77b4")
ax1.set_xticks(df["max_range"])
ax1.grid(True, linestyle="--", alpha=0.4)

ax2 = ax1.twinx()
ax2.plot(df["max_range"], df["surface_dos_l1_err"], marker="s", lw=1.8, ls="--", color="#d9534f", label="Surface DOS L1 error")
ax2.set_ylabel("Surface DOS L1 error", color="#d9534f")

plt.title("Localization & Truncation Convergence")
fig.tight_layout()
st.pyplot(fig)
plt.close(fig)

# --- Table & Download ---
st.subheader("Fidelity Metrics Table")
st.dataframe(df, use_container_width=True)
st.download_button(
    label="Download wannier_fidelity.csv",
    data=df.to_csv(index=False).encode("utf-8"),
    file_name="wannier_fidelity.csv",
    mime="text/csv",
)
