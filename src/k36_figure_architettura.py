"""Figure del paper 2: confronto delle architetture (Rizaldy 2024 vs questo lavoro), fusione dei sensori, progressione.
Disegni originali (nessuna figura altrui copiata); i numeri di Rizaldy vengono dal loro testo (Remote Sensing 16, 2336).
Dimensioni pensate per la stampa (larghezza colonna circa 6,5 pollici), carattere Times come il testo."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np

R = Path(__file__).resolve().parents[1]
OUT = R / "docs/paper2/figures"
plt.rcParams.update({"font.size": 8.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "font.family": "Times New Roman"})
TESTO, GRIGLIA = "#191919", "#e6e6e6"
BLU, BLU_CH, ARANCIO, GRIGIO, VERDE, ROSSO = "#257de0", "#9cc3ef", "#f47230", "#b5b5b5", "#2e9e5b", "#d6453d"


def salva(fig, nome):
    fig.savefig(OUT / nome, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(nome)


# ------------------------------------------------------------- architectures
fig, ax = plt.subplots(figsize=(7.2, 5.6))
ax.set_xlim(0, 10)
ax.set_ylim(0, 7.8)
ax.axis("off")
FS = 7.6


def box(x, y, w, h, t, col="#eef4fc", bordo=BLU, fs=FS, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06", fc=col, ec=bordo, lw=0.9))
    ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=fs, color=TESTO,
            fontweight="bold" if bold else "normal", linespacing=1.15)


def fr(x0, y0, x1, y1, col="#555", **kw):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=0.8, shrinkA=0, shrinkB=0, **kw))


G, GB = "#f3f3f3", "#8a8a8a"
# (a) Rizaldy et al. 2024
ax.text(0.02, 7.55, "(a) Rizaldy et al. 2024: multi-stream graph network, one hyperspectral sensor per model",
        fontsize=9, fontweight="bold", color=TESTO)
ax.text(0.02, 7.2, "Input: random 50 × 50 m blocks of 4096 points; trained end-to-end on the labelled traverses",
        fontsize=7.6, color="#555", style="italic")
righe = [("One sensor (raw bands):\nSWIR, VNIR or LWIR", "EdgeConv stream +\n3D-CNN along bands"),
         ("RGB colour", "EdgeConv stream"),
         ("28 geometric\ndescriptors", "EdgeConv stream")]
for (a, b), y in zip(righe, [6.2, 5.35, 4.5]):
    box(0.05, y, 1.95, 0.68, a, col=G, bordo=GB)
    box(2.35, y, 1.75, 0.68, b, col=G, bordo=GB)
    fr(2.0, y + 0.34, 2.35, y + 0.34, GB)
    fr(4.1, y + 0.34, 4.45, 5.69, GB)
box(4.45, 5.2, 1.4, 0.98, "Concatenation\n(intermediate\nfusion)", col=G, bordo=GB)
box(6.2, 5.2, 1.6, 0.98, "3 shared EdgeConv\nblocks with\nshortcuts", col=G, bordo=GB)
fr(5.85, 5.69, 6.2, 5.69, GB)
box(8.15, 5.05, 1.8, 1.28, "Per-point class\n\nOA 76.2 % (SWIR)", col="#e9e9e9", bordo="#555", fs=8, bold=True)
fr(7.8, 5.69, 8.15, 5.69, GB)

# (b) This study
ax.text(0.02, 3.95, "(b) This study: fusion of all sensors, two model families, self-training",
        fontsize=9, fontweight="bold", color=BLU)
ax.text(0.02, 3.6, "Input: each point and its 32 (network) or 16 / 64 (trees) nearest neighbours in 3D",
        fontsize=7.6, color="#555", style="italic")
ys = [2.75, 2.12, 1.49]
for t, y in zip(["VNIR, 51 bands", "SWIR, 141 bands", "LWIR, 126 bands"], ys):
    box(0.05, y, 1.45, 0.5, t, col="#f6f6f6", bordo="#999")
    box(1.8, y, 1.15, 0.5, "1D-CNN")
    fr(1.5, y + 0.25, 1.8, y + 0.25)
    fr(2.95, y + 0.25, 3.25, 2.1)
box(0.05, 0.15, 1.45, 1.05, "65 spectral\nindices + RGB", col="#f6f6f6", bordo="#999")
box(1.8, 0.62, 1.15, 0.5, "MLP")
fr(1.5, 0.87, 1.8, 0.87)
fr(2.95, 0.87, 3.25, 1.75)
box(3.25, 1.45, 1.35, 1.25, "Concatenation\n+ modality\ndropout\n→ token / point", col="#fff3ea", bordo=ARANCIO)
box(4.95, 1.55, 1.45, 1.05, "Attention over\n32 neighbours\n(2 Transformer\nlayers)")
fr(4.6, 2.07, 4.95, 2.07)
box(4.95, 0.05, 1.45, 1.15, "LightGBM on\n260 features\n(indices, PCA,\nkNN context)")
fr(1.5, 0.35, 4.95, 0.45)
box(6.75, 0.8, 1.35, 1.2, "Decision fusion\n(geometric\nmean) + kNN\nsmoothing", col="#fff3ea", bordo=ARANCIO)
fr(6.4, 2.07, 6.75, 1.6)
fr(6.4, 0.62, 6.75, 1.15)
box(6.75, 2.55, 1.35, 0.85, "Pseudo-labels\non the wall\n(proportional)", col="#fdf0f0", bordo=ROSSO)
fr(7.42, 2.0, 7.42, 2.55, ROSSO)
fr(6.75, 2.97, 5.68, 2.6, ROSSO, ls="--")
ax.text(5.55, 3.05, "retrain", fontsize=7, color=ROSSO, ha="center")
box(8.45, 0.8, 1.5, 1.2, "Final map\n(+ SWIR\nimputation)\nOA 79.7 %", col="#eaf6ee", bordo=VERDE, fs=8, bold=True)
fr(8.1, 1.4, 8.45, 1.4)
salva(fig, "f9_architectures.png")

# ------------------------------------------------------------- fusion: single sensor vs fused
sens = ["VNIR", "SWIR", "LWIR", "VNIR+SWIR", "All three", "All three\n+ RGB"]
xg = [60.6, 69.2, 39.7, 72.6, 72.6, 74.2]
riz = {"VNIR": 67.7, "SWIR": 76.2, "LWIR": 66.5}
fig, ax = plt.subplots(figsize=(7, 2.9))
x = np.arange(len(sens))
ax.bar(x, xg, 0.55, color=[BLU_CH] * 3 + [BLU] * 3, label="This study: gradient boosting, traverses only (inductive)")
for i, v in enumerate(xg):
    ax.text(i, v + 0.9, f"{v:.1f}", ha="center", fontsize=7.5)
for i, s in enumerate(sens[:3]):
    ax.plot([i - 0.32, i + 0.32], [riz[s]] * 2, color="#555", lw=1.8)
    ax.text(i + 0.35, riz[s], f"{riz[s]:.1f}", va="center", fontsize=7.5, color="#555")
ax.plot([], [], color="#555", lw=1.8, label="Rizaldy et al. 2024: same sensor + RGB + geometry")
ax.axhline(79.7, color=VERDE, ls="--", lw=1)
ax.text(5.45, 80.6, "final configuration, 79.7", fontsize=7.5, color=VERDE, ha="right")
ax.set_xticks(x, sens, fontsize=7.5)
ax.set_ylabel("OA (%)")
ax.set_ylim(30, 86)
ax.grid(axis="y", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left", bbox_to_anchor=(0, 1.0))
salva(fig, "f10_fusion.png")

# ------------------------------------------------------------- progression (waterfall)
passi = [("Rizaldy et al. 2024 (SWIR)", 76.2),
         ("Stage 1: fused ensemble (inductive)", 76.8),
         ("+ self-training", 78.55),
         ("+ no class-weight prior", 78.70),
         ("+ SWIR imputation", 78.91),
         ("+ geometric fusion (weight 0.3)", 79.04),
         ("+ trees without LWIR", 79.28),
         ("+ proportional pseudo-labels, trees", 79.35),
         ("+ LightGBM instead of XGBoost", 79.60),
         ("+ proportional pseudo-labels, network", 79.66)]
fig, ax = plt.subplots(figsize=(7, 3.3))
y = np.arange(len(passi))[::-1]
prev = None
for yi, (n, v) in zip(y, passi):
    if prev is None:
        ax.barh(yi, v - 74, left=74, color="#7a7a7a", height=0.6)
    elif n.startswith("Stage"):
        ax.barh(yi, v - 74, left=74, color=BLU_CH, height=0.6)
    else:
        ax.barh(yi, v - prev, left=prev, color=VERDE, height=0.6)
    ax.text(v + 0.05, yi, f"{v:.2f}" if prev is not None and not n.startswith("Stage") else f"{v:.1f}",
            va="center", fontsize=7.5)
    prev = v
ax.set_yticks(y, [p[0] for p in passi], fontsize=7.8)
ax.set_xlim(74, 80.6)
ax.set_xlabel("Overall accuracy (%), all test points")
ax.grid(axis="x", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
salva(fig, "f11_progression.png")
