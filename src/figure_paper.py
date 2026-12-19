"""Figures for the English paper (docs/paper/figures)."""
import shutil
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
OUT = R / "docs/paper/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "font.family": "DejaVu Sans"})
TESTO, GRIGLIA = "#191919", "#e6e6e6"
BLU, ARANCIO, GRIGIO, VERDE, ROSSO = "#257de0", "#f47230", "#b5b5b5", "#2e9e5b", "#d6453d"
NOMI = ["Saprolite", "Chert", "Sulphide", "Shale", "Purple shale", "Mafic A", "Mafic B",
        "Felsic A", "Felsic B", "Felsic C"]
LOOKUP = np.array([[226, 175, 165], [222, 150, 200], [209, 109, 106], [190, 190, 190], [178, 167, 211],
                   [150, 200, 140], [50, 160, 50], [120, 200, 220], [240, 180, 90], [235, 210, 170]]) / 255


def salva(fig, nome):
    fig.savefig(OUT / nome, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(nome)


# --------------------------------------------------------------- F1: dataset (riuso)
shutil.copy(R / "figure/fig1_mappa_litologie.png", OUT / "f1_dataset.png")
shutil.copy(R / "docs/letteratura/figure/rizaldy2024_remotesensing_fig06.png", OUT / "f_rizaldy2024_fig6.png")

# --------------------------------------------------------------- F2: architecture
fig, ax = plt.subplots(figsize=(13, 6.4))
ax.set_xlim(0, 13)
ax.set_ylim(-0.75, 6.4)
ax.axis("off")


def box(x, y, w, h, testo, col="#eef4fc", bordo=BLU, fs=8.3, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08",
                                fc=col, ec=bordo, lw=1.1))
    ax.text(x + w / 2, y + h / 2, testo, ha="center", va="center", fontsize=fs, color=TESTO,
            fontweight="bold" if bold else "normal")


def freccia(x0, y0, x1, y1, col="#555"):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1))


ax.text(0.05, 6.15, "(a) SpecFormer-kNN: per-point multi-sensor encoder + attention over 32 spatial neighbours",
        fontsize=10, color=TESTO, fontweight="bold")
ingressi = [("VNIR spectrum\n51 bands, 0.5–0.9 µm", "1D-CNN encoder\n(3 conv blocks) → 64"),
            ("SWIR spectrum\n141 bands, 1.0–2.4 µm", "1D-CNN encoder\n(3 conv blocks) → 64"),
            ("LWIR spectrum\n126 bands, 7.7–11.8 µm", "1D-CNN encoder\n(3 conv blocks) → 64"),
            ("Hand-crafted features\n65 spectral indices + RGB", "MLP\n→ 64")]
ys = [5.05, 4.25, 3.45, 2.65]
for (a, b), y in zip(ingressi, ys):
    box(0.1, y, 1.85, 0.62, a, col="#f6f6f6", bordo="#999", fs=7.6)
    box(2.25, y, 1.55, 0.62, b, fs=7.6)
    freccia(1.95, y + 0.31, 2.25, y + 0.31)
    freccia(3.8, y + 0.31, 4.25, 3.96)
box(4.25, 3.35, 1.6, 1.25, "Concatenate\n+ modality dropout\n(p = 0.15 per stream)\n→ linear 128", col="#fff3ea", bordo=ARANCIO, fs=7.6)
box(6.25, 3.35, 1.75, 1.25, "Token per point\n(centre + 32 nearest\nneighbours in 3D)\n+ relative position\nencoding (Δx, Δy, Δz, d, n_z)", fs=7.3)
freccia(5.85, 3.97, 6.25, 3.97)
box(8.4, 3.35, 1.6, 1.25, "2 × Transformer\nencoder layers\n(4 heads, d = 128)", fs=7.8)
freccia(8.0, 3.97, 8.4, 3.97)
box(10.4, 3.85, 1.25, 0.75, "Head on\ncentre token\n→ 10 classes", col="#eaf6ee", bordo=VERDE, fs=7.5)
box(10.4, 2.75, 1.25, 0.75, "Auxiliary head\n(point only,\nweight 0.3)", col="#f6f6f6", bordo="#999", fs=7.3)
freccia(10.0, 4.1, 10.4, 4.2)
freccia(5.05, 3.35, 10.4, 3.1, col="#999")
ax.text(11.8, 4.22, "P_net", fontsize=8.5, color=VERDE, va="center")

ax.text(0.05, 1.95, "(b) Fusion with gradient boosting, spatial smoothing and two rounds of confidence-filtered self-training",
        fontsize=10, color=TESTO, fontweight="bold")
box(0.1, 0.55, 2.0, 1.0, "XGBoost on 260 features\n(PCA-12 per sensor, indices,\nRGB, kNN-16/64 context)", fs=7.4)
box(0.1, -0.05, 2.0, 0.5, "SpecFormer-kNN (a)", fs=7.6)
ax.annotate("", (2.35,-0.05),(2.36,-0.05))
box(2.6, 0.25, 1.5, 1.0, "Average of\nclass probabilities\n(P_xgb + P_net)/2", col="#fff3ea", bordo=ARANCIO, fs=7.4)
freccia(2.1, 1.05, 2.6, 0.85)
freccia(2.1, 0.2, 2.6, 0.6)
box(4.55, 0.25, 1.55, 1.0, "kNN-16 smoothing\nin 3D on the\ntest cloud", fs=7.6)
freccia(4.1, 0.75, 4.55, 0.75)
box(6.6, 0.25, 2.15, 1.0, "Pseudo-labels on test points:\nconfidence ≥ 0.90,\n≤ 40 000 per class", col="#fdf0f0", bordo=ROSSO, fs=7.4)
freccia(6.1, 0.75, 6.6, 0.75)
box(9.25, 0.25, 1.75, 1.0, "Retrain both models\non true + pseudo labels\n(2 rounds)", fs=7.4)
freccia(8.75, 0.75, 9.25, 0.75)
box(11.45, 0.25, 1.45, 1.0, "Final map\nOA 78.6 %", col="#eaf6ee", bordo=VERDE, fs=8.2, bold=True)
freccia(11.0, 0.75, 11.45, 0.75)
ax.annotate("", (2.35, -0.05), (10.1, 0.25), arrowprops=dict(arrowstyle="-|>", color=ROSSO, lw=1.0, ls="--",
                                                           connectionstyle="arc3,rad=-0.12"))
ax.text(6.4, -0.62, "round 2: the round-1 ensemble becomes the teacher", fontsize=7.4, color=ROSSO, ha="center")
salva(fig, "f2_architecture.png")

# --------------------------------------------------------------- F3: maps
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"].astype(np.float64)
xy = xyz[:, :2] - xyz[:, :2].min(0)
yt = M["classe"][TE].astype(int)
P0 = np.load(R / "kaggle/k6_pseudo/out/prob_finale.npy").astype(np.float32)
pred = P0.argmax(1) + 1
Px_swir = None
sub = np.arange(0, len(TE), 3)
fig, ax = plt.subplots(1, 3, figsize=(15, 4.9))
for a, (tit, lab) in zip(ax[:2], [("(a) Reference labels (test points)", yt), ("(b) This work: prediction (OA 78.6 %)", pred)]):
    a.scatter(*xy[M["veg"]][::6].T, s=0.1, c="#e4e4e4", lw=0, rasterized=True)
    for j in range(1, 11):
        m = sub[lab[sub] == j]
        a.scatter(*xy[TE[m]].T, s=0.12, color=LOOKUP[j - 1], lw=0, rasterized=True)
    a.set_title(tit, loc="left", color=TESTO, fontsize=10)
ok = pred == yt
a = ax[2]
a.scatter(*xy[TE[sub[ok[sub]]]].T, s=0.12, c="#d8d8d8", lw=0, rasterized=True)
a.scatter(*xy[TE[sub[~ok[sub]]]].T, s=0.18, c=ROSSO, lw=0, rasterized=True)
a.set_title("(c) Errors (red) – 21.4 % of test points", loc="left", color=TESTO, fontsize=10)
for a in ax:
    a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color=LOOKUP[j], ms=6) for j in range(10)]
fig.legend(h, NOMI, loc="lower center", ncol=10, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 0.1))
fig.subplots_adjust(wspace=0.03, bottom=0.08)
salva(fig, "f3_maps.png")

# zoom on the felsic / sulphide sector
fig, ax = plt.subplots(1, 3, figsize=(15, 4.6))
zona = (xy[TE, 0] > 220) & (xy[TE, 0] < 520) & (xy[TE, 1] > 150) & (xy[TE, 1] < 560)
zi = np.where(zona)[0]
for a, (tit, lab) in zip(ax[:2], [("(a) Reference labels", yt), ("(b) This work", pred)]):
    for j in range(1, 11):
        m = zi[lab[zi] == j]
        a.scatter(*xy[TE[m]].T, s=0.35, color=LOOKUP[j - 1], lw=0, rasterized=True)
    a.set_title(tit, loc="left", color=TESTO, fontsize=10)
a = ax[2]
a.scatter(*xy[TE[zi[ok[zi]]]].T, s=0.35, c="#d8d8d8", lw=0, rasterized=True)
a.scatter(*xy[TE[zi[~ok[zi]]]].T, s=0.45, c=ROSSO, lw=0, rasterized=True)
a.set_title(f"(c) Errors (red) – accuracy in this sector {ok[zi].mean() * 100:.1f} %", loc="left", color=TESTO, fontsize=10)
for a in ax:
    a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
fig.legend(h, NOMI, loc="lower center", ncol=10, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.03))
fig.subplots_adjust(wspace=0.03, bottom=0.08)
salva(fig, "f4_maps_zoom.png")

# --------------------------------------------------------------- F5: per-class F1 vs Rizaldy
nostro = [0.783, 0.372, 0.743, 0.842, 0.318, 0.827, 0.742, 0.728, 0.658, 0.767]
riz_swir = [72.3, 43.9, 63.2, 82.0, 36.8, 81.6, 73.8, 72.3, 58.9, 72.9]
fig, ax = plt.subplots(figsize=(10, 3.4))
x = np.arange(10)
ax.bar(x - 0.2, riz_swir, 0.38, color=GRIGIO, label="Rizaldy et al. 2024, best model (SWIR + RGB + geometry), mF1 65.8")
ax.bar(x + 0.2, np.array(nostro) * 100, 0.38, color=BLU, label="This work (VNIR + SWIR + LWIR + RGB), mF1 67.8")
for i in range(10):
    d = nostro[i] * 100 - riz_swir[i]
    ax.text(i + 0.2, nostro[i] * 100 + 1.2, f"{d:+.1f}", ha="center", fontsize=7.6, color=VERDE if d > 0 else ROSSO)
ax.set_xticks(x, NOMI, fontsize=8.5)
ax.set_ylabel("F1 score (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2)
salva(fig, "f5_per_class_f1.png")

# --------------------------------------------------------------- F6: OA comparison
righe = [("PCT (Afifi et al. 2024), SWIR", 71.8, "lett"),
         ("Rizaldy et al. 2024, LWIR + RGB + geometry", 66.5, "lett"),
         ("Rizaldy et al. 2024, VNIR + RGB + geometry", 67.7, "lett"),
         ("Rizaldy et al. 2024, SWIR + RGB + geometry", 76.2, "lett"),
         ("This work – XGBoost, 3 sensors + RGB", 74.2, "noi"),
         ("This work – SpecFormer-kNN, 3 seeds", 73.5, "noi"),
         ("This work – ensemble + kNN smoothing", 76.8, "noi"),
         ("This work – + self-training (2 rounds)", 78.6, "noi")]
fig, ax = plt.subplots(figsize=(9.5, 3.6))
y = np.arange(len(righe))[::-1]
for yi, (n, v, t) in zip(y, righe):
    ax.barh(yi, v, color=GRIGIO if t == "lett" else BLU, height=0.62)
    ax.text(v + 0.3, yi, f"{v:.1f}", va="center", fontsize=9, color=TESTO)
ax.set_yticks(y, [r[0] for r in righe], fontsize=8.8)
ax.set_xlim(60, 82)
ax.set_xlabel("overall accuracy (%) on the official Tinto test split")
ax.grid(axis="x", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
salva(fig, "f6_oa_comparison.png")

# --------------------------------------------------------------- F7: sensor ablation
sens = ["VNIR", "SWIR", "LWIR", "VNIR+SWIR", "SWIR+LWIR", "VNIR+LWIR", "all three", "all three + RGB"]
xg = [60.6, 69.2, 39.7, 72.6, 68.0, 62.7, 72.6, 74.2]
fig, ax = plt.subplots(figsize=(9.5, 3.0))
x = np.arange(len(sens))
ax.bar(x, xg, 0.6, color=[GRIGIO] * 3 + ["#9cc3ef"] * 3 + [BLU] * 2)
for i, v in enumerate(xg):
    ax.text(i, v + 0.8, f"{v:.1f}", ha="center", fontsize=8.5)
ax.set_xticks(x, sens, fontsize=8.5)
ax.set_ylabel("OA (%)")
ax.set_ylim(30, 82)
ax.grid(axis="y", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
salva(fig, "f7_sensor_ablation.png")

# --------------------------------------------------------------- F8: errors vs distance to contact
d = pd.read_csv(R / "risultati/diagnostica_errori.csv")
d = d[d.variabile.str.startswith("distanza dal contatto")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.1))
etich = [f.replace(">=", "≥ ").replace("<", "< ") for f in d.fascia]
ax[0].bar(range(len(d)), d.accuratezza * 100, color=BLU)
ax[1].bar(range(len(d)), d.quota_errori * 100, color=ARANCIO)
for a, t in zip(ax, ["(a) accuracy per distance band (%)", "(b) share of all errors (%)"]):
    a.set_xticks(range(len(d)), etich, fontsize=8.5)
    a.set_xlabel("distance to the nearest mapped contact (m)")
    a.set_title(t, loc="left", color=TESTO, fontsize=10)
    a.grid(axis="y", color=GRIGLIA, lw=0.5)
    a.set_axisbelow(True)
fig.tight_layout()
salva(fig, "f8_errors_contacts.png")

# --------------------------------------------------------------- F9: synthetic -> real
fr = [1, 5, 20]
solo = [np.mean([30.5, 26.7, 41.0]), np.mean([57.3, 51.0, 55.8]), np.mean([68.9, 68.6, 68.0])]
mix = [np.mean([34.1, 26.8, 37.6]), np.mean([47.2, 47.8, 51.4]), np.mean([65.3, 63.7, 64.8])]
fig, ax = plt.subplots(figsize=(6.2, 3.2))
ax.plot(fr, solo, "o-", color=BLU, lw=2, ms=7, label="real labels only")
ax.plot(fr, mix, "s-", color=ARANCIO, lw=2, ms=7, label="real + degraded synthetic twin")
ax.axhline(6.3, color=GRIGIO, ls="--", lw=1.2)
ax.text(1.05, 8.5, "synthetic only → real: 6.3 %", fontsize=8, color="#666")
ax.set_xscale("log")
ax.set_xticks(fr, [f"{f} %" for f in fr])
ax.set_xlabel("fraction of the real training labels used")
ax.set_ylabel("OA on real test (%)")
ax.set_ylim(0, 80)
ax.grid(color=GRIGLIA, lw=0.5)
ax.legend(frameon=False, fontsize=8.5, loc="lower right")
salva(fig, "f9_synthetic.png")
