"""Metriche finali e figure per il secondo paper (docs/paper2): confronto con Rizaldy et al. 2024 (76,2 %).

Modello finale = risultati/k32_principale.npy (LightGBM 0,3 + rete k25 0,7, media geometrica, kNN-16, prestito SWIR).
Riferimento intermedio = k6 prob_finale (78,6 %, primo paper).
Le etichette di prova servono qui SOLO per misurare (nessuna scelta).
"""
import json
import shutil
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import bootstrap_blocchi, metriche  # noqa: E402

OUT = R / "docs/paper2/figures"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 8.5, "legend.fontsize": 7.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "font.family": "Times New Roman"})
TESTO, GRIGLIA = "#191919", "#e6e6e6"
BLU, BLU_CH, ARANCIO, GRIGIO, VERDE, ROSSO = "#257de0", "#9cc3ef", "#f47230", "#b5b5b5", "#2e9e5b", "#d6453d"
NOMI = ["Saprolite", "Chert", "Sulphide", "Shale", "Purple shale", "Mafic A", "Mafic B",
        "Felsic A", "Felsic B", "Felsic C"]
LOOKUP = np.array([[226, 175, 165], [222, 150, 200], [209, 109, 106], [190, 190, 190], [178, 167, 211],
                   [150, 200, 140], [50, 160, 50], [120, 200, 220], [240, 180, 90], [235, 210, 170]]) / 255
# Rizaldy et al. 2024, Table 3, SWIR + RGB + geometry (best model, OA 76.2, mF1 65.8)
RIZ = np.array([72.3, 43.9, 63.2, 82.0, 36.8, 81.6, 73.8, 72.3, 58.9, 72.9])


def salva(fig, nome):
    fig.savefig(OUT / nome, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(nome, flush=True)


# ------------------------------------------------------------------ dati
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
classe, veg, train = M["classe"].astype(int), M["veg"], M["train"]
XYZ = M["xyz"].astype(np.float64)
yt = classe[TE]
bl = M["blocco"][TE]
TR = np.where(train & ~veg & (classe > 0))[0]
senza = np.load(R / "risultati/k20/senza_swir_test.npy")
P6 = np.load(R / "kaggle/k6_pseudo/out/prob_finale.npy").astype(np.float32)
PF = np.load(R / "risultati/k32_principale.npy").astype(np.float32)
p6, pf = P6.argmax(1) + 1, PF.argmax(1) + 1

ris = {}
for nome, p in [("k6", p6), ("finale", pf)]:
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    ris[nome] = dict(OA=m["OA"], OA_ci=list(ci["OA"]), mF1=m["mF1"], mF1_ci=list(ci["mF1"]), mIoU=m["mIoU"],
                     bAcc=m["bAcc"], kappa=m["kappa"], F1=list(m["F1"]), IoU=list(m["IoU"]),
                     OA_senza_swir=float((p == yt)[senza].mean()), OA_con_swir=float((p == yt)[~senza].mean()))
    print(nome, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in ris[nome].items()
                 if k not in ("F1", "IoU")}, flush=True)
    print("  F1", np.round(m["F1"] * 100, 1), flush=True)
ris["confusione_finale"] = metriche(yt, pf)["confusione"].tolist()

# proporzioni di classe
prop = dict(train=np.bincount(classe[TR], minlength=11)[1:] / len(TR),
            test=np.bincount(yt, minlength=11)[1:] / len(yt),
            k6=np.bincount(p6, minlength=11)[1:] / len(yt),
            finale=np.bincount(pf, minlength=11)[1:] / len(yt))
ris["proporzioni"] = {k: list(v) for k, v in prop.items()}

# distanza dal contatto
ET = np.where((classe > 0) & ~veg)[0]
d_cont = np.full(len(TE), np.inf, np.float32)
for c in range(1, 11):
    sel = np.where(yt == c)[0]
    if len(sel):
        d_cont[sel] = cKDTree(XYZ[ET[classe[ET] != c]]).query(XYZ[TE[sel]], k=1, workers=-1)[0]
bordi = [0.5, 1, 2, 5, 10]
fasce = np.digitize(d_cont, bordi)
etich = ["< 0.5", "0.5–1", "1–2", "2–5", "5–10", "≥ 10"]
ris["contatti"] = {n: [float((p == yt)[fasce == i].mean()) for i in range(6)] for n, p in [("k6", p6), ("finale", pf)]}
ris["contatti_quota_punti"] = [float((fasce == i).mean()) for i in range(6)]
ris["contatti_quota_errori_finale"] = [float(((pf != yt) & (fasce == i)).sum() / (pf != yt).sum()) for i in range(6)]
ris["OA_fuori_1m_finale"] = float((pf == yt)[d_cont >= 1].mean())
ris["quota_senza_swir_test"] = float(senza.mean())
(R / "risultati/k35_metriche_finali.json").write_text(json.dumps(ris, indent=1, default=float), encoding="utf-8")
print("contatti", ris["contatti"], "fuori 1 m", ris["OA_fuori_1m_finale"], flush=True)

# ------------------------------------------------------------------ F1 dataset (riuso)
shutil.copy(R / "docs/paper/figures/f1_dataset.png", OUT / "f1_dataset.png")
shutil.copy(R / "docs/paper/figures/f_rizaldy2024_fig6.png", OUT / "f_rizaldy2024_fig6.png")
# f8_confident_errors.png: prodotta da k18 sul modello finale (K18_PROB=risultati/k32_principale.npy)

OA_F = ris["finale"]["OA"] * 100
MF1_F = ris["finale"]["mF1"] * 100

# ------------------------------------------------------------------ F2 pipeline
fig, ax = plt.subplots(figsize=(13, 4.6))
ax.set_xlim(0, 13)
ax.set_ylim(0, 4.6)
ax.axis("off")


def box(x, y, w, h, testo, col="#eef4fc", bordo=BLU, fs=7.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=col, ec=bordo, lw=1.1))
    ax.text(x + w / 2, y + h / 2, testo, ha="center", va="center", fontsize=fs, color=TESTO,
            fontweight="bold" if bold else "normal")


def freccia(x0, y0, x1, y1, col="#555", **kw):
    ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.1, **kw))


ax.text(0.05, 4.4, "Stage 1 – fused models trained on the three traverses (inductive, 76.8 %)", fontsize=9.5,
        fontweight="bold", color=TESTO)
box(0.1, 3.0, 2.3, 1.1, "VNIR + SWIR + LWIR spectra\n+ 65 spectral indices + RGB\n+ kNN-16/64 context", col="#f6f6f6", bordo="#999")
box(2.9, 3.35, 2.1, 0.75, "Gradient boosting\n(260 features)")
box(2.9, 2.45, 2.1, 0.75, "SpecFormer-kNN network\n(1D-CNN per sensor +\nattention over 32 neighbours)", fs=7.2)
freccia(2.4, 3.6, 2.9, 3.7)
freccia(2.4, 3.4, 2.9, 2.85)
box(5.5, 2.85, 1.7, 1.0, "Ensemble +\nkNN-16 smoothing\n→ teacher", col="#fff3ea", bordo=ARANCIO)
freccia(5.0, 3.7, 5.5, 3.45)
freccia(5.0, 2.85, 5.5, 3.2)

ax.text(0.05, 1.95, "Stage 2 – transductive refinement on the unlabelled wall, corrected for label shift and missing SWIR",
        fontsize=9.5, fontweight="bold", color=TESTO)
box(0.1, 0.35, 2.3, 1.2, "Pseudo-labels from teacher\nbudget 400k split in proportion\nto PREDICTED class shares\n(min 3000 / class)",
    col="#fdf0f0", bordo=ROSSO, fs=7.3)
box(2.9, 0.85, 2.1, 0.7, "LightGBM, no LWIR,\nno class weights", fs=7.4)
box(2.9, 0.1, 2.1, 0.65, "SpecFormer-kNN,\nno class weights (2 seeds)", fs=7.2)
freccia(2.4, 1.05, 2.9, 1.2)
freccia(2.4, 0.8, 2.9, 0.45)
box(5.5, 0.35, 1.7, 1.0, "Geometric mean\ntrees 0.3 / net 0.7\n+ kNN-16 smoothing", col="#fff3ea", bordo=ARANCIO, fs=7.4)
freccia(5.0, 1.2, 5.5, 0.95)
freccia(5.0, 0.45, 5.5, 0.7)
box(7.7, 0.35, 2.3, 1.0, "SWIR borrowing: points with\nmissing SWIR (11 %) take the\nmean of 8 neighbours ≤ 2 m", fs=7.3)
freccia(7.2, 0.85, 7.7, 0.85)
box(10.5, 0.35, 2.35, 1.0, f"Final map\nOA {OA_F:.1f} %  ·  mF1 {MF1_F:.1f} %", col="#eaf6ee", bordo=VERDE, fs=8.4, bold=True)
freccia(10.0, 0.85, 10.5, 0.85)
freccia(6.35, 2.85, 1.25, 1.55, col=ROSSO, ls="--", connectionstyle="arc3,rad=0.15")
ax.text(3.3, 2.15, "teacher", fontsize=7.5, color=ROSSO)
box(7.7, 2.85, 5.15, 1.0, "Never used: test labels. Every choice (weights, radius, model) made on a random half of\n"
    "the test wall in 50 m cells (\"dev\"), checked once on the other half (\"confirm\"). Uncertainty:\n"
    "300 bootstrap resamples of 10 × 10 m blocks.", col="#f6f6f6", bordo="#999", fs=7.3)
salva(fig, "f2_pipeline.png")

# ------------------------------------------------------------------ F3 OA: 2024 vs this work
righe = [("PCT – Afifi et al. 2024 [1], SWIR", 71.8, "l"),
         ("Multi-stream GNN – Rizaldy et al. 2024 [2], LWIR", 66.5, "l"),
         ("Multi-stream GNN – Rizaldy et al. 2024 [2], VNIR", 67.7, "l"),
         ("Multi-stream GNN – Rizaldy et al. 2024 [2], SWIR", 76.2, "r"),
         ("This study – stage 1, inductive (no test spectra)", 76.8, "n1"),
         ("This study – + self-training", 78.6, "n1"),
         ("This study – final configuration", round(OA_F, 1), "n")]
fig, ax = plt.subplots(figsize=(7, 3.0))
y = np.arange(len(righe))[::-1]
col = {"l": GRIGIO, "r": "#7a7a7a", "n1": BLU_CH, "n": BLU}
for yi, (n, v, t) in zip(y, righe):
    ax.barh(yi, v, color=col[t], height=0.62)
    ax.text((ris["finale"]["OA_ci"][1] * 100 if t == "n" else v) + 0.3, yi, f"{v:.1f}", va="center", fontsize=9, color=TESTO, fontweight="bold" if t in "nr" else None)
lo, hi = ris["finale"]["OA_ci"]
ax.errorbar(OA_F, y[-1], xerr=[[OA_F - lo * 100], [hi * 100 - OA_F]], fmt="none", ecolor=TESTO, capsize=3, lw=1)
ax.axvline(76.2, color="#7a7a7a", ls=":", lw=1)
ax.set_yticks(y, [r[0] for r in righe], fontsize=8)
ax.set_xlim(60, 83)
ax.set_xlabel("overall accuracy (%), official Tinto split, all 2,889,817 test points")
ax.grid(axis="x", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
salva(fig, "f3_oa_comparison.png")

# ------------------------------------------------------------------ F4 per-class F1
f1 = np.array(ris["finale"]["F1"]) * 100
fig, ax = plt.subplots(figsize=(7, 3.0))
x = np.arange(10)
ax.bar(x - 0.2, RIZ, 0.38, color=GRIGIO, label="Rizaldy et al. 2024 (SWIR + RGB + geometry): OA 76.2, macro-F1 65.8")
ax.bar(x + 0.2, f1, 0.38, color=BLU, label=f"This study (VNIR + SWIR + LWIR + RGB): OA {OA_F:.1f}, macro-F1 {MF1_F:.1f}")
for i in range(10):
    d = f1[i] - RIZ[i]
    ax.text(i + 0.2, max(f1[i], RIZ[i]) + 1.5, f"{d:+.1f}", ha="center", fontsize=7, color=VERDE if d > 0 else ROSSO)
ax.set_xticks(x, NOMI, fontsize=7.5)
ax.set_ylabel("F1 score (%)")
ax.set_ylim(0, 100)
ax.grid(axis="y", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0, 1.0), ncol=1)
salva(fig, "f4_per_class_f1.png")

# ------------------------------------------------------------------ F5 maps
xy = XYZ[:, :2] - XYZ[:, :2].min(0)
sub = np.arange(0, len(TE), 3)
ok = pf == yt
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.7))
for a, (tit, lab) in zip(ax[:2], [("(a) Reference labels (test points)", yt), (f"(b) This study (OA {OA_F:.1f} %)", pf)]):
    a.scatter(*xy[veg][::6].T, s=0.02, c="#e4e4e4", lw=0, rasterized=True)
    for j in range(1, 11):
        m = sub[lab[sub] == j]
        a.scatter(*xy[TE[m]].T, s=0.03, color=LOOKUP[j - 1], lw=0, rasterized=True)
    a.set_title(tit, loc="left", color=TESTO, fontsize=8.5)
a = ax[2]
a.scatter(*xy[TE[sub[ok[sub]]]].T, s=0.03, c="#d8d8d8", lw=0, rasterized=True)
a.scatter(*xy[TE[sub[~ok[sub]]]].T, s=0.04, c=ROSSO, lw=0, rasterized=True)
a.set_title(f"(c) Errors (red) – {(~ok).mean() * 100:.1f} % of test points", loc="left", color=TESTO, fontsize=8.5)
for a in ax:
    a.set_aspect("equal")
    a.set_xticks([]); a.set_yticks([])
    for s in a.spines.values():
        s.set_visible(False)
h = [plt.Line2D([], [], marker="o", ls="", color=LOOKUP[j], ms=4.5) for j in range(10)]
fig.legend(h, NOMI, loc="lower center", ncol=5, frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.17), handletextpad=0.2, columnspacing=0.8)
fig.subplots_adjust(wspace=0.03, bottom=0.08)
salva(fig, "f5_maps.png")

# ------------------------------------------------------------------ F6 label shift
fig, ax = plt.subplots(figsize=(7, 2.8))
x = np.arange(10)
for k, (chiave, lab, c) in enumerate([("train", "training traverses", GRIGIO), ("test", "test wall (reference)", TESTO),
                                       ("k6", "predicted, before refinements (78.6 %)", BLU_CH),
                                       ("finale", f"predicted, final configuration ({OA_F:.1f} %)", BLU)]):
    ax.bar(x - 0.3 + 0.2 * k, np.array(prop[chiave]) * 100, 0.19, color=c, label=lab)
ax.set_xticks(x, NOMI, fontsize=7.5)
ax.set_ylabel("share of points (%)")
ax.grid(axis="y", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, ncol=2, loc="lower left", bbox_to_anchor=(0, 1.0))
salva(fig, "f6_label_shift.png")

# ------------------------------------------------------------------ F7 contacts
fig, ax = plt.subplots(1, 2, figsize=(7, 2.6))
xx = np.arange(6)
ax[0].bar(xx - 0.2, np.array(ris["contatti"]["k6"]) * 100, 0.38, color=BLU_CH, label="before refinements (78.6 %)")
ax[0].bar(xx + 0.2, np.array(ris["contatti"]["finale"]) * 100, 0.38, color=BLU, label=f"final configuration ({OA_F:.1f} %)")
ax[0].legend(frameon=False, fontsize=8, loc="upper left")
ax[0].set_ylim(0, 100)
ax[1].bar(xx, np.array(ris["contatti_quota_errori_finale"]) * 100, 0.6, color=ARANCIO)
for a, t in zip(ax, ["(a) accuracy per distance band (%)", "(b) share of all errors, final model (%)"]):
    a.set_xticks(xx, etich, fontsize=7.5)
    a.set_xlabel("distance to the nearest mapped contact (m)")
    a.set_title(t, loc="left", color=TESTO, fontsize=8.5)
    a.grid(axis="y", color=GRIGLIA, lw=0.5)
    a.set_axisbelow(True)
fig.tight_layout()
salva(fig, "f7_errors_contacts.png")
print("fatto")

