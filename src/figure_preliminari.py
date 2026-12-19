"""Prime figure: mappa delle litologie, spettri veri vs sintetici, confronto dei modelli."""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import tinto_lib as T

R = Path(__file__).resolve().parents[1]
D = R / "data/estratti/Tinto/tinto3D.hyc"
OUT = R / "figure"
OUT.mkdir(exist_ok=True)
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "font.family": "DejaVu Sans"})
TESTO, TESTO2, GRIGLIA = "#191919", "#666666", "#e6e6e6"
BLU, ARANCIO, GRIGIO = "#257de0", "#f47230", "#b5b5b5"
NOMI = ["Saprolite", "Chert", "Sulphide", "Shale", "Purple shale", "Mafic A", "Mafic B",
        "Felsic A", "Felsic B", "Felsic C"]
# colori della convenzione del dataset (class lookup di labels_complete.hdr), resi più saturi
LOOKUP = np.array([[226, 175, 165], [222, 150, 200], [209, 109, 106], [190, 190, 190], [178, 167, 211],
                   [150, 200, 140], [50, 160, 50], [120, 200, 220], [240, 180, 90], [235, 210, 170]]) / 255

E = T.etichette(D)
c, xyz = E["classe"], E["xyz"]
xy = xyz[:, :2] - xyz[:, :2].min(0)

# ------------------------------------------------------------------ 1) mappa
fig, ax = plt.subplots(1, 2, figsize=(11, 5.2), gridspec_kw=dict(width_ratios=[1, 1]))
sub = np.arange(0, len(c), 4)
for k in (0, 1):
    a = ax[k]
    a.scatter(*xy[sub][E["veg"][sub]].T, s=0.15, c="#d9d9d9", lw=0, rasterized=True)
    for j in range(1, 11):
        m = sub[(c[sub] == j)]
        if k == 1:
            m = m[E["train"][m]]
        a.scatter(*xy[m].T, s=0.15 if k == 0 else 0.4, color=LOOKUP[j - 1], lw=0, rasterized=True)
    if k == 1:
        a.scatter(*xy[sub][~E["train"][sub] & ~E["veg"][sub]].T, s=0.15, c="#efefef", lw=0, rasterized=True, zorder=0)
    a.set_aspect("equal")
    a.set_xlabel("Easting (m, relative)")
    a.grid(color=GRIGLIA, lw=0.5)
    a.set_axisbelow(True)
ax[0].set_ylabel("Northing (m, relative)")
ax[0].set_title("Ground-truth lithology (10 classes)", loc="left", color=TESTO, fontsize=10)
ax[1].set_title("Training split: the three bench traverses (9 % of points)", loc="left", color=TESTO, fontsize=10)
h = [plt.Line2D([], [], marker="o", ls="", color=LOOKUP[j], ms=6) for j in range(10)]
h.append(plt.Line2D([], [], marker="o", ls="", color="#d9d9d9", ms=6))
fig.legend(h, NOMI + ["Vegetation (excluded)"], loc="lower center", ncol=6, frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, -0.06))
fig.subplots_adjust(bottom=0.08, wspace=0.12)
fig.savefig(OUT / "fig1_mappa_litologie.png", dpi=170, bbox_inches="tight")
plt.close(fig)
print("fig1")


# ------------------------------------------------- 2) spettri SWIR veri vs sintetici
def scala(p):
    m = re.search(r"reflectance scale factor = ([\d.]+)", open(p).read())
    return float(m.group(1)) if m else 65535.0


ok = ~E["veg"] & (c > 0)
idx = np.sort(np.random.default_rng(0).choice(np.where(ok)[0], 150000, replace=False))
ci = c[idx]
SP = {}
for v in ["real", "synth"]:
    p = T.leggi_ply(D / f"{v}.hyc/swir.ply")
    w = T.lunghezze_onda(p)
    S = T.spettri(p, scala(D / f"{v}.hyc/swir.hdr"))[idx]
    SP[v] = S / np.nanmean(S, 1, keepdims=True)   # forma: si toglie la luminosità
classi = [1, 6, 7, 8, 10]
fig, ax = plt.subplots(1, 5, figsize=(12, 3.3), sharey=True)
gap = np.r_[False, np.diff(w) > 30]           # interruzioni (bande d'acqua tolte)
for a, j in zip(ax, classi):
    for v, col, nome in [("real", BLU, "Real"), ("synth", ARANCIO, "Synthetic twin")]:
        Q = SP[v][ci == j]
        med = np.nanmedian(Q, 0)
        lo, hi = np.nanpercentile(Q, [25, 75], axis=0)
        for seg in np.split(np.arange(len(w)), np.where(gap)[0]):
            a.fill_between(w[seg], lo[seg], hi[seg], color=col, alpha=0.15, lw=0)
            a.plot(w[seg], med[seg], color=col, lw=2, label=nome if seg[0] == 0 else None)
    for x0 in (2200, 2260, 2340):
        a.axvline(x0, color="#999", lw=0.6, ls=":")
    a.set_title(NOMI[j - 1], loc="left", color=TESTO, fontsize=10)
    a.set_xlabel("Wavelength (nm)")
    a.grid(axis="y", color=GRIGLIA, lw=0.5)
ax[0].set_ylabel("Reflectance / spectrum mean")
ax[0].legend(frameon=False, loc="lower left", fontsize=8)
ax[2].text(2205, 0.42, "Al-OH", fontsize=7, color=TESTO2, rotation=90)
ax[2].text(2265, 0.42, "Fe-OH", fontsize=7, color=TESTO2, rotation=90)
ax[2].text(2345, 0.42, "Mg-OH", fontsize=7, color=TESTO2, rotation=90)
fig.suptitle("SWIR spectra of the same points: real data vs synthetic twin (median, IQR shaded)",
             x=0.01, ha="left", fontsize=10.5, color=TESTO)
fig.tight_layout()
fig.savefig(OUT / "fig2_spettri_vero_sintetico.png", dpi=170)
plt.close(fig)
print("fig2")

# ------------------------------------------------- 3) confronto modelli (risultati k2)
r = pd.read_csv(R / "kaggle/k2_esperimenti/out/risultati.csv")
scelti = [("VNIR | spettro + grandezze + contesto", "VNIR"),
          ("LWIR | spettro + grandezze + contesto", "LWIR"),
          ("SWIR | spettro (PCA)", "SWIR, spectrum only"),
          ("SWIR | spettro + grandezze", "SWIR + spectral features"),
          ("SWIR | spettro + grandezze + contesto", "SWIR + features + context"),
          ("MLP spettro intero | SWIR", "SWIR, MLP on full spectrum"),
          ("FUSIONE VNIR+SWIR | + contesto", "Fusion VNIR+SWIR"),
          ("FUSIONE VNIR+SWIR+LWIR | + contesto", "Fusion VNIR+SWIR+LWIR"),
          ("FUSIONE + RGB | + contesto", "Fusion + RGB"),
          ("DEGRADATO + VERO -> vero | fusione + contesto", "Fusion, real + synthetic train"),
          ("SINTETICO DEGRADATO -> vero | fusione + contesto", "Synthetic only → real")]
d = r.set_index("esperimento").loc[[s for s, _ in scelti]]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
yy = np.arange(len(scelti))[::-1]
fus = np.array(["Fusion" in n for _, n in scelti])
col = np.where(fus, BLU, GRIGIO)
ax.barh(yy, d["OA"] * 100, height=0.62, color=col)
ax.errorbar(d["OA"] * 100, yy, xerr=[(d["OA"] - d["OA_lo"]) * 100, (d["OA_hi"] - d["OA"]) * 100],
            fmt="none", ecolor="#444", lw=1, capsize=2)
for yv, v, hi in zip(yy, d["OA"] * 100, d["OA_hi"] * 100):
    ax.text(hi + 0.8, yv, f"{v:.1f}", va="center", fontsize=8, color=TESTO, zorder=5,
            bbox=dict(fc="white", ec="none", pad=0.6))
for x0, nome, ha, dx in [(71.8, "Afifi et al. 2024, best (SWIR) ", "right", -0.4),
                         (76.2, " Rizaldy et al. 2024, best (SWIR)", "left", 0.4)]:
    ax.axvline(x0, color="#333", lw=0.8, ls="--")
    ax.text(x0 + dx, len(scelti) - 0.35, nome, fontsize=7.5, color=TESTO2, ha=ha, va="bottom")
ax.set_yticks(yy, [n for _, n in scelti])
ax.set_xlabel("Overall accuracy on the official test split (%), 95 % CI from 10 m spatial-block bootstrap")
ax.set_xlim(0, 100)
ax.grid(axis="x", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
ax.set_title("XGBoost / MLP results, 2.89 M test points (deep network still running)",
             loc="left", color=TESTO, fontsize=10, pad=26)
fig.tight_layout()
fig.savefig(OUT / "fig3_confronto_modelli.png", dpi=170)
print("fig3")
