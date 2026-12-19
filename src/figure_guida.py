"""Figure originali per la guida in italiano (docs/guida_tinto.md)."""
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
import tinto_lib as T  # noqa: E402

D = R / "data/estratti/Tinto/tinto3D.hyc"
OUT = R / "docs/letteratura/figure"
OUT.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 9.5, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.edgecolor": "#888", "axes.labelcolor": "#333", "xtick.color": "#555",
                     "ytick.color": "#555", "font.family": "DejaVu Sans"})
TESTO, TESTO2, GRIGLIA = "#191919", "#666666", "#e6e6e6"
BLU, ARANCIO, GRIGIO = "#257de0", "#f47230", "#b5b5b5"
NOMI = ["Saprolite", "Chert", "Sulphide", "Shale", "Purple shale", "Mafic A", "Mafic B",
        "Felsic A", "Felsic B", "Felsic C"]
LOOKUP = np.array([[226, 175, 165], [222, 150, 200], [209, 109, 106], [190, 190, 190], [178, 167, 211],
                   [150, 200, 140], [50, 160, 50], [120, 200, 220], [240, 180, 90], [235, 210, 170]]) / 255
# colori più scuri per le linee (stessa tinta della convenzione del dataset)
LINEE = {"Saprolite": "#b0583f", "Chert": "#a8398a", "Shale": "#555555", "Mafic A": "#3c8a2e",
         "Felsic A": "#1f7fa3"}


def salva(fig, nome):
    fig.savefig(OUT / nome, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print(nome)


# ------------------------------------------------------------ g1: spettro elettromagnetico
def planck(l_um, Tk):
    l = l_um * 1e-6
    return 1 / l ** 5 / (np.exp(1.4388e-2 / (l * Tk)) - 1)


l = np.logspace(np.log10(0.3), np.log10(15), 600)
sole = planck(l, 5778) * (6.96e8 / 1.496e11) ** 2   # radianza solare che arriva a terra (senza atmosfera)
terra = planck(l, 300)
fig, ax = plt.subplots(2, 1, figsize=(10, 6.4), sharex=True, gridspec_kw=dict(height_ratios=[1.25, 1]))
a = ax[0]
a.loglog(l, sole / sole.max(), color=ARANCIO, lw=2)
a.loglog(l, terra / sole.max(), color=BLU, lw=2)
a.text(3.2, 0.12, "luce del Sole riflessa\ndalla superficie", color=ARANCIO, fontsize=9)
a.text(9.5, 0.03, "calore emesso\ndalla roccia (≈ 27 °C)", color=BLU, fontsize=9, ha="center")
a.set_ylim(1e-4, 30)
a.set_ylabel("energia relativa (scala log)")
a.set_title("Da dove arriva il segnale: riflessione (VNIR, SWIR) ed emissione termica (LWIR)",
            loc="left", color=TESTO, fontsize=10, pad=8)
for a in ax:
    for (x0, x1, nome, col) in [(0.504, 0.898, "VNIR", "#cfe3f7"), (1.005, 2.390, "SWIR", "#fde0c8"),
                                (7.85, 11.51, "LWIR", "#d9ecd3")]:
        a.axvspan(x0, x1, color=col, zorder=0)
    a.grid(color=GRIGLIA, lw=0.5, which="major")
for (x0, x1, nome) in [(0.504, 0.898, "VNIR\n0,50–0,90 µm"), (1.005, 2.390, "SWIR\n1,0–2,4 µm"),
                       (7.85, 11.51, "LWIR\n7,9–11,5 µm")]:
    ax[0].text(np.sqrt(x0 * x1), 2.5, nome, ha="center", va="bottom", fontsize=8.5, color=TESTO,
               fontweight="bold")
a = ax[1]
a.set_yticks([])
a.set_ylim(0, 6.2)
a.spines["left"].set_visible(False)
eventi = [(0.65, 5.2, "Fe³⁺ (ematite, goethite)\npendenza rossa e banda ~0,9 µm", "#b0583f"),
          (1.0, 3.7, "Fe²⁺ (clorite, pirosseni)\nbanda larga ~1,0 µm", "#6b4c9a"),
          (1.4, 2.2, "H₂O / OH\n1,4 e 1,9 µm\n(in parte coperte dall'atmosfera)", "#257de0"),
          (2.2, 5.2, "Al–OH 2,20 µm\n(muscovite, caolinite)", "#1f7fa3"),
          (2.26, 0.6, "Fe–OH 2,25 µm (clorite, epidoto)\nMg–OH 2,33 µm (clorite, anfiboli)", "#3c8a2e"),
          (9.0, 3.6, "Si–O: picchi \"reststrahlen\"\n8–10 µm (quarzo, feldspati,\nsilicati in genere)", "#a8398a")]
for x, y, t, c in eventi:
    a.plot([x, x], [0, y - 0.15], color=c, lw=1.3)
    a.text(x, y, t, color=c, fontsize=8, ha="center", va="bottom")
a.plot([2.33, 2.33], [0, 0.45], color="#3c8a2e", lw=1.3)   # Mg-OH
a.plot([1.9, 1.9], [0, 2.05], color="#257de0", lw=1.3)     # H2O 1,9 µm
a.set_xlim(0.3, 15)
a.set_xlabel("lunghezza d'onda (µm, scala logaritmica)")
a.set_xticks([0.4, 0.5, 0.7, 1, 1.5, 2, 2.5, 4, 7, 10, 14])
a.get_xaxis().set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))
a.set_title("Cosa si \"vede\" in ogni intervallo: le principali bande diagnostiche dei minerali",
            loc="left", color=TESTO, fontsize=10)
fig.tight_layout()
salva(fig, "g1_spettro_elettromagnetico.png")

# ------------------------------------------------------- g2: spettri reali medi per classe
def scala(p):
    m = re.search(r"reflectance scale factor = ([\d.]+)", open(p).read())
    return float(m.group(1)) if m else 65535.0


E = T.etichette(D)
c = E["classe"]
rng = np.random.default_rng(0)
scelte = ["Saprolite", "Chert", "Shale", "Mafic A", "Felsic A"]
fig, ax = plt.subplots(1, 3, figsize=(12, 3.8), gridspec_kw=dict(width_ratios=[1, 2.2, 1.6]))
for k, (s, titolo, unita) in enumerate([("vnir", "VNIR (riflettanza)", "nm"), ("swir", "SWIR (riflettanza)", "nm"),
                                        ("lwir", "LWIR (emissività, unità del file)", "nm")]):
    p = T.leggi_ply(D / f"real.hyc/{s}.ply")
    w = T.lunghezze_onda(p)
    hdr = D / f"real.hyc/{s}.hdr"
    sc = scala(hdr) if hdr.exists() else (255451.69 if s == "lwir" else 65535.0)
    chiavi = [kk for kk in p if kk.startswith("scalar_")]
    for nome in scelte:
        j = NOMI.index(nome) + 1
        idx = np.sort(rng.choice(np.where(E["train"] & ~E["veg"] & (c == j))[0], 3000, replace=False))
        S = np.stack([np.asarray(p[kk][kk])[idx] for kk in chiavi], 1).astype(np.float32) / sc
        S[S == 0] = np.nan
        med = np.nanmedian(S, 0)
        if s == "swir":  # bande d'acqua: interrompe la linea
            med[(w > 1340) & (w < 1460)] = np.nan
            med[(w > 1790) & (w < 1960)] = np.nan
        ax[k].plot(w, med, color=LINEE[nome], lw=1.6, label=nome)
    ax[k].set_title(titolo, loc="left", color=TESTO, fontsize=10)
    ax[k].set_xlabel("lunghezza d'onda (nm)")
    ax[k].grid(color=GRIGLIA, lw=0.5)
for x, t, dx in [(2200, "Al-OH", -70), (2250, "Fe-OH", 0), (2335, "Mg-OH", 70)]:
    ax[1].axvline(x, color="#999", lw=0.8, ls="--")
    ax[1].text(x + dx, ax[1].get_ylim()[1], t, fontsize=7, color=TESTO2, ha="center", va="bottom")
ax[0].set_ylabel("mediana sui punti di addestramento")
ax[2].legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.0, 1.0))
fig.tight_layout()
salva(fig, "g2_spettri_classi_reali.png")

# ---------------------------------------------------------- g3: pseudo-etichette su Tinto
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
P = np.load(R / "kaggle/k6_pseudo/out/prob_finale.npy").astype(np.float32)
xy = M["xyz"][:, :2]
conf, lab = P.max(1), P.argmax(1)
sel = []
for j in range(10):
    i = np.where((lab == j) & (conf >= 0.9))[0]
    sel.append(rng.choice(i, min(40000, len(i)), replace=False))
sel = np.concatenate(sel)
fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
sub = np.arange(0, len(TE), 6)
TR = np.where(M["train"] & ~M["veg"] & (M["classe"] > 0))[0]
for a in ax:
    a.scatter(*xy[TE[sub]].T, s=0.1, c="#ececec", lw=0, rasterized=True)
    a.set_aspect("equal")
    a.set_xticks([]), a.set_yticks([])
    for sp in a.spines.values():
        sp.set_visible(False)
ax[0].scatter(*xy[TR[::3]].T, s=0.25, c=LOOKUP[M["classe"][TR[::3]] - 1], lw=0, rasterized=True)
ax[0].set_title("1. Etichette vere: solo 3 transetti\n(298 mila punti, 9 %)", loc="left", fontsize=9.5)
sc = ax[1].scatter(*xy[TE[sub]].T, s=0.15, c=conf[sub], cmap="viridis", vmin=0.3, vmax=1, lw=0, rasterized=True)
ax[1].set_title("2. Il modello \"insegnante\" prevede tutta la parete:\ncolore = sicurezza (probabilità massima)", loc="left", fontsize=9.5)
cb = fig.colorbar(sc, ax=ax[1], fraction=0.035, pad=0.01)
cb.set_label("probabilità", fontsize=8)
s2 = sel[::2]
ax[2].scatter(*xy[TE[s2]].T, s=0.25, c=LOOKUP[lab[s2]], lw=0, rasterized=True)
ax[2].scatter(*xy[TR[::3]].T, s=0.25, c=LOOKUP[M["classe"][TR[::3]] - 1], lw=0, rasterized=True)
ax[2].set_title("3. Si aggiungono come \"pseudo-etichette\" i punti\ncon probabilità ≥ 0,9 (max 40 000 per classe)", loc="left", fontsize=9.5)
h = [plt.Line2D([], [], marker="o", ls="", color=LOOKUP[j], ms=5) for j in range(10)]
fig.legend(h, NOMI, loc="lower center", ncol=10, frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout()
salva(fig, "g3_pseudo_etichette.png")

# ----------------------------------------------------------------- g4: confronto risultati
righe = [("Afifi et al. 2024 – PCT, solo SWIR", 71.8, "lett"),
         ("Rizaldy et al. 2024 – multi-stream, SWIR + RGB + geometria", 76.2, "lett"),
         ("Noi – XGBoost, 3 sensori + RGB + contesto", 74.2, "noi"),
         ("Noi – rete SpecFormer-kNN, 3 sensori", 73.5, "noi"),
         ("Noi – ensemble rete + XGBoost + lisciatura", 76.8, "noi"),
         ("Noi – + pseudo-etichette (2 giri)", 78.6, "noi")]
fig, ax = plt.subplots(figsize=(9.5, 3.6))
y = np.arange(len(righe))[::-1]
for yi, (n, v, t) in zip(y, righe):
    ax.barh(yi, v, color=GRIGIO if t == "lett" else BLU, height=0.62)
    ax.text(v + 0.3, yi, f"{v:.1f}".replace(".", ","), va="center", fontsize=9, color=TESTO)
ax.set_yticks(y, [r[0] for r in righe], fontsize=8.8)
ax.set_xlim(60, 84)
ax.set_xlabel("accuratezza globale (OA, %) su tutti i 2,89 milioni di punti di prova")
ax.grid(axis="x", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
ax.set_title("Risultati su tutti i punti di prova (stessa divisione ufficiale di Tinto)", loc="left", color=TESTO, fontsize=10)
fig.tight_layout()
salva(fig, "g4_confronto_tutti_i_punti.png")

fig, ax = plt.subplots(figsize=(9.5, 1.9))
righe2 = [("Wu et al. 2026 – MGDC (SWIR + RGB + geometria)", 80.93, "lett"), ("Noi – pseudo-etichette", 78.2, "noi")]
y = np.arange(2)[::-1]
for yi, (n, v, t) in zip(y, righe2):
    ax.barh(yi, v, color=GRIGIO if t == "lett" else BLU, height=0.55)
    ax.text(v + 0.3, yi, f"{v:.1f}".replace(".", ","), va="center", fontsize=9, color=TESTO)
ax.set_yticks(y, [r[0] for r in righe2], fontsize=8.8)
ax.set_xlim(60, 84)
ax.set_xlabel("OA (%) con il protocollo MGDC: 1024 punti campionati da ciascuno dei 195 blocchi di 50 m")
ax.grid(axis="x", color=GRIGLIA, lw=0.5)
ax.set_axisbelow(True)
fig.tight_layout()
salva(fig, "g5_confronto_protocollo_mgdc.png")

# ------------------------------------------------------ g6: errori vs distanza dal contatto
d = pd.read_csv(R / "risultati/diagnostica_errori.csv")
d = d[d.variabile.str.startswith("distanza dal contatto")]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.2))
ax[0].bar(range(len(d)), d.accuratezza * 100, color=BLU)
ax[1].bar(range(len(d)), d.quota_errori * 100, color=ARANCIO)
for a, t in zip(ax, ["accuratezza (%) per fascia di distanza", "quota degli errori totali (%)"]):
    a.set_xticks(range(len(d)), [f.replace("–", "–") for f in d.fascia], fontsize=8.5)
    a.set_xlabel("distanza dal contatto geologico più vicino (m)")
    a.set_title(t, loc="left", color=TESTO, fontsize=10)
    a.grid(axis="y", color=GRIGLIA, lw=0.5)
    a.set_axisbelow(True)
fig.tight_layout()
salva(fig, "g6_errori_distanza_contatto.png")
