"""A (locale, CPU leggera): gli errori "sicuri" lontani dai contatti sono colpa del modello o dell'etichetta?

Errori considerati: modello finale (prob_finale, 78,6 %), confidenza >= 0,97, distanza dal contatto >= 5 m.
Per le coppie (classe vera -> classe predetta) più frequenti si confrontano tre gruppi:
  V = punti corretti della classe vera, P = punti corretti della classe predetta, E = gli errori.
Misura: per ogni punto di E, lo spettro (indici spettrali standardizzati) è più vicino al baricentro di V
o di P? Lo stesso per i punti di V (controllo). Figura: spettri SWIR mediani dei tre gruppi.
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI  # noqa: E402

OUT = R / os.environ.get("K18_OUT", "risultati/k18")
OUT.mkdir(parents=True, exist_ok=True)
NOMI = ["Saprolite", "Chert", "Sulphide", "Shale", "Purple shale", "Mafic A", "Mafic B", "Felsic A", "Felsic B", "Felsic C"]
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
TR = np.where(M["train"] & ~M["veg"] & (M["classe"] > 0))[0]
yt = M["classe"][TE].astype(int)
P = np.load(R / os.environ.get("K18_PROB", "kaggle/k6_pseudo/out/prob_finale.npy")).astype(np.float32)
pred, conf = P.argmax(1) + 1, P.max(1)
d_cont = np.load(R / "risultati/distanza_contatto_test.npy")
assert len(d_cont) == len(TE)

nomi = json.load(open(R / "kaggle/k1_prepara/out/nomi_grandezze.json"))
sel = [i for i, n in enumerate(nomi) if "@" not in n and ("pc" not in n or n.split("pc")[-1] in "12345")
       and not n.startswith("lwir_pc")]
G = np.load(R / "kaggle/k1_prepara/out/grandezze_real.npy", mmap_mode="r")
X = np.asarray(G[TE][:, sel], np.float32)
Xtr = np.asarray(G[TR][:, sel], np.float32)
mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6
X = (X - mu) / sd
print("indici usati:", len(sel))

lontano = d_cont >= 5
err = (pred != yt) & (conf >= 0.97) & lontano
giusti = (pred == yt) & lontano
tot_err = (pred != yt).sum()
print(f"errori sicuri e lontani: {err.sum()} = {err.sum() / tot_err:.1%} di tutti gli errori")
coppie = pd.Series(list(zip(yt[err], pred[err]))).value_counts().head(6)
righe = []
for (v, p), n in coppie.items():
    E, Vg, Pg = np.where(err & (yt == v) & (pred == p))[0], np.where(giusti & (yt == v))[0], np.where(giusti & (yt == p))[0]
    cv, cp = np.median(X[Vg], 0), np.median(X[Pg], 0)
    def piu_vicino_a_p(idx):
        return float((((X[idx] - cp) ** 2).sum(1) < ((X[idx] - cv) ** 2).sum(1)).mean())
    rng = np.random.default_rng(0)
    Vs = rng.choice(Vg, min(len(Vg), 50000), replace=False)
    righe.append(dict(vera=NOMI[v - 1], predetta=NOMI[p - 1], n_errori=int(n), quota_errori_sicuri=n / err.sum(),
                      errori_piu_simili_alla_predetta=piu_vicino_a_p(E),
                      controllo_corretti_della_vera_simili_alla_predetta=piu_vicino_a_p(Vs)))
T = pd.DataFrame(righe)
T.to_csv(OUT / "coppie_errori_sicuri.csv", index=False)
print(T.to_string(index=False, float_format=lambda x: f"{x:.2f}"))

# figura: spettri SWIR mediani per le 3 coppie principali
WL = np.array(json.load(open(R / "risultati/lunghezze_swir.json")))
F = np.load(R / "kaggle/k1_prepara/out/forma_swir_real.npy", mmap_mode="r")
plt.rcParams.update({"font.family": "Times New Roman", "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=False)
for a, ((v, p), n) in zip(ax, list(coppie.items())[:3]):
    for gruppo, col, et in [(np.where(giusti & (yt == v))[0], "#257de0", f"correct {NOMI[v - 1]}"),
                            (np.where(giusti & (yt == p))[0], "#2e9e5b", f"correct {NOMI[p - 1]}"),
                            (np.where(err & (yt == v) & (pred == p))[0], "#d6453d", f"errors: {NOMI[v - 1]} → {NOMI[p - 1]}")]:
        g = np.sort(np.random.default_rng(1).choice(gruppo, min(len(gruppo), 20000), replace=False))
        S = np.exp(np.asarray(F[TE[g]], np.float32))
        a.plot(WL, np.median(S, 0), color=col, lw=1.1, label=et)
    lettera = "abc"[list(coppie.index).index((v, p))]
    a.set_title(f"({lettera}) {NOMI[v - 1]} → {NOMI[p - 1]}, n = {n:,}", fontsize=8.5, loc="left")
    a.set_xlabel("wavelength (nm)")
    a.grid(color="#e6e6e6", lw=0.5)
    a.legend(frameon=False, fontsize=6.5, loc="lower left")
ax[0].set_ylabel("SWIR reflectance / mean (median)")
fig.tight_layout()
fig.savefig(R / os.environ.get("K18_FIG", "docs/paper/figures/f11_confident_errors.png"), dpi=300, bbox_inches="tight")
print("figura salvata")
