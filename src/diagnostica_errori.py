"""Dove sbaglia il modello al 78,6 % (k6, ensemble giro 2 lisciato)? Analisi locale, solo descrittiva.

Per ogni punto di prova: distanza dal contatto geologico più vicino (punto etichettato di classe
diversa), ombreggiatura, inclinazione, distanza dal punto di addestramento più vicino.
Per ogni fascia: quota di punti, accuratezza, quota degli errori totali.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI  # noqa: E402

M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
classe, train, veg, xyz = M["classe"].astype(int), M["train"], M["veg"], M["xyz"].astype(np.float64)
ombra, nz = M["ombra"][TE].astype(np.float32), M["normale_z"][TE].astype(np.float32)
P = np.load(R / "kaggle/k6_pseudo/out/prob_finale.npy").astype(np.float32)
pred = P.argmax(1) + 1
yt = classe[TE]
ok = pred == yt
conf = P.max(1)
print(f"OA complessiva {ok.mean():.3f}  punti {len(TE)}  errori {(~ok).sum()}")

# distanza dal contatto: per ogni classe, albero dei punti etichettati di ALTRE classi (vegetazione esclusa)
ET = np.where((classe > 0) & ~veg)[0]
d_cont = np.full(len(TE), np.inf, np.float32)
for c in range(1, 11):
    altri = ET[classe[ET] != c]
    sel = np.where(yt == c)[0]
    if len(sel):
        d_cont[sel] = cKDTree(xyz[altri]).query(xyz[TE[sel]], k=1, workers=-1)[0]
    print(f"  contatti classe {c} fatti", flush=True)
TR = np.where(train & ~veg & (classe > 0))[0]
d_tr = cKDTree(xyz[TR]).query(xyz[TE], k=1, workers=-1)[0].astype(np.float32)


def fasce(nome, v, bordi, etichette=None):
    k = np.digitize(v, bordi)
    righe = []
    for i in range(len(bordi) + 1):
        m = k == i
        if m.sum() == 0:
            continue
        lab = etichette[i] if etichette else (f"< {bordi[0]}" if i == 0 else
                                              f">= {bordi[-1]}" if i == len(bordi) else f"{bordi[i-1]}–{bordi[i]}")
        righe.append(dict(fascia=lab, quota_punti=m.mean(), accuratezza=ok[m].mean(),
                          quota_errori=(~ok[m]).sum() / (~ok).sum()))
    T = pd.DataFrame(righe)
    print(f"\n== {nome}\n" + T.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
    T.insert(0, "variabile", nome)
    return T


tab = [fasce("distanza dal contatto geologico (m)", d_cont, [0.5, 1, 2, 5, 10]),
       fasce("distanza dal punto di addestramento più vicino (m)", d_tr, [5, 20, 50, 100, 200]),
       fasce("ombreggiatura (quantili)", ombra, list(np.quantile(ombra, [0.1, 0.25, 0.5, 0.75, 0.9]).round(3))),
       fasce("normale_z (|nz| quantili, 0=parete verticale)", np.abs(nz),
             list(np.quantile(np.abs(nz), [0.1, 0.25, 0.5, 0.75, 0.9]).round(3))),
       fasce("confidenza del modello", conf, [0.5, 0.7, 0.9, 0.97])]
pd.concat(tab).to_csv(R / "risultati/diagnostica_errori.csv", index=False)

# OA escludendo fasce attorno ai contatti (solo diagnostica)
print("\n== OA escludendo una fascia attorno ai contatti")
for b in [0, 0.5, 1, 2, 5]:
    m = d_cont >= b
    print(f"  fascia {b:>3} m: OA {ok[m].mean():.3f} su {m.mean():.1%} dei punti")

# per classe: accuratezza vicino (<2 m) e lontano dai contatti
print("\n== per classe: accuratezza entro 2 m dal contatto / oltre 2 m / quota punti entro 2 m")
for c in range(1, 11):
    m = yt == c
    v, l = m & (d_cont < 2), m & (d_cont >= 2)
    print(f"  {CLASSI[c-1]:13s} {ok[v].mean():.3f} / {ok[l].mean():.3f} / {v.sum() / m.sum():.1%}")

# confusioni principali: vicino o lontano dai contatti
print("\n== confusioni principali: quota entro 2 m dal contatto")
err = np.where(~ok)[0]
coppie = pd.Series(list(zip(yt[err], pred[err]))).value_counts().head(8)
for (a, b), n in coppie.items():
    m = (yt == a) & (pred == b)
    print(f"  {CLASSI[a-1]:>12s} -> {CLASSI[b-1]:12s} {n / len(err):5.1%} degli errori, "
          f"entro 2 m dal contatto: {(d_cont[m] < 2).mean():.1%}, dist. mediana {np.median(d_cont[m]):.1f} m")
np.save(R / "risultati/distanza_contatto_test.npy", d_cont)
