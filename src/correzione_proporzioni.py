"""Correzione a posteriori delle proporzioni di classe (Saerens et al., 2002), in locale.

Regole fissate prima di guardare il risultato:
- priore "efficace" di addestramento = n_c * w_c, con w_c = (N/n_c)^0,5 (i pesi di classe usati
  in addestramento) -> proporzionale a sqrt(n_c);
- EM non supervisionato sulle probabilità di prova: pi <- media_i q_i, q_i ∝ p_i * pi / p_tr,
  fino a convergenza (max 200 iterazioni); nessuna etichetta di prova usata;
- modello principale: ensemble (rete + XGB fusione+RGB) corretto, poi lisciatura kNN16;
- variante di sensibilità: priore di addestramento = n_c (ignorando i pesi).
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI, bootstrap_blocchi, metriche  # noqa: E402

M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
classe, train, veg, blocco, xyz = M["classe"], M["train"], M["veg"], M["blocco"], M["xyz"]
TR = np.where(train & ~veg & (classe > 0))[0]
yt = classe[TE].astype(np.int64)
n_tr = np.bincount(classe[TR].astype(int), minlength=11)[1:].astype(float)
Pr = np.load(R / "kaggle/k3_rete/out/prob_rete_fusione.npy").astype(np.float32)
Px = np.load(R / "kaggle/k2_esperimenti/out/prob_xgb_fusione_rgb.npy").astype(np.float32)
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)


def em(P, p_tr, iterazioni=200, tol=1e-6):
    p_tr = p_tr / p_tr.sum()
    pi = p_tr.copy()
    for it in range(iterazioni):
        Q = P * (pi / p_tr)
        Q /= Q.sum(1, keepdims=True)
        nuovo = Q.mean(0)
        if np.abs(nuovo - pi).max() < tol:
            break
        pi = nuovo
    return Q.astype(np.float32), pi, it + 1


def liscia(Q):
    return np.mean(Q[VT], axis=1)


righe = []


def valuta(nome, Q):
    p = Q.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
    righe.append(r)
    np.save(R / f"risultati/confusione_proporzioni_{len(righe):02d}.npy", m["confusione"])
    print(f"{nome:58s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f}", flush=True)


vero = np.bincount(yt, minlength=11)[1:] / len(yt)
stime = {}
for nome, P in [("Rete", Pr), ("XGB", Px), ("Ensemble", 0.5 * (Pr + Px))]:
    valuta(f"{nome}", P)
    valuta(f"{nome} + lisciatura", liscia(P))
    for etichetta, p_tr in [("priore sqrt(n)", np.sqrt(n_tr)), ("priore n", n_tr)]:
        Q, pi, it = em(P, p_tr)
        stime[f"{nome}, {etichetta}"] = pi
        print(f"  EM {nome} {etichetta}: {it} iterazioni", flush=True)
        valuta(f"{nome} + correzione ({etichetta})", Q)
        valuta(f"{nome} + correzione ({etichetta}) + lisciatura", liscia(Q))

pd.DataFrame(righe).to_csv(R / "risultati/risultati_proporzioni.csv", index=False)
T = pd.DataFrame(stime, index=CLASSI)
T["vero test (solo diagnostica)"] = vero
T["addestramento"] = n_tr / n_tr.sum()
T.to_csv(R / "risultati/proporzioni_stimate.csv")
print((T * 100).round(1).to_string())
