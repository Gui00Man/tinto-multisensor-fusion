"""Kaggle, notebook 4 (CPU): ensemble XGBoost + rete, lisciatura spaziale, tabella finale.

Regole fissate in anticipo: ensemble = media semplice delle probabilità (pesi uguali);
lisciatura = media delle probabilità sui 16 punti di prova più vicini (incluso il punto).
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

# <<LIB>>


def trova(nome):
    return sorted(glob.glob(f"/kaggle/input/**/{nome}", recursive=True))[0]


W = "/kaggle/working"
M = np.load(trova("meta.npz"))
classe, blocco, xyz = M["classe"], M["blocco"], M["xyz"]
TE = np.load(trova("indici_test.npy"))
yt = classe[TE].astype(np.int64)
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)

P = {"XGB fusione+RGB": np.load(trova("prob_xgb_fusione_rgb.npy")).astype(np.float32),
     "XGB fusione": np.load(trova("prob_xgb_fusione.npy")).astype(np.float32),
     "XGB SWIR": np.load(trova("prob_xgb_swir.npy")).astype(np.float32),
     "XGB sintetico degradato": np.load(trova("prob_xgb_sint_degr.npy")).astype(np.float32),
     "Rete fusione (3 semi)": np.load(trova("prob_rete_fusione.npy")).astype(np.float32),
     "Rete SWIR": np.load(trova("prob_rete_swir.npy")).astype(np.float32)}
P["Ensemble rete + XGB (fusione)"] = 0.5 * (P["Rete fusione (3 semi)"] + P["XGB fusione+RGB"])
P["Ensemble rete + XGB (SWIR)"] = 0.5 * (P["Rete SWIR"] + P["XGB SWIR"])


def liscia(Q, passi=1):
    for _ in range(passi):
        Q = np.mean(Q[VT], axis=1)
    return Q


righe = []
etichette = {}
for nome in list(P):
    for lis, Q in [("", P[nome]), (" + lisciatura kNN", liscia(P[nome]))]:
        p = Q.argmax(1) + 1
        m = metriche(yt, p)
        ci = bootstrap_blocchi(yt, p, blocco[TE])
        r = dict(esperimento=nome + lis, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
                 mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
                 mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"])
        for j, c in enumerate(CLASSI):
            r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
        righe.append(r)
        np.save(f"{W}/confusione_insieme_{len(righe):02d}.npy", m["confusione"])
        etichette[nome + lis] = p.astype(np.int8)
        print(f"{nome + lis:50s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} mIoU {m['mIoU']:.3f}",
              flush=True)
pd.DataFrame(righe).to_csv(f"{W}/risultati_insieme.csv", index=False)
np.savez_compressed(f"{W}/etichette_test.npz", indici=TE, vero=yt.astype(np.int8),
                    **{f"e{i:02d}": v for i, v in enumerate(etichette.values())})
json.dump(list(etichette), open(f"{W}/nomi_etichette.json", "w"))
