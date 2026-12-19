"""B (locale, CPU, 6 core): il LWIR (pixel 1,2 m) peggiora i confini?

XGBoost con lo stesso insieme di k6 giro 2 (veri + pseudo, seme 2) e stessi iperparametri, con e senza
le colonne LWIR. Confronto dell'accuratezza per fascia di distanza dal contatto (< 0,5, 0,5-1, 1-2, 2-5, >= 5 m)
e dell'ensemble con la rete giro 2. Analisi descrittiva: nessuna scelta di modello.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import SENSORI  # noqa: E402

T0 = time.time()
OUT = R / "risultati/k19"
OUT.mkdir(parents=True, exist_ok=True)
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
classe, train, test, veg = M["classe"], M["train"], M["test"], M["veg"]
xyz = M["xyz"].astype(np.float64)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso /= peso.mean()
d_cont = np.load(R / "risultati/distanza_contatto_test.npy")
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)
K6 = R / "kaggle/k6_pseudo/out"
P_xgb1, P_rete1, P_rete2 = (np.load(K6 / f).astype(np.float32) for f in
                            ["prob_xgb_giro1.npy", "prob_rete_giro1.npy", "prob_rete_giro2.npy"])
Q = np.mean((0.5 * (P_xgb1 + P_rete1))[VT], axis=1)
rng = np.random.default_rng(2)
conf, lab = Q.max(1), Q.argmax(1)
sc = []
for c in range(10):
    i = np.where((lab == c) & (conf >= 0.90))[0]
    if len(i) > 40000:
        i = rng.choice(i, 40000, replace=False)
    sc.append(i)
s = np.concatenate(sc)
IDX = np.concatenate([TR, TE[s]])
LAB = np.concatenate([y_all[TR], lab[s] + 1])

nomi = json.load(open(R / "kaggle/k1_prepara/out/nomi_grandezze.json"))
G = np.load(R / "kaggle/k1_prepara/out/grandezze_real.npy", mmap_mode="r")
bordi = [0, 0.5, 1, 2, 5, np.inf]
righe = []
for nome, sensori in [("con LWIR (VNIR+SWIR+LWIR+RGB)", SENSORI + ["rgb"]), ("senza LWIR (VNIR+SWIR+RGB)", ["vnir", "swir", "rgb"])]:
    cols = np.array([i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in sensori])
    X = np.empty((len(xyz), len(cols)), np.float32)
    for a in range(0, len(xyz), 300000):
        X[a:a + 300000] = np.asarray(G[a:a + 300000][:, cols], np.float32)
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            tree_method="hist", objective="multi:softprob", random_state=2, max_bin=128, n_jobs=6)
    clf.fit(X[IDX], LAB - 1, sample_weight=peso[LAB - 1])
    Xte = X[TE]
    P = np.vstack([clf.predict_proba(Xte[a:a + 300000]) for a in range(0, len(TE), 300000)]).astype(np.float32)
    del X, Xte, clf
    np.save(OUT / f"prob_xgb_{'con' if nome.startswith('con') else 'senza'}_lwir.npy", P.astype(np.float16))
    for tipo, PP in [("XGB", P), ("liscia(XGB + rete giro2)", np.mean((0.5 * (P + P_rete2))[VT], axis=1))]:
        ok = PP.argmax(1) + 1 == yt
        r = dict(modello=f"{tipo} {nome}", OA=ok.mean())
        for a, b in zip(bordi[:-1], bordi[1:]):
            r[f"{a}-{b} m"] = ok[(d_cont >= a) & (d_cont < b)].mean()
        righe.append(r)
        print(r, round(time.time() - T0), "s", flush=True)
T = pd.DataFrame(righe)
T.to_csv(OUT / "lwir_confini.csv", index=False)
print(T.to_string(index=False, float_format=lambda x: f"{x:.3f}"))
