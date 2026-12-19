"""Kaggle, notebook 8 (GPU): grandezze geometriche 3D contro le zone di shale sbagliate.

Motivazione (diagnostica locale): un terzo degli errori residui è shale classificato come
saprolite / mafic A / chert / sulphide in zone intere lontane dai contatti, con alta confidenza.
Lo spettro da solo non basta; la forma della superficie (fissilità, rugosità, stratificazione) è
informazione nuova.

Regole fissate PRIMA di guardare il risultato:
- grandezze geometriche dai k vicini (k = 16, 64, 256; spaziatura ~0,33 m -> ~0,7 / 1,4 / 2,8 m):
  autovalori della covarianza (linearità, planarità, dispersione, omnivarianza, anisotropia,
  entropia, variazione di superficie), verticalità, rugosità (distanza dal piano locale),
  quota relativa e intervallo di quota, densità (distanza dal k-esimo vicino),
  tessitura RGB (deviazione standard della luminosità tra i vicini);
- insieme di addestramento identico per controllo e prova: punti veri + pseudo-etichette da
  prob_finale (k6) con prob >= 0,90, max 40 000 per classe;
- XGBoost con gli stessi iperparametri di k2; controllo = stesse colonne di k2 (fusione+RGB),
  prova = + geometria; stesso seme;
- ensemble = media (XGB + rete del giro 2 di k6) poi lisciatura kNN16;
- modello principale: ensemble con XGB + geometria, lisciato.
"""
import glob
import json
import time

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial import cKDTree

# <<LIB>>

T0 = time.time()


def trova(nome):
    return sorted(glob.glob(f"/kaggle/input/**/{nome}", recursive=True))[0]


SRC = trova("meta.npz").rsplit("/", 1)[0]
W = "/kaggle/working"
M = np.load(f"{SRC}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float64)
N = len(xyz)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(trova("indici_test.npy")))
y_all = classe.astype(np.int64)
yt = y_all[TE]
nomi = json.load(open(f"{SRC}/nomi_grandezze.json"))
G = np.load(f"{SRC}/grandezze_real.npy", mmap_mode="r")
lum = np.asarray(G[:, nomi.index("rgb_lum")], np.float32)

# ------------------------------------------------------------------ geometria
KS = (16, 64, 256)
albero = cKDTree(xyz)
nomi_geo = [f"geo_{g}@k{k}" for k in KS for g in
            ["lin", "plan", "disp", "omni", "aniso", "entropia", "curv", "vert", "rugo", "rugo_rel",
             "dz", "zrange", "dens", "lum_sd"]]
GEO = np.zeros((N, len(nomi_geo)), np.float32)
passo = 100000
for s in range(0, N, passo):
    e = min(s + passo, N)
    dist, V = albero.query(xyz[s:e], k=max(KS) + 1, workers=-1)
    col = 0
    for k in KS:
        nb = xyz[V[:, 1:k + 1]]                       # (b, k, 3)
        mu = nb.mean(1)
        d = nb - mu[:, None]
        C = np.einsum("bki,bkj->bij", d, d) / k
        lam, vec = np.linalg.eigh(C)                  # crescenti
        l3, l2, l1 = [np.maximum(lam[:, i], 1e-12) for i in range(3)]
        somma = l1 + l2 + l3
        e1, e2, e3 = l1 / somma, l2 / somma, l3 / somma
        n = vec[:, :, 0]                              # normale = autovettore minimo
        p = xyz[s:e] - mu
        rugo = np.abs((p * n).sum(1))
        f = [(l1 - l2) / l1, (l2 - l3) / l1, l3 / l1, np.cbrt(e1 * e2 * e3), (l1 - l3) / l1,
             -(e1 * np.log(e1) + e2 * np.log(e2) + e3 * np.log(e3)), e3, 1 - np.abs(n[:, 2]),
             rugo, rugo / np.sqrt(l1), xyz[s:e, 2] - mu[:, 2], nb[:, :, 2].max(1) - nb[:, :, 2].min(1),
             dist[:, k], lum[V[:, 1:k + 1]].std(1)]
        GEO[s:e, col:col + len(f)] = np.stack(f, 1)
        col += len(f)
    if s % 1000000 == 0:
        print(f"  geometria {e}/{N} ({round(time.time() - T0)} s)", flush=True)
GEO = np.nan_to_num(GEO, nan=0, posinf=0, neginf=0)
np.save(f"{W}/geometria.npy", GEO.astype(np.float16))
json.dump(nomi_geo, open(f"{W}/nomi_geometria.json", "w"))
print("geometria", GEO.shape, round(time.time() - T0), "s", flush=True)

# ------------------------------------------------------------------ addestramento
COLS = [i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in SENSORI + ["rgb"]]
X_old = np.asarray(G[:, COLS], np.float32)
P0 = np.load(trova("prob_finale.npy")).astype(np.float32)
P_rete = np.load(trova("prob_rete_giro2.npy")).astype(np.float32)
rng = np.random.default_rng(8)
conf, lab = P0.max(1), P0.argmax(1) + 1
ip, lp = [], []
for c in range(1, 11):
    idx = np.where((lab == c) & (conf >= 0.90))[0]
    if len(idx) > 40000:
        idx = rng.choice(idx, 40000, replace=False)
    ip.append(TE[idx]); lp.append(np.full(len(idx), c))
ip, lp = np.concatenate(ip), np.concatenate(lp)
IDX = np.concatenate([TR, ip])
LAB = np.concatenate([y_all[TR], lp])
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso /= peso.mean()
print("addestramento", len(IDX), "di cui pseudo", len(ip), flush=True)
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)

righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
    righe.append(r)
    np.save(f"{W}/confusione_geo_{len(righe):02d}.npy", m["confusione"])
    pd.DataFrame(righe).to_csv(f"{W}/risultati_geometria.csv", index=False)
    print(f"{nome:50s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f} F1 shale {m['F1'][3]:.2f} sapr {m['F1'][0]:.2f} chert {m['F1'][1]:.2f} "
          f"({round(time.time() - T0)} s)", flush=True)


def liscia(Q):
    return np.mean(Q[VT], axis=1)


valuta("partenza k6 (prob_finale)", P0)
for nome, blocchi_x, nomi_x in [("controllo: XGB senza geometria", [X_old], [nomi[i] for i in COLS]),
                                ("XGB + geometria 3D", [X_old, GEO], [nomi[i] for i in COLS] + nomi_geo),
                                ("XGB solo geometria + RGB", [GEO, X_old[:, [j for j, i in enumerate(COLS) if nomi[i].startswith("rgb")]]], None)]:
    Xtr = np.hstack([b[IDX] for b in blocchi_x])
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device="cuda",
                            objective="multi:softprob", random_state=0, max_bin=128)
    clf.fit(Xtr, LAB - 1, sample_weight=peso[LAB - 1])
    del Xtr
    Px = np.vstack([clf.predict_proba(np.hstack([b[TE[s:s + 400000]] for b in blocchi_x]))
                    for s in range(0, len(TE), 400000)]).astype(np.float32)
    if nomi_x is not None and "+ geometria" in nome:
        imp = pd.Series(clf.feature_importances_, index=nomi_x).sort_values(ascending=False)
        imp.to_csv(f"{W}/importanza_geometria.csv")
        print("  più importanti:", list(imp.index[:15]), flush=True)
        print("  quota di importanza della geometria:", round(imp[nomi_geo].sum(), 3), flush=True)
    valuta(nome, Px)
    if nome.startswith("XGB solo"):
        continue
    E = liscia(0.5 * (Px + P_rete))
    valuta(f"ensemble rete giro2 + {nome} + lisciatura", E)
    if "+ geometria" in nome:
        np.save(f"{W}/prob_geometria.npy", E.astype(np.float16))
print("fatto in", round(time.time() - T0), "s")
