"""Kaggle, notebook 7 (GPU): classificatore specialista per shale / mafic A / mafic B.

Motivazione: dopo le pseudo-etichette (78,6 %) gli errori principali restano shale->mafic A e
mafic B->mafic A; l'F1 di mafic B non è migliorato (regola concordata: allora prima lo specialista).

Regole fissate PRIMA di guardare il risultato:
- modello di partenza = ensemble del giro 2 di k6 lisciato (prob_finale.npy, 78,6 %);
- specialista XGBoost (stessi iperparametri di k2) addestrato solo su shale, mafic A, mafic B:
  punti veri di addestramento + pseudo-etichette di prob_finale con prob >= 0,90 (max 40 000 per classe);
- grandezze nuove: (a) SWIR 2200-2390 nm dopo rimozione del continuo: profondità a 2250 (Fe-OH,
  clorite/epidoto), 2310, 2335 (Mg-OH, clorite/anfibolo), 2360, rapporti, posizione del minimo;
  (b) contesto a voxel: media delle grandezze di base in celle di 2, 5 e 10 m;
- combinazione: la massa di probabilità che il modello di partenza dà alle 3 classi viene
  ridistribuita secondo lo specialista; poi lisciatura kNN16;
- modello principale: specialista con (a)+(b); controlli: senza grandezze nuove, solo (a).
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
xyz = M["xyz"].astype(np.float32)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(trova("indici_test.npy")))
y_all = classe.astype(np.int64)
yt = y_all[TE]
P0 = np.load(trova("prob_finale.npy")).astype(np.float32)
SPEC = [4, 6, 7]  # shale, maficA, maficB (etichette 1..10)
S0 = [c - 1 for c in SPEC]
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)
print("pronto", round(time.time() - T0), "s", flush=True)

# ------------------------------------------------------------------ grandezze
nomi = json.load(open(f"{SRC}/nomi_grandezze.json"))
COLS = [i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in SENSORI + ["rgb"]]
BASE = [i for i, n in enumerate(nomi) if "@" not in n]
G = np.load(f"{SRC}/grandezze_real.npy", mmap_mode="r")
X_old = np.asarray(G[:, COLS], np.float32)

WL = np.array(json.loads(LUNGHEZZE_SWIR))
F = np.load(f"{SRC}/forma_swir_real.npy", mmap_mode="r")
nuove = {}
for s in range(0, len(xyz), 400000):
    Sb = np.exp(np.asarray(F[s:s + 400000], np.float32))
    ww, cr = rimozione_continuo(WL, Sb, 2195, 2390)
    def prof(x, larg=8):
        k = np.abs(ww - x) <= larg
        return 1 - np.nanmean(cr[:, k], axis=1)
    d = dict(m_2250=prof(2250), m_2310=prof(2310), m_2335=prof(2335), m_2360=prof(2360), m_2210=prof(2210))
    p, x = minimo_assorbimento(ww, cr, 2295, 2385)
    d["m_prof_mgoh2"], d["m_pos_mgoh2"] = p, x
    with np.errstate(invalid="ignore", divide="ignore"):
        d["m_r2335_2250"] = d["m_2335"] / (d["m_2250"] + 1e-3)
        d["m_r2250_2210"] = d["m_2250"] / (d["m_2210"] + 1e-3)
        d["m_r2310_2335"] = d["m_2310"] / (d["m_2335"] + 1e-3)
    for k, v in d.items():
        nuove.setdefault(k, []).append(np.nan_to_num(np.asarray(v, np.float32), nan=0, posinf=0, neginf=0))
X_min = np.stack([np.concatenate(v) for v in nuove.values()], 1)
print("grandezze mafiche", X_min.shape, round(time.time() - T0), "s", flush=True)

Xb = np.c_[np.asarray(G[:, BASE], np.float32), X_min]
ctx = []
for lato in (2.0, 5.0, 10.0):
    chiave = np.floor(xyz / lato).astype(np.int64)
    _, inv, nvox = np.unique(chiave, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    somma = np.zeros((len(nvox), Xb.shape[1]), np.float64)
    np.add.at(somma, inv, Xb)
    ctx.append((somma / nvox[:, None])[inv].astype(np.float32))
    ctx.append(np.log1p(nvox[inv]).astype(np.float32)[:, None])
X_vox = np.hstack(ctx)
del ctx, Xb
print("contesto a voxel", X_vox.shape, round(time.time() - T0), "s", flush=True)

# ------------------------------------------------------------------ insieme di addestramento
rng = np.random.default_rng(7)
conf, lab = P0.max(1), P0.argmax(1) + 1
ip, lp = [], []
for c in SPEC:
    idx = np.where((lab == c) & (conf >= 0.90))[0]
    if len(idx) > 40000:
        idx = rng.choice(idx, 40000, replace=False)
    ip.append(TE[idx]); lp.append(np.full(len(idx), c))
ip, lp = np.concatenate(ip), np.concatenate(lp)
print("pseudo specialista", len(ip), "accuratezza (diagnostica)", round((lp == y_all[ip]).mean(), 3), flush=True)
tr3 = TR[np.isin(y_all[TR], SPEC)]
IDX = np.concatenate([tr3, ip])
LAB = np.searchsorted(SPEC, np.concatenate([y_all[tr3], lp]))
cnt = np.bincount(LAB, minlength=3)
peso = (cnt.sum() / cnt) ** 0.5
peso /= peso.mean()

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
    np.save(f"{W}/confusione_spec_{len(righe):02d}.npy", m["confusione"])
    pd.DataFrame(righe).to_csv(f"{W}/risultati_specialista.csv", index=False)
    print(f"{nome:55s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f} F1 shale/mafA/mafB {m['F1'][3]:.2f}/{m['F1'][5]:.2f}/{m['F1'][6]:.2f} "
          f"({round(time.time() - T0)} s)", flush=True)


def liscia(Q):
    return np.mean(Q[VT], axis=1)


valuta("partenza: pseudo giro 2 (prob_finale)", P0)

for nome, blocchi_x in [("specialista, grandezze vecchie", [X_old]),
                        ("specialista, + grandezze mafiche", [X_old, X_min]),
                        ("specialista, + mafiche + contesto voxel", [X_old, X_min, X_vox])]:
    Xtr = np.hstack([b[IDX] for b in blocchi_x])
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device="cuda",
                            objective="multi:softprob", random_state=0, max_bin=128)
    clf.fit(Xtr, LAB, sample_weight=peso[LAB])
    del Xtr
    Ps = []
    for s in range(0, len(TE), 400000):
        Ps.append(clf.predict_proba(np.hstack([b[TE[s:s + 400000]] for b in blocchi_x])))
    Ps = np.vstack(Ps).astype(np.float32)
    if nome.endswith("voxel"):
        imp = pd.Series(clf.feature_importances_).sort_values(ascending=False)
        print("  colonne più importanti (indici):", list(imp.index[:15]), flush=True)
    P = P0.copy()
    P[:, S0] = P0[:, S0].sum(1, keepdims=True) * Ps
    valuta(nome, P)
    valuta(nome + " + lisciatura kNN16", liscia(P))
    if nome.endswith("voxel"):
        np.save(f"{W}/prob_specialista.npy", liscia(P).astype(np.float16))
print("fatto in", round(time.time() - T0), "s")
