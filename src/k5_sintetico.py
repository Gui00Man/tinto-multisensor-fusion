"""Kaggle, notebook 5 (GPU): dal sintetico al vero, con allineamento dei domini.

Il passaggio diretto sintetico -> vero fallisce (OA ~5 %) perché gli spettri sintetici sono
riflettanze "pulite", quelli veri contengono residui sistematici di atmosfera/illuminazione.
Strategie (nessuna usa etichette del vero oltre a quelle di addestramento; le statistiche di
dominio sono calcolate su TUTTI i punti non vegetati, senza etichette):
  A  nessun allineamento (log forma dello spettro)
  B  centratura per dominio: a ogni banda si toglie la media di scena del proprio dominio
  C  B + standardizzazione per dominio delle grandezze
  D  C + CORAL (si "ricolora" il sintetico con la covarianza del vero)
Esperimento poche etichette: frazioni 1, 5, 20, 100 % dei blocchi da 10 m di addestramento,
solo vero contro vero + sintetico degradato allineato (C).
"""
import glob
import hashlib
import os
import re
import subprocess
import time
import zipfile

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

# <<LIB>>

T0 = time.time()
W, TMP = "/kaggle/working", "/kaggle/tmp"
os.makedirs(TMP, exist_ok=True)
Z = f"{TMP}/Tinto.zip"
subprocess.run(["wget", "-q", "-O", Z, "https://rodare.hzdr.de/record/2256/files/Tinto.zip?download=1"], check=True)
with zipfile.ZipFile(Z) as z:
    z.extractall(TMP, [n for n in z.namelist() if n.startswith("Tinto/tinto3D.hyc/") and "/._" not in n
                       and not any(k in n for k in ["mineral", "rgb"])])
os.remove(Z)
D = f"{TMP}/Tinto/tinto3D.hyc"
print("estratto", round(time.time() - T0), "s", flush=True)

E = etichette(D)
for v in ["real", "synth", "degr"]:   # stesso ordine dei punti in tutti i file?
    Pv = leggi_ply(f"{D}/{v}.hyc/swir.ply")["vertices"]
    print(v, "stesso xyz delle etichette:", bool(np.allclose(Pv["x"][::997], E["xyz"][::997, 0])), flush=True)
y = E["classe"].astype(np.int64)
ok = ~E["veg"] & (y > 0)
TR = np.where(E["train"] & ok)[0]
TE = np.where(~E["train"] & ok)[0]
blocco = blocchi(E["xyz"], 10.0)
_, V16 = cKDTree(E["xyz"]).query(E["xyz"], k=16, workers=-1)
V16 = V16.astype(np.int32)
cnt = np.bincount(y[TR], minlength=11)[1:]
peso_classe = (cnt.sum() / cnt) ** 0.5
peso_classe /= peso_classe.mean()


def scala(path):
    m = re.search(r"reflectance scale factor = ([\d.]+)", open(path).read())
    return float(m.group(1)) if m else 65535.0


def media_vicini(X):
    out = np.empty_like(X)
    for s in range(0, len(X), 200000):
        out[s:s + 200000] = X[V16[s:s + 200000]].mean(1)
    return out


# ------------------------------------------------------------- rappresentazioni
R = {}   # R[(variante, modo)] = matrice grandezze
pca = {}
for sens in SENSORI:
    blocchi_d = {}
    for v in ["real", "synth", "degr"]:
        ply = leggi_ply(f"{D}/{v}.hyc/{sens}.ply")
        w = lunghezze_onda(ply)
        S = spettri(ply, scala(f"{D}/{v}.hyc/{sens}.hdr"))
        F = forma_spettrale(S)
        Fc = F - F[ok].mean(0)                    # B: centratura per dominio (senza etichette)
        G = np.column_stack(list(GRANDEZZE[sens](w, S).values())).astype(np.float32)
        blocchi_d[v] = (F.astype(np.float16), Fc.astype(np.float16), G)
        del F, Fc
        print(v, sens, "scala %.0f" % scala(f"{D}/{v}.hyc/{sens}.hdr"),
              "mediana %.3f" % np.nanmedian(S[ok][::50]), round(time.time() - T0), "s", flush=True)
        del S
    # PCA addestrata sugli spettri sintetici (A) e sui centrati di tutti i domini (B)
    pA = PCA(12, random_state=0).fit(blocchi_d["synth"][0][TR][::2].astype(np.float32))
    pB = PCA(12, random_state=0).fit(np.vstack([blocchi_d[v][1][ok][::30] for v in blocchi_d]).astype(np.float32))
    tr_ = lambda p, A: np.vstack([p.transform(A[i:i + 400000].astype(np.float32)) for i in range(0, len(A), 400000)]).astype(np.float32)
    for v, (F, Fc, G) in blocchi_d.items():
        Gs = (G - G[ok].mean(0)) / (G[ok].std(0) + 1e-6)   # C: standardizzazione per dominio
        PB = tr_(pB, Fc)
        R.setdefault((v, "A"), []).append(np.c_[tr_(pA, F), G])
        R.setdefault((v, "B"), []).append(np.c_[PB, G])
        R.setdefault((v, "C"), []).append(np.c_[PB, Gs])
    del blocchi_d
for k in list(R):
    X = np.column_stack(R[k]).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    if k[1] == "C":
        X[ok] = (X[ok] - X[ok].mean(0)) / (X[ok].std(0) + 1e-6)
    R[k] = np.c_[X, media_vicini(X)].astype(np.float16)
    del X
print("tabelle", {k: v.shape for k, v in R.items()}, round(time.time() - T0), "s", flush=True)


def coral(Xs, Xt, eps=1.0):
    """Allinea le covarianze: sbianca il sorgente e lo ricolora con il bersaglio."""
    def radice(C, inv):
        a, U = np.linalg.eigh(C)
        a = np.clip(a, 1e-6, None)
        return (U * (a ** (-0.5 if inv else 0.5))) @ U.T
    ms, mt = Xs.mean(0), Xt.mean(0)
    Cs = np.cov(Xs[::20].T) + eps * np.eye(Xs.shape[1])
    Ct = np.cov(Xt[::20].T) + eps * np.eye(Xs.shape[1])
    return ((Xs - ms) @ radice(Cs, True) @ radice(Ct, False) + mt).astype(np.float32)


for v in ["synth", "degr"]:
    Xd = R[(v, "C")].astype(np.float32)
    Xd[ok] = coral(Xd[ok], R[("real", "C")][ok].astype(np.float32))
    R[(v, "D")] = Xd.astype(np.float16)
    del Xd

R[("real", "D")] = R[("real", "C")]   # CORAL modifica solo il sorgente
righe = []


def xgb_pp(Xtr, ytr, Xte, seed=0):
    """Come sopra, ma accetta insiemi di addestramento in cui mancano alcune classi."""
    Xtr, Xte = np.asarray(Xtr, np.float32), np.asarray(Xte, np.float32)
    presenti = np.unique(ytr)
    if len(presenti) < 10:
        mappa = np.zeros(11, np.int64)
        mappa[presenti] = np.arange(1, len(presenti) + 1)
        Pp = _xgb_pp(Xtr, mappa[ytr], Xte, seed, peso_classe[presenti - 1])
        P = np.zeros((len(Xte), 10), np.float32)
        P[:, presenti - 1] = Pp
        return P
    return _xgb_pp(Xtr, ytr, Xte, seed, peso_classe)


def _xgb_pp(Xtr, ytr, Xte, seed, pesi):
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device="cuda", max_bin=128,
                            objective="multi:softprob", random_state=seed)
    clf.fit(Xtr, ytr - 1, sample_weight=pesi[ytr - 1])
    return np.vstack([clf.predict_proba(Xte[s:s + 500000]) for s in range(0, len(Xte), 500000)])


def valuta(nome, P, **extra):
    p = P.argmax(1) + 1
    m = metriche(y[TE], p)
    ci = bootstrap_blocchi(y[TE], p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"], mF1=m["mF1"],
             mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"], kappa=m["kappa"], **extra)
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][j]
    righe.append(r)
    np.save(f"{W}/confusione_sint_{len(righe):02d}.npy", m["confusione"])
    pd.DataFrame(righe).to_csv(f"{W}/risultati_sintetico.csv", index=False)
    print(f"{nome:55s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} mIoU {m['mIoU']:.3f} "
          f"({round(time.time() - T0)} s)", flush=True)


# 1) sintetico -> vero con le quattro strategie (già eseguito nella versione 2: vedi log)
PARTE1 = False
for v in (["synth", "degr"] if PARTE1 else []):
    for modo in "ABCD":
        P = xgb_pp(R[(v, modo)][TR], y[TR], R[("real", modo)][TE])
        valuta(f"{v} -> vero | {modo}", P, sorgente=v, allineamento=modo, frazione=0.0)
# controllo: vero -> vero con le stesse rappresentazioni
for modo in ("AC" if PARTE1 else ""):
    P = xgb_pp(R[("real", modo)][TR], y[TR], R[("real", modo)][TE])
    valuta(f"vero -> vero | {modo}", P, sorgente="real", allineamento=modo, frazione=1.0)

# 2) poche etichette vere, con e senza sintetico degradato allineato (C)
rng = np.random.default_rng(0)
bl_tr = np.unique(blocco[TR])
for fraz in [0.01, 0.05, 0.20]:
    for rip in range(3):
        scelti = rng.choice(bl_tr, max(1, int(round(fraz * len(bl_tr)))), replace=False)
        sub = TR[np.isin(blocco[TR], scelti)]
        P = xgb_pp(R[("real", "C")][sub], y[sub], R[("real", "C")][TE], seed=rip)
        valuta(f"solo vero {fraz:.0%} (rip {rip})", P, sorgente="real", allineamento="C", frazione=fraz, rip=rip,
               n_vero=len(sub))
        Xtr = np.vstack([R[("real", "C")][sub], R[("degr", "C")][TR]])
        ytr = np.concatenate([y[sub], y[TR]])
        P = xgb_pp(Xtr, ytr, R[("real", "C")][TE], seed=rip)
        valuta(f"vero {fraz:.0%} + sintetico degr. (rip {rip})", P, sorgente="real+degr", allineamento="C",
               frazione=fraz, rip=rip, n_vero=len(sub))
print("fatto in", round(time.time() - T0), "s")
