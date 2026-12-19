"""Kaggle, notebook 1: scarica Tinto da RODARE e prepara le tabelle di grandezze.

Uscite in /kaggle/working:
  meta.npz                     coordinate, classi, maschere train/test/vegetazione, blocchi 10 m
  grandezze_{real,degr,synth}.npy   (punti × grandezze) float16
  nomi_grandezze.json
  forma_{vnir,swir,lwir}_real.npy   spettri "forma" (log riflettanza / media) float16, per l'MLP
"""
import hashlib
import json
import os
import subprocess
import time
import zipfile

import numpy as np
from scipy.spatial import cKDTree
from sklearn.decomposition import PCA

# <<LIB>>

T0 = time.time()
W = "/kaggle/working"
TMP = "/kaggle/tmp"
os.makedirs(TMP, exist_ok=True)
Z = f"{TMP}/Tinto.zip"
if not os.path.exists(Z):
    subprocess.run(["wget", "-q", "-O", Z, "https://rodare.hzdr.de/record/2256/files/Tinto.zip?download=1"],
                   check=True)
h = hashlib.md5()
with open(Z, "rb") as f:
    for b in iter(lambda: f.read(1 << 24), b""):
        h.update(b)
assert h.hexdigest() == "e55483f1a6c95ed178ac639be54ec823", "md5 diverso"
with zipfile.ZipFile(Z) as z:
    z.extractall(TMP, [n for n in z.namelist() if n.startswith("Tinto/tinto3D")])
D = f"{TMP}/Tinto/tinto3D.hyc"
print("estratto", round(time.time() - T0), "s", flush=True)

# ------------------------------------------------------------------ etichette e maschere
E = etichette(D)
train = np.load(f"{D}/train_mask.npy").astype(bool).ravel()
test = np.load(f"{D}/test_mask.npy").astype(bool).ravel()
veg = ~np.load(f"{D}/veg_mask.npy").astype(bool).ravel()   # ATTENZIONE: il .npy vale True dove NON c'è vegetazione
assert (veg == E["veg"]).all()
print("controllo maschere: train npy", train.sum(), "ply", E["train"].sum(), "| test", test.sum(),
      "| veg", veg.sum(), "| sovrapposizione train/test", (train & test).sum(), flush=True)
xyz = E["xyz"]
blocchi_id = blocchi(xyz, 10.0)
np.savez_compressed(f"{W}/meta.npz", xyz=(xyz - xyz.min(0)).astype(np.float32), classe=E["classe"],
                    classe_base=E["classe_base"], train=train, test=test, veg=veg,
                    blocco=blocchi_id.astype(np.int32), ombra=E["ombra"], normale_z=E["normale_z"])
for nome, m in [("train", train), ("test", test)]:
    c = np.bincount(E["classe"][m & ~veg], minlength=11)
    print(nome, "punti per classe 0..10:", c.tolist(), flush=True)

# --------------------------------------------------------------- vicini (stessi per tutte)
albero = cKDTree(xyz)
_, V16 = albero.query(xyz, k=16, workers=-1)
_, V64 = albero.query(xyz, k=64, workers=-1)
V16, V64 = V16.astype(np.int32), V64.astype(np.int32)
d1, _ = albero.query(xyz[::500], k=2)
print("vicini calcolati; distanza mediana dal punto più vicino %.3f m" % np.median(d1[:, 1]),
      round(time.time() - T0), "s", flush=True)


def contesto(X, V, std=True, blocco=200000):
    M = np.empty_like(X)
    Sd = np.empty_like(X) if std else None
    for s in range(0, len(X), blocco):
        nb = X[V[s:s + blocco]]
        M[s:s + blocco] = nb.mean(1)
        if std:
            Sd[s:s + blocco] = nb.std(1)
    return M, Sd


# ------------------------------------------------------------------ grandezze per variante
pca = {}
nomi = None
for variante in ["real", "degr", "synth"]:
    blocchi_g, nomi_v = [], []
    for sens in SENSORI:
        ply = leggi_ply(f"{D}/{variante}.hyc/{sens}.ply")
        w = lunghezze_onda(ply)
        S = spettri(ply)
        F = forma_spettrale(S)
        if variante == "real":
            np.save(f"{W}/forma_{sens}_real.npy", F.astype(np.float16))
            sel = train & ~veg
            pca[sens] = PCA(12, random_state=0).fit(F[sel][::3])
            print(sens, "bande", len(w), "%.0f–%.0f" % (w.min(), w.max()),
                  "varianza spiegata PCA %.3f" % pca[sens].explained_variance_ratio_.sum(), flush=True)
        P = pca[sens].transform(F).astype(np.float32)
        blocchi_g.append(P)
        nomi_v += [f"{sens}_pc{i + 1}" for i in range(P.shape[1])]
        G = GRANDEZZE[sens](w, S)
        blocchi_g.append(np.column_stack(list(G.values())))
        nomi_v += list(G.keys())
        del S, F
        print(variante, sens, "ok", round(time.time() - T0), "s", flush=True)
    if variante == "real":
        rgb = spettri(leggi_ply(f"{D}/real.hyc/rgb.ply"))
        rgbn = np.nan_to_num(rgb / np.nanmean(rgb, 1, keepdims=True), nan=1.0)
        blocchi_g.append(np.c_[rgbn, np.nanmean(rgb, 1)].astype(np.float32))
        nomi_v += ["rgb_r", "rgb_g", "rgb_b", "rgb_lum"]
    else:  # le varianti sintetiche non hanno RGB: colonne a zero per avere la stessa tabella
        blocchi_g.append(np.zeros((len(xyz), 4), np.float32))
        nomi_v += ["rgb_r", "rgb_g", "rgb_b", "rgb_lum"]
    X = np.column_stack(blocchi_g).astype(np.float32)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    m16, s16 = contesto(X, V16)
    m64, _ = contesto(X, V64, std=False)
    tutto = np.column_stack([X, m16, s16, m64]).astype(np.float16)
    nomi_tutti = nomi_v + [f"{n}@m16" for n in nomi_v] + [f"{n}@s16" for n in nomi_v] + [f"{n}@m64" for n in nomi_v]
    np.save(f"{W}/grandezze_{variante}.npy", tutto)
    nomi = nomi_tutti
    print(variante, "tabella", tutto.shape, round(time.time() - T0), "s", flush=True)
    del X, m16, s16, m64, tutto
json.dump(nomi, open(f"{W}/nomi_grandezze.json", "w"))
print("fatto in", round(time.time() - T0), "s")
