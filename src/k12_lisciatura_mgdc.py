"""Locale: lisciatura spaziale di MGDC (Wu et al. 2026, eq. 3) applicata alle nostre probabilità.

Operatore documentato: grafo kNN euclideo sulle sole coordinate XY, centro incluso, k = 64,
beta = 1, R = 3 giri di media uniforme delle probabilità.
Due modi di applicarlo:
(a) protocollo MGDC: blocchi 50 x 50 m (XY) dei punti di prova, 1024 punti campionati per blocco,
    grafo costruito DENTRO il blocco campionato (come nel loro codice); 20 campionamenti, media;
(b) su tutta la nuvola di prova (2,89 milioni di punti), stesso operatore.
Nessuna scelta di parametri sul test: si usano solo i valori documentati (più il nostro kNN16 x1).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import metriche  # noqa: E402

M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"][TE].astype(np.float64)
yt = M["classe"][TE].astype(int)
K6 = R / "kaggle/k6_pseudo/out"
P_x2 = np.load(K6 / "prob_xgb_giro2.npy").astype(np.float32)
P_r2 = np.load(K6 / "prob_rete_giro2.npy").astype(np.float32)
E = 0.5 * (P_x2 + P_r2)                       # ensemble giro 2 NON lisciato
P0 = np.load(K6 / "prob_finale.npy").astype(np.float32)  # = liscia kNN16 (E)


def propaga(P, pts, k, giri):
    k = min(k, len(pts))
    _, V = cKDTree(pts).query(pts, k=k, workers=-1)
    V = V.astype(np.int32)
    Q = P.copy()
    for _ in range(giri):
        N = np.empty_like(Q)
        for s in range(0, len(Q), 100000):
            N[s:s + 100000] = Q[V[s:s + 100000]].mean(1)
        Q = N
    return Q


def oa(P, y):
    return (P.argmax(1) + 1 == y).mean()


# ---------------------------------------------------------------- (a) protocollo MGDC
chiave = np.floor(xyz[:, :2] / 50.0).astype(np.int64)
_, blk = np.unique(chiave, axis=0, return_inverse=True)
blk = blk.ravel()
nb = blk.max() + 1
gruppi = [np.where(blk == b)[0] for b in range(nb)]
gruppi = [g for g in gruppi if len(g) >= 1024]
print(f"blocchi 50 m con >= 1024 punti di prova: {len(gruppi)} (MGDC dichiara 195)")
res = {"ensemble senza lisciatura": [], "nostra kNN16 x1 (3D, tutta la nuvola)": [],
       "MGDC k64 x3 XY nel blocco": [], "MGDC k64 x3 XY nel blocco su prob_finale": []}
rng = np.random.default_rng(0)
for rip in range(20):
    sel = np.concatenate([rng.choice(g, 1024, replace=False) for g in gruppi])
    y = yt[sel]
    res["ensemble senza lisciatura"].append(oa(E[sel], y))
    res["nostra kNN16 x1 (3D, tutta la nuvola)"].append(oa(P0[sel], y))
    Pm, Pf = [], []
    for i in range(len(gruppi)):
        s = sel[i * 1024:(i + 1) * 1024]
        Pm.append(propaga(E[s], xyz[s, :2], 64, 3))
        Pf.append(propaga(P0[s], xyz[s, :2], 64, 3))
    res["MGDC k64 x3 XY nel blocco"].append(oa(np.vstack(Pm), y))
    res["MGDC k64 x3 XY nel blocco su prob_finale"].append(oa(np.vstack(Pf), y))
print("\n(a) protocollo MGDC, 20 campionamenti (media ± dev. std)")
for n, v in res.items():
    print(f"  {n:45s} {100 * np.mean(v):.2f} ± {100 * np.std(v):.2f}")

# ---------------------------------------------------------------- (b) tutta la nuvola di prova
print("\n(b) tutti i 2,89 milioni di punti di prova")
print(f"  {'ensemble senza lisciatura':45s} {100 * oa(E, yt):.2f}")
print(f"  {'nostra kNN16 x1 3D (riferimento 78,6)':45s} {100 * oa(P0, yt):.2f}")
for nome, pts, k, g in [("MGDC k64 x3 XY", xyz[:, :2], 64, 3), ("k64 x3 3D", xyz, 64, 3)]:
    print(f"  {nome:45s} {100 * oa(propaga(E, pts, k, g), yt):.2f}", flush=True)
