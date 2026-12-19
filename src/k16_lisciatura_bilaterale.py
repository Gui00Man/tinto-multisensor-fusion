"""1a (locale, CPU): lisciatura delle probabilità che rispetta i bordi (filtro bilaterale).

Oggi: P_i <- media uniforme sui 16 vicini 3D (kNN16) -> 78,6 %. Al bordo i vicini oltre il contatto
pesano quanto gli altri e sfumano il confine.
Qui: P_i <- somma_j w_ij P_j / somma_j w_ij con w_ij = exp(-||f_i - f_j||^2 / (2 sigma^2)),
f = 24 componenti spettrali (PCA 1-12 di VNIR e SWIR, standardizzate), sigma = mediana delle distanze
spettrali tra punto e vicini (regola fissata a priori, nessuna taratura sul test).

Regole fissate PRIMA di guardare il risultato:
- ingresso: ensemble NON lisciato del giro 2 di k6, E = (XGB giro 2 + rete giro 2) / 2;
- principale: bilaterale kNN16, sigma = mediana;
- controllo: kNN16 uniforme (= prob_finale, 78,6 %);
- sensibilità (solo riportate, non scelte): k = 32; sigma x 0,5 e x 2; due passate.
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI, bootstrap_blocchi, metriche  # noqa: E402

T0 = time.time()
OUT = R / "risultati/k16"
OUT.mkdir(parents=True, exist_ok=True)
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"][TE].astype(np.float64)
yt = M["classe"][TE].astype(int)
bl = M["blocco"][TE]
K6 = R / "kaggle/k6_pseudo/out"
E = 0.5 * (np.load(K6 / "prob_xgb_giro2.npy").astype(np.float32) + np.load(K6 / "prob_rete_giro2.npy").astype(np.float32))

nomi = json.load(open(R / "kaggle/k1_prepara/out/nomi_grandezze.json"))
col = [i for i, n in enumerate(nomi) if "@" not in n and (n.startswith("vnir_pc") or n.startswith("swir_pc"))]
assert len(col) == 24
G = np.load(R / "kaggle/k1_prepara/out/grandezze_real.npy", mmap_mode="r")
F = np.empty((len(TE), len(col)), np.float32)
for s in range(0, len(TE), 300000):
    F[s:s + 300000] = np.asarray(G[TE[s:s + 300000]][:, col], np.float32)
F = (F - F.mean(0)) / (F.std(0) + 1e-6)
print("grandezze pronte", round(time.time() - T0), "s", flush=True)

righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], mF1=m["mF1"], mIoU=m["mIoU"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(OUT / "risultati_k16.csv", index=False)
    print(f"{nome:52s} OA {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"chert {m['F1'][1]:.2f} purple {m['F1'][4]:.2f} mafB {m['F1'][6]:.2f} felB {m['F1'][8]:.2f} "
          f"({round(time.time() - T0)} s)", flush=True)


albero = cKDTree(xyz)
V = {k: albero.query(xyz, k=k, workers=-1)[1].astype(np.int32) for k in (16, 32)}
print("vicini pronti", round(time.time() - T0), "s", flush=True)


def dist2(Vk):
    out = np.empty(Vk.shape, np.float32)
    for s in range(0, len(Vk), 200000):
        out[s:s + 200000] = ((F[Vk[s:s + 200000]] - F[s:s + 200000, None]) ** 2).sum(-1)
    return out


D2 = {k: dist2(V[k]) for k in V}
sig2 = {k: float(np.median(D2[k][:, 1:])) for k in D2}   # esclude il punto stesso
print("sigma^2 mediana", {k: round(v, 3) for k, v in sig2.items()}, flush=True)


def bilaterale(P, k, fattore=1.0, passate=1):
    W = np.exp(-D2[k] / (2 * sig2[k] * fattore ** 2)).astype(np.float32)
    W /= W.sum(1, keepdims=True)
    Q = P
    for _ in range(passate):
        N = np.empty_like(Q)
        for s in range(0, len(Q), 200000):
            N[s:s + 200000] = (W[s:s + 200000, :, None] * Q[V[k][s:s + 200000]]).sum(1)
        Q = N
    return Q


valuta("ensemble giro 2 senza lisciatura", E)
valuta("controllo: kNN16 uniforme (prob_finale)", E[V[16]].mean(1))
Pb = bilaterale(E, 16)
np.save(OUT / "prob_bilaterale.npy", Pb.astype(np.float16))
valuta("PRINCIPALE: bilaterale kNN16, sigma mediana", Pb)
valuta("sensibilità: bilaterale kNN32", bilaterale(E, 32))
valuta("sensibilità: bilaterale kNN16, sigma x 0,5", bilaterale(E, 16, 0.5))
valuta("sensibilità: bilaterale kNN16, sigma x 2", bilaterale(E, 16, 2.0))
valuta("sensibilità: bilaterale kNN16, 2 passate", bilaterale(E, 16, passate=2))
print("fatto in", round(time.time() - T0), "s")
