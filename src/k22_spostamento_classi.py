"""Correzione dello spostamento delle proporzioni di classe SENZA etichette di test.

Diagnosi (k21): shale è il 15 % del training ma il 33 % del test; chert 7,4 % -> 1 %. Inoltre in
addestramento usiamo pesi di classe (n/n_c)^0,5, che gonfiano le classi rare (chert, purple).
Spostamenti per classe imparati su metà test (k21, NON legittimi come risultato) danno +2,5 punti
sulla metà di conferma: il margine c'è. Qui lo si cerca con metodi che non usano etichette di test.

Regole fissate prima:
 R1 togliere l'effetto dei pesi di classe: P_c <- P_c / w_c, rinormalizzato (w_c = pesi usati in training);
 R2 EM di Saerens (2002) sulle P di R1: stima le proporzioni del test dalle sole predizioni, 100 iterazioni;
 R3 = R2 + prestito SWIR k20 (k8, 2 m, regola già fissata).
 Principale: R3. Si riportano tutto il test e la metà di conferma di k21.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI, bootstrap_blocchi, metriche  # noqa: E402

OUT = R / "risultati/k22"
OUT.mkdir(parents=True, exist_ok=True)
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
TR = np.where(M["train"] & ~M["veg"] & (M["classe"] > 0))[0]
xyz = M["xyz"][TE].astype(np.float64)
yt = M["classe"][TE].astype(int)
bl = M["blocco"][TE]
cnt = np.bincount(M["classe"][TR], minlength=11)[1:].astype(float)
w = (cnt.sum() / cnt) ** 0.5
w /= w.mean()
pi_tr = cnt / cnt.sum()
pi_eff = pi_tr * w / (pi_tr * w).sum()     # proporzioni "viste" dal modello pesato
v, c = M["veg"], M["classe"]
mn = M["xyz"][~v & (c > 0), :2].min(0)
cel = np.floor((xyz[:, :2] - mn) / 50).astype(np.int64)
cid = cel[:, 0] * 100000 + cel[:, 1]
u = np.unique(cid)
dev_cel = set(np.random.default_rng(0).choice(u, len(u) // 2, replace=False).tolist())
CON = ~np.isin(cid, list(dev_cel))

P0 = np.load(R / "kaggle/k6_pseudo/out/prob_finale.npy").astype(np.float32)
senza = np.load(R / "risultati/k20/senza_swir_test.npy")


def norm(Q):
    return Q / Q.sum(1, keepdims=True)


def em(P, prior_modello, it=100):
    q = prior_modello.copy()
    for _ in range(it):
        A = norm(P * (q / prior_modello))
        qn = A.mean(0)
        if np.abs(qn - q).max() < 1e-6:
            break
        q = qn
    return A, q


def presta(P, raggio=2.0, k=8):
    val, q = np.where(~senza)[0], np.where(senza)[0]
    d, j = cKDTree(xyz[val]).query(xyz[q], k=k, distance_upper_bound=raggio, workers=4)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    S = (P[val[j]] * ok[..., None]).sum(1)
    n = ok.sum(1)
    Q = P.copy()
    Q[q[n > 0]] = S[n > 0] / n[n > 0, None]
    return Q


righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    mc = metriche(yt[CON], p[CON])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], mF1=m["mF1"], mIoU=m["mIoU"],
             OA_conferma=mc["OA"])
    for j, cc in enumerate(CLASSI):
        r[f"F1_{cc}"] = m["F1"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(OUT / "risultati_k22.csv", index=False)
    print(f"{nome:44s} OA {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f} | conferma {mc['OA']:.4f}", flush=True)


valuta("riferimento prob_finale", P0)
P1 = norm(P0 / w)
valuta("R1 senza effetto pesi di classe", P1)
P2, q = em(P1, pi_tr)
print("  proporzioni stimate da EM:", np.round(q, 3).tolist())
print("  proporzioni vere (solo controllo):", np.round(np.bincount(yt, minlength=11)[1:] / len(yt), 3).tolist())
valuta("R2 + EM di Saerens", P2)
P3 = presta(P2)
np.save(OUT / "prob_r3.npy", P3.astype(np.float16))
valuta("PRINCIPALE R3 = R2 + prestito SWIR", P3)
valuta("controllo: EM senza R1 (prior effettivo)", em(P0, pi_eff)[0])
valuta("controllo: R1 + prestito SWIR (senza EM)", presta(P1))
