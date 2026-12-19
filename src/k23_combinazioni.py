"""Combinazioni legittime (nessuna etichetta di test usata per scegliere, oppure scelta sulla metà sviluppo
e misura sulla metà conferma, come in k21).

C1 = R1 (togli pesi di classe) + prestito SWIR              [regole a priori, k22]
C2 = C1 con ensemble peso XGB 0,3 e media geometrica         [peso scelto su sviluppo in k21]
C3 = C2 + lisciatura adattiva: solo i punti con confidenza < soglia vengono rimpiazzati dalla media
     sui 64 vicini (soglia scelta su sviluppo tra 0,5 0,6 0,7 0,8)
C4 = C2 + voto di maggioranza dei 16 vicini al posto della media delle probabilità
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import bootstrap_blocchi, metriche  # noqa: E402

M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
TR = np.where(M["train"] & ~M["veg"] & (M["classe"] > 0))[0]
xyz = M["xyz"][TE].astype(np.float64)
yt = M["classe"][TE].astype(int)
bl = M["blocco"][TE]
cnt = np.bincount(M["classe"][TR], minlength=11)[1:].astype(float)
w = (cnt.sum() / cnt) ** 0.5
w /= w.mean()
v, c = M["veg"], M["classe"]
mn = M["xyz"][~v & (c > 0), :2].min(0)
cel = np.floor((xyz[:, :2] - mn) / 50).astype(np.int64)
cid = cel[:, 0] * 100000 + cel[:, 1]
u = np.unique(cid)
DEV = np.isin(cid, list(set(np.random.default_rng(0).choice(u, len(u) // 2, replace=False).tolist())))
CON = ~DEV
K6 = R / "kaggle/k6_pseudo/out"
Px = np.load(K6 / "prob_xgb_giro2.npy").astype(np.float32)
Pn = np.load(K6 / "prob_rete_giro2.npy").astype(np.float32)
senza = np.load(R / "risultati/k20/senza_swir_test.npy")
albero = cKDTree(xyz)
_, V16 = albero.query(xyz, k=16, workers=4)
norm = lambda Q: Q / Q.sum(1, keepdims=True)  # noqa: E731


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


def geo(a, b, wa):
    L = wa * np.log(np.clip(a, 1e-6, 1)) + (1 - wa) * np.log(np.clip(b, 1e-6, 1))
    E = np.exp(L - L.max(1, keepdims=True))
    return norm(E)


def mis(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    print(f"{nome:52s} tutto {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} | "
          f"sviluppo {(p == yt)[DEV].mean():.4f} conferma {(p == yt)[CON].mean():.4f}", flush=True)
    return (p == yt)[DEV].mean()


liscia = lambda Q: Q[V16].mean(1)  # noqa: E731
mis("riferimento prob_finale", np.load(K6 / "prob_finale.npy").astype(np.float32))
C1 = presta(norm(liscia(0.5 * Px + 0.5 * Pn) / w))
mis("C1 = R1 + prestito SWIR", C1)
C2 = presta(norm(liscia(geo(Px, Pn, 0.3)) / w))
np.save(R / "risultati/k21/prob_c2.npy", C2.astype(np.float16))
mis("C2 = C1 con peso XGB 0,3 geometrica", C2)
_, V64 = albero.query(xyz, k=64, workers=4)
M64 = np.empty_like(C2)
for s in range(0, len(C2), 200000):
    M64[s:s + 200000] = C2[V64[s:s + 200000]].mean(1)
del V64
mig, ms = -1, None
for soglia in [0.5, 0.6, 0.7, 0.8]:
    Q = C2.copy()
    low = C2.max(1) < soglia
    Q[low] = M64[low]
    d = mis(f"C3 lisciatura adattiva, soglia {soglia} (quota {low.mean():.2f})", Q)
    if d > mig:
        mig, ms = d, soglia
print("C3 soglia scelta su sviluppo:", ms)
voti = np.zeros_like(C2)
lab = C2.argmax(1)
for k in range(16):
    voti[np.arange(len(C2)), lab[V16[:, k]]] += 1
mis("C4 voto di maggioranza 16 vicini", voti + 1e-3 * C2)
