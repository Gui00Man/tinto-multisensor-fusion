"""k28: modello SENZA SWIR per i punti di prova che non hanno lo SWIR (11 % del test, accuratezza ~72 %).

Oggi XGBoost vede in quei punti uno SWIR tutto a zero, situazione quasi assente nel training (2,7 %).
Qui un XGBoost addestrato solo su VNIR + LWIR + RGB (stesse pseudo-etichette di k26) li classifica.
Regole fissate prima:
- PRINCIPALE M1: come k26, ma nei punti senza SWIR la componente XGB è il modello senza SWIR;
  poi liscia16 e prestito SWIR (k8, 2 m) come sempre;
- varianti: M2 = M1 senza prestito; M3 = M1 con prestito a metà (50 % proprio, 50 % vicini).
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import xgboost as xgb
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import SENSORI, bootstrap_blocchi, metriche  # noqa: E402

T0 = time.time()
OUT = R / "risultati/k28"
OUT.mkdir(parents=True, exist_ok=True)
log_f = open(OUT / "log.txt", "a", encoding="utf-8")


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    log_f.write(m + "\n"); log_f.flush()


M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
classe, veg = M["classe"], M["veg"]
TR = np.where(M["train"] & ~veg & (classe > 0))[0]
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"][TE].astype(np.float64)
y_all = classe.astype(np.int64)
yt = y_all[TE]
bl = M["blocco"][TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:].astype(float)
w = (cnt.sum() / cnt) ** 0.5
w /= w.mean()
v, c = M["veg"], M["classe"]
mn = M["xyz"][~v & (c > 0), :2].min(0)
cel = np.floor((xyz[:, :2] - mn) / 50).astype(np.int64)
cid = cel[:, 0] * 100000 + cel[:, 1]
u = np.unique(cid)
DEV = np.isin(cid, list(set(np.random.default_rng(0).choice(u, len(u) // 2, replace=False).tolist())))
senza = np.load(R / "risultati/k20/senza_swir_test.npy")
_, V16 = cKDTree(xyz).query(xyz, k=16, workers=4)
norm = lambda Q: Q / Q.sum(1, keepdims=True)  # noqa: E731
Pn = np.load(R / "kaggle/k6_pseudo/out/prob_rete_giro2.npy").astype(np.float32)
INS = np.load(R / "risultati/k25_insegnante.npy").astype(np.float32)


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
    return norm(np.exp(L - L.max(1, keepdims=True)))


def mis(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    log(f"{nome:58s} tutto {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} mIoU {m['mIoU']:.3f} | "
        f"sviluppo {(p == yt)[DEV].mean():.4f} conferma {(p == yt)[~DEV].mean():.4f} ({round(time.time() - T0)} s)")


conf, lab = INS.max(1), INS.argmax(1)
freq = np.bincount(lab, minlength=10) / len(lab)
quota = np.maximum(3000, np.round(freq * 400000)).astype(int)
rng = np.random.default_rng(2)
sc = []
for k in range(10):
    i = np.where((lab == k) & (conf >= 0.90))[0]
    if len(i) > quota[k]:
        i = rng.choice(i, quota[k], replace=False)
    sc.append(i)
s = np.sort(np.concatenate(sc))
log("pseudo per classe:", np.bincount(lab[s], minlength=10).tolist(), "totale", len(s),
    f"| accuratezza (diagnostica) {(lab[s] + 1 == yt[s]).mean():.3f}")
IDX = np.concatenate([TR, TE[s]])
LAB = np.concatenate([y_all[TR], lab[s] + 1])

nomi = json.load(open(R / "kaggle/k1_prepara/out/nomi_grandezze.json"))
cols = np.array([i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in ["vnir", "lwir", "rgb"]])
G = np.load(R / "kaggle/k1_prepara/out/grandezze_real.npy", mmap_mode="r")
XI = np.asarray(G[np.sort(IDX)][:, cols], np.float32)
ordine = np.argsort(IDX)
LABs = LAB[ordine]
XT = np.empty((len(TE), len(cols)), np.float32)
for a in range(0, len(TE), 300000):
    XT[a:a + 300000] = np.asarray(G[TE[a:a + 300000]][:, cols], np.float32)
del G
log("dati pronti", round(time.time() - T0), "s")

mis("insegnante", INS)
clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                        tree_method="hist", objective="multi:softprob", random_state=2, max_bin=128, n_jobs=8)
clf.fit(XI, LABs - 1)
q = np.where(senza)[0]
Pq = clf.predict_proba(XT[q]).astype(np.float32)
log(f"XGB senza SWIR sui punti senza SWIR: accuratezza {(Pq.argmax(1) + 1 == yt[q]).mean():.4f}")
X26 = np.load(R / "risultati/k26/prob_xgb_senza_pesi.npy").astype(np.float32)
log(f"XGB k26 sugli stessi punti:           accuratezza {(X26[q].argmax(1) + 1 == yt[q]).mean():.4f}")
Xm = X26.copy()
Xm[q] = Pq
np.save(OUT / "prob_xgb_misto.npy", Xm.astype(np.float16))
Rn = norm(Pn / w)
mis("riferimento k26", np.load(R / "risultati/k26/prob_ens_senza_pesi.npy").astype(np.float32))
base = geo(Xm, Rn, 0.3)[V16].mean(1)
F = presta(base)
np.save(OUT / "prob_m1.npy", F.astype(np.float16))
mis("PRINCIPALE M1", F)
mis("M2 senza prestito", base)
mis("M3 prestito a metà", 0.5 * (base + F))
log("fatto in", round(time.time() - T0), "s")
