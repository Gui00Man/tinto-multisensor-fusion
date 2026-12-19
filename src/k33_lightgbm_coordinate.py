"""k33: LightGBM k29 + coordinate x, y, z come grandezze.
Idea: con pseudo-etichette su tutta la parete, gli alberi possono imparare "in questa zona questi spettri
sono shale" (adattamento locale del dominio). Rischio: rinforzare gli errori dell'insegnante.
Regola fissata prima: PRINCIPALE = LightGBM con coordinate 0,3 + rete k6 0,7 (stesso schema della variante k29).

k29: LightGBM (stesse pseudo-etichette proporzionali e colonne senza LWIR di k26, nessun peso),
per diversità. Regola fissata prima: PRINCIPALE = media(LightGBM, XGB k26) al posto di XGB k26 nell'ensemble.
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
OUT = R / "risultati/k33"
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
cols = np.array([i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in ["vnir", "swir", "rgb"]])
G = np.load(R / "kaggle/k1_prepara/out/grandezze_real.npy", mmap_mode="r")
XYZ_ALL = M["xyz"].astype(np.float32) - M["xyz"].min(0).astype(np.float32)
XI = np.c_[np.asarray(G[np.sort(IDX)][:, cols], np.float32), XYZ_ALL[np.sort(IDX)]]
ordine = np.argsort(IDX)
LABs = LAB[ordine]
XT = np.empty((len(TE), len(cols) + 3), np.float32)
for a in range(0, len(TE), 300000):
    XT[a:a + 300000] = np.c_[np.asarray(G[TE[a:a + 300000]][:, cols], np.float32), XYZ_ALL[TE[a:a + 300000]]]
del G
log("dati pronti", round(time.time() - T0), "s")

mis("insegnante", INS)
import lightgbm as lgb
clf = lgb.LGBMClassifier(n_estimators=600, num_leaves=255, learning_rate=0.05, subsample=0.8, subsample_freq=1,
                         colsample_bytree=0.8, max_bin=128, random_state=29, n_jobs=6, verbose=-1)
clf.fit(XI, LABs - 1)
Px = np.vstack([clf.predict_proba(XT[a:a + 300000]) for a in range(0, len(TE), 300000)]).astype(np.float32)
np.save(OUT / "prob_lgbm.npy", Px.astype(np.float16))
mis("lgbm_xyz da solo", Px)
Rn = norm(Pn / w)
X26 = np.load(R / "risultati/k26/prob_xgb_senza_pesi.npy").astype(np.float32)
mis("riferimento k26", np.load(R / "risultati/k26/prob_ens_senza_pesi.npy").astype(np.float32))
mis("PRINCIPALE: media(lgbm, XGB k26) 0,3 + rete 0,7", presta(geo(norm(Px + X26), Rn, 0.3)[V16].mean(1)))
mis("variante: solo lgbm 0,3 + rete 0,7", presta(geo(Px, Rn, 0.3)[V16].mean(1)))
log("fatto in", round(time.time() - T0), "s")
