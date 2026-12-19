"""k27 = giro successivo di k26: insegnante = ensemble k26 (79,35 %), budget e seme da riga di comando.
PRINCIPALE dichiarato: budget 400 000 (stessa regola, solo insegnante migliore). 800 000 = variante.

k26 = k24 con insegnante k25_insegnante (79,3 %) e colonne SENZA LWIR (VNIR+SWIR+RGB), solo senza pesi.

Testo originale di k24:
Pseudo-etichette PROPORZIONALI alle classi predette + XGBoost senza pesi di classe (CPU).

Diagnosi: il test è 33 % shale e 1 % chert, ma in k6 le pseudo-etichette erano tagliate a 40 000 per classe:
shale (~950 000 punti nel test) contribuiva quanto chert (~30 000). Più i pesi di classe (n/n_c)^0,5.
Il training risultante "crede" che il chert sia comune -> errori shale -> chert/sulphide.

Regole fissate prima (nessuna etichetta di test usata):
- insegnante: C2 di k23 (79,0 %);
- candidati: confidenza >= 0,90; budget totale 400 000 (come k6), ripartito in proporzione alla
  frequenza delle classi PREDETTE sul test, minimo 3 000 per classe;
- XGBoost come k6 (600 alberi, prof. 8, ...), SENZA pesi di classe, seme 2;
- PRINCIPALE: prestito SWIR( liscia16( geometrica(XGB nuovo 0,3 ; rete giro2 / w) ) ).
- riportati: XGB nuovo da solo; variante con pesi di classe.
"""
import json
import os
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
BUDGET = int(os.environ.get("K27_BUDGET", "400000"))
OUT = R / f"risultati/k27_{BUDGET // 1000}k"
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
INS = np.load(R / "risultati/k26/prob_ens_senza_pesi.npy").astype(np.float32)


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
quota = np.maximum(3000, np.round(freq * BUDGET)).astype(int)
rng = np.random.default_rng(27)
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
XI = np.asarray(G[np.sort(IDX)][:, cols], np.float32)
ordine = np.argsort(IDX)
LABs = LAB[ordine]
XT = np.empty((len(TE), len(cols)), np.float32)
for a in range(0, len(TE), 300000):
    XT[a:a + 300000] = np.asarray(G[TE[a:a + 300000]][:, cols], np.float32)
del G
log("dati pronti", round(time.time() - T0), "s")

mis("insegnante C2", INS)
for tag, sw in [("senza pesi", None)]:
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
                            tree_method="hist", objective="multi:softprob", random_state=27, max_bin=128, n_jobs=8)
    clf.fit(XI, LABs - 1, sample_weight=sw)
    Px = np.vstack([clf.predict_proba(XT[a:a + 300000]) for a in range(0, len(TE), 300000)]).astype(np.float32)
    np.save(OUT / f"prob_xgb_{tag.replace(' ', '_')}.npy", Px.astype(np.float16))
    mis(f"XGB nuovo {tag}", Px)
    Pxc = Px if sw is None else norm(Px / w)
    F = presta(geo(Pxc, norm(Pn / w), 0.3)[V16].mean(1))
    np.save(OUT / f"prob_ens_{tag.replace(' ', '_')}.npy", F.astype(np.float16))
    mis(f"{'PRINCIPALE ' if sw is None else ''}ensemble ({tag}) + liscia + prestito SWIR", F)
log("fatto in", round(time.time() - T0), "s")
