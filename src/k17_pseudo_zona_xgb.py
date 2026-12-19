"""2a (locale, CPU): XGBoost con pseudo-etichette scelte PER ZONA contro scelte per classe (come k6).

Stesso insegnante (prob_finale, 78,6 %), stessi iperparametri e stesso seme; cambia solo la scelta.
Regole fissate PRIMA di guardare il risultato:
- controllo: pseudo >= 0,90, max 40 000 per classe (regola di k6), seme 2;
- trattamento: pseudo_zona.scegli_per_zona (vedi quel file);
- principale: liscia kNN16((XGB zona + rete giro 2 di k6) / 2) contro liscia kNN16((XGB controllo + rete giro 2) / 2);
- riportati anche: XGB da soli; accuratezza per distanza dalle traverse (< 20 m, 20-50, > 50 m).
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI, SENSORI, bootstrap_blocchi, metriche  # noqa: E402
from pseudo_zona import scegli_per_zona  # noqa: E402

T0 = time.time()
OUT = R / "risultati/k17"
OUT.mkdir(parents=True, exist_ok=True)
log_f = open(OUT / "log.txt", "a", encoding="utf-8")


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    log_f.write(m + "\n"); log_f.flush()


M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float64)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()
mn_xy = xyz[~veg & (classe > 0), :2].min(0)
d_tr = cKDTree(xyz[TR]).query(xyz[TE], k=1, workers=-1)[0]
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)
K6 = R / "kaggle/k6_pseudo/out"
P0 = np.load(K6 / "prob_finale.npy").astype(np.float32)
P_rete2 = np.load(K6 / "prob_rete_giro2.npy").astype(np.float32)

nomi = json.load(open(R / "kaggle/k1_prepara/out/nomi_grandezze.json"))
COLS = np.array([i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in SENSORI + ["rgb"]])
G = np.load(R / "kaggle/k1_prepara/out/grandezze_real.npy", mmap_mode="r")
XG = np.empty((len(xyz), len(COLS)), np.float32)
for s in range(0, len(xyz), 300000):
    XG[s:s + 300000] = np.asarray(G[s:s + 300000][:, COLS], np.float32)
del G
log("pronto", round(time.time() - T0), "s")

righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    ok = p == yt
    fasce = [ok[d_tr < 20].mean(), ok[(d_tr >= 20) & (d_tr < 50)].mean(), ok[d_tr >= 50].mean()]
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], mF1=m["mF1"], mIoU=m["mIoU"],
             OA_vicino=fasce[0], OA_medio=fasce[1], OA_lontano=fasce[2])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(OUT / "risultati_k17.csv", index=False)
    log(f"{nome:58s} OA {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} | "
        f"<20 m {fasce[0]:.3f} 20-50 {fasce[1]:.3f} >50 m {fasce[2]:.3f} ({round(time.time() - T0)} s)")


liscia = lambda Q: np.mean(Q[VT], axis=1)  # noqa: E731


def scegli_per_classe(P, seme=2):
    rng = np.random.default_rng(seme)
    conf, lab = P.max(1), P.argmax(1)
    sc = []
    for c in range(10):
        i = np.where((lab == c) & (conf >= 0.90))[0]
        if len(i) > 40000:
            i = rng.choice(i, 40000, replace=False)
        sc.append(i)
    s = np.sort(np.concatenate(sc))
    return s, lab[s] + 1, dict(n=len(s), quota_lontani=float((d_tr[s] > 50).mean()))


valuta("riferimento k6 (prob_finale)", P0)
for nome, f in [("controllo: pseudo per classe (k6)", scegli_per_classe),
                ("zona: pseudo per zona (2a)", lambda P: scegli_per_zona(P, TE, TR, xyz, mn_xy))]:
    s, lab, info = f(P0)
    log(f"  {nome}: {info['n']} pseudo-etichette, quota oltre 50 m dalle traverse {info['quota_lontani']:.2f}, "
        f"accuratezza (diagnostica) {(lab == yt[s]).mean():.3f}")
    idx = np.concatenate([TR, TE[s]])
    y = np.concatenate([y_all[TR], lab])
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
                            random_state=2, max_bin=128, n_jobs=-1)
    clf.fit(XG[idx], y - 1, sample_weight=peso[y - 1])
    Xte = XG[TE]
    Px = np.vstack([clf.predict_proba(Xte[i:i + 300000]) for i in range(0, len(TE), 300000)]).astype(np.float32)
    del clf, Xte
    tag = "zona" if nome.startswith("zona") else "classe"
    np.save(OUT / f"prob_xgb_{tag}.npy", Px.astype(np.float16))
    valuta(f"XGB {nome}", Px)
    valuta(f"{'PRINCIPALE: ' if tag == 'zona' else ''}liscia(XGB {tag} + rete giro2)", liscia(0.5 * (Px + P_rete2)))
log("fatto in", round(time.time() - T0), "s")
