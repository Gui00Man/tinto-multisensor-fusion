"""Scelta delle pseudo-etichette PER ZONA (idea 2a), condivisa da k17 (XGBoost) e k15 (--pseudo_zona).

Regole fissate PRIMA di guardare il risultato:
- insegnante: prob_finale di k6 (78,6 %);
- candidati: confidenza >= 0,90; nelle zone lontane (> 50 m dal punto di addestramento più vicino) >= 0,80;
- celle XY da 50 m (origine = minimo della scena): al massimo 500 pseudo-etichette per (cella, classe)
  e 2000 per cella, scelte a caso; nessun tetto globale per classe.
Il confronto è con la scelta di k6 (>= 0,90, al massimo 40 000 per classe, nessun vincolo spaziale).
"""
import numpy as np
from scipy.spatial import cKDTree


def scegli_per_zona(P, TE, TR, xyz, mn_xy, seme=2, soglia=0.90, soglia_lontano=0.80, lontano=50.0,
                    max_cella_classe=500, max_cella=2000):
    rng = np.random.default_rng(seme)
    d_tr = cKDTree(xyz[TR]).query(xyz[TE], k=1, workers=-1)[0]
    conf, lab = P.max(1), P.argmax(1)
    cand = (conf >= np.where(d_tr > lontano, soglia_lontano, soglia))
    cel = np.floor((xyz[TE, :2] - mn_xy) / 50.0).astype(np.int64)
    cid = cel[:, 0] * 100000 + cel[:, 1]
    scelti = []
    idx_c = np.where(cand)[0]
    o = idx_c[np.argsort(cid[idx_c], kind="stable")]
    _, ini = np.unique(cid[o], return_index=True)
    for g in np.split(o, ini[1:]):
        presi = []
        for c in np.unique(lab[g]):
            gc = g[lab[g] == c]
            if len(gc) > max_cella_classe:
                gc = rng.choice(gc, max_cella_classe, replace=False)
            presi.append(gc)
        presi = np.concatenate(presi)
        if len(presi) > max_cella:
            presi = rng.choice(presi, max_cella, replace=False)
        scelti.append(presi)
    s = np.sort(np.concatenate(scelti))
    info = dict(n=len(s), quota_lontani=float((d_tr[s] > lontano).mean()),
                quota_lontani_test=float((d_tr > lontano).mean()),
                per_classe=np.bincount(lab[s], minlength=10).tolist())
    return s, lab[s] + 1, info   # posizioni in TE, etichette 1..10
