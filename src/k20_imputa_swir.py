"""E (locale, CPU leggera): punti di prova SENZA SWIR (11 % del test, solo 2,7 % del training).

Scoperta di k18: 316 604 punti di prova hanno lo spettro SWIR tutto nullo (buco di acquisizione).
Su di loro l'accuratezza è 70 % contro 79,6 %. Ma il punto con SWIR più vicino dista in mediana 0,67 m.
Idea: per questi punti prendere in prestito la decisione dei vicini che lo SWIR ce l'hanno.

Regole fissate PRIMA di guardare il risultato:
- ingresso: prob_finale (78,6 %);
- PRINCIPALE: se un punto di prova non ha SWIR, P_i <- media delle P dei k = 8 punti di prova con SWIR
  più vicini entro 2 m (se ce n'è almeno uno); altrimenti P_i invariato;
- sensibilità (solo riportate): k = 16; raggio 1 m e 4 m; stessa regola estesa ai punti senza VNIR;
  media pesata 50/50 tra la P del punto e quella dei vicini.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import CLASSI, bootstrap_blocchi, metriche  # noqa: E402

OUT = R / "risultati/k20"
OUT.mkdir(parents=True, exist_ok=True)
M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"][TE].astype(np.float64)
yt = M["classe"][TE].astype(int)
bl = M["blocco"][TE]
P0 = np.load(R / "kaggle/k6_pseudo/out/prob_finale.npy").astype(np.float32)


def nullo(sensore):
    F = np.load(R / f"kaggle/k1_prepara/out/forma_{sensore}_real.npy", mmap_mode="r")
    out = np.zeros(len(TE), bool)
    for i in range(0, len(TE), 400000):
        out[i:i + 400000] = (np.asarray(F[TE[i:i + 400000]][:, ::5]) == 0).all(1)
    return out


senza_swir, senza_vnir = nullo("swir"), nullo("vnir")
np.save(OUT / "senza_swir_test.npy", senza_swir)
print(f"senza SWIR {senza_swir.mean():.3f}, senza VNIR {senza_vnir.mean():.3f}, entrambi {(senza_swir & senza_vnir).mean():.3f}")

righe = []


def valuta(nome, P, gruppo):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, bl)
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], mF1=m["mF1"], mIoU=m["mIoU"],
             OA_senza_swir=(p == yt)[senza_swir].mean(), OA_con_swir=(p == yt)[~senza_swir].mean(),
             modificati=int(gruppo))
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(OUT / "risultati_k20.csv", index=False)
    print(f"{nome:55s} OA {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} | "
          f"senza SWIR {r['OA_senza_swir']:.3f} con {r['OA_con_swir']:.3f} | modificati {gruppo}", flush=True)


def presta(P, mancanti, k=8, raggio=2.0, peso_vicini=1.0):
    validi = np.where(~mancanti)[0]
    q = np.where(mancanti)[0]
    d, j = cKDTree(xyz[validi]).query(xyz[q], k=k, distance_upper_bound=raggio, workers=4)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    S = (P[validi[j]] * ok[..., None]).sum(1)
    n = ok.sum(1)
    con = n > 0
    Q = P.copy()
    Pv = S[con] / n[con, None]
    Q[q[con]] = peso_vicini * Pv + (1 - peso_vicini) * P[q[con]]
    return Q, int(con.sum())


valuta("riferimento: prob_finale", P0, 0)
Q, n = presta(P0, senza_swir)
np.save(OUT / "prob_imputata.npy", Q.astype(np.float16))
valuta("PRINCIPALE: senza SWIR <- vicini con SWIR (k8, 2 m)", Q, n)
valuta("sensibilità: k16, 2 m", *presta(P0, senza_swir, k=16))
valuta("sensibilità: k8, 1 m", *presta(P0, senza_swir, raggio=1.0))
valuta("sensibilità: k8, 4 m", *presta(P0, senza_swir, raggio=4.0))
valuta("sensibilità: 50/50 punto e vicini", *presta(P0, senza_swir, peso_vicini=0.5))
valuta("sensibilità: anche i punti senza VNIR", *presta(P0, senza_swir | senza_vnir))
