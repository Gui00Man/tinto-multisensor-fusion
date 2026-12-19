"""Prove rapide (CPU) sulle probabilità già calcolate, con un protocollo che evita di "imparare il test".

Il test viene diviso a caso in due metà per celle XY da 50 m (seme 0):
  SVILUPPO  -> qui si provano le ipotesi e si scelgono i parametri;
  CONFERMA  -> qui si misura UNA volta la combinazione scelta, contro il riferimento.
Riferimento: prob_finale (78,6 %).

Ipotesi provate (tutte post-hoc, sulle probabilità di k6 giro 2):
 H1 peso dell'ensemble rete/XGB (oggi 0,5);
 H2 media geometrica (log-probabilità) invece che aritmetica;
 H3 spostamenti per classe del logit (10 parametri, salita a coordinate sulla OA di sviluppo);
 H4 raggio del prestito SWIR (k20) scelto sullo sviluppo;
 H5 per i punti senza SWIR, peso diverso rete/XGB.
"""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

R = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(R / "src"))
from tinto_lib import bootstrap_blocchi, metriche  # noqa: E402

T0 = time.time()
OUT = R / "risultati/k21"
OUT.mkdir(parents=True, exist_ok=True)
log_f = open(OUT / "log.txt", "w", encoding="utf-8")


def log(*a):
    m = " ".join(str(x) for x in a)
    print(m, flush=True)
    log_f.write(m + "\n"); log_f.flush()


M = np.load(R / "kaggle/k1_prepara/out/meta.npz")
TE = np.load(R / "kaggle/k3_rete/out/indici_test.npy")
xyz = M["xyz"][TE].astype(np.float64)
yt = M["classe"][TE].astype(int)
bl = M["blocco"][TE]
v, c = M["veg"], M["classe"]
mn = M["xyz"][~v & (c > 0), :2].min(0)
cel = np.floor((xyz[:, :2] - mn) / 50).astype(np.int64)
cid = cel[:, 0] * 100000 + cel[:, 1]
u = np.unique(cid)
rng = np.random.default_rng(0)
dev_cel = set(rng.choice(u, len(u) // 2, replace=False).tolist())
DEV = np.isin(cid, list(dev_cel))
CON = ~DEV
log(f"celle {len(u)}, sviluppo {DEV.mean():.3f} dei punti, conferma {CON.mean():.3f}")

K6 = R / "kaggle/k6_pseudo/out"
Px = np.load(K6 / "prob_xgb_giro2.npy").astype(np.float32)
Pn = np.load(K6 / "prob_rete_giro2.npy").astype(np.float32)
P0 = np.load(K6 / "prob_finale.npy").astype(np.float32)
senza = np.load(R / "risultati/k20/senza_swir_test.npy")
_, VT = cKDTree(xyz).query(xyz, k=16, workers=4)
liscia = lambda Q: np.mean(Q[VT], axis=1)  # noqa: E731
log("pronto", round(time.time() - T0), "s")


def oa(P, S):
    return float((P[S].argmax(1) + 1 == yt[S]).mean())


righe = []


def riga(nome, P):
    r = dict(prova=nome, OA_sviluppo=oa(P, DEV), OA_conferma=oa(P, CON), OA_tutto=oa(P, np.ones(len(yt), bool)))
    righe.append(r)
    pd.DataFrame(righe).to_csv(OUT / "prove.csv", index=False)
    log(f"{nome:48s} sviluppo {r['OA_sviluppo']:.4f}  conferma {r['OA_conferma']:.4f}  tutto {r['OA_tutto']:.4f}")
    return r


riga("riferimento prob_finale", P0)

# H1 peso
mig_w, mig = 0.5, -1
for w in [0.3, 0.4, 0.5, 0.6, 0.7]:
    r = riga(f"H1 peso XGB {w}", liscia(w * Px + (1 - w) * Pn))
    if r["OA_sviluppo"] > mig:
        mig, mig_w = r["OA_sviluppo"], w
# H2 geometrica
lg = lambda Q: np.log(np.clip(Q, 1e-6, 1))  # noqa: E731
def geo(w):
    L = w * lg(Px) + (1 - w) * lg(Pn)
    E = np.exp(L - L.max(1, keepdims=True))
    return E / E.sum(1, keepdims=True)
rg = riga(f"H2 media geometrica peso {mig_w}", liscia(geo(mig_w)))
usa_geo = rg["OA_sviluppo"] > mig
B = liscia(geo(mig_w)) if usa_geo else liscia(mig_w * Px + (1 - mig_w) * Pn)
log(f"scelta: peso {mig_w}, {'geometrica' if usa_geo else 'aritmetica'}")

# H4 prestito SWIR
def presta(P, raggio, k=8):
    val = np.where(~senza)[0]
    q = np.where(senza)[0]
    d, j = cKDTree(xyz[val]).query(xyz[q], k=k, distance_upper_bound=raggio, workers=4)
    ok = np.isfinite(d)
    j = np.where(ok, j, 0)
    S = (P[val[j]] * ok[..., None]).sum(1)
    n = ok.sum(1)
    Q = P.copy()
    Q[q[n > 0]] = S[n > 0] / n[n > 0, None]
    return Q

mig_r, mig = 0, oa(B, DEV)
for rr in [1, 2, 4, 8]:
    r = riga(f"H4 prestito SWIR raggio {rr} m", presta(B, rr))
    if r["OA_sviluppo"] > mig:
        mig, mig_r = r["OA_sviluppo"], rr
if mig_r:
    B = presta(B, mig_r)
log(f"scelta: raggio {mig_r}")

# H3 spostamenti per classe (sul logaritmo), salita a coordinate su sviluppo
LB = np.log(np.clip(B, 1e-6, 1))
b = np.zeros(10, np.float32)
idx = np.where(DEV)[0][::4]   # sottocampione per velocità
def oa_b(bb, S=idx):
    return float(((LB[S] + bb).argmax(1) + 1 == yt[S]).mean())
base = oa_b(b)
for giro in range(3):
    for k in range(10):
        for passo in [-0.6, -0.3, -0.15, 0.15, 0.3, 0.6]:
            t = b.copy(); t[k] += passo
            s = oa_b(t)
            if s > base + 1e-4:
                base, b = s, t
    log(f"  giro {giro}: OA sviluppo (sottocampione) {base:.4f}, spostamenti {np.round(b, 2).tolist()}")
E = np.exp(LB + b)
BB = E / E.sum(1, keepdims=True)
riga("H3 spostamenti per classe", BB)
scelta_b = oa(BB, DEV) > oa(B, DEV)
F = BB if scelta_b else B
np.save(OUT / "prob_scelta.npy", F.astype(np.float16))

# misura finale UNA volta sulla conferma
log("\n=== CONFERMA (misura unica) ===")
for nome, P in [("riferimento prob_finale", P0), ("combinazione scelta su sviluppo", F)]:
    p = P.argmax(1) + 1
    m = metriche(yt[CON], p[CON])
    ci = bootstrap_blocchi(yt[CON], p[CON], bl[CON])
    log(f"{nome:36s} conferma OA {m['OA']:.4f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f}")
m = metriche(yt, F.argmax(1) + 1)
log(f"combinazione scelta su TUTTO il test: OA {m['OA']:.4f} mF1 {m['mF1']:.3f} (ottimista: metà usata per scegliere)")
log("fatto in", round(time.time() - T0), "s")
