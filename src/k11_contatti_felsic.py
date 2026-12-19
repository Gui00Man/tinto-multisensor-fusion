"""Locale (CPU + GPU 6 GB): due idee economiche sul 78,6 % di k6, solo componente XGBoost.

La rete non si può riaddestrare in locale (4 s/passo): si cambia solo l'XGB del giro 2 e si
riusa la rete del giro 2 di k6 così com'è. Confronto sempre contro un controllo rifatto qui con
lo stesso codice (XGB giro 2 riprodotto), così le differenze non dipendono dall'ambiente.

Regole fissate PRIMA di guardare il risultato:
ESPERIMENTO 1 - contatti esclusi dall'addestramento
- insieme del giro 2 di k6: punti veri + pseudo-etichette (insegnante = liscia(media XGB1, rete1),
  prob >= 0,90, max 40 000 per classe, seme 2); XGB con gli iperparametri di k2/k6, seme 2;
- campo di etichette denso: etichette vere sui punti di addestramento, argmax dell'insegnante
  sui punti di prova; distanza dal contatto = distanza dal punto più vicino del campo con classe
  diversa; si tolgono dall'addestramento (veri e pseudo) i punti con distanza < 1 m;
- controllo: stesso XGB senza togliere nulla; sensibilità: soglia 0,5 m;
- principale 1: liscia((rete giro 2 + XGB senza contatti 1 m) / 2) contro liscia((rete giro 2 + XGB controllo) / 2).
ESPERIMENTO 2 - specialista felsic A/B/C (gerarchico)
- partenza: prob_finale di k6 (78,6 %); specialista XGB solo su felsic A, B, C
  (veri + pseudo di prob_finale con prob >= 0,90, max 40 000 per classe, seme 7);
- grandezze nuove SWIR (rimozione del continuo 2100-2390 nm e 1350-1850 nm): profondità a 2165,
  2180, 2200, 2210, 2225, 2265 (jarosite), 2320, 2350; posizione fine e larghezza del minimo Al-OH
  (mica bianca: si sposta con la fengite), asimmetria, rapporti 2165/2200 e 2180/2165 (caolinite,
  alunite, pirofillite), profondità a 1480 e 1760 (alunite), pendenza 1000-1300 (Fe2+);
  + media delle grandezze nuove nei voxel da 2 e 5 m;
- la massa di probabilità che prob_finale dà alle 3 classi felsiche viene ridistribuita secondo
  lo specialista; poi lisciatura kNN16;
- principale 2: specialista con grandezze vecchie + nuove + voxel; controllo: solo grandezze vecchie.
COMBINAZIONE (solo se annunciata qui): specialista dell'esperimento 2 applicato all'ensemble
principale dell'esperimento 1 (invece che a prob_finale).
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
from tinto_lib import CLASSI, SENSORI, bootstrap_blocchi, metriche, minimo_assorbimento, rimozione_continuo  # noqa: E402

T0 = time.time()
K1, K6 = R / "kaggle/k1_prepara/out", R / "kaggle/k6_pseudo/out"
OUT = R / "risultati/k11"
OUT.mkdir(parents=True, exist_ok=True)


def log(*a):
    msg = " ".join(str(x) for x in a)
    print(msg, flush=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


M = np.load(K1 / "meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float32)
N = len(xyz)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(R / "kaggle/k3_rete/out/indici_test.npy"))
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()
_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)


def liscia(Q):
    return np.mean(Q[VT], axis=1)


righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"], kappa=m["kappa"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"] = m["F1"][j]
    righe.append(r)
    pd.DataFrame(righe).to_csv(OUT / "risultati_k11.csv", index=False)
    log(f"{nome:62s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
        f"F1 felA/B/C {m['F1'][7]:.2f}/{m['F1'][8]:.2f}/{m['F1'][9]:.2f} ({round(time.time() - T0)} s)")


carica = lambda n: np.load(K6 / n).astype(np.float32)  # noqa: E731
P_xgb1, P_rete1, P_rete2, P0 = (carica(f) for f in ["prob_xgb_giro1.npy", "prob_rete_giro1.npy",
                                                     "prob_rete_giro2.npy", "prob_finale.npy"])
valuta("riferimento k6 (prob_finale)", P0)

nomi = json.load(open(K1 / "nomi_grandezze.json"))
COLS = np.array([i for i, n in enumerate(nomi) if n.partition("@")[0].split("_")[0] in SENSORI + ["rgb"]])
G = np.load(K1 / "grandezze_real.npy", mmap_mode="r")
XG = np.empty((N, len(COLS)), np.float32)
for s in range(0, N, 300000):
    XG[s:s + 300000] = np.asarray(G[s:s + 300000][:, COLS], np.float32)
del G
log("tabella XGB", XG.shape, round(time.time() - T0), "s")


def nuovo_xgb(seme):
    return xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                             colsample_bytree=0.8, tree_method="hist", device="cuda",
                             objective="multi:softprob", random_state=seme, max_bin=128)


def predici(clf, blocchi_x, righe_idx):
    out = []
    for s in range(0, len(righe_idx), 300000):
        r = righe_idx[s:s + 300000]
        out.append(clf.predict_proba(np.hstack([b[r] for b in blocchi_x])))
    return np.vstack(out).astype(np.float32)


# ================================================================== ESPERIMENTO 1
insegnante = liscia(0.5 * (P_xgb1 + P_rete1))
rng = np.random.default_rng(2)
conf, lab = insegnante.max(1), insegnante.argmax(1)
scelti = []
for c in range(10):
    idx = np.where((lab == c) & (conf >= 0.90))[0]
    if len(idx) > 40000:
        idx = rng.choice(idx, 40000, replace=False)
    scelti.append(idx)
s = np.concatenate(scelti)
log(f"pseudo giro 2: {len(s)}, accuratezza (diagnostica) {(lab[s] + 1 == yt[s]).mean():.3f}")
IDX = np.concatenate([TR, TE[s]])
LAB = np.concatenate([y_all[TR], lab[s] + 1])

campo_idx = np.concatenate([TR, TE])
campo_lab = np.concatenate([y_all[TR], lab + 1])
d_cont = np.full(len(IDX), np.inf, np.float32)
for c in range(1, 11):
    altri = campo_idx[campo_lab != c]
    sel = np.where(LAB == c)[0]
    if len(sel):
        d_cont[sel] = cKDTree(xyz[altri]).query(xyz[IDX[sel]], k=1, workers=-1)[0]
np.save(OUT / "distanza_contatto_addestramento.npy", d_cont)
log("distanza dal contatto pronta; quota < 0,5 m", round(float((d_cont < 0.5).mean()), 3),
    "< 1 m", round(float((d_cont < 1).mean()), 3), round(time.time() - T0), "s")

Px = {}
for nome, soglia in [("controllo (XGB giro 2 rifatto)", 0.0), ("senza contatti < 1 m", 1.0),
                     ("senza contatti < 0,5 m", 0.5)]:
    k = d_cont >= soglia
    clf = nuovo_xgb(2)
    clf.fit(XG[IDX[k]], LAB[k] - 1, sample_weight=peso[LAB[k] - 1])
    P = predici(clf, [XG], TE)
    del clf
    Px[soglia] = P
    np.save(OUT / f"prob_xgb_soglia{soglia}.npy", P.astype(np.float16))
    log(f"  addestramento {k.sum()} punti")
    valuta(f"E1 XGB {nome}", P)
    valuta(f"E1 rete giro2 + XGB {nome} + lisciatura" + ("  [PRINCIPALE 1]" if soglia == 1.0 else ""),
           liscia(0.5 * (P_rete2 + P)))
E1 = liscia(0.5 * (P_rete2 + Px[1.0]))

# ================================================================== ESPERIMENTO 2
WL = np.array(json.load(open(R / "risultati/lunghezze_swir.json")))
F = np.load(K1 / "forma_swir_real.npy", mmap_mode="r")
nuove = {}
for s0 in range(0, N, 200000):
    Sb = np.exp(np.asarray(F[s0:s0 + 200000], np.float32))
    ww, cr = rimozione_continuo(WL, Sb, 2100, 2390)

    def prof(x, larg=7):
        k = np.abs(ww - x) <= larg
        if not k.any():
            k = np.abs(ww - x) == np.abs(ww - x).min()
        return 1 - np.mean(cr[:, k], axis=1)

    d = {f"f_{x}": prof(x) for x in (2165, 2180, 2200, 2210, 2225, 2265, 2320, 2350)}
    p, x = minimo_assorbimento(ww, cr, 2170, 2230)
    d["f_prof_aloh"], d["f_pos_aloh"] = p, x
    # larghezza a metà profondità e asimmetria del minimo Al-OH
    k = (ww >= 2140) & (ww <= 2260)
    sub = cr[:, k]
    meta = 1 - 0.5 * np.clip(p, 1e-3, None)[:, None]
    sotto = sub <= meta
    wk = ww[k]
    primo = np.where(sotto.any(1), wk[sotto.argmax(1)], np.nan)
    ultimo = np.where(sotto.any(1), wk[len(wk) - 1 - sotto[:, ::-1].argmax(1)], np.nan)
    d["f_larg_aloh"] = ultimo - primo
    with np.errstate(invalid="ignore", divide="ignore"):
        d["f_asim_aloh"] = (x - primo) / (ultimo - primo)
        d["f_r2165_2200"] = d["f_2165"] / (d["f_2200"] + 1e-3)
        d["f_r2180_2165"] = d["f_2180"] / (d["f_2165"] + 1e-3)
        d["f_r2265_2200"] = d["f_2265"] / (d["f_2200"] + 1e-3)
    ww2, cr2 = rimozione_continuo(WL, Sb, 1350, 1850)
    for x in (1480, 1760):
        kk = np.abs(ww2 - x) <= 10
        d[f"f_{x}"] = 1 - np.mean(cr2[:, kk], axis=1)
    b1000 = Sb[:, np.abs(WL - 1010) <= 15].mean(1)
    b1300 = Sb[:, np.abs(WL - 1300) <= 15].mean(1)
    with np.errstate(invalid="ignore", divide="ignore"):
        d["f_pend_1000_1300"] = b1300 / b1000
    for kk, v in d.items():
        nuove.setdefault(kk, []).append(np.nan_to_num(np.asarray(v, np.float32), nan=0, posinf=0, neginf=0))
NOMI_F = list(nuove)
X_fel = np.stack([np.concatenate(v) for v in nuove.values()], 1)
del nuove, F
ctx = []
for lato in (2.0, 5.0):
    chiave = np.floor(xyz / lato).astype(np.int64)
    _, inv, nvox = np.unique(chiave, axis=0, return_inverse=True, return_counts=True)
    inv = inv.ravel()
    somma = np.zeros((len(nvox), X_fel.shape[1]), np.float64)
    np.add.at(somma, inv, X_fel)
    ctx.append((somma / nvox[:, None])[inv].astype(np.float32))
X_vox = np.hstack(ctx)
del ctx
log("grandezze felsiche", X_fel.shape, "contesto", X_vox.shape, round(time.time() - T0), "s")

SPEC = [8, 9, 10]
S0 = [c - 1 for c in SPEC]
rng = np.random.default_rng(7)
conf, lab = P0.max(1), P0.argmax(1) + 1
ip, lp = [], []
for c in SPEC:
    idx = np.where((lab == c) & (conf >= 0.90))[0]
    if len(idx) > 40000:
        idx = rng.choice(idx, 40000, replace=False)
    ip.append(TE[idx]); lp.append(np.full(len(idx), c))
ip, lp = np.concatenate(ip), np.concatenate(lp)
log("pseudo specialista", len(ip), "per classe", [int((lp == c).sum()) for c in SPEC],
    "accuratezza (diagnostica)", round(float((lp == y_all[ip]).mean()), 3))
tr3 = TR[np.isin(y_all[TR], SPEC)]
IDX2 = np.concatenate([tr3, ip])
LAB2 = np.searchsorted(SPEC, np.concatenate([y_all[tr3], lp]))
c3 = np.bincount(LAB2, minlength=3)
peso3 = (c3.sum() / c3) ** 0.5
peso3 /= peso3.mean()

Ps_best = None
for nome, blocchi_x in [("solo grandezze vecchie", [XG]),
                        ("vecchie + felsiche", [XG, X_fel]),
                        ("vecchie + felsiche + voxel", [XG, X_fel, X_vox])]:
    clf = nuovo_xgb(0)
    clf.fit(np.hstack([b[IDX2] for b in blocchi_x]), LAB2, sample_weight=peso3[LAB2])
    Ps = predici(clf, blocchi_x, TE)
    if nome.endswith("voxel"):
        imp = clf.feature_importances_
        nomi_tutti = [f"g{i}" for i in range(XG.shape[1])] + NOMI_F + [f"{n}@vox2" for n in NOMI_F] + [f"{n}@vox5" for n in NOMI_F]
        ordine = np.argsort(imp)[::-1][:15]
        log("  più importanti:", [nomi[COLS[i]] if i < XG.shape[1] else nomi_tutti[i] for i in ordine])
        Ps_best = Ps
    del clf
    P = P0.copy()
    P[:, S0] = P0[:, S0].sum(1, keepdims=True) * Ps
    valuta(f"E2 specialista felsic, {nome} + lisciatura" + ("  [PRINCIPALE 2]" if nome.endswith("voxel") else ""),
           liscia(P))
np.save(OUT / "prob_specialista_felsic.npy", Ps_best.astype(np.float16))

# ================================================================== COMBINAZIONE
P = E1.copy()
P[:, S0] = E1[:, S0].sum(1, keepdims=True) * Ps_best
Pc = liscia(P)
np.save(OUT / "prob_combinazione.npy", Pc.astype(np.float16))
valuta("COMBINAZIONE: E1 principale + specialista felsic + lisciatura", Pc)
log("fatto in", round(time.time() - T0), "s")
