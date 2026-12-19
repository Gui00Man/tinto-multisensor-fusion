"""Kaggle, notebook 6 (GPU): auto-addestramento con pseudo-etichette, ensemble, pulizia spaziale.

Regole fissate PRIMA di guardare il risultato (nessuna scelta sui dati di prova):
- insegnante iniziale = ensemble 76,8 %: media (rete fusione 3 semi + XGB fusione+RGB), lisciata kNN16;
- pseudo-etichette: punti di prova con probabilità massima >= 0,90, al massimo 40 000 per classe
  (scelti a caso), mai le etichette vere della prova;
- 2 giri; in ogni giro: XGB (stessi iperparametri di k2, colonne fusione+RGB) e rete SpecFormer-kNN
  (stessa architettura di k3, 2 semi, 15 "epoche" da 300k punti) addestrati su vero + pseudo;
  l'ensemble del giro (media XGB + rete, lisciata) è l'insegnante del giro dopo;
- modello principale dichiarato in anticipo: ensemble del giro 2 con lisciatura kNN16;
- pulizia spaziale alternativa (riportata accanto): diffusione sul grafo kNN16,
  Q <- 0,5 P + 0,5 media_vicini(Q), 10 iterazioni.
"""
import glob
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import xgboost as xgb
from scipy.spatial import cKDTree

# <<LIB>>

T0 = time.time()
torch.backends.cudnn.benchmark = True


def trova(nome):
    return sorted(glob.glob(f"/kaggle/input/**/{nome}", recursive=True))[0]


SRC = trova("meta.npz").rsplit("/", 1)[0]
W = "/kaggle/working"
dev = "cuda"
M = np.load(f"{SRC}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float32)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(trova("indici_test.npy")))
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()
print("train", len(TR), "test", len(TE), flush=True)

_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)


def liscia(Q):
    return np.mean(Q[VT], axis=1)


def diffondi(P, it=10, a=0.5):
    Q = P.copy()
    for _ in range(it):
        Q = a * P + (1 - a) * np.mean(Q[VT], axis=1)
    return Q


righe = []


def valuta(nome, P, extra=None):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"], **(extra or {}))
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
    righe.append(r)
    np.save(f"{W}/confusione_pseudo_{len(righe):02d}.npy", m["confusione"])
    pd.DataFrame(righe).to_csv(f"{W}/risultati_pseudo.csv", index=False)
    print(f"{nome:55s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f} ({round(time.time() - T0)} s)", flush=True)


def pseudo(Q, soglia=0.90, massimo=40000, seme=0):
    rng = np.random.default_rng(seme)
    conf, lab = Q.max(1), Q.argmax(1)
    scelti = []
    for c in range(10):
        idx = np.where((lab == c) & (conf >= soglia))[0]
        if len(idx) > massimo:
            idx = rng.choice(idx, massimo, replace=False)
        scelti.append(idx)
    s = np.concatenate(scelti)
    acc = (lab[s] + 1 == yt[s]).mean()  # solo diagnostica, non usata per nessuna scelta
    print(f"  pseudo-etichette: {len(s)} punti, per classe {[len(x) for x in scelti]}, "
          f"accuratezza (diagnostica) {acc:.3f}", flush=True)
    return TE[s], lab[s] + 1


# ------------------------------------------------------------------ XGBoost
nomi = json.load(open(f"{SRC}/nomi_grandezze.json"))


def colonne_fusione_rgb():
    scelte = []
    for i, n in enumerate(nomi):
        s = n.partition("@")[0].split("_")[0]
        if s == "rgb" or s in SENSORI:
            scelte.append(i)
    return np.array(scelte)


COLS = colonne_fusione_rgb()
G = np.load(f"{SRC}/grandezze_real.npy", mmap_mode="r")
XG = np.asarray(G[:, COLS], np.float32)
print("tabella XGB", XG.shape, round(time.time() - T0), "s", flush=True)


def xgb_giro(idx, lab, seme):
    w = peso[lab - 1]
    clf = xgb.XGBClassifier(n_estimators=600, max_depth=8, learning_rate=0.05, subsample=0.8,
                            colsample_bytree=0.8, tree_method="hist", device="cuda",
                            objective="multi:softprob", random_state=seme, max_bin=128)
    clf.fit(XG[idx], lab - 1, sample_weight=w)
    Xte = XG[TE]
    P = np.vstack([clf.predict_proba(Xte[s:s + 500000]) for s in range(0, len(Xte), 500000)])
    del clf
    return P.astype(np.float32)


# ------------------------------------------------------------------ rete (come k3)
def standard(A, idx):
    A = np.asarray(A, np.float32)
    mu, sd = A[idx[::5]].mean(0), A[idx[::5]].std(0) + 1e-4
    return torch.tensor((A - mu) / sd, dtype=torch.float16, device=dev)


SP = {s: standard(np.load(f"{SRC}/forma_{s}_real.npy"), TR) for s in SENSORI}
base = [i for i, n in enumerate(nomi) if "@" not in n]
GT = standard(np.c_[np.asarray(G[:, base], np.float32), M["normale_z"], xyz[:, 2]], TR)
K = 32
_, V = cKDTree(xyz).query(xyz, k=K + 1, workers=-1)
VN = torch.tensor(V.astype(np.int32), device=dev)
XYZ = torch.tensor(xyz, device=dev)
NZ = torch.tensor(M["normale_z"].astype(np.float32), device=dev)
del V
print("ingressi rete pronti", round(time.time() - T0), "s", flush=True)


class EncSpettro(nn.Module):
    def __init__(self, d=64):
        super().__init__()
        def blk(a, b, k):
            return nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.GELU())
        self.c = nn.Sequential(blk(1, 32, 7), nn.MaxPool1d(2), blk(32, 64, 5), nn.MaxPool1d(2),
                               blk(64, 96, 3), nn.AdaptiveAvgPool1d(4))
        self.o = nn.Linear(384, d)

    def forward(self, x):
        return self.o(self.c(x[:, None]).flatten(1))


class Rete(nn.Module):
    def __init__(self, sensori, tab=True, d=128, k=K):
        super().__init__()
        self.sensori, self.tab, self.k = sensori, tab, k
        self.enc = nn.ModuleDict({s: EncSpettro() for s in sensori})
        n = 64 * len(sensori)
        if tab:
            self.mt = nn.Sequential(nn.Linear(GT.shape[1], 128), nn.GELU(), nn.Linear(128, 64))
            n += 64
        self.fus = nn.Sequential(nn.Linear(n, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, d))
        strato = nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True,
                                            activation="gelu")
        self.tr = nn.TransformerEncoder(strato, 2, enable_nested_tensor=False)
        self.testa = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10))
        self.aux = nn.Linear(d, 10)

    def codifica(self, idx, allena=False):
        parti = [self.enc[s](SP[s][idx].float()) for s in self.sensori]
        if self.tab:
            parti.append(self.mt(GT[idx].float()))
        if allena and len(parti) > 1:
            spento = torch.rand(len(idx), len(parti), device=dev) < 0.15
            spento = spento & ~spento.all(1, keepdim=True)
            parti = [p * (~spento[:, j:j + 1]).float() for j, p in enumerate(parti)]
        return self.fus(torch.cat(parti, 1))

    def posizioni(self, c, nb, allena=False):
        rel = XYZ[nb] - XYZ[c][:, None]
        if allena:
            a = torch.rand(len(c), 1, device=dev) * 6.2832
            x, yv = rel[..., 0], rel[..., 1]
            rel = torch.stack([x * a.cos() - yv * a.sin(), x * a.sin() + yv * a.cos(), rel[..., 2]], -1)
        dist = rel.norm(dim=-1, keepdim=True)
        return torch.cat([rel / 0.5, dist / 0.5, NZ[nb][..., None]], -1)

    def forward(self, c, allena=False, emb=None):
        nb = VN[c][:, :self.k + 1].long()
        B = nb.shape
        h = self.codifica(nb.reshape(-1), allena).view(*B, -1) if emb is None else emb[nb].float()
        tok = self.tr(h + self.pos(self.posizioni(c, nb, allena)))
        return self.testa(tok[:, 0]), self.aux(h[:, 0])


def rete_giro(idx, lab, seme, epoche=15, lotto=512):
    torch.manual_seed(seme)
    net = Rete(SENSORI).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    per_epoca = len(TR) // lotto  # stesso costo per epoca di k3, qualunque sia il numero di pseudo
    passi = epoche * per_epoca
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=passi, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(peso, dtype=torch.float32, device=dev),
                                label_smoothing=0.05)
    scaler = torch.amp.GradScaler("cuda")
    I = torch.tensor(idx, device=dev)
    L = torch.tensor(lab - 1, device=dev)
    for ep in range(epoche):
        net.train()
        tot = 0.0
        for i in range(per_epoca):
            b = torch.randint(0, len(I), (lotto,), device=dev)
            c, yb = I[b], L[b]
            with torch.autocast("cuda", dtype=torch.float16):
                z, za = net(c, allena=True)
                loss = lossf(z.float(), yb) + 0.3 * lossf(za.float(), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == epoche - 1:
            print(f"    rete seme {seme} epoca {ep + 1} perdita {tot / per_epoca:.3f} "
                  f"({round(time.time() - T0)} s)", flush=True)
    net.eval()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        emb = torch.empty((len(xyz), 128), dtype=torch.float16, device=dev)
        for s in range(0, len(xyz), 50000):
            emb[s:s + 50000] = net.codifica(torch.arange(s, min(s + 50000, len(xyz)), device=dev))
        te = torch.tensor(TE, device=dev)
        out = []
        for s in range(0, len(te), 8192):
            z, _ = net(te[s:s + 8192], emb=emb)
            out.append(torch.softmax(z.float(), 1).cpu().numpy())
    del net, emb
    torch.cuda.empty_cache()
    return np.vstack(out).astype(np.float32)


# ------------------------------------------------------------------ giri
P_rete0 = np.load(trova("prob_rete_fusione.npy")).astype(np.float32)
P_xgb0 = np.load(trova("prob_xgb_fusione_rgb.npy")).astype(np.float32)
E = 0.5 * (P_rete0 + P_xgb0)
valuta("giro 0: ensemble rete + XGB", E, dict(giro=0))
insegnante = liscia(E)
valuta("giro 0: ensemble + lisciatura kNN16", insegnante, dict(giro=0))
valuta("giro 0: ensemble + diffusione sul grafo", diffondi(E), dict(giro=0))

for giro in (1, 2):
    print(f"=== giro {giro}", flush=True)
    ip, lp = pseudo(insegnante, seme=giro)
    idx = np.concatenate([TR, ip])
    lab = np.concatenate([y_all[TR], lp])
    Px = xgb_giro(idx, lab, giro)
    np.save(f"{W}/prob_xgb_giro{giro}.npy", Px.astype(np.float16))
    valuta(f"giro {giro}: XGB (vero + pseudo)", Px, dict(giro=giro))
    Pr = np.mean([rete_giro(idx, lab, 10 * giro + s) for s in range(2)], 0)
    np.save(f"{W}/prob_rete_giro{giro}.npy", Pr.astype(np.float16))
    valuta(f"giro {giro}: rete 2 semi (vero + pseudo)", Pr, dict(giro=giro))
    E = 0.5 * (Px + Pr)
    valuta(f"giro {giro}: ensemble rete + XGB", E, dict(giro=giro))
    insegnante = liscia(E)
    valuta(f"giro {giro}: ensemble + lisciatura kNN16", insegnante, dict(giro=giro, principale=(giro == 2)))
    valuta(f"giro {giro}: ensemble + diffusione sul grafo", diffondi(E), dict(giro=giro))

# ensemble più ampio (diversità): tutti i modelli di tutti i giri, pesi uguali
Ptutti = np.mean([P_rete0, P_xgb0] + [np.load(f"{W}/prob_{m}_giro{g}.npy").astype(np.float32)
                                      for g in (1, 2) for m in ("xgb", "rete")], 0)
valuta("tutti i giri: ensemble 6 modelli", Ptutti, dict(giro="tutti"))
valuta("tutti i giri: ensemble 6 modelli + lisciatura kNN16", liscia(Ptutti), dict(giro="tutti"))
valuta("tutti i giri: ensemble 6 modelli + diffusione", diffondi(Ptutti), dict(giro="tutti"))
np.save(f"{W}/prob_finale.npy", insegnante.astype(np.float16))
print("fatto in", round(time.time() - T0), "s")
