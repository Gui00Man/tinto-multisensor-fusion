"""Kaggle, notebook 13 (GPU): rete a blocchi di k9 addestrata 3 volte più a lungo + media su più inferenze (TTA).

Motivazione: k9 (15 000 passi/seme) arriva a 77,9-78,0 % da sola; la perdita scendeva ancora a fine corsa.
Regole fissate PRIMA di guardare il risultato:
- stessa rete, stesse etichette (vere + pseudo di prob_finale >= 0,90, max 40 000/classe) e stessi
  iperparametri di k9; unica differenza: 1 seme x 45 000 passi (OneCycle sullo stesso numero di passi);
- pesi salvati (/kaggle/working/rete_blocchi_lunga.pt) per riusarli;
- inferenza: come k9 (ogni blocco diviso in gruppi casuali da 4096 punti, ~18 coperture per punto),
  ripetuta 4 volte con rotazione attorno alla verticale di 0, 90, 180, 270 gradi e partizioni diverse; media;
- modello principale: liscia((questa rete con TTA + rete giro 2 di k6 + XGB giro 2 di k6) / 3),
  da confrontare con 78,6 % (k6) e 78,5 % (stessa formula con k9).
"""
import glob
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.spatial import cKDTree

# <<LIB>>

T0 = time.time()
torch.backends.cudnn.benchmark = True
dev = "cuda"


def trova(nome):
    return sorted(glob.glob(f"/kaggle/input/**/{nome}", recursive=True))[0]


SRC = trova("meta.npz").rsplit("/", 1)[0]
W = "/kaggle/working"
M = np.load(f"{SRC}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float32)
N = len(xyz)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
assert np.array_equal(TE, np.load(trova("indici_test.npy")))
y_all = classe.astype(np.int64)
yt = y_all[TE]
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()

# ------------------------------------------------------------------ etichette (vere + pseudo)
P0 = np.load(trova("prob_finale.npy")).astype(np.float32)
rng = np.random.default_rng(9)
conf, lab = P0.max(1), P0.argmax(1) + 1
ip, lp = [], []
for c in range(1, 11):
    idx = np.where((lab == c) & (conf >= 0.90))[0]
    if len(idx) > 40000:
        idx = rng.choice(idx, 40000, replace=False)
    ip.append(TE[idx]); lp.append(np.full(len(idx), c))
ETI = np.full(N, -1, np.int64)
ETI[np.concatenate(ip)] = np.concatenate(lp) - 1
ETI[TR] = y_all[TR] - 1
print("punti etichettati", (ETI >= 0).sum(), flush=True)

# ------------------------------------------------------------------ ingressi su GPU
def standard(A, idx):
    A = np.asarray(A, np.float32)
    mu, sd = A[idx[::5]].mean(0), A[idx[::5]].std(0) + 1e-4
    return torch.tensor((A - mu) / sd, dtype=torch.float16, device=dev)


SP = {s: standard(np.load(f"{SRC}/forma_{s}_real.npy"), TR) for s in SENSORI}
nomi = json.load(open(f"{SRC}/nomi_grandezze.json"))
base = [i for i, n in enumerate(nomi) if "@" not in n]
G = np.load(f"{SRC}/grandezze_real.npy", mmap_mode="r")
GT = standard(np.c_[np.asarray(G[:, base], np.float32), M["normale_z"], xyz[:, 2]], TR)
XYZ = torch.tensor(xyz, device=dev)
NZ = torch.tensor(M["normale_z"].astype(np.float32), device=dev)
ETI_t = torch.tensor(ETI, device=dev)
print("ingressi su GPU", round(time.time() - T0), "s", flush=True)

# ------------------------------------------------------------------ blocchi
LATO, PASSO, NP = 50.0, 12.5, 4096
cella = np.floor(xyz[:, :2] / PASSO).astype(np.int64)
cella -= cella.min(0)
nx, ny = cella.max(0) + 1
cid = cella[:, 0] * ny + cella[:, 1]
ordine = np.argsort(cid, kind="stable")
inizio = np.searchsorted(cid[ordine], np.arange(nx * ny + 1))
blocchi = []
for gx in range(-1, nx):
    for gy in range(-1, ny):
        parti = [ordine[inizio[a * ny + b]:inizio[a * ny + b + 1]]
                 for a in range(gx - 1, gx + 3) for b in range(gy - 1, gy + 3)
                 if 0 <= a < nx and 0 <= b < ny]
        if parti:
            v = np.concatenate(parti)
            if len(v) >= 512:
                blocchi.append(v.astype(np.int64))
nb = np.array([len(b) for b in blocchi])
n_eti = np.array([(ETI[b] >= 0).sum() for b in blocchi])
print(f"blocchi {len(blocchi)}, punti per blocco mediana {int(np.median(nb))} max {nb.max()}, "
      f"con etichette {(n_eti > 0).sum()}", flush=True)
BL = [torch.tensor(b, device=dev) for b in blocchi]
p_blocco = n_eti / n_eti.sum()


def campione(b):
    v = BL[b]
    if len(v) >= NP:
        return v[torch.randperm(len(v), device=dev)[:NP]]
    return v[torch.randint(0, len(v), (NP,), device=dev)]


# ------------------------------------------------------------------ modello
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


@torch.no_grad()
def knn(x, k):  # x: (B, N, C) -> indici (B, N, k)
    d = torch.cdist(x.float(), x.float())
    return d.topk(k, dim=-1, largest=False).indices


def edge(x, idx):  # (B,N,C),(B,N,k) -> (B,N,k,2C)
    B, N, C = x.shape
    k = idx.shape[-1]
    vic = torch.gather(x, 1, idx.reshape(B, N * k, 1).expand(-1, -1, C)).view(B, N, k, C)
    xi = x[:, :, None].expand(-1, -1, k, -1)
    return torch.cat([xi, vic - xi], -1)


class EdgeConv(nn.Module):
    def __init__(self, a, b):
        super().__init__()
        self.f = nn.Sequential(nn.Linear(2 * a, b), nn.LayerNorm(b), nn.GELU(), nn.Linear(b, b),
                               nn.LayerNorm(b), nn.GELU())

    def forward(self, x, idx):
        return self.f(edge(x, idx)).max(2).values


class ReteBlocchi(nn.Module):
    def __init__(self, d=128, k=20):
        super().__init__()
        self.k = k
        self.enc = nn.ModuleDict({s: EncSpettro() for s in SENSORI})
        self.mt = nn.Sequential(nn.Linear(GT.shape[1], 128), nn.GELU(), nn.Linear(128, 64))
        self.fus = nn.Sequential(nn.Linear(64 * 4, d), nn.LayerNorm(d), nn.GELU())
        self.pos = nn.Sequential(nn.Linear(4, 32), nn.GELU(), nn.Linear(32, 32))
        self.e1 = EdgeConv(d + 32, 128)
        self.e2 = EdgeConv(128, 128)
        self.e3 = EdgeConv(128, 128)
        self.glob = nn.Sequential(nn.Linear(384, 256), nn.LayerNorm(256), nn.GELU())
        self.testa = nn.Sequential(nn.Linear(384 + 256 + d, 256), nn.LayerNorm(256), nn.GELU(),
                                   nn.Dropout(0.3), nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 10))

    def codifica(self, idx, allena):
        parti = [self.enc[s](SP[s][idx].float()) for s in SENSORI] + [self.mt(GT[idx].float())]
        if allena:
            spento = torch.rand(len(idx), 4, device=dev) < 0.15
            spento = spento & ~spento.all(1, keepdim=True)
            parti = [p * (~spento[:, j:j + 1]).float() for j, p in enumerate(parti)]
        return self.fus(torch.cat(parti, 1))

    def forward(self, idx, allena=False, angolo=0.0):  # idx: (B, NP)
        B, n = idx.shape
        h = self.codifica(idx.reshape(-1), allena).view(B, n, -1)
        p = XYZ[idx]
        p = p - p.mean(1, keepdim=True)
        if allena:
            a = torch.rand(B, 1, device=dev) * 6.2832
            x, yv = p[..., 0], p[..., 1]
            p = torch.stack([x * a.cos() - yv * a.sin(), x * a.sin() + yv * a.cos(), p[..., 2]], -1)
        elif angolo:
            ca, sa = float(np.cos(angolo)), float(np.sin(angolo))
            x, yv = p[..., 0], p[..., 1]
            p = torch.stack([x * ca - yv * sa, x * sa + yv * ca, p[..., 2]], -1)
        x0 = torch.cat([h, self.pos(torch.cat([p / 25.0, NZ[idx][..., None]], -1))], -1)
        x1 = self.e1(x0, knn(p, self.k))
        x2 = self.e2(x1, knn(x1, self.k))
        x3 = self.e3(x2, knn(x2, self.k))
        loc = torch.cat([x1, x2, x3], -1)
        g = self.glob(loc).max(1, keepdim=True).values.expand(-1, n, -1)
        return self.testa(torch.cat([loc, g, h], -1))


def allena(seme, passi=15000, lotto=4):
    torch.manual_seed(seme)
    g = np.random.default_rng(seme)
    net = ReteBlocchi().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=passi, pct_start=0.1)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(peso, dtype=torch.float32, device=dev),
                                label_smoothing=0.05, ignore_index=-1)
    scaler = torch.amp.GradScaler("cuda")
    tot = 0.0
    for it in range(passi):
        net.train()
        bs = g.choice(len(BL), lotto, p=p_blocco)
        idx = torch.stack([campione(b) for b in bs])
        with torch.autocast("cuda", dtype=torch.float16):
            z = net(idx, allena=True)
            loss = lossf(z.float().reshape(-1, 10), ETI_t[idx].reshape(-1))
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()
        sch.step()
        tot += loss.item()
        if (it + 1) % 1000 == 0:
            print(f"  seme {seme} passo {it + 1}/{passi} perdita {tot / 1000:.3f} ({round(time.time() - T0)} s)", flush=True)
            tot = 0.0
    return net


pos_test = np.full(N, -1, np.int64)
pos_test[TE] = np.arange(len(TE))
POS_t = torch.tensor(pos_test, device=dev)


@torch.no_grad()
def prevedi(net, seme, angolo=0.0):
    net.eval()
    torch.manual_seed(1000 + seme)
    somma = torch.zeros((len(TE), 10), device=dev)
    conta = torch.zeros(len(TE), device=dev)
    coda = []

    def svuota():
        idx = torch.stack(coda)
        with torch.autocast("cuda", dtype=torch.float16):
            pr = torch.softmax(net(idx, angolo=angolo).float(), -1)
        pt = POS_t[idx]
        m = pt >= 0
        somma.index_add_(0, pt[m], pr[m])
        conta.index_add_(0, pt[m], torch.ones(int(m.sum()), device=dev))
        coda.clear()

    for b in range(len(BL)):
        v = BL[b]
        if (POS_t[v] >= 0).sum() == 0:
            continue
        v = v[torch.randperm(len(v), device=dev)]
        resto = (-len(v)) % NP
        if resto:
            v = torch.cat([v, v[torch.randint(0, len(v), (resto,), device=dev)]])
        for s in range(0, len(v), NP):
            coda.append(v[s:s + NP])
            if len(coda) == 4:
                svuota()
    if coda:
        svuota()
    print(f"  copertura: min {conta.min().item():.0f} mediana {conta.median().item():.0f} volte", flush=True)
    return (somma / conta.clamp(min=1)[:, None]).cpu().numpy()


_, VT = cKDTree(xyz[TE]).query(xyz[TE], k=16, workers=-1)


def liscia(Q):
    return np.mean(Q[VT], axis=1)


righe = []


def valuta(nome, P):
    p = P.argmax(1) + 1
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"])
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
    righe.append(r)
    np.save(f"{W}/confusione_blocchi_{len(righe):02d}.npy", m["confusione"])
    pd.DataFrame(righe).to_csv(f"{W}/risultati_blocchi.csv", index=False)
    print(f"{nome:55s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f} F1 shale {m['F1'][3]:.2f} mafB {m['F1'][6]:.2f} ({round(time.time() - T0)} s)",
          flush=True)


P_rete2 = np.load(trova("prob_rete_giro2.npy")).astype(np.float32)
P_xgb2 = np.load(trova("prob_xgb_giro2.npy")).astype(np.float32)
valuta("riferimento k6 (prob_finale)", P0)
net = allena(0, passi=45000)
torch.save(net.state_dict(), f"{W}/rete_blocchi_lunga.pt")
Ps = []
for j, ang in enumerate((0.0, 90.0, 180.0, 270.0)):
    P = prevedi(net, 10 + j, angolo=np.deg2rad(ang))
    Ps.append(P)
    np.save(f"{W}/prob_blocchi_lunga_rot{int(ang)}.npy", P.astype(np.float16))
    if j == 0:
        valuta("rete a blocchi 45 000 passi, senza TTA", P)
Pb = np.mean(Ps, 0)
np.save(f"{W}/prob_blocchi_lunga_tta.npy", Pb.astype(np.float16))
valuta("rete a blocchi 45 000 passi, TTA 4 rotazioni", Pb)
valuta("rete a blocchi 45 000 passi, TTA + lisciatura", liscia(Pb))
E = liscia((Pb + P_rete2 + P_xgb2) / 3)
np.save(f"{W}/prob_ensemble_lunga.npy", E.astype(np.float16))
valuta("PRINCIPALE: blocchi lunga TTA + rete giro2 + XGB giro2 + lisciatura", E)
print("fatto in", round(time.time() - T0), "s")
