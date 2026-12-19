"""Kaggle, notebook 3 (GPU): rete profonda multi-sensore con attenzione sui vicini.

Architettura ("SpecFormer-kNN"):
  - un codificatore 1D-CNN per ogni sensore (VNIR 51, SWIR 141, LWIR 126 bande, spettri "forma")
    + un MLP sulle grandezze spettrali fatte a mano e RGB  -> 4 flussi da 64
  - fusione per concatenazione con "modality dropout" (un flusso intero spento con p=0,15)
  - per ogni punto: i 32 vicini più prossimi (posizione relativa + normale come codifica di
    posizione) passano in 2 strati transformer; si classifica il token del punto centrale
  - testa ausiliaria sul solo punto (senza vicini), peso 0,3
Regole fissate in anticipo (nessuna scelta sul test): 25 epoche, AdamW 1e-3, OneCycle,
pesi di classe (n/n_c)^0,5, label smoothing 0,05, 3 semi per il modello principale.
Varianti di controllo (1 seme): solo SWIR (confronto diretto con lo stato dell'arte),
fusione senza vicini (k=1).
"""
import glob
import json
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn
from scipy.spatial import cKDTree

# <<LIB>>

T0 = time.time()
torch.backends.cudnn.benchmark = True
SRC = sorted(glob.glob("/kaggle/input/**/meta.npz", recursive=True))[0].rsplit("/", 1)[0]
W = "/kaggle/working"
dev = "cuda"
M = np.load(f"{SRC}/meta.npz")
classe, train, test, veg, blocco = M["classe"], M["train"], M["test"], M["veg"], M["blocco"]
xyz = M["xyz"].astype(np.float32)
TR = np.where(train & ~veg & (classe > 0))[0]
TE = np.where(test & ~veg & (classe > 0))[0]
y_all = classe.astype(np.int64)
cnt = np.bincount(y_all[TR], minlength=11)[1:]
peso = (cnt.sum() / cnt) ** 0.5
peso = peso / peso.mean()
print("train", len(TR), "test", len(TE), flush=True)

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
print("ingressi su GPU", {s: tuple(v.shape) for s, v in SP.items()}, tuple(GT.shape),
      round(time.time() - T0), "s", flush=True)

K = 32
_, V = cKDTree(xyz).query(xyz, k=K + 1, workers=-1)
VN = torch.tensor(V.astype(np.int32), device=dev)
XYZ = torch.tensor(xyz, device=dev)
NZ = torch.tensor(M["normale_z"].astype(np.float32), device=dev)
del V
print("vicini", round(time.time() - T0), "s", flush=True)
Y = torch.tensor(y_all - 1, device=dev)


# ------------------------------------------------------------------------ modello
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
        self.tr = nn.TransformerEncoder(strato, 2)
        self.testa = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10))
        self.aux = nn.Linear(d, 10)

    def codifica(self, idx, allena=False):
        parti = [self.enc[s](SP[s][idx].float()) for s in self.sensori]
        if self.tab:
            parti.append(self.mt(GT[idx].float()))
        if allena and len(parti) > 1:  # modality dropout: spegne un flusso intero
            spento = torch.rand(len(idx), len(parti), device=dev) < 0.15
            tutti = spento.all(1, keepdim=True)
            spento = spento & ~tutti
            parti = [p * (~spento[:, j:j + 1]).float() for j, p in enumerate(parti)]
        return self.fus(torch.cat(parti, 1))

    def posizioni(self, c, nb, allena=False):
        rel = XYZ[nb] - XYZ[c][:, None]
        if allena:  # rotazione casuale attorno alla verticale
            a = torch.rand(len(c), 1, device=dev) * 6.2832
            x, yv = rel[..., 0], rel[..., 1]
            rel = torch.stack([x * a.cos() - yv * a.sin(), x * a.sin() + yv * a.cos(), rel[..., 2]], -1)
        dist = rel.norm(dim=-1, keepdim=True)
        return torch.cat([rel / 0.5, dist / 0.5, NZ[nb][..., None]], -1)

    def forward(self, c, allena=False, emb=None):
        nb = VN[c][:, :self.k + 1].long()  # il primo vicino è il punto stesso
        B = nb.shape
        if emb is None:
            h = self.codifica(nb.reshape(-1), allena).view(*B, -1)
        else:
            h = emb[nb].float()
        if self.k == 0:
            z = self.testa(h[:, 0])
            return z, z
        tok = self.tr(h + self.pos(self.posizioni(c, nb, allena)))
        return self.testa(tok[:, 0]), self.aux(h[:, 0])


def allena(sensori, tab=True, k=K, seme=0, epoche=25, lotto=512):
    torch.manual_seed(seme)
    np.random.seed(seme)
    net = Rete(sensori, tab, k=k).to(dev)
    opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
    passi = epoche * (len(TR) // lotto)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=passi, pct_start=0.15)
    lossf = nn.CrossEntropyLoss(weight=torch.tensor(peso, dtype=torch.float32, device=dev),
                                label_smoothing=0.05)
    scaler = torch.cuda.amp.GradScaler()
    tr = torch.tensor(TR, device=dev)
    for ep in range(epoche):
        net.train()
        perm = tr[torch.randperm(len(tr), device=dev)]
        tot = 0.0
        for i in range(len(TR) // lotto):
            c = perm[i * lotto:(i + 1) * lotto]
            with torch.autocast("cuda", dtype=torch.float16):
                z, za = net(c, allena=True)
                loss = lossf(z.float(), Y[c]) + 0.3 * lossf(za.float(), Y[c])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            scaler.step(opt)
            scaler.update()
            sch.step()
            tot += loss.item()
        if ep % 5 == 4 or ep == epoche - 1:
            print(f"  {'+'.join(sensori)} k={k} seme {seme} epoca {ep + 1} perdita {tot / (i + 1):.3f} "
                  f"({round(time.time() - T0)} s)", flush=True)
    return net


@torch.no_grad()
def prevedi(net):
    net.eval()
    with torch.autocast("cuda", dtype=torch.float16):
        emb = torch.empty((len(xyz), 128), dtype=torch.float16, device=dev)
        for s in range(0, len(xyz), 50000):
            emb[s:s + 50000] = net.codifica(torch.arange(s, min(s + 50000, len(xyz)), device=dev))
        out = []
        te = torch.tensor(TE, device=dev)
        for s in range(0, len(te), 8192):
            z, _ = net(te[s:s + 8192], emb=emb)
            out.append(torch.softmax(z.float(), 1).cpu().numpy())
    return np.vstack(out)


righe = []


def valuta(nome, P, extra):
    p = P.argmax(1) + 1
    yt = y_all[TE]
    m = metriche(yt, p)
    ci = bootstrap_blocchi(yt, p, blocco[TE])
    r = dict(esperimento=nome, OA=m["OA"], OA_lo=ci["OA"][0], OA_hi=ci["OA"][1], bAcc=m["bAcc"],
             mF1=m["mF1"], mF1_lo=ci["mF1"][0], mF1_hi=ci["mF1"][1], mIoU=m["mIoU"],
             mIoU_lo=ci["mIoU"][0], mIoU_hi=ci["mIoU"][1], kappa=m["kappa"], **extra)
    for j, c in enumerate(CLASSI):
        r[f"F1_{c}"], r[f"IoU_{c}"] = m["F1"][j], m["IoU"][j]
    righe.append(r)
    np.save(f"{W}/confusione_rete_{len(righe):02d}.npy", m["confusione"])
    json.dump(righe, open(f"{W}/risultati_rete.json", "w"), default=float, indent=1)
    print(f"{nome:50s} OA {m['OA']:.3f} [{ci['OA'][0]:.3f}-{ci['OA'][1]:.3f}] mF1 {m['mF1']:.3f} "
          f"mIoU {m['mIoU']:.3f} ({round(time.time() - T0)} s)", flush=True)


np.save(f"{W}/indici_test.npy", TE.astype(np.int32))

# 1) modello principale: fusione completa, 3 semi
Ps = []
for seme in range(3):
    net = allena(SENSORI, True, K, seme)
    P = prevedi(net)
    Ps.append(P)
    valuta(f"SpecFormer-kNN fusione, seme {seme}", P, dict(modello="SpecFormer-kNN", sensori="tutti", semi=1))
    del net
    torch.cuda.empty_cache()
Pm = np.mean(Ps, 0)
np.save(f"{W}/prob_rete_fusione.npy", Pm.astype(np.float16))
valuta("SpecFormer-kNN fusione, media 3 semi", Pm, dict(modello="SpecFormer-kNN", sensori="tutti", semi=3))

# 2) controlli
for nome, sens, tab, k in [("solo SWIR (spettro, con vicini)", ["swir"], False, K),
                           ("solo LWIR (spettro, con vicini)", ["lwir"], False, K),
                           ("solo VNIR (spettro, con vicini)", ["vnir"], False, K),
                           ("fusione senza vicini (k=0)", SENSORI, True, 0)]:
    net = allena(sens, tab, k, 0)
    P = prevedi(net)
    if nome.startswith("solo SWIR"):
        np.save(f"{W}/prob_rete_swir.npy", P.astype(np.float16))
    valuta(f"SpecFormer-kNN {nome}", P, dict(modello="SpecFormer-kNN", sensori="+".join(sens), semi=1, k=k))
    del net
    torch.cuda.empty_cache()
print("fatto in", round(time.time() - T0), "s")
