"""Per l'appendice del paper 2: numero di parametri della rete e variabilita' tra i due semi di k25."""
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

R = Path(__file__).resolve().parents[1]


class EncSpettro(nn.Module):  # copia di k25
    def __init__(self, d=64):
        super().__init__()
        def blk(a, b, k):
            return nn.Sequential(nn.Conv1d(a, b, k, padding=k // 2), nn.BatchNorm1d(b), nn.GELU())
        self.c = nn.Sequential(blk(1, 32, 7), nn.MaxPool1d(2), blk(32, 64, 5), nn.MaxPool1d(2),
                               blk(64, 96, 3), nn.AdaptiveAvgPool1d(4))
        self.o = nn.Linear(384, d)


def conta(ntab=67, d=128):
    m = nn.ModuleDict({
        "enc": nn.ModuleDict({s: EncSpettro() for s in ["vnir", "swir", "lwir"]}),
        "mt": nn.Sequential(nn.Linear(ntab, 128), nn.GELU(), nn.Linear(128, 64)),
        "fus": nn.Sequential(nn.Linear(256, d), nn.LayerNorm(d), nn.GELU()),
        "pos": nn.Sequential(nn.Linear(5, 64), nn.GELU(), nn.Linear(64, d)),
        "tr": nn.TransformerEncoder(nn.TransformerEncoderLayer(d, 4, 256, 0.1, batch_first=True, norm_first=True),
                                    2, enable_nested_tensor=False),
        "testa": nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 10)), "aux": nn.Linear(d, 10)})
    return sum(p.numel() for p in m.parameters())


print("parametri rete:", conta())

k23 = str(R / "src/k23_combinazioni.py")
sys.path.insert(0, str(R / "src"))
g = {"__file__": k23}
exec(open(k23, encoding="utf-8").read().split("liscia = lambda Q")[0], g)
mis, presta, geo, norm, V16 = (g[k] for k in ["mis", "presta", "geo", "norm", "V16"])
LG = np.load(R / "risultati/k29/prob_lgbm.npy").astype(np.float32)
for s in (0, 1):
    K = norm(np.load(R / f"risultati/k25/prob_rete_k25_seme{s}.npy").astype(np.float32))
    mis(f"rete k25 seme {s} da sola", K)
    mis(f"finale con seme {s}", presta(geo(LG, K, 0.3)[V16].mean(1)))
