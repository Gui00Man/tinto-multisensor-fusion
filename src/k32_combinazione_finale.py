"""k32: combinazione finale con la rete corretta k25 (pseudo proporzionali, nessun peso di classe).

Regole fissate prima:
- componente ad alberi: LightGBM k29 (scelta fatta in k29 su sviluppo e confermata sulla conferma);
- PRINCIPALE: prestito SWIR( liscia16( geometrica(LightGBM 0,3 ; rete k25 0,7) ) ),
  rete k25 = media dei semi disponibili;
- variante V1: rete = media(k25, rete k6 giro 2 / w) (più varietà);
- variante V2: peso alberi 0,4 e 0,2.
La scelta tra principale e varianti si fa sulla metà SVILUPPO; la CONFERMA si legge una volta.
"""
import glob
import sys
from pathlib import Path

import numpy as np

R = Path(__file__).resolve().parents[1]
__file__k23 = str(R / "src/k23_combinazioni.py")
sys.path.insert(0, str(R / "src"))
_g = {"__file__": __file__k23}
exec(open(__file__k23, encoding="utf-8").read().split("liscia = lambda Q")[0], _g)
mis, presta, geo, norm, V16, w, Pn = (_g[k] for k in ["mis", "presta", "geo", "norm", "V16", "w", "Pn"])
liscia = lambda Q: Q[V16].mean(1)  # noqa: E731

semi = sorted(glob.glob(str(R / "risultati/k25/prob_rete_k25_seme*.npy")))
print("semi k25 disponibili:", [Path(s).name for s in semi])
K25 = norm(np.mean([np.load(s).astype(np.float32) for s in semi], 0))
LG = np.load(R / "risultati/k29/prob_lgbm.npy").astype(np.float32)
R6 = norm(Pn / w)
mis("riferimento: LightGBM + rete k6 (79,60)", presta(liscia(geo(LG, R6, 0.3))))
mis("rete k25 da sola", K25)
mis("rete k6 giro 2 (/w) da sola", R6)
F = presta(liscia(geo(LG, K25, 0.3)))
np.save(R / "risultati/k32_principale.npy", F.astype(np.float16))
mis("PRINCIPALE: LightGBM 0,3 + rete k25 0,7", F)
V1 = presta(liscia(geo(LG, norm(K25 + R6), 0.3)))
np.save(R / "risultati/k32_v1.npy", V1.astype(np.float16))
mis("V1: LightGBM 0,3 + media(rete k25, rete k6)", V1)
for a in (0.2, 0.4):
    mis(f"V2: LightGBM {a} + rete k25", presta(liscia(geo(LG, K25, a))))
