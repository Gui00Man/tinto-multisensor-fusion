# Multi-sensor hyperspectral fusion on the Tinto benchmark

Lithological segmentation of a 3D hyperspectral point cloud (Corta Atalaya open pit, Iberian Pyrite Belt) by fusing **VNIR, SWIR, LWIR and RGB**. Evaluated on the official split of the [Tinto benchmark](https://doi.org/10.14278/rodare.2256): 2,889,817 test points, 10 classes.

📄 **Preprint:** [`docs/paper2/paper_tinto_fusion_en.pdf`](docs/paper2/paper_tinto_fusion_en.pdf)

## Results (all test points, official split)

| Method | Sensors | Setting | OA (%) | macro-F1 (%) |
|:---|:---|:---:|:---:|:---:|
| PCT, Afifi et al. 2024 | SWIR | inductive | 71.8 | – |
| Multi-stream GNN, Rizaldy et al. 2024 | SWIR + RGB + geometry | inductive | 76.2 | 65.8 |
| **This work, Stage 1** | VNIR + SWIR + LWIR + RGB | inductive | **76.8** [75.9–77.6] | 66.1 |
| **This work, final** | VNIR + SWIR + LWIR + RGB | transductive | **79.7** [78.7–80.5] | **68.9** |

The two settings are reported separately:

- **Inductive:** trained on the labelled traverses only, so it is directly comparable with published results. The fused ensemble matches the best single-sensor network: +0.6 points, within the confidence interval.
- **Transductive:** also uses the *unlabelled* test-wall spectra, through self-training with pseudo-labels; the test labels are never used. It reaches 79.7 % OA.

On a confirmation half of the wall, which was never used for any choice, the final configuration scores 78.8 %. Confidence intervals come from a spatial block bootstrap.

![Architectures](docs/paper2/figures/f9_architectures.png)

### Main ingredients

1. **Physics-based spectral features.** An illumination-invariant "shape" spectrum, plus 65 indices from continuum-removed absorptions (Al-OH, Fe-OH, Mg-OH, Fe²⁺/Fe³⁺, LWIR Si-O, …).
2. **SpecFormer-kNN network** (0.49 M parameters):
   - one 1D-CNN per sensor, with modality dropout;
   - a Transformer attending over the 32 nearest 3D neighbours.
3. **Gradient boosting** (XGBoost / LightGBM) on the same features, with kNN context statistics.
4. **Decision-level fusion:** a weighted geometric mean of the two models, followed by kNN-16 smoothing.
5. **Self-training on the unlabelled wall.** Pseudo-labels are allocated in proportion to the predicted class shares, to address a strong **label shift** between the training traverses and the test wall.
6. **SWIR imputation** for the 11 % of test points whose SWIR spectrum is missing.

![Step-by-step](docs/paper2/figures/f11_progression.png)

## Repository layout

```
src/
  tinto_lib.py                 shared I/O and feature utilities
  k1_prepara.py                download Tinto from RODARE, build feature tables
  k2_esperimenti.py … k9_*.py  Stage-1 experiments (sensor ablation, network, ensemble, self-training)
  k10_* … k34_*.py             Stage-2 refinements, negative results, MGDC protocol
  k32_combinazione_finale.py   final combination (fusion, smoothing, SWIR imputation)
  k35_* … k38_*.py             paper figures and metrics
  md2pdf_paper.py              Markdown → PDF renderer used for the preprint
  costruisci_kernel.py         packs a script + tinto_lib into a single Kaggle kernel
docs/paper2/                   preprint (Markdown source, PDF, figures)
```

The script names and comments are in Italian; the paper is in English.

## Reproducing

1. Install the dependencies:

   ```
   pip install -r requirements.txt
   ```

2. Get the data from RODARE (DOI [10.14278/rodare.2256](https://doi.org/10.14278/rodare.2256), CC BY 4.0). `k1_prepara.py` downloads it and checks the MD5. The data are **not** redistributed here.
3. Stage 1 was run as Kaggle kernels (GPU), packed by `costruisci_kernel.py`.
4. Stage 2 was run locally on an RTX 3060 Laptop GPU with 6 GB: about 2 h per network seed, and about 25 min for LightGBM on 8 CPU threads. Run the k24, k25, k26 and k29/k31 scripts, then `k32_combinazione_finale.py`.

Hyperparameters are listed in Appendix A of the preprint.

## Citation

```
Manzi, G. (2026). Multi-Sensor Hyperspectral Fusion for Lithological Mapping of 3D Point Clouds:
Inductive and Transductive Results on the Tinto Benchmark. Preprint.
```

Please also cite the dataset: Afifi et al. (2024), *Tinto: Multisensor benchmark for 3D hyperspectral point cloud segmentation in the geosciences*, IEEE TGRS.

## Licence

- **Code:** MIT (see `LICENSE`).
- **Paper text and own figures:** CC BY 4.0.
- **Figure 7, panels (a) and (b):** cropped from Rizaldy et al. 2024, *Remote Sensing* 16, 2336 (CC BY 4.0).
