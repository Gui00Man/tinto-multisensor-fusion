# Multi-Sensor Hyperspectral Fusion for Lithological Mapping of 3D Point Clouds: Inductive and Transductive Results on the Tinto Benchmark

@@ **Guido Manzi**
@@ *Independent researcher*
@@ Preprint, December 2026

> **Abstract.** Tinto is a public benchmark for the lithological segmentation of a hyperspectral point cloud of an open-pit wall, with VNIR, SWIR and LWIR spectra, RGB colour and ten geological classes. The best published result under the official protocol, 76.2 % overall accuracy (OA), was obtained by a multi-stream graph network that uses a single hyperspectral sensor. This study fuses all three sensors and compares the two designs. The proposed pipeline combines illumination-invariant spectral features and mineral indices, a lightweight neighbourhood-attention network and gradient boosting, fused at the decision level. Trained only on the labelled traverses (inductive setting), it reaches 76.8 % OA, comparable to the previous state of the art. When the unlabelled spectra of the test wall are also used for self-training (transductive setting), it reaches 79.7 % OA (95 % CI 78.7–80.5) and 68.9 % macro-F1 on all 2.89 million test points. Two properties of the benchmark proved important: a strong shift in class proportions between training traverses and test wall, worth about 1.5 OA points, and missing SWIR spectra for 11 % of the test points. Simple corrections for both contributed about one point. An analysis of the residual errors shows that about one third lie within 1 m of mapped contacts.
>
> **Keywords:** hyperspectral point cloud; multi-sensor data fusion; lithological mapping; semantic segmentation; self-training; label shift; Tinto benchmark

## 1. Introduction

Hyperspectral imaging of outcrops and mine faces allows lithology and alteration mineralogy to be mapped remotely, rapidly and safely. When hyperspectral images are projected onto a photogrammetric 3D model, each point carries a position, a colour and one or more spectra. Such a dataset is called a *hypercloud*, and its classification into rock types produces a 3D geological map.

The Tinto benchmark [1] provides such data for the Corta Atalaya open pit in the Iberian Pyrite Belt, with three spectral ranges: visible and near infrared (VNIR), short-wave infrared (SWIR) and long-wave infrared (LWIR). Training labels are restricted to three bench traverses; the rest of the wall, about 2.9 million points, forms the test set. Models must therefore extrapolate tens to hundreds of metres away from the labelled data.

The strongest published model evaluated under the official protocol is the multi-stream graph network of Rizaldy et al. [2], which reaches 76.2 % OA with SWIR. Each model in [2] uses a single hyperspectral sensor, and the fusion of several sensors is listed there as future work. This study addresses two questions: *how much does multi-sensor fusion improve lithological mapping on Tinto, and which design choices are responsible for the gain?* No new deep architecture is proposed; established components are combined, compared with the 2024 design and evaluated step by step.

The terms used throughout the paper are defined in Table 1. Results are always reported for two settings: *inductive*, comparable with [2], and *transductive*, which additionally uses the unlabelled test spectra.

Table: Terminology used in this paper.

| Term | Meaning |
|:---|:---|
| Inductive setting | models trained on the labelled traverses only; test spectra are seen only at prediction time |
| Transductive setting | the unlabelled spectra of the test wall are also used during training (never its labels) |
| Pseudo-label | a class predicted by the model for an unlabelled point and then used as a training label |
| Teacher | the model whose confident predictions provide the pseudo-labels |
| Self-training | retraining on true labels plus pseudo-labels |
| Label shift | a difference in class proportions between training and test data |
| Stage 1 | the inductive fused ensemble (76.8 % OA) |
| Stage 2 | the transductive refinement: self-training (Stage 2a, 78.6 %) and corrections for label shift and missing SWIR (final configuration, 79.7 %) |

The main contributions are:

1. A fusion pipeline for VNIR, SWIR, LWIR and RGB that reaches 76.8 % OA in the inductive setting and 79.7 % OA and 68.9 % macro-F1 in the transductive setting, on all test points.
2. A systematic comparison of the two designs (Table 2, Figure 1) and a step-by-step decomposition of the gain (Figure 5).
3. The identification of two properties of the benchmark that affect any method, label shift and missing SWIR spectra, together with simple corrections.
4. An analysis of residual errors that separates contact-related errors from confident errors in large, spectrally atypical patches.

## 2. Related Work

**The Tinto benchmark.** Afifi et al. [1] introduced the dataset and evaluated point-cloud networks such as PointNet, PointNet++, DGCNN and the Point Cloud Transformer (PCT). The best result on real data was 71.8 % OA, obtained by PCT with SWIR. A synthetic twin with simulated spectra was released alongside the real data.

**Multi-stream networks.** Rizaldy et al. [2] proposed a network based on EdgeConv in which hyperspectral bands, RGB colour and 28 eigenvalue-based geometric descriptors are processed by separate streams and then fused in a shared graph network, with a 3D convolution along the spectral axis acting as channel attention. The network reached 76.2 %, 67.7 % and 66.5 % OA with SWIR, VNIR and LWIR, respectively. Their ablation showed that concatenating modalities at the input does not help, whereas separate streams do. Channel-attention modules were further studied on the synthetic data [3].

**Multi-sensor fusion.** Afifi et al. [5] fused several hyperspectral sensors on Tinto with residual MLPs and early, intermediate and late fusion, and reported gains over single-sensor models. The full results are not openly available, which prevents a quantitative comparison.

**Spatial consistency.** Wu et al. [4] proposed a mask-guided diffusion-consistency network (MGDC), trained jointly with strong kNN smoothing. It reports 80.9 % OA under a different test protocol, discussed in Section 6.2.

## 3. Dataset and Evaluation Protocol

**Sensors.** VNIR (51 bands, 0.50–0.90 µm) and SWIR (141 bands, 1.0–2.4 µm) were acquired from tripod-mounted cameras; LWIR (126 bands, 7.7–11.8 µm) comes from an airborne survey with a ground footprint of about 1.2 m. All three are projected onto the same photogrammetric point cloud [1]. VNIR is mainly sensitive to iron oxides and hydroxides, SWIR to OH-bearing minerals (white mica, chlorite, kaolinite, alunite, jarosite) and LWIR to the silicate framework (quartz, feldspars, mafic minerals).

**Classes and split.** The ten classes are saprolite, chert, sulphide, shale, purple shale, mafic A and B, and felsic A, B and C; vegetation is excluded. The official split is used: 297,968 labelled training points on three traverses and 2,889,817 test points, all of which are evaluated.

**Metrics.** Overall accuracy (OA), macro-F1 (the unweighted mean of class-wise F1, "unbal-mF1" in [2]), mean intersection over union (mIoU), balanced accuracy and Cohen's kappa are reported. 95 % confidence intervals come from 300 bootstrap resamples of 10 × 10 m spatial blocks.

**Model selection.** Stage 1 and Stage 2a were fixed before any test score was inspected. For the final corrections, a few pre-listed options (such as ensemble weights or an imputation radius) had to be compared. To avoid selecting on the whole test set, the test wall was divided into 50 m cells, randomly assigned to a *development* half (54 % of the points) and a *confirmation* half (46 %). Options were compared on the development half only, and the selected configuration was evaluated once on the confirmation half. Test labels were never used for training.

## 4. Methodology

### 4.1 Design Comparison

Figure 1 and Table 2 summarise the differences between the 2024 multi-stream network and the proposed pipeline.

Table: Design comparison between the multi-stream network of Rizaldy et al. [2] and the pipeline proposed in this study.

| Design aspect | Rizaldy et al. 2024 [2] | This study |
|:---|:---|:---|
| Hyperspectral input | one sensor per model (SWIR, VNIR or LWIR) | all three sensors in a single model |
| Spectral representation | raw bands; 3D convolution along the band axis as channel attention | illumination-invariant shape spectrum and 65 indices from continuum-removed absorptions |
| Additional modalities | RGB and 28 geometric descriptors, each in its own stream | RGB as features; geometry only as relative neighbour position |
| Fusion strategy | intermediate fusion of stream outputs within one network | feature-level fusion of sensors; decision-level fusion of two model families |
| Spatial context | EdgeConv on dynamic kNN graphs within 50 × 50 m blocks of 4096 points | fixed 3D neighbourhood: attention over 32 neighbours; feature statistics over 16 and 64 neighbours |
| Model families | one deep network | 1D-CNN + Transformer network; gradient-boosted trees |
| Training data | labelled traverses | Stage 1: labelled traverses; Stage 2: plus pseudo-labels on the wall |
| Class imbalance | class weights 1 − n~c~/n | Stage 1: class weights; Stage 2: none, pseudo-labels proportional to predicted class shares |
| Post-processing | none | kNN-16 probability smoothing; SWIR imputation |
| OA, all test points | 76.2 % (SWIR) | 76.8 % inductive; 79.7 % transductive |

![Figure 1. Architectures compared. (a) Multi-stream graph network of Rizaldy et al. [2], redrawn from its description. (b) Proposed pipeline: the three sensors and the spectral indices are encoded separately and fused into one token per point, which attends to its 32 nearest neighbours; a gradient-boosting model receives the same information as tabular features; both are fused at the decision level, and the fused prediction provides pseudo-labels on the unlabelled wall (Stage 2).](figures/f9_architectures.png){w=0.85}

Three considerations motivated the design. First, the sensors are complementary: classes that are similar in one range may be separable in another, for instance units with similar OH-bearing minerals in SWIR but different iron-oxide content in VNIR. Second, the training data consist of only three traverses; a network that must learn the position and depth of absorption features from about 300,000 points risks also learning the illumination and geometry of those traverses, so explicit, illumination-robust spectral descriptors were provided to both models. Third, models of different families make partly independent errors, so their combination can exceed either alone.

### 4.2 Spectral Features

For each sensor, a *shape spectrum* is computed as the logarithm of the spectrum divided by its mean, which removes multiplicative illumination effects, together with 12 principal components fitted on training points only. The following indices are derived after continuum removal: depth and wavelength position of the Al-OH (2150–2228 nm), Fe-OH (2228–2290 nm) and Mg-OH/carbonate (2290–2380 nm) absorptions; ferrous and ferric iron ratios; the 900 nm crystal-field band; the kaolinite/alunite doublet ratio; LWIR Si-O, felsic and mafic emissivity minima and quartz ratios; RGB colour and luminance. This gives 65 per-point features. For the tree model, spatial context is added as the mean and standard deviation of these features over the 16 nearest neighbours and their mean over the 64 nearest neighbours: 260 features in total.

### 4.3 SpecFormer-kNN Network

Each sensor is encoded by a dedicated 1D-CNN (three blocks of convolution, batch normalisation, GELU and pooling, then a linear projection to 64 dimensions), and the spectral indices by an MLP. The four embeddings are concatenated with *modality dropout*: during training each stream is set to zero with probability 0.15, so that the model remains informative when a sensor is missing or noisy. A linear layer produces a 128-dimensional token per point. The tokens of each point and of its 32 nearest neighbours in 3D receive a learned relative-position encoding and pass through two Transformer encoder layers; the class is predicted from the centre token. An auxiliary head on the centre point alone keeps the per-point encoder discriminative. The network has 0.49 million parameters; training details are given in Appendix A.

The main difference from [2] is how spatial context is introduced. In [2], dynamic graphs are rebuilt in feature space at each layer on large blocks. Here the neighbourhood is fixed in 3D and small, so every labelled point can serve as a training sample without block sampling. A block network in the style of [2], with the same fused encoders, did not perform better (Table 5).

### 4.4 Gradient Boosting

Stage 1 uses XGBoost [6] and Stage 2 uses LightGBM [7], both with 600 trees on the 260 features (Appendix A); LightGBM improved the Stage-2 ensemble by 0.25 OA points. In Stage 2 the tree model does not use LWIR features (Section 5.3).

### 4.5 Decision-Level Fusion and Smoothing

The class probabilities of the tree model, T, and of the network, N, are combined through a weighted geometric mean, P proportional to T^w^ · N^(1−w)^, renormalised over the classes, and then averaged over the 16 nearest neighbours in 3D. Compared with the arithmetic mean, the geometric mean penalises classes on which the two models disagree. Stage 1 uses the arithmetic mean with equal weights; Stage 2 uses the geometric mean with w = 0.3, selected on the development half among 0.3, 0.4, 0.5, 0.6 and 0.7.

### 4.6 Self-Training (Stage 2)

The fused prediction of Stage 1 serves as a *teacher*. Points of the test wall predicted with a probability of at least 0.90 become candidate pseudo-labels; both models are retrained from scratch on true plus pseudo-labels, and the new ensemble becomes the next teacher. Only the unlabelled spectra and the model's own predictions are used. In Stage 2a, up to 40,000 pseudo-labels per class were drawn at random among the candidates, with class weights, for two rounds. The final configuration introduces two changes, motivated by the label shift described in Section 5.5:

- **Proportional allocation of pseudo-labels.** A budget of 400,000 pseudo-labels is distributed among the classes in proportion to the class shares predicted on the wall by the teacher, with a minimum of 3,000 per class, and drawn at random among the candidates of each class. The training set thus reflects the class distribution of the wall rather than that of the traverses. A posteriori, 85 % of these pseudo-labels were correct.
- **Removal of class weights.** Class weights shift predictions towards rare classes. On Tinto, several classes that are rare on the traverses, such as chert, are even rarer on the wall, so weighting works against accuracy.

### 4.7 Imputation of Missing SWIR

For 11.0 % of the test points (2.7 % of the training points) the SWIR spectrum is entirely zero; VNIR is also missing for 6.2 % of the test points, always together with SWIR. These gaps stem from the projection of the SWIR images onto the point cloud. On such points accuracy was 70 %, against 80 % elsewhere, while the nearest point with a valid SWIR spectrum lies at a median distance of only 0.67 m. The class probabilities of each point without SWIR are therefore replaced by the mean probabilities of its eight nearest test points with SWIR within 2 m; points without such neighbours keep their own prediction.

## 5. Results

### 5.1 Overall Accuracy

Table 3 compares the proposed pipeline with published results under the official protocol, separating the inductive and transductive settings; Figure 2 shows the same comparison graphically.

Table: Results on all 2,889,817 test points of the official Tinto split. Ind. = inductive, Trans. = transductive (Table 1). 95 % confidence intervals from a spatial block bootstrap.

| Method | Sensors | Setting | OA (%) | macro-F1 (%) | mIoU (%) |
|:---|:---|:---:|:---:|:---:|:---:|
| PCT, Afifi et al. [1] | SWIR | Ind. | 71.8 | – | – |
| Multi-stream GNN, Rizaldy et al. [2] | LWIR + RGB + geometry | Ind. | 66.5 | – | – |
| Multi-stream GNN, Rizaldy et al. [2] | VNIR + RGB + geometry | Ind. | 67.7 | – | – |
| Multi-stream GNN, Rizaldy et al. [2] | SWIR + RGB + geometry | Ind. | 76.2 | 65.8 | – |
| **This study, Stage 1** | **VNIR + SWIR + LWIR + RGB** | **Ind.** | **76.8 [75.9–77.6]** | **66.1** | **51.6** |
| This study, Stage 2a | VNIR + SWIR + LWIR + RGB | Trans. | 78.6 [77.6–79.4] | 67.8 | 53.6 |
| **This study, final** | **VNIR + SWIR + LWIR + RGB** | **Trans.** | **79.7 [78.7–80.5]** | **68.9 [67.1–70.5]** | **54.8** |

![Figure 2. Overall accuracy on the official Tinto test split (all test points). Grey: published results [1, 2]; light blue: Stage 1 and Stage 2a of this study; blue: final configuration with its 95 % block-bootstrap interval. The dotted line marks the previous state of the art.](figures/f3_oa_comparison.png){w=0.75}

In the **inductive setting**, which is directly comparable with [2], the fused ensemble reaches 76.8 %, a gain of 0.6 points that lies within the confidence interval: sensor fusion alone matches, but does not clearly exceed, the best single-sensor network. In the **transductive setting**, self-training raises OA to 78.6 %, and the corrections for label shift and missing SWIR to 79.7 %, with a balanced accuracy of 72.3 % and a Cohen's kappa of 0.746. On the confirmation half alone, which was not used for any choice, the final configuration reaches 78.8 % against 77.8 % for Stage 2a. Repeating Stage 2 with two network seeds gives 79.65 % and 79.61 % (79.66 % for their average), so seed variability is small compared with the confidence interval.

### 5.2 Class-Wise Performance

Table 4 and Figure 3 report class-wise F1 scores. F1 increases for seven classes, is unchanged for mafic B and decreases for chert (−1.1) and purple shale (−5.4). The largest gains concern sulphide (+13.2), saprolite (+7.6) and felsic B (+7.4), units whose identification benefits from combining iron-related (VNIR) and OH-related (SWIR) absorptions. Chert and purple shale occur as thin, rare units and are the most affected by spatial smoothing and by the correction for label shift, which lowers the predicted frequency of classes that are rarer on the wall than on the traverses.

Table: Class-wise F1 scores (%) of the best model of Rizaldy et al. [2] (SWIR + RGB + geometry, Table 3 of that study) and of the final configuration of this study. Best value per class in bold.

| Class | Test share (%) | Rizaldy et al. [2] | This study | Δ |
|:---|:---:|:---:|:---:|:---:|
| Saprolite | 10.7 | 72.3 | **79.9** | +7.6 |
| Chert | 1.0 | **43.9** | 42.8 | −1.1 |
| Sulphide | 4.5 | 63.2 | **76.4** | +13.2 |
| Shale | 32.8 | 82.0 | **85.5** | +3.5 |
| Purple shale | 1.4 | **36.8** | 31.4 | −5.4 |
| Mafic A | 25.7 | 81.6 | **83.2** | +1.6 |
| Mafic B | 10.2 | 73.8 | 73.8 | 0.0 |
| Felsic A | 5.8 | 72.3 | **73.4** | +1.1 |
| Felsic B | 3.0 | 58.9 | **66.3** | +7.4 |
| Felsic C | 5.1 | 72.9 | **76.7** | +3.8 |
| **Mean (macro-F1)** | – | 65.8 | **68.9** | **+3.1** |

![Figure 3. Class-wise F1 scores of the best model of Rizaldy et al. [2] and of the final configuration of this study. Values above the bars are differences in F1 points.](figures/f4_per_class_f1.png){w=0.85}

### 5.3 Contribution of Sensor Fusion

Figure 4 reports the OA of the gradient-boosting model of Stage 1 for each sensor and their combinations.

![Figure 4. Effect of sensor fusion. Bars: OA of the Stage-1 gradient-boosting model (inductive) for single sensors and their combinations. Horizontal lines: multi-stream network of [2] with the same single sensor plus RGB and geometry. Dashed line: final configuration.](figures/f10_fusion.png){w=0.85}

With a single sensor, the network of [2] is clearly superior: 76.2 % against 69.2 % for SWIR, with larger differences for VNIR and LWIR. The single-sensor models of this study use no RGB, and the network of this study behaves similarly to the trees in this setting (SWIR 69.8 %, VNIR 59.5 %, LWIR 38.1 %). **The multi-stream graph network is therefore the stronger single-sensor encoder.** Sensor fusion closes most of this gap: VNIR + SWIR adds 3.4 points to SWIR alone and RGB a further 1.6 points, for 74.2 % with the tree model alone; the ensemble with the network reaches 76.8 %. The gain over [2] thus comes from combining sensors and model families, and, in the transductive setting, from the unlabelled data, not from a better single-sensor encoder. The multi-stream encoder of [2], applied to each sensor within a fused model, is therefore a promising direction.

LWIR requires separate consideration. Its 1.2 m footprint is coarse compared with the metre-scale mapped geology. In Stage 1, adding LWIR to VNIR and SWIR left the tree-model OA unchanged; in Stage 2, removing the LWIR features from the tree model improved the ensemble by 0.5 points (79.0 % against 78.5 % in a controlled comparison), with gains located far from contacts. LWIR is retained in the network, where modality dropout lets it contribute only when informative.

### 5.4 Step-by-Step Analysis

Figure 5 decomposes the improvement from the previous state of the art to the final configuration; each step was evaluated on all test points and selected on the development half. Self-training provides the largest single gain (+1.8 points). The corrections of the final configuration add 1.1 points in total: none is large on its own, but their effects accumulate.

![Figure 5. Step-by-step improvement in OA on all test points. Grey: previous state of the art [2]; light blue: Stage 1 (inductive); green: gain of each subsequent step.](figures/f11_progression.png){w=0.85}

### 5.5 Label Shift Between Traverses and Wall

The class distribution of the training traverses differs markedly from that of the test wall (Figure 6). Shale makes up 14.9 % of the training points but 32.8 % of the test points; chert decreases from 7.4 % to 1.0 % and mafic B from 21.1 % to 10.2 %. A model trained on the traverses inherits their class distribution as a prior: even the final configuration predicts only 29.0 % shale and 3.3 % chert.

![Figure 6. Share of each class in the training traverses, in the test wall (reference labels) and in the predictions of Stage 2a and of the final configuration.](figures/f6_label_shift.png){w=0.85}

The size of this effect was estimated with a *diagnostic experiment that uses test labels and is not a valid result*: ten class-wise offsets on the log-probabilities were fitted on the development half and applied to the confirmation half. OA rose to 80.3 % on the confirmation half and 81.2 % on all points, so knowledge of the true class proportions of the wall would be worth about 1.5 points. A standard label-free correction of class priors based on expectation–maximisation [8] did not recover this gain, possibly because the shift varies across the wall; the proportional allocation of pseudo-labels recovers part of it. As a property of the benchmark split, this shift limits any model trained on the traverses with their class distribution.

### 5.6 Qualitative Comparison

Figure 7 compares the predictions of [2] and of this study in approximately the same oblique view. Both maps reproduce the large-scale geology: the mafic arc in the north, the sulphide body in the east and the felsic sequence in the south-west. The prediction of this study shows fewer scattered points of wrong classes within the shale background, but over-predicts chert and saprolite in the western sector. The errors concentrate in the eastern sulphide–shale zone and along the felsic sequence.

![Figure 7. Qualitative comparison in an oblique view. (a, b) Ground truth and prediction of the multi-stream network (76.2 % OA), cropped from Rizaldy et al. [2], Figure 6, panels (i) and (h) (© the authors, CC BY 4.0; cropped, panel letters removed). (c–e) Ground truth of the test points, prediction of the final configuration and its errors, rendered by this study from a similar viewpoint.](figures/f12_oblique_comparison.png)

### 5.7 Negative Results

Several alternatives were evaluated under the same protocol without improving the results (Table 5). They are reported for completeness, as they delimit the design space explored.

Table: Alternatives that did not improve the pipeline. OA on all test points; reference value in parentheses.

| Alternative | Implementation | Outcome |
|:---|:---|:---|
| Block-based network as in [2] | DGCNN on 50 × 50 m blocks of 4096 points with the fused encoders of this study | 78.2 % alone, 78.5 % in ensemble (78.6 %) |
| Explicit geometric features | eigenvalue-based shape descriptors at three scales | no gain; 1.4 % of feature importance |
| Mineralogical specialists | second-stage models for felsic A/B/C and mafic classes with 18 additional SWIR indices | no gain |
| Cleaner training labels | removal of training points within 1 m of a contact | no gain |
| Joint training with strong smoothing | block network with a differentiable kNN-64 smoothing layer, as in [4] | 74.8 % under the protocol of [4] |
| Self-supervised pre-training | masked spectral auto-encoder on all 3.2 M points | no gain in ensemble |
| Dedicated model without SWIR | tree model on VNIR, LWIR and RGB for points lacking SWIR | inferior to imputation |
| Larger budgets | more pseudo-labels or rounds; larger tree models; coordinates as features | saturated (±0.05 points) |

## 6. Discussion

### 6.1 Analysis of Residual Errors

Figure 8 relates accuracy to the distance from the nearest mapped contact. Points within 1 m of a contact are 18 % of the test set but 37 % of the errors; within 0.5 m accuracy drops to 48 %, whereas beyond 1 m OA reaches 84.4 %. These errors combine mixed signals at the sensor footprint, uncertainty in the position of mapped contacts and the smoothing inherent to neighbourhood-based models. The corrections of the final configuration improved accuracy at all distances, most clearly beyond 2 m from contacts.

![Figure 8. (a) Accuracy per class of distance to the nearest mapped contact, for Stage 2a and the final configuration. (b) Share of all errors of the final configuration in each distance class.](figures/f7_errors_contacts.png){w=0.85}

A second group consists of confident errors in large patches far from contacts. Errors with a predicted probability of at least 0.97 located at least 5 m from a contact account for 25 % of all errors of the final configuration. The four largest groups are all points mapped as shale but predicted as mafic A (36,000 points), sulphide (26,000), saprolite (26,000) and chert (24,000). For the sulphide and chert groups, 80 % and 70 % of the points are spectrally closer to the median of the predicted class than to that of shale, against 12 % and 4 % for correctly classified shale (Figure 9). These points are therefore either spectrally atypical shale absent from the traverses or units mapped at a coarser scale than the spectra resolve, and they cannot be corrected by a model trained on the available labels. The mafic A and saprolite groups, by contrast, remain spectrally closer to shale (12 % and 10 % closer to the predicted class) and represent genuine model errors.

![Figure 9. Confident errors far from contacts (final configuration): median SWIR spectra of points mapped as shale but predicted as mafic A, sulphide or saprolite, compared with the median spectra of correctly classified points of the two classes involved.](figures/f8_confident_errors.png)

### 6.2 Comparison with MGDC

MGDC [4] reports 80.9 % OA with SWIR, RGB and geometry under a different protocol: in each 50 m cell with at least 100 test points, 1024 points are sampled (with replacement where fewer are available), for 195 blocks. Re-implementing this protocol yields the same 195 blocks, on which the final configuration of this study scores 79.3 ± 0.1 %, 1.6 points below MGDC. The ablations in [4] indicate that its gain stems mainly from joint training with strong spatial smoothing. An attempt to reproduce this component from its description was unsuccessful (Table 5), and the code of [4] is not publicly available. Combining MGDC-style spatial consistency with multi-sensor fusion remains an open question.

### 6.3 Limitations

The transductive result requires the unlabelled test wall at training time. This matches the practical mapping scenario, in which the entire outcrop is available, but it is not directly comparable with inductive results; for this reason both settings are reported. Some options of the final configuration were selected using test labels on the development half; the confirmation half, evaluated once, gives 78.8 %. A stricter protocol would select these options on held-out traverses. Only one site and one split were evaluated. Finally, the network of this study is a weaker single-sensor encoder than that of [2], and a combination of both designs has not yet been tested.

## 7. Conclusions

The multi-stream network of Rizaldy et al. showed that each modality of a hypercloud benefits from a dedicated processing stream, and reached 76.2 % OA on Tinto with a single hyperspectral sensor. Following the direction indicated in that study, this work fused all three hyperspectral sensors with RGB, using physics-based spectral descriptors, a lightweight neighbourhood-attention network and gradient boosting. In the inductive setting the fused pipeline reaches 76.8 %, on par with the best single-sensor network. In the transductive setting, self-training on the unlabelled wall with corrections for label shift and missing SWIR raises OA to 79.7 % and macro-F1 to 68.9 %. Two properties of the benchmark were identified that are relevant to any future method: a strong label shift between traverses and test wall, and missing SWIR spectra for 11 % of the test points. Future work should combine multi-stream encoders with multi-sensor fusion, select model options on held-out traverses, and develop spatially aware corrections for label shift.

## Data and Code Availability

The Tinto dataset is available from RODARE (DOI 10.14278/rodare.2256) under a CC BY 4.0 licence [1]. Panels (a) and (b) of Figure 7 are cropped from [2] under a CC BY 4.0 licence. The code for feature extraction, model training, evaluation and figures is available at https://github.com/Gui00Man/tinto-multisensor-fusion.

## Acknowledgements

The author thanks the creators of the Tinto benchmark at the Helmholtz-Zentrum Dresden-Rossendorf, Helmholtz Institute Freiberg for Resource Technology, for making the data openly available.

## Conflicts of Interest

The author declares no conflict of interest.

## Appendix A. Implementation Details

Table: Hyperparameters and computing resources. Stage-1 settings were fixed a priori; settings marked with * were selected on the development half.

| Component | Setting |
|:---|:---|
| Spectral features | shape spectrum log(S / mean S); 12 PCA components per sensor; 65 indices; kNN-16 mean and std, kNN-64 mean (trees) |
| Network encoders | per sensor: Conv1d 32 (k = 7), 64 (k = 5), 96 (k = 3) with batch norm, GELU, max pooling, adaptive pooling to 4, linear to 64; indices: MLP 128 → 64 |
| Network context | 32 nearest neighbours in 3D; relative position (Δx, Δy, Δz, distance, n~z~) → MLP → 128; 2 pre-norm Transformer layers, 4 heads, feed-forward 256, dropout 0.1 |
| Network training | 15 epochs of 582 steps; batch 512 (gradient accumulation 4 × 128); AdamW, weight decay 0.01; one-cycle schedule, peak learning rate 0.002; label smoothing 0.05; auxiliary loss weight 0.3; modality dropout 0.15; random rotation about the vertical axis; 0.49 M parameters; 2 seeds in Stage 2 |
| XGBoost (Stage 1) | 600 trees, depth 8, learning rate 0.05, row and column subsampling 0.8, histogram method; class weights (n / n~c~)^0.5^ |
| LightGBM (Stage 2) | 600 trees, 255 leaves, learning rate 0.05, row and column subsampling 0.8, 128 bins; no class weights; no LWIR features* |
| Fusion and smoothing | Stage 1: arithmetic mean, equal weights; Stage 2: geometric mean, tree weight 0.3*; kNN-16 average in 3D |
| Pseudo-labels | candidates with probability ≥ 0.90; Stage 2a: ≤ 40,000 per class, 2 rounds; final: 400,000 in proportion to predicted class shares, ≥ 3,000 per class* |
| SWIR imputation | mean of 8 nearest test points with SWIR within 2 m* |
| Evaluation | 300 bootstrap resamples of 10 × 10 m blocks; development and confirmation halves from 50 m cells (random seed 0) |
| Computing | Stage 1 on a cloud GPU (Kaggle); Stage 2 network about 2 h per seed on a laptop GPU (NVIDIA RTX 3060, 6 GB); LightGBM about 25 min on 8 CPU threads |

## References

1. Afifi, A.J.; Thiele, S.T.; Rizaldy, A.; Lorenz, S.; Ghamisi, P.; Tolosana-Delgado, R.; Kirsch, M.; Gloaguen, R.; Heizmann, M. Tinto: Multisensor benchmark for 3D hyperspectral point cloud segmentation in the geosciences. *IEEE Transactions on Geoscience and Remote Sensing* 2024. arXiv:2305.09928. Data: DOI 10.14278/rodare.2256.
2. Rizaldy, A.; Afifi, A.J.; Ghamisi, P.; Gloaguen, R. Improving mineral classification using multimodal hyperspectral point cloud data and multi-stream neural network. *Remote Sensing* 2024, 16, 2336. DOI 10.3390/rs16132336.
3. Rizaldy, A.; Ghamisi, P.; Gloaguen, R. Channel attention module for segmentation of 3D hyperspectral point clouds in geological applications. *ISPRS Archives* 2024, XLVIII-4/W11-2024, 103.
4. Wu, M.; Liu, L.; Xie, X. Mask-guided diffusion-consistency network for multimodal hyperspectral point-cloud mineral mapping. *Remote Sensing* 2026, 18, 3430. DOI 10.3390/rs18193430.
5. Afifi, A.J.; Rizaldy, A.; Arbash, E.; Lorenz, S.; Gloaguen, R.; Heizmann, M. Multi-sensor multi-stream data fusion using deep learning for hyperspectral point cloud segmentation. In *Proceedings of WHISPERS 2024*, Helsinki, Finland. DOI 10.1109/WHISPERS65427.2024.10876491.
6. Chen, T.; Guestrin, C. XGBoost: A scalable tree boosting system. In *Proceedings of the 22nd ACM SIGKDD International Conference on Knowledge Discovery and Data Mining*, 2016, 785–794.
7. Ke, G.; Meng, Q.; Finley, T.; Wang, T.; Chen, W.; Ma, W.; Ye, Q.; Liu, T.-Y. LightGBM: A highly efficient gradient boosting decision tree. In *Advances in Neural Information Processing Systems 30*, 2017.
8. Saerens, M.; Latinne, P.; Decaestecker, C. Adjusting the outputs of a classifier to new a priori probabilities: a simple procedure. *Neural Computation* 2002, 14, 21–41.
