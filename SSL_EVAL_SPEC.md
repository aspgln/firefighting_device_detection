# SSL / Embedding Evaluation Spec — Bobyard take-home extension

Purpose of this document: a complete spec for a Jupyter notebook (or notebook + `src/` modules) that compares feature extractors for open-set construction-symbol recognition and evaluates a kNN-based deployment pipeline on top of the chosen encoder. It supersedes the classifier + "cluster only the rejected crops" evaluation in `Report_final.md`.

Motivation, in one paragraph: the original pipeline evaluated open-set behaviour in a setting where labels leaked in twice — once to train the feature extractor (supervised YOLO26n-cls), once to decide which crops get clustered (only those rejected by the supervised classifier). In deployment neither is available. The honest protocol is: compare encoders on classes they never saw, using training-free measurements; then evaluate rejection and clustering on top of the chosen encoder with every hyperparameter tuned on seen data only.

---

## 0. Fixed inputs — do not change

- **Detector:** frozen `models/detector_singleclass_yolo26m.pt`, conf 0.25, mini-NMS at IoU 0.5. Reuse its predicted boxes everywhere. No retraining.
- **Crops:** context crops — box grown 50% per side with a minimum 16 px pad, cut from full-resolution images.
- **Split (leave-classes-out):**

  | split | images | crops | content |
  |---|---|---|---|
  | train | 92 | 2,515 | 35 seen classes |
  | val_seen | 24 | 709 | seen classes only |
  | val_unseen | 14 | 136 | 5 held-out classes + singleton `explosion-proof-smoke-detector` |
  | test | 18 | 424 | 411 seen + 13 unseen; touched **once**, at the very end |

  Held-out classes: `fire-broadcasting-line`, `fire-equipment-power-monitoring-line`, `gun-type-infrared-camera`, `speaker`, `voltage-signal-sensor`.

- **Crop record schema:** every crop carries `crop_id, image_id, class, split, bbox`. Embedding caches must preserve this so every evaluation reads the same file.

---

## 1. Encoder rows

| id | encoder | trained on our crops | uses seen labels | embedding used | priority |
|---|---|---|---|---|---|
| E1 | YOLO26n-cls penultimate (`models/classifier_crops_yolo26n.pt`) | yes | yes | 1280-d, after 1×1 conv + SiLU + global-avg-pool, **before** the linear layer | run first |
| E4 | SimCLR ResNet-18, STL10 checkpoint (UvA tutorial), frozen | no | no | 512-d backbone output; projection head discarded | run first |
| E5 | DINOv2 ViT-S/14, frozen | no | no | 384-d CLS token (optional variant: CLS ⊕ mean patch token, 768-d) | run first |
| E2 | SimCLR ResNet-18, random init, trained on our crops | yes | no | 512-d backbone | run second |
| E3 | SimCLR ResNet-18, STL10 init, full finetune on our crops | yes | no | 512-d backbone | run second |
| E6 | DINOv2 ViT-S/14, last 2–4 blocks finetuned with SimCLR loss on our crops, earlier blocks frozen | yes | no | 384-d CLS | **run last** |

Notes:
- Never use E1's 35-way logits as features — they are a projection onto seen classes.
- Never use the SimCLR projection-head output — it is discarded at eval by design.
- E2/E3/E6 all use the SimCLR objective on crops; E6 answers "does line-art adaptation help a natural-image prior?"

### 1.1 SimCLR training recipe (E2, E3, E6)

- Raw PyTorch (no Lightning). Batch 256, temperature 0.07 (ablate 0.1 if time), AdamW, cosine schedule, ~100 epochs on 2,515 train crops (E6: fewer epochs, lower LR for the unfrozen blocks).
- Input size: ResNet-18 at 96–128 px; DINOv2 at 224 (patch 14).
- Sanity check at init: loss ≈ log(2N − 1) for batch size N.
- **Augmentations — line-art only:**
  - small rotation (±15°), translation, mild scale (0.8–1.2)
  - dilate / erode line-thickness jitter (morphological, 1 px)
  - resample / render noise (mild JPEG or Gaussian noise)
  - background-context paste: same symbol pasted onto a different drawing patch
- **Do not use:** colour jitter, grayscale, aggressive random-resized-crop, horizontal/vertical flip, Gaussian blur. Colour and adjacent text encode class identity; blur destroys 1 px strokes.
- Known issue to document, not fix: with `24V-power-cord` at 37% of crops, a batch of 256 contains ~95 same-class crops acting as false negatives in InfoNCE.

---

## 2. Embedding pipeline — identical for every row

1. Embed **all** crops (train, val_seen, val_unseen, test) once per encoder.
2. Cache to `embeddings/{encoder_id}.npz` with arrays `Z, crop_id, image_id, class, split`.
3. Subtract the **train-set mean** μ from every embedding (ablation: with / without centering; centering expected to help DINOv2, which is anisotropic).
4. L2-normalise rows.
5. Cosine similarity everywhere. Euclidean distance on unit vectors gives identical rankings; use whichever the library supports.
6. No PCA (except inside the HDBSCAN baseline in §3.D).

All downstream code reads only the cached npz.

---

## 3. Evaluation columns — run every column for every encoder row

Metrics convention (consistent with the original report): per-class **recall**, **precision**, **confusion matrix**; report **macro averages** alongside micro because one class is 37% of the data.

### A. Encoder quality — training-free; this column selects the encoder

| measurement | what it answers |
|---|---|
| **recall@1** — leave-one-out 1-NN: for each crop, does its single nearest neighbour share its class? per class + macro | is the nearest neighbour the right symbol? |
| **pairwise separation** — histograms of same-class vs different-class cosine similarity, and AUROC of "same class" from similarity; overall and per hard group (green-box family 4/5/16/21/33, the two valve temperatures, the two BC variants) | is there any threshold that separates same from different? if not, no downstream step can fix it |
| **effective rank** of the embedding covariance (RankMe-style) | dimensional collapse check for SSL rows |
| **NN montages** — 20 random crops × top-5 neighbours, one figure per encoder | what is the encoder keying on: glyph, letter code, or background? |

Run recall@1 and pairwise separation on **val_unseen** (headline) and val_seen (sanity). Report per-class recall@1 on val_unseen.

### B. kNN naming

kNN settings: k = 5, distance-weighted vote; k = 1 when only one label per class exists. Fixed across all rows.

| setting | gallery | query | report |
|---|---|---|---|
| B1 seen, closed-set | all train crops | val_seen | per-class recall / precision, macro, confusion matrix — sanity, should be ≈0.99 |
| B2 unseen, few-shot | k ∈ {1, 2, 5, 10} labelled crops per unseen class sampled from val_unseen | remaining val_unseen crops | macro recall, mean ± std over 10 random draws, plotted vs k — **one line per encoder; this is the headline plot** |
| B3 mixed | train + k unseen labels | val_seen ∪ val_unseen | full 40-class confusion matrix; read the seen↔unseen off-diagonal |

Caveat to implement: near-duplicate crops from the same sheet inflate leave-one-out numbers; also report a variant where gallery and query come from different `image_id`s.

### C. Rejection (seen vs unseen — binary)

- **Score:** mean cosine similarity to the 5 nearest **train** crops (train is the gallery; the query is never in it).
- **Threshold:** per encoder, the 2.5th percentile of scores on **correctly-named val_seen crops** (accepts 97.5% of correct seen crops). Frozen. val_unseen is never used for calibration.
- **Compare scores:** max-softmax (E1 only — the original τ rule), 1-NN similarity, 5-NN mean similarity, and "reject if softmax low OR distance far".
- **Report:** AUROC and FPR@95TPR for each score; at the frozen threshold, the 2×2 confusion matrix (seen / unseen × accepted / rejected) → **unseen recall** (fraction of unseen crops flagged), **seen over-rejection rate**, and **named-wrongly** (target: 0).

Deployment order: gate first, then name. Rejection runs before the classifier because the classifier will name anything.

### D. Clustering of the rejected pool

- **Primary method:** hierarchical agglomerative clustering (HAC), average linkage, `metric='precomputed'` on `D = 1 − Z @ Z.T`, cut with `distance_threshold = t`, no `n_clusters`.
- **Choosing `t` (labelled route):** sweep `t` on val_seen crops; take the **smallest** value with purity ≈ 1.0 (prefer over-splitting, which costs the estimator one merge click, over merging, which is a silent miscount). Freeze.
- **Choosing `t` (label-free route, for the zero-shot bound):** histogram of each crop's distance to its 5th nearest neighbour; place `t` at the valley, toward the low side. Fallback if unimodal: cut the dendrogram at the largest merge-height jump. Report how close the label-free `t` lands to the labelled `t`.
- **Baseline (one run, for continuity with the report):** L2 → PCA(20) → HDBSCAN(min_cluster_size 5) on the same pool.
- **Also run:** HAC at the frozen `t` on **all** val crops (val_seen ∪ val_unseen) with no labels used — the pure zero-shot bound.
- **Report:** cluster-vs-class contingency matrix, purity, number of clusters vs true number of classes, noise / singleton fraction, ARI as the single summary; **human effort** = #clusters + #singletons to label.

---

## 4. The deployment pipeline (one)

```
detector (frozen) → context crop → encoder → centre + L2
  → gate: 5-NN similarity to train gallery
      ≥ threshold → name by kNN vote
      <  threshold → UNKNOWN pool
  → HAC on UNKNOWN pool at t → one montage per cluster + singleton tray
  → human names clusters → named crops added to gallery as prototypes (no retraining)
```

---

## 5. Test protocol

- All selection — encoder, centering on/off, `t`, rejection threshold — happens on val_seen / val_unseen.
- Test is run **exactly once**, with the chosen encoder and frozen `t` and threshold, reusing the frozen detector's predicted boxes on the 18 test sheets.
- Report the original end-to-end table for **original pipeline vs new pipeline** on the same 424 boxes:

  | outcome | seen (411) | unseen (13) |
  |---|---|---|
  | correctly named | | — |
  | flagged UNKNOWN | | |
  | named wrongly | | |
  | missed | | |

- Caveat to state: 13 unseen test boxes from 2 classes — high variance; val_unseen (136 boxes, 5 classes) is the headline for the encoder comparison. Test measures new *images* of known-unseen classes, not new classes.

---

## 6. Suggested notebook structure

1. Setup: load crop index, frozen detector boxes, split definitions.
2. Embed + cache (one cell per encoder; skips if npz exists).
3. Preprocess: centre + normalise; helper `load_embeddings(encoder_id, center=True)`.
4. Column A for all encoders → summary table + pairwise histogram figure + montages.
5. Column B → B1 table, B2 headline plot, B3 confusion.
6. Column C → AUROC table, 2×2 at threshold.
7. Column D → `t` sweep on val_seen, label-free `t` histogram, HAC on pool, HDBSCAN baseline, HAC on all val, contingency matrices.
8. Pick encoder; freeze config to `config/final.json`.
9. Test — single guarded cell (refuses to run if results folder exists).
10. SimCLR training scripts (E2, E3, then E6 last) live in `src/simclr/` and write to `embeddings/` in the same npz format so the notebook picks them up unchanged.

---

## 7. Arguments the write-up must surface

- A naive SimCLR vs BYOL vs DINOv2 vs supervised comparison varies pretraining data, architecture, objective and supervision at once; the grid separates initialisation × objective × adaptation.
- InfoNCE false negatives: the 37% class puts ~95 same-class "negatives" in a batch of 256, and softmax weighting concentrates repulsion on the most similar ones — an argument for negative-free objectives on this data.
- Standard SSL augmentations destroy the CAD signal (colour = class, adjacent letter code = class, 1 px strokes).
- Softmax confidence conflates "uncertain among seen classes" (rare classes → over-rejection) with "unseen"; distance to the seen gallery separates them.
- PCA existed only to make HDBSCAN's density estimate work in 1280-d; HAC with a calibrated cosine cutoff needs neither PCA nor a minimum cluster size, and `t` is a property of the encoder that transfers across sheets.
- The split holds out classes, not drawing sources. Future: a second drawing set, rotating class holdouts (leave-classes-out CV), full-sheet tiled inference with cross-tile NMS.

---

## 8. Deferred

Linear probe (kNN is its training-free analogue and doubles as the deployment classifier), DINOv2 seen-label adapter (E7), BYOL, attention / occlusion-sensitivity maps, Mahalanobis rejection, mAP@R.
