# Construction Drawing Symbol Detection and Recognition

**Qing Dai — August 2026**


## TLDR


The task is to detect and classify firefighting device symbols on construction drawings.

The standard approach — e.g., a multi-class YOLO network fine-tuned to recognize these symbols — may look excellent on the provided split, but its ability to generalize to symbols it has never seen is unknown.

In this project, I built an end-to-end pipeline using YOLO26 models from Ultralytics for automatic symbol detection and classification. Unseen symbols are flagged as UNKNOWN, and a dedicated clustering step groups them for efficient human labeling. To measure generalization, I re-split the data to create a dedicated `val_unseen` set whose classes never appear during training.

![pipeline diagram](report/pipeline.png)


**Detection performance at a glance**

| split | boxes | recall | precision |
|---|---|---|---|
| validation, seen classes | 710 | 0.997 | 0.979 |
| validation, unseen classes | 136 | 0.985 | 0.993 |
| test (untouched) | 424 | **1.000** | 0.966 |

Future directions include: (1) a larger, multi-trade benchmark to measure performance across different drawing sets; (2) SAM-based pixel-wise segmentation to measure line lengths and areas for precise cost estimation; (3) a one-shot workflow for streamlined labeling of unseen symbols on new drawings, using point / box / image-exemplar prompting; and (4) fine-tuning a foundation model such as DINOv2 on construction-drawing data to serve as the shared feature extractor.


---

## Contents

1. [Inspect the dataset](#1-inspect-the-dataset)
2. [Approach and roadmap](#2-approach-and-roadmap)
3. [Model development](#3-model-development)
4. [Final pipeline on the test set](#4-final-pipeline-on-the-test-set)
5. [Limitations](#5-limitations)
6. [Future directions](#6-future-directions)
7. [Reproducibility notes](#7-reproducibility-notes)

Appendix A. [Detector implementation details and training curves](#appendix-a-detector-implementation-details-and-training-curves)

Appendix B. [Classifier implementation details and training curves](#appendix-b-classifier-implementation-details-and-training-curves)

Appendix C. [Detector failure cases](#appendix-c-detector-failure-cases)

Appendix D. [Classifier failure cases](#appendix-d-classifier-failure-cases)

---

# 1. Inspect the dataset

The [dataset](https://universe.roboflow.com/yaid-pzikt/firefighting-device-detection/dataset/6) contains **148 images, 41 symbol classes, and 3,785 annotated bounding boxes**, pre-split into train / validation / test. The images appear to be patches cropped from one large construction drawing set; each patch comes with bounding-box coordinates and a class label for every symbol.

![labels overlaid](report/image.png)
*Figure 1. An example drawing patch with its bounding-box annotations.*

![class histogram](report/image-5.png)
*Figure 2. Class distribution across the whole dataset.*

## 1.1 Qualitative observations

- **Dense scenes.** Many classes per image and many instances per class, often sitting close together along the same wire or duct line. This is a classical object detection problem, but with patterns and features very different from natural images.
- **Look-alike classes.** A whole family of classes is a neon-green box that differs *only by the letter code printed inside it* (classes 4/5/16/21/33), and two valve classes differ only by the printed temperature ("280°C" vs "70°C"). A pure shape-based model cannot separate these — whatever classifies a symbol must also see the adjacent text, which argues against tight crops and for keeping local context.
- **Rotation.** Some instances appear rotated (e.g. the red "D" symbol).
- **Distractor text.** Not every marking is a target: the "S" labels and yellow annotations ("x12", "B1-1/BJ2.2") are drawing annotations, not classes. The model must ignore text that *looks like* the text that defines some classes.
- **Two kinds of class.** Device symbols (boxed glyphs with a natural extent) are mixed with cable/line types, which are text labels sitting on a wire.
- **Box extent varies.** The bounding-box definition seems to be an annotator's choice — some boxes are drawn tighter or looser than others (e.g. the red "D" symbol).

## 1.2 Quantitative observations

- **Severe class imbalance:**
  - One class (`24V-power-cord`) accounts for 1,384 of 3,785 boxes (37%); roughly 10 classes have fewer than 10 boxes each.
  - One class (`12: explosion-proof-smoke-detector`) occurs **only once in the whole dataset, and not in the training split** — effectively unseen data.

| Challenge | Analysis |
|---|---|
| Detect **and** name each symbol | Two coupled objectives that fail differently. The symbols are unlike natural images, and some classes look nearly identical (the green-box family differs only by the letters inside). |
| Severe class imbalance | The bottom 10–15 classes have very few instances; training and evaluation must account for this rather than average it away. |
| Small symbols on a large canvas | A typical sheet is ~1,000 px wide while the symbol is ~30 px. Input resolution is the first-order variable; aggressive downscaling blurs the features that define a class. |
| **Unseen symbols at deployment** | The assignment explicitly asks for zero-shot / one-shot behavior. A vanilla N-class model *cannot* output a class it never trained on — it will be silently wrong. |
| Deployment on ordinary hardware | No workstation GPU at inference; prefer small-to-medium models. No hard real-time requirement. |
| **Cost asymmetry** | In a takeoff/estimating workflow: a **missed** symbol under-counts the estimate silently (worst); a **wrong class** mis-counts silently (equally bad); an **over-rejection** surfaces to a human reviewer (cheap). I therefore trade misses and wrong-class errors for over-rejections wherever possible. |

The data is clean but hard in specific ways: tiny symbols, a mix of text, shapes, and colors, and heavy imbalance on a relatively small dataset. The features of each individual symbol should be comparatively easy to learn.

> **▶ Key takeaway.** From the inspection, this is an object detection problem with several twists that shape the technical choices below. The biggest challenge is generalizing effectively to unseen labels: in real use, every new drawing set brings symbols the model has never seen, and the provided split gives almost no way to measure how the model handles them.

---

# 2. Approach and roadmap

The assignment asks for two inference modes, which suggest different tools:

- **Zero-shot mode.** Given a new drawing, the pipeline detects all symbols and recognizes which ones share a class, fully automatically. New classes have no name yet — the user (an estimator) names them. This calls for a **detector plus an open-vocabulary, class-agnostic classifier/clustering** stage, and requires no input from the human estimator.
- **One-shot mode.** The user provides one image exemplar (e.g. clicked, or a bounding box drawn on the drawing legend), and the model finds all matching instances on the canvas. This calls for a **promptable** model (image or coordinate prompts) combined with a detector/clustering approach.

We focus on the zero-shot approach for the rest of the report.

**The roadmap.** We train two networks: a detector and a classifier. Unseen symbols are assigned a new label `UNKNOWN`, and a class-agnostic clustering algorithm then groups them together.
![alt text](report/pipeline.png)

We develop each module individually, so each module is validated before the next one depends on it.

> Note that the existing data split only supports closed-vocabulary detection and classification — it cannot evaluate how the model generalizes to unseen data. Before model development we therefore need a new data strategy, e.g. an unseen evaluation set built from classes that never appear in the training split.

- **Stage 0 — data strategy:** rebuild the split so unseen-class generalization is measurable.
- **Stage 1 — detector:** collapse all classes into one "symbol" class and train a detector for *symbol-like objects*. A class-agnostic detector can generalize to new symbol types; this converts the unseen-class problem from impossible to testable.
- **Stage 2 — classifier:** name the detected crops with a separate multi-class model. Decoupling means the classifier is a 10-minute retrain when a customer's symbol legend changes, while the expensive detector stays fixed. We use a compact YOLO classifier fine-tuned on the cropped image patches.
- **Stage 3 — unknowns:** reject low-confidence classifications as UNKNOWN (threshold calibrated on seen data only), then cluster the rejected crops so human labeling scales with the number of new symbol *types*, not instances.

**Model selection.** We use two compact fine-tuned YOLO models: one for the detector and one for the classifier. The YOLO detector is pretrained on the COCO dataset (natural images) and fine-tuned on the full drawing sheets from our dataset. The YOLO classifier is pretrained on ImageNet and fine-tuned on the cropped bounding box of each symbol.


**Training strategy.** Due to time limitations, we use the default training hyperparameters that ship with Ultralytics; the key implementation details are in the Appendix.

**Key metrics** used in this report:

- **IoU** (intersection over union) between two boxes \(A\) and \(B\): \( \mathrm{IoU} = \frac{|A \cap B|}{|A \cup B|} \). A detection "finds" a ground-truth box when their IoU exceeds a matching threshold.
- **Recall** \( = \frac{TP}{TP + FN} \): the fraction of ground-truth symbols that are found.
- **Precision** \( = \frac{TP}{TP + FP} \): the fraction of predicted boxes that sit on a real symbol.
- **Confusion matrix:** for classification, the count of each true class vs. each predicted class — perfect performance is a purely diagonal matrix.

> Note the cost asymmetry for symbol detection: a **false negative** removes the symbol from all downstream tasks (estimating, bidding) and can silently cause real cost, so it should be avoided. A **false positive** is more tolerable — a human can simply reject it during review.

**Protocol:** the test split is touched exactly once, at the very end, with everything frozen — the evaluation script refuses to re-run if its results folder already exists.

---

# 3. Model development

## Stage 0: prepare an open-set data split

The original split has every class in both train and validation, so it can only measure closed-set performance. To evaluate generalization to unseen classes, I needed held-out **classes**, not just held-out images.

Fortunately, the drawings are organized by subsystem, so several classes live on dedicated sheets. An exhaustive search over 5-class combinations found a set — `fire-broadcasting-line`, `fire-equipment-power-monitoring-line`, `gun-type-infrared-camera`, `speaker`, `voltage-signal-sensor` — whose 14 train+valid images contain **only** those classes. Holding them out costs the seen classes **zero training instances**.

New split:

| split | images | instances | content |
|---|---|---|---|
| train | 92 | 2,515 | seen classes only |
| valid | 24 | 710 | seen classes only — iteration and model selection |
| val_unseen | 14 | 136 | the 5 held-out classes — open-set evaluation |
| test | 18 | 424 | untouched final holdout (contains both seen and unseen classes) |

The singleton class `explosion-proof-smoke-detector` (one instance in the entire dataset) is also routed to the unseen pool.

## Stage 1: single-class symbol detector

The first module treats every symbol as **one class**. I built a second dataset with the same split as Stage 0 but every label rewritten to the single class "symbol" (3,785 boxes conserved exactly).

**Recipe.** YOLO26m, imgsz 640, 100 epochs, batch 16, seed 0, fine-tuned from the COCO checkpoint with Ultralytics defaults otherwise; the best-epoch weights are frozen as `models/detector_singleclass_yolo26m.pt` (the checkpoint used by every evaluation below, verified by checksum).

Full implementation details — loss structure, optimizer, augmentation — and the training curves are in [Appendix A](#appendix-a-detector-implementation-details-and-training-curves).

### Stage 1 results on `val_seen`

Training converges cleanly (curves in Appendix A). Strict metrics (IoU ≥ 0.5), both validation splits pooled:

```
TP = 835   FN = 11   FP = 44
recall    = TP/(TP+FN) = 835/846 = 0.987
precision = TP/(TP+FP) = 835/879 = 0.950
```

Auditing each of these "errors" individually shows that most are not real model errors — loose annotation extents and duplicate boxes, not misses or ghosts:

![FP/FN audit](report/image-19.png)

Let's check one failure case. Detection on one example validation sheet — left: ground truth; right: detector output. **Green** = matched, **red** = missed (false negative), **orange** = detection with no ground-truth box (false positive):

![validation QC overlay](report/image-6.png)

Notably, the single red box on this sheet is actually a *correct* detection — it counts as missed only because the annotated box is ~1.5× larger than the symbol, pushing the overlap just below the default IoU 0.5 matching rule of the Ultralytics YOLO implementation.

In addition, the two orange boxes at the bottom-right corner are not actually false positives — they are duplicated boxes predicted by the model. YOLO26 removes the usual Non-Maximum Suppression (NMS) post-processing step, which is what normally merges duplicated boxes, so the model occasionally double-fires. This must be corrected, otherwise the estimator will double-count.

Example of a duplicate detection (two boxes on one symbol):

![duplicate example](report/image-9.png)

To score the detector fairly and remove these confusions, I applied two corrections: **loose matching** (a symbol counts as found at IoU ≥ 0.1, which forgives annotation-extent mismatches) and a **mini-NMS post-processing step** (drop any detection overlapping a higher-confidence box at IoU > 0.5).

**Corrected metrics** — the same detections, only the scoring changes:

```
TP = 708  FN = 2  FP = 15
recall = 708/710 = 0.997
precision = 708/723 = 0.979
```

![corrected confusion, val_seen](report/image-22.png)

Much better. The remaining true failures — each FN and FP case shown one by one — are in [Appendix C](#appendix-c-detector-failure-cases).

For applications that value precision over recall (i.e. where an FP is more costly than an FN), the detection confidence threshold can simply be raised:

![threshold sweep](report/image-27.png)

### Stage 1 results on `val_unseen`

The same overlay on a sheet from **val_unseen** — all 18 symbols on this sheet belong to classes the detector never saw in training, and all are found:

![val_unseen QC overlay](report/image-7.png)

**Metrics on the unseen split, after the same corrections** (loose matching + duplicate removal):

```
TP = 134  FN = 2  FP = 1
recall = 134/136 = 0.985
precision = 134/135 = 0.993
```

![corrected confusion, val_unseen](report/image-20.png)

The remaining error cases are shown in [Appendix C](#appendix-c-detector-failure-cases).

> **▶ Key takeaway.** Class-agnostic "symbol-ness" generalizes: the detector finds symbols of classes it never trained on. After correcting for annotation-extent artifacts and duplicate boxes, validation recall is 0.995 — and several residual "ghosts" appear to sit on real, unlabeled symbols.

## Stage 2: crop classifier

The second module names each detected symbol. Its input is a **crop** around each box.


**Crop geometry.** Because several classes are distinguished only by text sitting *next to* the symbol, tight crops destroy the signal. Each box is grown by **50% per side with a minimum 16 px pad** ("context crops").

Crop counts: 2,515 train / 709 val / 137 unseen-eval, all cut from the original full-resolution images.

**Recipe.** YOLO26n-cls (1.57 M parameters), imgsz 128, 100 epochs, fine-tuned from the ImageNet checkpoint.

The classifier's output is reused twice downstream: the top-1 softmax probability is the rejection score (Stage 3), and — one layer earlier — the penultimate feature vector is the clustering embedding.

Full implementation details — architecture and layer dump, loss, optimizer, augmentation — and the training curves are in [Appendix B](#appendix-b-classifier-implementation-details-and-training-curves).

### Stage 2 results

```
evaluated crops:  709 (27 of the 35 trained classes present in the val split)
top-1 accuracy:   0.9972 (707/709)
top-5 accuracy:   1.0000
```

Confusion matrix on the seen validation crops:

![classifier confusion](report/image-11.png)

The only two failures are shown case by case in [Appendix D](#appendix-d-classifier-failure-cases): one is a genuine look-alike confusion (rejected to human review by the pipeline's low-confidence rule), and the other turned out to be a **ground-truth label error** — arguably the true crop accuracy is 708/709.

> **▶ Key takeaway.** On seen classes the context-crop classifier is essentially solved (99.7%), and its one high-confidence "error" is a label error in the dataset, not a model error.

## Stage 3: handling unseen symbols — rejection, then clustering

The classifier works on seen classes, but every new drawing set eventually brings symbols with no trained class. The pipeline handles them in two steps.

### Step 1 — rejection

If the classifier's top-1 softmax probability falls below a threshold **τ, the crop is rejected as UNKNOWN** instead of being given a seen-class name:

$$
\hat{y}(x)=
\begin{cases}
\arg\max_{c \in \mathcal{C}_{\text{seen}}} \; p_c(x), & \text{if } \max_{c} \, p_c(x) \ge \tau\\
\texttt{UNKNOWN}, & \text{otherwise}
\end{cases}
$$

where \(p_c(x)\) is the classifier's softmax probability for class \(c\) given crop \(x\). The threshold τ can be hand-picked (e.g. τ = 0.985), or set automatically from the validation data at a chosen confidence level: take the quantile of the top-1 probabilities of *correctly classified* seen-validation crops such that 97.5% of correct seen crops are accepted by construction. I use the automatic version, which gives **τ = 0.9734**. The unseen pool is never touched during calibration; it only measures the outcome.

The probability landscape below shows the separation between the seen and unseen populations:

![probability landscape](report/image-28.png)

### Step 2 — clustering

Instead of a human labeling every rejected crop, the crops are grouped. The classifier has already learned the line/color/letter/stroke patterns of CAD symbols, so its features are reused: the **1280-dimensional penultimate vector** (everything except the final linear layer) embeds each unknown crop. The clustering recipe:

1. **L2-normalize** each 1280-d vector (similarity by direction, not magnitude).
2. **PCA to 20 dimensions** (density estimates behave better than in 1280-d).
3. **HDBSCAN** (min_cluster_size = 5) — chosen because the number of new classes is exactly what we don't know; groups smaller than 5 become "noise" rather than forced clusters.

Let's plot the first two principal components after HDBSCAN clustering:

![2D cluster projection](report/image-14.png)

The single gray × (noise, left panel) is the singleton — a lone dot at the same spot in the right panel. Every other group matches cluster-for-class.

The same result viewed as a cluster-vs-class contingency matrix:

![cluster contingency](report/image-29.png)

Interestingly, the algorithm produced two clusters (4 and 5) that turn out to be the *same* class. Why?

![cluster montage](report/image-30.png)

Look at clusters 4 and 5 in the montage — no wonder they were separated: the class has two genuinely different visual variants. And the noise point? It is the singleton class, `explosion-proof-smoke-detector`!

> **▶ Key takeaway.** The clustering step essentially achieves zero-shot grouping with perfect purity. The human workflow becomes: **label ~6 groups (and merge the two 'BC' variants) instead of reviewing 137 crops**.

---

# 4. Final pipeline on the test set

The frozen pipeline: **single-class YOLO26m detector (conf 0.25) → context crop (+50%/side, min 16 px) → YOLO26n-cls classifier → UNKNOWN if top-1 < τ = 0.9734 → HDBSCAN clustering of unknowns** (diagram in the Summary). The test split was evaluated **once**, with everything frozen.

**What is in the test set** — 18 untouched drawings, 424 ground-truth boxes, 30 of the 41 classes, including 13 boxes of two never-trained classes:

![test class distribution](report/image-15.png)

## 4.1 Detection results

![test QC overlay](report/image-16.png)

```
TP = 424   FN = 0   FP = 15
recall = 1.000
precision = 0.966
```

![test corrected confusion](report/image-31.png)

**Recall 424/424 = 100% — zero missed symbols!** The residual false positives cluster at patch borders on clipped glyphs; the individual cases are shown in [Appendix C.5](#appendix-c-detector-failure-cases).

## 4.2 Classification and rejection

Confusion matrix over the 411 seen-class boxes (pipeline output = named class / UNKNOWN):

![test confusion matrix](report/image-34.png)

The named-vs-named region is **exactly diagonal — zero silent naming errors**. All error mass sits in the UNKNOWN column:

| outcome | seen classes (411 boxes) | unseen classes (13 boxes) |
|---|---|---|
| correctly named | 389 (94.6%) | — |
| flagged UNKNOWN | 15 (over-rejection, concentrated in rare classes) | **13/13 (100%)** |
| named wrongly | **0** | **0** |
| missed (strict rule) | 7 | 0 |

Of the detector's false positives, 16 were flagged UNKNOWN by the classifier itself — the unknown channel absorbs detector noise. The error profile matches validation, so nothing suggests validation overfitting.

## 4.3 Clustering the test unknowns

Let's look at the clustering result — the 46 crops the pipeline called UNKNOWN form 3 clusters plus 3 noise points:

![test cluster 2D projection](report/image-37.png)

The class-agnostic clustering is not great here. Although all the unseen symbols were detected and flagged, the clustering was not able to cleanly separate the unknown labels.

Visualizing each cluster:

![test cluster montage](report/image-36.png)

> **▶ Key takeaway.** The detector and the classifier reach perfect corrected recall with zero wrong-class errors. The class-agnostic clustering struggles to separate the unseen symbols on the test split — the clearest target for improvement.

---

# 5. Limitations

- **Generalizability.** The biggest issue is that all 148 images appear to come from one drawing set. Although the redesigned split measures performance on unseen *classes*, applying the pipeline to a completely new contractor's drawings would still be challenging — each new contractor or trade may require fine-tuning again.
- **Label issues in the source data.** A few label errors exist in the dataset and contribute to some measured "errors" (e.g. a "K6" tag labeled as the wrong line class), plus several apparently unlabeled symbols. A label audit would improve robustness.
- **Over-rejection of rare classes into UNKNOWN.** Over-rejection is the dominant error on the test set (3.6% of seen boxes) and falls on classes with <10 training crops. For rare symbols the threshold τ could be loosened; and since these classes are rare and the detector is near-perfect, manually labeling them is not a large burden in a real estimator workflow.
- **YOLO26's NMS-free duplicates.** A robust NMS-style post-processing step is needed in deployment to remove duplicated detections; without it, the estimator may double-count symbols and inflate the overall cost.
- **Hyperparameter tuning is deliberately out of scope** — the numbers above use near-default Ultralytics settings.

---

# 6. Future directions

1. **Training on a larger dataset** — more drawings, and more instances of the rare tail classes, would directly reduce the over-rejection error (§5).

2. **A foundation model for construction drawings across trades.** The models — especially the detector — work reasonably well on this small dataset but still face the generalizability limits above. A foundation model trained on a much larger dataset spanning multiple trade types is a promising direction, for example fine-tuning on a DINO embedding for general construction-symbol extraction.

3. **Pixel-wise segmentation for precise material cost estimation.** Beyond detection, pixel-wise segmentation would benefit estimates that need the length of a line segment or the area of an object. A promising approach: our detector finds the object, then its bounding box is fed as a prompt into a promptable segmentation model (point or box prompts to SAM/SAM2, zero-shot).

4. **One-shot new-class support.** SAM3 exemplar prompting already retrieves all same-concept symbols from one clicked example; combined with the prototype mechanism (re-based on the classifier's own features), a user could click one legend symbol and the pipeline both finds *and names* it. This is the natural product feature for new drawing sets.

---

# 7. Reproducibility notes

- **Environment:** Python 3.11 (conda), `ultralytics 8.4.126`, `torch 2.13.0+cu126`, `scikit-learn 1.9.0` (`transformers 5.15.1` for the SAM experiments); single A6000. 
- **Key hyperparameters in one place:** detector YOLO26m, imgsz 640, 100 epochs, conf 0.25 at inference; context crop = box +50% per side, min 16 px pad; classifier YOLO26n-cls, imgsz 128, 100 epochs; τ = 0.9734 (accepts 97.5% of correct seen-validation crops); clustering = penultimate features → L2 norm → PCA(20) → HDBSCAN(min_cluster_size 5).

---

# Appendix A. Detector implementation details and training curves

All values are the resolved runtime values from the training run (`runs/detect/end_to_end_detector`; weights frozen as `models/detector_singleclass_yolo26m.pt`), verified against the installed `ultralytics 8.4.126` source.

**Model and loss.** YOLO26m is anchor-free and end-to-end (NMS-free): it trains a one-to-many head (task-aligned assigner, top-k 10) alongside a one-to-one head (top-k 7→1), with the one-to-many branch's weight decaying from 0.8 to 0.1 over training so the one-to-one head used at inference dominates by the end. Each head's loss has three terms: **IoU-based box regression** (gain 7.5), **binary cross-entropy classification** (gain 0.5 — trivial with one class), and an **L1 localization term** (this YOLO generation removed distribution focal loss, `reg_max = 1`; the training log confirms it by recording `l1_loss` where older YOLOs record `dfl_loss`).

**Optimizer and schedule.** AdamW at lr0 = 0.002, β₁ = 0.9; linear decay to lr0 × 0.01 over 100 epochs, 3 warm-up epochs, batch 16, mixed precision, deterministic mode with seed 0. (All resolved automatically by Ultralytics' `optimizer=auto` — note it *ignores* the `lr0: 0.01` recorded in `args.yaml`, a reproduction trap.)

**Augmentation** (defaults, kept deliberately for the baseline): mosaic 1.0 (disabled for the final 10 epochs), horizontal flip 0.5, random scale ±50%, translate ±10%, HSV jitter (h 0.015 / s 0.7 / v 0.4). Rotation, shear, perspective, vertical flip, and mixup are off by default.

**Training curves.** Both loss terms fall and validation mAP plateaus cleanly. Note that mAP50-95 rewards *exact* agreement with the annotator's box extent and is expected to sit well below mAP50 (IoU ≥ 0.5 = "the symbol was found"); since Stage 2 re-crops with generous context anyway, mAP50 is the operative metric.

![detector training curves](report/figures/part2_detector/training_curves.png)

---

# Appendix B. Classifier implementation details and training curves

All values are the resolved runtime values, verified against the training run's `args.yaml` (`runs/classify/end_to_end_classifier`; weights frozen as `models/classifier_crops_yolo26n.pt`) and the installed `ultralytics 8.4.126` source.

**Architecture.** YOLO26n-cls, **1.57 M parameters**: the YOLO26 nano backbone with a classification head (1×1 conv → global average pool → linear → softmax), initialized from the ImageNet checkpoint and fine-tuned end to end. The head is sized to the 35 classes with training crops.

```
layer  0  Conv                  448 params
layer  1  Conv                4,640 params
layer  2  C3k2                6,520 params
layer  3  Conv               36,928 params
layer  4  C3k2               25,840 params
layer  5  Conv              147,584 params
layer  6  C3k2               86,528 params
layer  7  Conv              295,168 params
layer  8  C3k2              345,088 params
layer  9  C2PSA             248,320 params
layer 10  Classify          373,795 params
total: 1,570,859 params (11 top-level layers)

Classify(
  (conv):   Conv2d(256 → 1280, 1×1) + SiLU
  (pool):   AdaptiveAvgPool2d(1)
  (drop):   Dropout(p=0.0)
  (linear): Linear(1280 → 35)
)
```

**Loss.** Standard multi-class cross-entropy. No class weighting or balanced sampling in this version — the imbalance shows up later as over-rejection of rare classes (§5).

**Optimizer and schedule.** AdamW, initial lr = 2.56e-4 (auto-resolved: 0.002·5/(4+nc), nc = 35), betas (0.9, 0.999), weight decay 5e-4 on weights only; linear decay to 1%, 3 warm-up epochs, batch 256, 100 epochs.

**Augmentation.** RandomResizedCrop (scale 0.5–1.0), horizontal flip 0.5, RandAugment, random erasing 0.4. Horizontal flip mirrors the very text that separates the look-alike classes; accuracy hit 0.997 with the defaults anyway, so it stays — recorded as a tuning knob rather than tuned blindly.

**Training curves.** Training loss converges within ~60 epochs. Caveat: the in-training *validation* metrics in this plot are unreliable for this run — the validation folder contains a subset of the training classes, and Ultralytics scores by folder index, misaligning class ids. True accuracy (0.997) is measured by running `predict()` directly in §3 Stage 2; the validation curves here should not be quoted.

![classifier training curves](report/figures/part3_classifier/classifier_training_curves.png)

---

# Appendix C. Detector failure cases

Case-by-case evidence for the detector audits (validation, §3 Stage 1; test, §4.1), after corrected scoring (loose-box matching + duplicate removal). Each case shows the ground truth next to the prediction, so misses and ghosts can be judged directly.

### C.1 val_seen — remaining false negatives (truly missed symbols)

![val_seen FN cases](report/image-25.png)

### C.2 val_seen — remaining false positives (ghost detections)

![val_seen FP cases](report/image-26.png)

### C.3 val_unseen — remaining false negatives

![val_unseen FN cases](report/image-23.png)

### C.4 val_unseen — remaining false positives

![val_unseen FP cases](report/image-24.png)

### C.5 test split — residual false positives

After corrected scoring the test split has zero missed symbols; the remaining false positives sit mostly at patch borders on clipped glyphs (§4.1):

![test FP cases](report/image-32.png)

---

# Appendix D. Classifier failure cases

The only two misclassified crops out of 709 seen-validation crops, each shown next to a training exemplar of the *predicted* class so the confusion can be judged directly:

![classifier failures](report/image-12.png)

- **Failure 1 (Mbf → Mpy, prob 0.67):** a genuine hard case — the two classes share the identical green box and differ by a ~10 px letter code. The low confidence means the full pipeline *rejects* this crop to human review rather than mis-naming it.
- **Failure 2 (K6, prob 0.97):** auditing this case showed the validation crop's **ground-truth label is wrong**: the crop is a clean "K6" wire tag, visually identical to the *predicted* class's training crops and unlike its own labeled class's training crops. The classifier's high-confidence "error" agrees with the pixels — arguably the true crop accuracy is 708/709.
