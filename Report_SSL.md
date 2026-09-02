# Construction Drawing Symbol Detection and Recognition

**Qing Dai — September 1st 2026**


## Summary 


The task is to detect and classify firefighting device symbols on construction drawings.

The standard approach — a multi-class YOLO network fine-tuned to recognize these symbols — may look excellent on the provided split, but its ability to generalize to symbols it has never seen is unknown. It is also fully supervised, requiring a large amount of manual annotation.

To make generalization measurable, I first re-split the dataset with a dedicated `val_unseen` set: 5 held-out classes that appear only in validation, never in training.

![data strategy](report_ssl_figs/data-strategy.png)

I then built an end-to-end, two-stage pipeline that takes an engineering drawing and accelerates the takeoff estimation process:

- **Stage 1 — detection:** a class-agnostic detector finds all construction symbols, both seen and unseen classes. Test result: **100% recall, 96.6% precision**.
- **Stage 2 — naming:** a feature encoder embeds each cropped symbol; crops are named by nearest-neighbour lookup against the labelled training crops. Unfamiliar crops are rejected as UNKNOWN, and a clustering step groups the unknowns. The process is fully automatic; the only human input is naming each unseen-symbol group.

![pipeline](report_ssl_figs/pipeline.png)

For the encoder, I compared supervised learning against two self-supervised (SSL) contrastive-learning strategies — one on a ResNet-18 backbone, one on a vision transformer (DINOv2 ViT-S/14) — using the resulting embeddings directly for classification.

![training](report_ssl_figs/training.png)

### Key results

**Detection**

| split | boxes | recall | precision |
|---|---|---|---|
| validation, seen classes | 710 | 0.997 | 0.979 |
| validation, unseen classes | 136 | 0.985 | 0.993 |
| test (untouched) | 424 | **1.000** | 0.966 |

**Naming and rejection on the test set** (rejection criterion → kNN naming → clustering; details §4.2):

| test outcome | supervised YOLO26n-cls (E1) | SimCLR ResNet-18 (E3) | **SimCLR DINOv2 (E6, deployed)** |
|---|---|---|---|
| seen (411): named correctly / UNKNOWN / wrong | 399 / 12 / 0 | 398 / 11 / **2** | 396 / 15 / 0 |
| unseen (13): flagged UNKNOWN | 13/13 | **1/13** | **13/13** |
| unseen: silently named wrongly | 0 | **12** | **0** |
| invalid symbols counted as real symbols (of the 15 detector FPs) | 1 | 2 | **0** |

- Seen-class naming accuracy is ≥ 0.995 for all three embeddings.
- The deployed SSL encoder (DINOv2 ViT-S/14, fine-tuned without labels) achieves **zero wrong names, 13/13 unseen symbols flagged for review, and zero invalid symbols in the count** — matching the supervised baseline without any label supervision.
- The choice of embedding decides the rejection behaviour: with the ResNet-18 SSL embedding, 12 of 13 unseen symbols are silently mis-named.

**Clustering the test unknowns** (details §4.3):

| run | embedding | algorithm | result |
|---|---|---|---|
| original | classifier penultimate | PCA + HDBSCAN | 3 clusters + 3 noise — classes merged |
| ablation | SimCLR DINOv2 | PCA + HDBSCAN | purity 0.84 — classes still merged |
| **deployed** | **SimCLR DINOv2** | **HAC, calibrated cut** | **10 clusters + 9 singletons, purity 0.977** |

- With the SSL embedding and the calibrated HAC cut, the UNKNOWN pool separates into pure, human-reviewable groups; new classes surface as their own clusters instead of being merged into existing ones.

Future directions include: (1) a larger, multi-trade benchmark to measure performance across different drawing sets; (2) SAM-based pixel-wise segmentation to measure line lengths and areas for precise cost estimation; (3) a one-shot workflow for streamlined labeling of unseen symbols on new drawings, using point / box / image-exemplar prompting; and (4) fine-tuning a foundation model such as DINOv2 on construction-drawing data to serve as the shared feature extractor — **(4) is implemented in this updated version of the report.**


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

Appendix E. [kNN naming error cases](#appendix-e-knn-naming-error-cases)

Appendix F. [SSL encoder implementation details and training curves](#appendix-f-ssl-encoder-implementation-details-and-training-curves)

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

## Stage 2: naming the detected crops

The second module names each detected symbol. Its input is a **crop** around each box.


**Crop geometry.** Because several classes are distinguished only by text sitting *next to* the symbol, tight crops destroy the signal. Each box is grown by **50% per side with a minimum 16 px pad** ("context crops").

Crop counts: 2,515 train / 709 val / 137 unseen-eval, all cut from the original full-resolution images.

**Two naming approaches are compared.** The original pipeline names each crop with a supervised classifier (Stage 2a). This revision adds a second, label-free route (Stage 2b): learn a feature **embedding** with contrastive self-supervised learning, then name each crop by a k-nearest-neighbour (kNN) lookup against the labelled training crops.

**All implemented encoders.** The full grid separates *initialisation* × *adaptation* × *supervision*; each row was trained (where needed) and embedded once, and all evaluation reads the cached embeddings (implementation details in [Appendix F](#appendix-f-ssl-encoder-implementation-details-and-training-curves); training notebooks in `ssl_eval/`):

| id | backbone | pretraining (dataset, objective) | training on our crops | embedding used | in main text |
|---|---|---|---|---|---|
| E1 | YOLO26n-cls (CNN) | ImageNet, supervised | **supervised** 35-class training (= the Stage 2a classifier) | 1280-d penultimate vector | yes |
| E2 | ResNet-18 | none — random init | SimCLR, all layers, 300 ep — **no labels** | 512-d backbone output | – |
| E3 | ResNet-18 | STL10, SimCLR (contrastive) | SimCLR finetune, all layers, 100 ep — **no labels** | 512-d backbone output | yes |
| E4 | ResNet-18 | STL10, SimCLR | none — frozen | 512-d backbone output | – |
| E5 | ViT-S/14 | LVD-142M, DINOv2 (self-distillation) | none — frozen | 384-d CLS token | – |
| E5m | ViT-S/14 | LVD-142M, DINOv2 | none — frozen (same weights as E5) | 768-d CLS + mean patch token, concatenated | – |
| E6 | ViT-S/14 | LVD-142M, DINOv2 (self-distillation) | SimCLR finetune, last 2 blocks, 30 ep — **no labels** | 384-d CLS token | yes |

The main text reports one representative per learning paradigm — **E1** (supervised), **E3** (SSL, convolutional), **E6** (SSL, transformer; the deployed encoder) — the remaining rows (E2 scratch, E4/E5/E5m frozen baselines) were evaluated the same way and are ranked in the `ssl_eval` notebooks; none outperformed E6 on any open-set measurement.

Why bother, when the supervised classifier already scores 99.7%? Two reasons. **Deployment:** a supervised head can only output the classes it was trained on; an embedding + gallery can name *any* class for which even one labelled crop exists — new symbols become a gallery edit, not a retrain. **Evaluation honesty:** supervised features were shaped by the class labels, so measuring open-set behaviour on them lets label information leak into the "unseen" evaluation; the label-free rows keep that measurement clean.

### Stage 2a: supervised crop classifier

**Recipe.** YOLO26n-cls (1.57 M parameters), imgsz 128, 100 epochs, fine-tuned from the ImageNet checkpoint.

The classifier's output is reused twice downstream: the top-1 softmax probability is the rejection score (Stage 3), and — one layer earlier — the penultimate feature vector is embedding E1.

Full implementation details — architecture and layer dump, loss, optimizer, augmentation — and the training curves are in [Appendix B](#appendix-b-classifier-implementation-details-and-training-curves).

```
evaluated crops:  709 (27 of the 35 trained classes present in the val split)
top-1 accuracy:   0.9972 (707/709)
top-5 accuracy:   1.0000
```

Confusion matrix on the seen validation crops:

![classifier confusion](report/image-11.png)

The only two failures are shown case by case in [Appendix D](#appendix-d-classifier-failure-cases): one is a genuine look-alike confusion (rejected to human review by the pipeline's low-confidence rule), and the other turned out to be a **ground-truth label error** — arguably the true crop accuracy is 708/709.

> **▶ Key takeaway.** On seen classes the context-crop classifier is essentially solved (99.7%), and its one high-confidence "error" is a label error in the dataset, not a model error.

### Stage 2b: contrastive embeddings + kNN naming

**Contrastive training in one paragraph.** SimCLR makes two independently augmented views of each crop and trains the network to pull the two views together while pushing them away from every other crop in the batch (InfoNCE loss; batch 256, temperature 0.07, AdamW + cosine schedule, ~2,500 unlabelled train crops). The augmentations are **tuned for CAD line art**: small rotation (±15°), translation, mild scale, 1 px dilate/erode line-thickness jitter, mild noise, and pasting the symbol onto a different drawing patch (background invariance). Standard SSL augmentations — colour jitter, grayscale, flips, blur, aggressive crops — are deliberately *off*: on these drawings colour encodes class, the adjacent letter code encodes class, and blur destroys 1 px strokes.

**Naming rule (identical for every embedding).** Embed the crop → subtract the train-set mean → L2-normalize → cosine similarity → distance-weighted kNN vote (k = 5) against the gallery of labelled train crops. No trained head anywhere.

**Results on the seen validation crops** (708 detector crops; recall/precision averaged over classes):

| embedding | accuracy | errors | recall (per-class avg) | precision (per-class avg) |
|---|---|---|---|---|
| E1 — supervised YOLO26n-cls | 0.9972 | 2 | 0.929 | 0.977 |
| E3 — SimCLR ResNet-18 | 0.9972 | 2 | 0.929 | 0.980 |
| E6 — SimCLR DINOv2 | 0.9972 | 2 | 0.929 | 0.977 |

![kNN confusion matrices by embedding](report/figures/ssl/stage2_knn_confusions.png)

All three embeddings tie *exactly* — and fail on the **same two crops**, shown case by case in [Appendix E](#appendix-e-knn-naming-error-cases). Neither is a model error: one crop belongs to the dataset's singleton class (zero training instances — no naming method can get it; Stage 3's rejection criterion is responsible for it), and the other is the same K6 **ground-truth label error** already documented in Appendix D. Effectively every nameable crop is named correctly, by every embedding.

> **▶ Key takeaway.** Label-free contrastive embeddings + a 5-NN lookup fully match the supervised classifier on seen classes — supervision is not what does the work here. Naming can therefore run on a gallery lookup that extends to brand-new classes without retraining, and seen-class accuracy cannot choose between embeddings — their open-set behaviour (Stage 3) decides.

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

**New in this revision — rejection by distance instead of confidence.** The softmax rule requires the supervised classifier. The embedding route (Stage 2b) suggests a classifier-free score: the **mean cosine similarity of the crop to its 5 nearest labelled train crops** — literally "how close is this crop to anything we know?". For a crop with (centered, L2-normalized) embedding \(z_x\) and the \(k = 5\) nearest gallery crops \(\mathcal{N}_k(x)\) from the training set \(\mathcal{G}\):

$$
s(x) \;=\; \frac{1}{k} \sum_{j \in \mathcal{N}_k(x)} \cos\!\left(z_x,\, z_j\right),
\qquad
\hat{y}(x)=
\begin{cases}
\text{kNN vote over } \mathcal{G}, & \text{if } s(x) \ge \tau_d\\[2pt]
\texttt{UNKNOWN}, & \text{otherwise}
\end{cases}
$$

The threshold is calibrated by the *same* rule as the softmax version — the quantile that accepts 97.5% of **correctly named** seen-validation crops, with the unseen pool never touched:

$$
\tau_d \;=\; Q_{2.5\%}\left(\; s(x) \;:\; x \in \text{val\_seen},\; \hat{y}_{\text{kNN}}(x) = y(x) \;\right) \;=\; 0.813 \;\text{ (E6 embedding)}
$$

Side by side on the validation splits:

![rejection score comparison](report/figures/ssl/stage3_rejection_comparison.png)

On validation the two scores are statistically tied — AUROC 0.999 for both, and at their thresholds both catch 100% of the unseen crops at an identical 2.7% seen over-rejection. The distance score is still preferred for the final pipeline, for structural reasons: it needs **no trained classifier head** (so it also applies to classes added later as few-shot prototypes, which have no softmax entry at all), and softmax confidence conflates "uncertain among seen classes" (rare classes → over-rejection) with "unseen" — distance to the gallery keeps those apart.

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

**New in this revision — same clustering, better embedding.** To isolate the embedding's contribution, the recipe above is kept *identical* (L2 → PCA(20) → HDBSCAN min_cluster_size 5) and only the features change: classifier penultimate (E1) → SimCLR-adapted DINOv2 (E6). (Pool note: this run clusters the 133 *detector* crops of the unseen validation sheets rather than the 137 ground-truth crops — the detector missed 3 boxes, among them the singleton, so the "noise point = singleton" observation cannot repeat here.)

Result on the E6 embedding: **6 clusters + 1 noise point for 5 true classes, purity 1.00, ARI 0.82** — and `fire-broadcasting-line` again splits into the same two visual variants that produced clusters 4/5 above, confirming that split is a property of the data, not of one embedding.

![HDBSCAN on E6 — 2D projection](report/figures/ssl/stage3_cluster_2d_E6.png)

![HDBSCAN on E6 — cluster montage](report/figures/ssl/stage3_cluster_montage_E6.png)

**The deployed pipeline upgrades the clustering algorithm too.** PCA existed only to make HDBSCAN's density estimate workable in high dimensions, and min_cluster_size 5 silently discards new classes with fewer than 5 instances as "noise". The final pipeline instead uses **hierarchical agglomerative clustering (HAC, average linkage) on cosine distance, cut at a calibrated distance t = 0.32** — the largest cut that keeps clusters pure (≥ 0.99) on seen validation crops. HAC needs no PCA and no minimum cluster size: a 2-crop class becomes a small cluster, a 1-crop class becomes a singleton for the review tray, and t is a property of the encoder ("how far apart can two crops of the same symbol be"), so it transfers to new sheets. On the validation rejected pool it yields 11 clusters + 9 singletons at purity 1.00.

---

# 4. Final pipeline on the test set

Two frozen pipelines are evaluated on the same test split, each **once**, with everything frozen and calibrated on validation data only:

- **Original:** single-class YOLO26m detector (conf 0.25) → context crop (+50%/side, min 16 px) → YOLO26n-cls classifier → UNKNOWN if top-1 softmax < τ = 0.9734 → HDBSCAN clustering of unknowns.
- **New (this revision):** the *same* frozen detector and crops → **E6 embedding** (SimCLR-adapted DINOv2) → centre + L2 → **distance rejection criterion** (reject as UNKNOWN if the mean 5-NN cosine similarity to the train gallery is below τ = 0.813) → **kNN naming** (k = 5) → **HAC clustering** of unknowns at t = 0.32. No supervised classifier anywhere; the evaluation script refuses to re-run once its results folder exists.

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

The named-vs-named region is **exactly diagonal — zero silent naming errors**. All error mass sits in the UNKNOWN column. The same outcome table, for both pipelines on the same 424 ground-truth boxes:

| outcome | original — seen (411) | original — unseen (13) | **new (E6) — seen (411)** | **new (E6) — unseen (13)** |
|---|---|---|---|---|
| correctly named | 389 (94.6%) | — | **396 (96.4%)** | — |
| flagged UNKNOWN | 15 | **13/13 (100%)** | 15 | **13/13 (100%)** |
| named wrongly | **0** | **0** | **0** | **0** |
| missed | 7 (strict rule) | 0 | **0** | 0 |

Reading the comparison honestly: both pipelines keep the two properties that matter — **zero wrong names and 100% of unseen symbols flagged** — at an identical over-rejection of 15 seen boxes. The new pipeline names 7 more boxes correctly because the 7 "missed (strict rule)" boxes are recovered under the corrected matching (loose IoU + mini-NMS) applied consistently throughout this revision; the embedding then names all of them right. All 15 non-symbol detections (the detector's false positives) are caught as UNKNOWN by the distance rejection criterion and routed to human review instead of being classified as symbols (original: 16 flagged by the classifier). The error profile matches validation, so nothing suggests validation overfitting.

**Does the encoder choice matter? A post-hoc ablation.** The same frozen pipeline (rejection criterion → kNN naming → clustering), run with each of the three Stage 2 embeddings and each embedding's own validation-calibrated threshold. (Only E6 was the pre-registered test run; E1/E3 are post-hoc — but their thresholds were frozen on validation before the test, so nothing here was tuned on test data.)

| test outcome | E1 — supervised (τ=0.860) | E3 — SimCLR ResNet-18 (τ=0.686) | E6 — SimCLR DINOv2 (τ=0.813) |
|---|---|---|---|
| seen (411): named correctly | 399 | 398 | 396 |
| seen: flagged UNKNOWN | 12 | 11 | 15 |
| seen: named wrongly | 0 | **2** | 0 |
| unseen (13): flagged UNKNOWN | 13/13 | **1/13** | 13/13 |
| unseen: **named wrongly** | 0 | **12** | 0 |
| invalid symbols counted as real symbols (of the 15 detector FPs) | 1 | 2 | **0** |

Seen-class naming is a three-way tie (all ≥ 0.995 raw kNN accuracy) — but the open-set column separates the encoders brutally. **E3's rejection criterion collapses:** 12 of the 13 unseen symbols score *above* its threshold, sail through the accept branch, and are silently given seen-class names (all nine `fire-equipment-power-monitoring-line` crops become other wire-tag line classes at similarity 0.70–0.82; the `voltage-signal-sensor` crops become `coded-temperature-detector`). Those crops never reach the clustering/human stage at all — the cardinal silent-miscount failure. Two mechanisms compound: E3's 96 px input (inherited from its STL10 checkpoint) nearly erases the ~10 px letter codes that distinguish the line classes, so unseen line symbols embed close to seen ones; and its seen-crop scores are widely spread (median 0.844, 2.5th percentile 0.686), dragging τ so low that almost everything passes. E6 shows the opposite geometry: seen scores tight around 0.908, τ = 0.813, and every unseen crop scoring 0.48–0.71 — a clean gap below the bar. This collapse was fully visible in validation (E3 rejection AUROC 0.906, 53% unseen recall) before the test — the test merely confirms that the validation-based encoder selection was measuring the right thing. E1, as expected from validation, matches E6 on unseen safety; its one blemish is an invalid detection accepted by the rejection criterion and counted as a real symbol, where E6 catches all 15.

## 4.3 Clustering the test unknowns

**Original pipeline.** The 46 crops the pipeline called UNKNOWN form 3 clusters plus 3 noise points:

![test cluster 2D projection](report/image-37.png)

The class-agnostic clustering is not great here. Although all the unseen symbols were detected and flagged, the clustering was not able to cleanly separate the unknown labels — different classes end up merged inside one cluster, which is exactly the silent-miscount failure mode.

Visualizing each cluster:

![test cluster montage](report/image-36.png)

**Fair comparison — same HDBSCAN recipe, new embedding.** To separate the embedding's contribution from the algorithm's, the *old* clustering recipe (L2 → PCA(20) → HDBSCAN min_cluster_size 5) is first run unchanged on the new pipeline's UNKNOWN pool (43 crops: 28 rejected boxes + all 15 detector FPs), only swapping in the E6 embedding: **3 clusters + 6 noise, purity 0.84, ARI 0.60** — better than the original, but it still merges classes: 3 of the 4 `voltage-signal-sensor` crops end up buried inside a cluster of 13 detector FPs.

![test HDBSCAN on E6](report/figures/ssl/test_cluster_hdbscan_E6.png)

The mechanism is structural, not a tuning accident: with only 4 crops, an unseen class *cannot* satisfy `min_cluster_size = 5`, so HDBSCAN's only options are "absorb them into a neighbouring cluster" or "call them noise" — exactly the silent-merge failure the estimator must avoid. A better embedding cannot fix a constraint like that; the algorithm has to go.

The 2D projection (counterpart of the original pipeline's projection above) makes the difference visible — one shared PCA view of the same 43 crops, clustered both ways, with the true classes on the right. HDBSCAN's green cluster spans **two** groups that the truth panel shows are different things (the detector-FP group, bottom left, and the small `voltage-signal-sensor` group, middle); HAC keeps them apart as separate clusters:

![test 2D projection, E6](report/figures/ssl/test_cluster_2d_E6.png)

**Deployed pipeline (HAC).** HAC at the frozen cut t = 0.32 on the same E6 pool has no minimum cluster size, and groups the 43 crops into **10 clusters + 9 singletons at purity 0.977** — the 4 `voltage-signal-sensor` crops form their own clean cluster, and a single cluster mixes two crops; every other group is one class:

![test cluster montage, new pipeline](report/figures/ssl/test_cluster_montage_E6.png)

The two unseen test classes behave differently: all 4 `voltage-signal-sensor` crops land in one clean cluster, while the 9 `fire-equipment-power-monitoring-line` crops split across 4 small groups (over-splitting). Notably, 12 of the 15 detector false positives cluster *together* (two FP-only clusters) — the noise sorts itself into its own bins instead of contaminating symbol clusters. The failure mode has flipped in the cheap direction: the original clustering **merged** different classes (a silent miscount for the estimator); the new one **over-splits** pure groups, which costs a few extra merge-clicks in review (~19 items to look at) but never miscounts silently.

Summary of the three test-time clustering runs on one line each:

| run | embedding | algorithm | result on the test UNKNOWN pool |
|---|---|---|---|
| original | classifier penultimate | PCA(20) + HDBSCAN(min 5) | 3 clusters + 3 noise, classes merged |
| ablation | **E6** | PCA(20) + HDBSCAN(min 5) | 3 clusters + 6 noise, purity 0.84 — still merges (min-size constraint) |
| deployed | **E6** | **HAC @ t = 0.32** | 10 clusters + 9 singletons, **purity 0.977** — over-splits, never merges |

Both upgrades were necessary: the embedding sharpens the geometry, but only removing HDBSCAN's minimum-cluster-size constraint lets small unseen classes (4 crops!) surface as their own group.

> **▶ Key takeaway.** The new pipeline preserves the original's perfect record where it matters (zero wrong names, 100% of unseen flagged, every non-symbol detection caught and routed to review), names 7 more seen boxes correctly, and turns the original's weakest stage — test-time clustering that merged classes — into pure, reviewable groups. And it does so with **no supervised classifier at all**: new classes are a gallery edit away, not a retrain away.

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
- **New pipeline (this revision):** E6 encoder = DINOv2 ViT-S/14, last 2 blocks + new projection head SimCLR-finetuned on the 2,512 unlabelled train crops (batch 256, temperature 0.07, 30 epochs, 224 px, line-art augmentations); embeddings centred on the train mean and L2-normalized; naming = distance-weighted kNN, k = 5, cosine; rejection τ = 0.813 (same 97.5% calibration rule); clustering = HAC, average linkage, cosine distance, cut t = 0.32. Implementation: `ssl_eval/` notebooks 00–03 (crops, embeddings, SimCLR training), 10–11 (evaluation + calibration), 12 (guarded one-shot test).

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

---

# Appendix E. kNN naming error cases

Every seen-validation naming error of the Stage 2b kNN route, per embedding. Each row shows the query crop next to the nearest *train* crop of the (wrongly) predicted class — the evidence that drove the vote. All three embeddings fail on the **same two crops**: the singleton-class crop (`explosion-proof-smoke-detector` — zero training instances, so no naming method can succeed; the Stage 3 rejection criterion is responsible for it) and the K6 label-error crop already analyzed in Appendix D.

### E.1 supervised YOLO26n-cls embedding (E1)

![E1 kNN errors](report/figures/ssl/stage2_errors_E1.png)

### E.2 SimCLR ResNet-18 embedding (E3)

![E3 kNN errors](report/figures/ssl/stage2_errors_E3.png)

### E.3 SimCLR DINOv2 embedding (E6)

![E6 kNN errors](report/figures/ssl/stage2_errors_E6.png)

---

# Appendix F. SSL encoder implementation details and training curves

All SSL encoders share one recipe (implemented in `ssl_eval/src/simclr_utils.py`; training notebooks `ssl_eval/02_*` and `ssl_eval/03_*`); the rows differ only in initialization and which parameters receive gradients — so the comparison isolates those choices.

**Objective (SimCLR / InfoNCE, "NT-Xent").** Each crop \(x\) produces two independently augmented views; a projection head maps each view's backbone feature to \(u = g(f(\text{view}))\). With batch size \(N\), the \(2N\) L2-normalized projections are compared by cosine similarity at temperature \(T = 0.07\), and each view must identify its partner among all \(2N - 1\) candidates:

$$
\ell_{i} = -\log \frac{\exp\!\left(\cos(u_i, u_{p(i)})/T\right)}{\sum_{j \neq i} \exp\!\left(\cos(u_i, u_j)/T\right)}
$$

where \(p(i)\) is view \(i\)'s partner. Sanity check: with random features the expected loss is \(\log(2N-1) = 6.24\) at \(N = 256\); both trainings started at 6.15–6.23. The projection head is used **only** inside this loss and discarded at evaluation — cached embeddings come from the backbone readout listed in the Stage 2 table.

**Shared training setup.** Raw PyTorch (no Lightning). Batch 256 (two views → 512 images per step), AdamW (weight decay 1e-4), cosine learning-rate schedule to zero, seed 42, training pool = the 2,512 matched train-split crops, labels never used. Known data issue, documented rather than fixed: `24V-power-cord` is 37% of the pool, so a 256-crop batch holds ~95 same-class crops acting as false negatives inside InfoNCE.

**Augmentations (line-art specific, identical for all SSL rows).** Small affine (rotation ±15°, translation ≤8%, scale 0.8–1.2, white fill), 1 px line-thickness jitter (3×3 morphological min/max filter, p = 0.3), mild Gaussian noise (σ = 0.02, p = 0.5), and background-context paste (the symbol region pasted onto a different random crop, p = 0.3). Deliberately **not** used — colour jitter, grayscale, flips, blur, aggressive random-resized-crop — because colour and adjacent letter codes encode class identity and blur destroys 1 px strokes:

![augmentation examples](report/figures/ssl/ssl_augmentation_examples.png)

## F.1 ResNet-18 rows (E2 scratch, E3 STL10-finetune)

**Architecture.** torchvision ResNet-18 whose `fc` is replaced by the projection head Linear(512→512) → ReLU → Linear(512→128); input 96 px with the STL10 checkpoint's normalization ((0.5,)/(0.5,)). Embedding = 512-d global-average-pooled backbone output.

**Per-row settings.** E3: STL10 SimCLR checkpoint init, all layers trained, lr 1e-4 (low, so early noisy gradients don't destroy the pretrained features), 100 epochs — final loss 2.68. E2: random init, lr 5e-4, 300 epochs (scratch needs longer than the spec's ~100 on 2.5k images) — final loss 0.29. Note the inversion: the *lowest* loss (E2) is not the best encoder — with 2.5k images scratch partly memorizes the instance task, and E2's rejection later collapses.

![ResNet SimCLR loss curves](report/figures/ssl/ssl_resnet_loss_curves.png)

## F.2 DINOv2 row (E6)

**Architecture.** DINOv2 ViT-S/14 (22.3 M params, torch-hub weights, LVD-142M pretraining) at 224 px, ImageNet normalization. Frozen: patch embedding, position embeddings, CLS token, blocks 0–9. Trained: **blocks 10–11, the final LayerNorm, and a new projection head** Linear(384→512) → ReLU → Linear(512→128) — 3.81 M trainable params. Embedding = 384-d CLS token after the final norm (identical readout to frozen E5, so E5 vs E6 isolates adaptation).

**Optimizer.** Two AdamW parameter groups: the fresh head at lr 3e-4, the pretrained blocks + norm at 3e-5 (10× lower — the random head emits noisy gradients early on, and the low block lr keeps the pretrained weights nearly still until the head settles). 30 epochs (~270 steps), cosine to zero. Final loss 2.90.

![DINOv2 SimCLR loss curve](report/figures/ssl/ssl_dino_loss_curve.png)

**Frozen rows (E4, E5, E5m).** No training — E4 is the untouched STL10 checkpoint, E5/E5m the untouched DINOv2 weights with two readouts (CLS; CLS + mean patch token). They serve as the "no adaptation" baselines of the grid.
