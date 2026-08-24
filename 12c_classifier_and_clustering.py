# %% [markdown]
# # 12c — CLASSIFIER + CLUSTERING: stage-2 development and open-set evaluation
#
# Last modified: 260824
#
# Third script of the decoupled reproduction series (12a data -> 12b detector ->
# 12c classifier + clustering -> 12d test). Content = parts 3 and 4 of the monolithic
# 10b, unchanged; only the wiring is decoupled so classifier work never touches the
# detector or the test split.
#
#   3a   train yolo26n-cls on the context crops (guarded), training curves,
#        architecture print
#   3a2  V2 baseline: frozen DINOv2 prototypes (the training-free competitor)
#   3b   validation accuracy V1 vs V2, confusion matrix, failure gallery, metrics
#   3c   calibrate the rejection threshold tau + write models/pipeline_config.yaml
#   4    open-set behaviour: rejection of the unseen_eval pool (V1 vs V2),
#        probability landscape, HDBSCAN clustering of the rejected crops + 2D view
#
# Inputs : crops/context/                       (built by 12a - run that first)
#          Firefighting Device Detection.openset/data.yaml   (class names only)
#          yolo26n-cls.pt                       (ImageNet pretrained, training only)
# Outputs: models/classifier_crops_yolo26n.pt   (copied from training run)
#          models/v2_dino_prototypes.npz
#          models/pipeline_config.yaml          (tau + every frozen pipeline value)
#          report/figures/part3_classifier/, part4_clustering/
#
# Standalone: does NOT need the detector or its weights (the detector entries written
# into pipeline_config.yaml are the frozen constants from the config cell below).
# How to retrain from scratch: delete models/classifier_crops_yolo26n.pt and run 3a
# (~10 min). With the weights present the script is inference + plotting only.

# %% [markdown]
# ## 0. Configuration

# %%
import pathlib
import shutil
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
from PIL import Image
import torch
from ultralytics import YOLO
from helper import classifier_penultimate_features, cluster_montage

BASE = pathlib.Path(__file__).resolve().parent

# --- data ---------------------------------------------------------------------
SPLIT_41CLASS    = BASE / "Firefighting Device Detection.openset"   # class names
UNSEEN_CLASS_IDS = [13, 14, 20, 36, 39]   # held out by 06b: never in train/valid sheets

# --- stage 1 constants, repeated here ONLY to write pipeline_config.yaml -------
# (the detector itself is trained/evaluated in 12b; these are its frozen values)
DETECTOR_WEIGHTS_NAME = "detector_singleclass_yolo26m.pt"
DETECTOR_CONF         = 0.25              # deployment confidence threshold
DETECTOR_IMAGE_SIZE   = 640

# --- crop geometry (must match what 12a used to build crops/) ------------------
CROP_GROW    = 0.5    # each side grows by 50% of box size -> keeps adjacent text
CROP_MIN_PAD = 16     # minimum padding in pixels (small boxes still get context)

# --- stage 2: crop classifier + open-set rejection -----------------------------
CLASSIFIER_PRETRAINED = BASE / "yolo26n-cls.pt"
CLASSIFIER_EPOCHS     = 100
CLASSIFIER_IMAGE_SIZE = 128                   # context crops are ~60-190 px
CLASSIFIER_BATCH      = 256
# tau selection hyperparameter: tau is calibrated as the probability quantile that
# ACCEPTS this fraction of CORRECT seen-validation crops (the rest are over-rejected
# as "unknown"). tau itself stays CALIBRATED from the validation data - this fraction
# is the only hand-set knob. The frozen v14 pipeline used 0.95; 0.975 rejects less
# (fewer over-rejections, slightly more risk of naming unseen symbols).
ACCEPT = 0.975

# --- stage 3: clustering of unknowns (settled by the 07g embedder comparison) ---
CLUSTER_MIN_SIZE = 5    # HDBSCAN min_cluster_size
PCA_DIMENSIONS   = 20

# --- evaluation ----------------------------------------------------------------
IOU_MATCH = 0.5         # written to pipeline_config.yaml for 12d's matching rule
SEED      = 0

# --- output layout -------------------------------------------------------------
MODELS  = BASE / "models"
CROPS   = BASE / "crops"
FIGURES = BASE / "report" / "figures"
PART3   = FIGURES / "part3_classifier"
PART4   = FIGURES / "part4_clustering"
for p in [MODELS, PART3, PART4]:
    p.mkdir(parents=True, exist_ok=True)

CLASSIFIER_WEIGHTS = MODELS / "classifier_crops_yolo26n.pt"
PIPELINE_CONFIG    = MODELS / "pipeline_config.yaml"

assert torch.cuda.is_available()
if not (CROPS / "context" / "train").exists():
    raise FileNotFoundError(f"{CROPS}/context missing - run 12a_prepare_datasets.py first")
names = yaml.safe_load(open(SPLIT_41CLASS / "data.yaml"))["names"]
crop_class_dir = lambda cid: f"{cid:02d}_{names[cid]}"
print(f"{len(names)} classes; unseen held-out ids: "
      f"{[(c, names[c]) for c in UNSEEN_CLASS_IDS]}")

# %% [markdown]
# # PART 3 — stage 2: the crop classifier
# A yolo26n-cls model fine-tuned on the context crops of the 36 seen classes (built by
# 12a). The 5 unseen classes plus the one zero-training-crop class stay in the separate
# unseen_eval pool that the classifier NEVER sees.

# %% [markdown]
# ## 3a. Train the classifier (guarded — ~10 min when it actually runs)

# %%
if CLASSIFIER_WEIGHTS.exists():
    print(f"SKIP training - {CLASSIFIER_WEIGHTS} exists (delete it to retrain)")
else:
    classifier_model = YOLO(str(CLASSIFIER_PRETRAINED))
    classifier_model.train(data=str(CROPS / "context"),
                           epochs=CLASSIFIER_EPOCHS, imgsz=CLASSIFIER_IMAGE_SIZE,
                           batch=CLASSIFIER_BATCH, seed=SEED,
                           project=str(BASE / "runs" / "classify"), name="end_to_end_classifier")
    shutil.copy(BASE / "runs" / "classify" / "end_to_end_classifier" / "weights" / "best.pt",
                CLASSIFIER_WEIGHTS)
    print(f"trained and copied best weights -> {CLASSIFIER_WEIGHTS}")

classifier = YOLO(str(CLASSIFIER_WEIGHTS))
class_id_of_head = {i: int(n.split("_")[0]) for i, n in classifier.names.items()}

# %%
# classifier training curves from the run that produced the current weights.
# CAVEAT on the val panel: the in-training validator scores by folder INDEX, and the
# val folder holds only 27 of the 35 train classes - the indices misalign, so
# val/loss (and the in-training top1 of 0.629) are artifacts of that mismatch, not
# real performance. The trustworthy validation number is the direct predict()
# accuracy in 3b (0.997). The train loss curve is unaffected.
classifier_run = next((r for r in [BASE / "runs/classify/end_to_end_classifier",
                                   BASE / "runs/classify/crop_cls_v1"]
                       if (r / "results.csv").exists()), None)
if classifier_run is None:
    raise FileNotFoundError("no classifier training run with a results.csv found")
print(f"training curves from: {classifier_run}")
cls_history = pd.read_csv(classifier_run / "results.csv")
fig, axes = plt.subplots(1, 2, figsize=(11, 4))
axes[0].plot(cls_history["epoch"], cls_history["train/loss"])
axes[0].set_title("train cross-entropy loss")
axes[1].plot(cls_history["epoch"], cls_history["val/loss"], color="tab:red")
axes[1].set_title("in-training val loss - MISLEADING\n(folder-index artifact, see cell comment)")
for ax in axes:
    ax.set_xlabel("epoch"); ax.grid(alpha=.3)
plt.tight_layout()
fig.savefig(PART3 / "classifier_training_curves.png", dpi=110); plt.show()

# %%
# the classifier's architecture, layer by layer. The last entry (Classify head) is
# printed in full detail: its .linear INPUT is the penultimate feature vector that
# part 4 reuses as the clustering embedding, and its softmax output is the
# rejection score - so these last few layers carry the whole open-set design.
total_params = 0
for k, layer in enumerate(classifier.model.model):
    n_params = sum(p.numel() for p in layer.parameters())
    total_params += n_params
    print(f"layer {k:2d}  {type(layer).__name__:14s} {n_params:>10,} params")
print(f"total: {total_params:,} params "
      f"({len(list(classifier.model.model))} top-level layers)")

print("\nthe Classify head, expanded (the last layers of the network):")
print(classifier.model.model[-1])

# %% [markdown]
# ## 3a2. V2 baseline — frozen DINOv2 prototypes (the training-free competitor)
# The report's comparison: fine-tuned small CNN (V1, 3a) vs frozen self-supervised ViT
# features + class prototypes (V2, this cell). DINOv2-small (ViT-S/14, 22M params)
# stays FROZEN: each crop -> CLS-token embedding, L2-normalized; each class = the
# normalized mean of its training-crop embeddings; prediction = cosine similarity to
# the nearest prototype. No training - one forward pass over the crop dataset.
# Why not fine-tune DINOv2: frozen features are the point (a new class = a new
# prototype from a few crops, zero retraining = the one-shot mechanism); the
# fine-tuned seat is already taken by the 14x smaller V1.

# %%
from transformers import AutoImageProcessor, AutoModel

DINO_NAME = "facebook/dinov2-small"
dino_processor = AutoImageProcessor.from_pretrained(DINO_NAME)
dino_model = AutoModel.from_pretrained(DINO_NAME).to("cuda").eval()

dino_embeddings = {}                      # split -> (files, class ids, embeddings)
for split in ["train", "val", "unseen_eval"]:
    files, class_ids = [], []
    for class_dir in sorted((CROPS / "context" / split).iterdir()):
        for f in sorted(class_dir.glob("*.png")):
            files.append(f)
            class_ids.append(int(class_dir.name.split("_")[0]))
    vectors = []
    with torch.no_grad():
        for k in range(0, len(files), 64):
            images = [Image.open(f).convert("RGB") for f in files[k:k + 64]]
            inputs = dino_processor(images=images, return_tensors="pt").to("cuda")
            cls_token = dino_model(**inputs).last_hidden_state[:, 0]
            vectors.append(torch.nn.functional.normalize(cls_token, dim=1).cpu().numpy())
    dino_embeddings[split] = (files, np.array(class_ids), np.concatenate(vectors))
    print(f"{split}: {len(files)} crops embedded")

train_files, train_ids, train_vectors = dino_embeddings["train"]
prototype_ids = sorted(set(train_ids.tolist()))
prototypes = np.stack([train_vectors[train_ids == c].mean(axis=0) for c in prototype_ids])
prototypes /= np.linalg.norm(prototypes, axis=1, keepdims=True)
np.savez(MODELS / "v2_dino_prototypes.npz",
         class_ids=np.array(prototype_ids), prototypes=prototypes)
print(f"{len(prototype_ids)} class prototypes -> {MODELS / 'v2_dino_prototypes.npz'}")

# %% [markdown]
# ## 3b. Validation accuracy — V1 vs V2 — confusion matrix, failure gallery
# Both classifiers scored on the SAME validation crops. V1 via direct predict()
# (deployment preprocessing; the Ultralytics in-training top1 metric is misleading
# here - validation folder holds a subset of the training classes, which misaligns
# its index - never quote it). V2 via cosine similarity to the prototypes from 3a2.

# %%
validation_records = []
for class_dir in sorted((CROPS / "context" / "val").iterdir()):
    files = sorted(class_dir.glob("*.png"))
    for f, r in zip(files, classifier.predict(files, verbose=False)):
        true_id = int(class_dir.name.split("_")[0])
        validation_records.append({"file": f, "true": true_id,
                                   "predicted": class_id_of_head[int(r.probs.top1)],
                                   "probability": float(r.probs.top1conf),
                                   "top5_hit": true_id in
                                       [class_id_of_head[int(i)] for i in r.probs.top5]})
validation_df = pd.DataFrame(validation_records)
validation_df["correct"] = validation_df["true"] == validation_df["predicted"]

# V2 on the SAME crops - alignment is guaranteed because both loops iterate the
# class folders and files in identical sorted order (asserted, not assumed)
val_files_v2, _, val_vectors_v2 = dino_embeddings["val"]
assert list(validation_df["file"]) == val_files_v2, "crop order mismatch V1 vs V2"
similarity = val_vectors_v2 @ prototypes.T
validation_df["predicted_v2"] = [prototype_ids[k] for k in similarity.argmax(axis=1)]
validation_df["similarity_v2"] = similarity.max(axis=1)
validation_df["correct_v2"] = validation_df["true"] == validation_df["predicted_v2"]

print(f"seen-validation accuracy on the same {len(validation_df)} crops:")
print(f"  V1 fine-tuned yolo26n-cls  : {validation_df['correct'].mean():.4f} "
      f"({(~validation_df['correct']).sum()} failures)")
print(f"  V2 frozen DINOv2 prototypes: {validation_df['correct_v2'].mean():.4f} "
      f"({(~validation_df['correct_v2']).sum()} failures)")
validation_df.assign(file=[f.name for f in validation_df["file"]]).to_csv(
    PART3 / "validation_predictions.csv", index=False)

# confusion matrix with class ids, only classes that have validation crops
ids_true = sorted(validation_df["true"].unique())
ids_pred = sorted(set(validation_df["predicted"]) | set(ids_true))
confusion = np.zeros((len(ids_true), len(ids_pred)), int)
for _, r in validation_df.iterrows():
    confusion[ids_true.index(r["true"]), ids_pred.index(r["predicted"])] += 1
fig, ax = plt.subplots(figsize=(0.42 * len(ids_pred) + 2, 0.42 * len(ids_true) + 2))
ax.imshow(confusion, cmap="Blues", vmax=max(1, np.percentile(confusion[confusion > 0], 90)))
for i in range(len(ids_true)):
    for j in range(len(ids_pred)):
        if confusion[i, j]:
            ax.text(j, i, confusion[i, j], ha="center", va="center", fontsize=7,
                    color="white" if confusion[i, j] > confusion.max() * .5 else "black")
ax.set_xticks(range(len(ids_pred)), ids_pred, fontsize=7)
ax.set_yticks(range(len(ids_true)), ids_true, fontsize=7)
ax.set_xlabel("predicted class id"); ax.set_ylabel("true class id")
ax.set_title("classifier confusion on seen validation crops (counts)")
plt.tight_layout(); fig.savefig(PART3 / "validation_confusion_matrix.png", dpi=110); plt.show()

# %%
# every misclassified validation crop, with what the model saw instead
failure_rows = []
for _, r in validation_df[~validation_df["correct"]].iterrows():
    failure_rows.append({"image_path": r["file"],
                         "true": r["true"], "predicted": r["predicted"],
                         "probability": r["probability"]})
if failure_rows:
    # one row per failure case: left = the ground-truth crop, right = what the
    # classifier predicted (a training exemplar of that class)
    fig, axes = plt.subplots(len(failure_rows), 2,
                             figsize=(9, 4.5 * len(failure_rows)))
    axes = np.atleast_2d(axes)
    rng = np.random.default_rng(SEED)
    for k, r in enumerate(failure_rows):
        ax_gt, ax_pred = axes[k]
        ax_gt.imshow(Image.open(r["image_path"]))
        ax_gt.set_title(f'GROUND TRUTH: class {r["true"]} {names[r["true"]][:30]}'
                        f'\n[{r["image_path"].name}]', fontsize=9)
        exemplar_dir = CROPS / "context" / "train" / crop_class_dir(r["predicted"])
        ax_pred.imshow(Image.open(rng.choice(sorted(exemplar_dir.glob("*.png")))))
        ax_pred.set_title(f'PREDICTED: class {r["predicted"]} {names[r["predicted"]][:30]}'
                          f' @ {r["probability"]:.2f}\n(training exemplar of that class)',
                          fontsize=9)
        for ax in (ax_gt, ax_pred):
            ax.axis("off")
    fig.suptitle(f"all {len(failure_rows)} classifier failures on seen validation "
                 f"(left = the crop, right = what it was mistaken for)", fontsize=11)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(PART3 / "validation_failure_gallery.png", dpi=110); plt.show()
else:
    print("no classifier failures on seen validation")

# %%
# success gallery - the counterpart of the failure gallery: one CORRECTLY classified
# validation crop each for a handful of different classes. The text-twin valve
# classes (same glyph, distinguished only by the printed 280/70/70' temperature
# label) are always included when available - they are the cases the context-crop
# design exists for, so getting them right is the "good example" worth displaying.
# The twins are found by NAME, not hardcoded ids (the inspection notes list them in
# COCO ids, which are YOLO ids + 1 - deriving from the data avoids that trap).
# The remaining slots are filled with randomly chosen other classes (seeded, so the
# figure is stable).
SHOWCASE_CLASSES = 10
correct_df = validation_df[validation_df["correct"]]
available = sorted(correct_df["true"].unique())
text_twins = [int(c) for c in available
              if names[c].startswith("normally-open-smoke-exhaust-valve")]
others = [c for c in available if c not in text_twins]
rng = np.random.default_rng(SEED)
filler = rng.choice(others, size=min(SHOWCASE_CLASSES - len(text_twins), len(others)),
                    replace=False)
showcase_ids = text_twins + sorted(int(c) for c in filler)

ncol = 5
nrow = int(np.ceil(len(showcase_ids) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(3.4 * ncol, 3.8 * nrow))
for ax, cid in zip(np.atleast_1d(axes).ravel(), showcase_ids):
    candidates = correct_df[correct_df["true"] == cid].reset_index(drop=True)
    example = candidates.iloc[rng.integers(len(candidates))]
    ax.imshow(Image.open(example["file"]))
    ax.set_title(f'class {cid}: {names[cid][:26]}\n'
                 f'predicted correctly @ {example["probability"]:.3f}', fontsize=8)
    ax.axis("off")
for ax in np.atleast_1d(axes).ravel()[len(showcase_ids):]:
    ax.axis("off")
fig.suptitle(f"correct classifications across {len(showcase_ids)} classes "
             f"(first {len(text_twins)} = the text-twin valves {text_twins}, "
             f"distinguished only by the printed temperature)", fontsize=11)
plt.tight_layout()
fig.savefig(PART3 / "validation_success_gallery.png", dpi=110, bbox_inches="tight")
plt.show()

# %%
# classifier metrics in one block - copy straight into the report
per_class_accuracy = validation_df.groupby("true")["correct"].mean()
correct_probs = validation_df.loc[validation_df["correct"], "probability"]
print("=== classifier metrics — seen validation, direct predict() ===")
print(f"model:               yolo26n-cls, "
      f"{sum(p.numel() for p in classifier.model.parameters()):,} params, "
      f"{len(class_id_of_head)} trained classes")
print(f"evaluated crops:     {len(validation_df)} "
      f"({validation_df['true'].nunique()} classes present in the val split)")
print(f"top-1 accuracy:      {validation_df['correct'].mean():.4f} "
      f"({validation_df['correct'].sum()}/{len(validation_df)})")
print(f"top-5 accuracy:      {validation_df['top5_hit'].mean():.4f}")
print(f"macro accuracy:      {per_class_accuracy.mean():.4f} "
      f"(mean of per-class accuracies; worst class "
      f"{per_class_accuracy.min():.3f} = {names[per_class_accuracy.idxmin()]})")
print(f"failures:            {(~validation_df['correct']).sum()} "
      f"(both shown in validation_failure_gallery.png)")
print(f"top-1 prob, correct: median {correct_probs.median():.4f}, "
      f"5th percentile {correct_probs.quantile(0.05):.4f} "
      f"(this quantile becomes tau in 3c)")

# %% [markdown]
# ## 3c. Calibrate the rejection threshold tau
# tau is NOT hand-picked: it is the probability quantile that keeps ACCEPT (set in
# the config cell) of the CORRECT seen-validation predictions. Everything below tau
# is stamped "unknown". Raising ACCEPT lowers tau (fewer over-rejections, more risk
# of naming unseen symbols).

# %%
correct_probabilities = validation_df.loc[validation_df["correct"], "probability"]
tau = float(np.quantile(correct_probabilities, 1 - ACCEPT))
print(f"tau = {tau:.4f}  (accepts {ACCEPT:.1%} of correct seen-validation crops)")

previous_config = CROPS / "v2_config.yaml"
if previous_config.exists():
    previous_tau = yaml.safe_load(open(previous_config))["tau_v1"]
    print(f"cross-check vs frozen 07b value {previous_tau:.4f} (ACCEPT 0.95): "
          f"{'MATCH' if abs(previous_tau - tau) < 1e-4 else 'DIFFERENT (expected when ACCEPT != 0.95; otherwise weights were retrained?)'}")

# the frozen pipeline configuration that 12d reads - the detector entries are the
# frozen constants from the config cell (the weights themselves come from 12b)
if not (MODELS / DETECTOR_WEIGHTS_NAME).exists():
    print(f"WARNING: models/{DETECTOR_WEIGHTS_NAME} not on disk yet - run 12b before 12d")
yaml.safe_dump({
    "detector_weights": f"models/{DETECTOR_WEIGHTS_NAME}",
    "detector_confidence": DETECTOR_CONF,
    "detector_image_size": DETECTOR_IMAGE_SIZE,
    "crop_grow": CROP_GROW, "crop_min_pad": CROP_MIN_PAD,
    "classifier_weights": str(CLASSIFIER_WEIGHTS.relative_to(BASE)),
    "classifier_image_size": CLASSIFIER_IMAGE_SIZE,
    "accept_rate": ACCEPT, "tau": tau,
    "unseen_class_ids": UNSEEN_CLASS_IDS,
    "iou_match": IOU_MATCH,
    "cluster_min_size": CLUSTER_MIN_SIZE, "pca_dimensions": PCA_DIMENSIONS,
}, open(PIPELINE_CONFIG, "w"), sort_keys=False)
print(f"frozen pipeline configuration -> {PIPELINE_CONFIG}")

# %% [markdown]
# # PART 4 — open-set behaviour: rejection + clustering
# The unseen_eval pool (5 held-out classes + the zero-training-crop class) through the
# classifier: correct behaviour is probability < tau -> "unknown". Then the rejected
# crops are clustered with the classifier's own penultimate features so a human could
# label whole groups at once - the mechanism for absorbing new symbol types.

# %%
unseen_records = []
for class_dir in sorted((CROPS / "context" / "unseen_eval").iterdir()):
    files = sorted(class_dir.glob("*.png"))
    for f, r in zip(files, classifier.predict(files, verbose=False)):
        unseen_records.append({"file": f, "true": int(class_dir.name.split("_")[0]),
                               "top1": class_id_of_head[int(r.probs.top1)],
                               "probability": float(r.probs.top1conf)})
unseen_df = pd.DataFrame(unseen_records)
unseen_df["rejected"] = unseen_df["probability"] < tau
# persisted so 12d can quote validation-era numbers without rerunning this script
unseen_df.assign(file=[f.name for f in unseen_df["file"]]).to_csv(
    PART4 / "unseen_predictions.csv", index=False)
unknown_recall = unseen_df["rejected"].mean()
false_unknown = (correct_probabilities < tau).mean()
print(f"unknown-recall on unseen_eval: {unknown_recall:.3f} "
      f"({unseen_df['rejected'].sum()}/{len(unseen_df)} rejected)")
print(f"false-unknown on correct seen validation: {false_unknown:.3f} "
      f"(by construction ~= 1 - ACCEPT = {1-ACCEPT:.2f})")
danger = unseen_df[~unseen_df["rejected"]]
print(f"unseen crops NAMED as a seen class (the dangerous error): {len(danger)}")
if len(danger):
    print(danger.assign(file=[f.name for f in danger["file"]])
          [["file", "true", "top1", "probability"]].to_string(index=False))

# V2 rejection on the same unseen crops - the number that decided the architecture.
# tau_v2 calibrated by the identical seen-only rule (accept ACCEPT of correct crops).
unseen_files_v2, _, unseen_vectors_v2 = dino_embeddings["unseen_eval"]
assert list(unseen_df["file"]) == unseen_files_v2, "crop order mismatch V1 vs V2"
tau_v2 = float(np.quantile(
    validation_df.loc[validation_df["correct_v2"], "similarity_v2"], 1 - ACCEPT))
unseen_similarity_v2 = (unseen_vectors_v2 @ prototypes.T).max(axis=1)
unknown_recall_v2 = float((unseen_similarity_v2 < tau_v2).mean())
print(f"\nopen-set comparison on the same {len(unseen_df)} unseen crops:")
print(f"  V1 softmax + tau {tau:.4f}       : unknown-recall {unknown_recall:.3f}")
print(f"  V2 cosine  + tau_v2 {tau_v2:.4f} : unknown-recall {unknown_recall_v2:.3f}")
print("  -> V1 is deployed; V2's generic features keep unseen CAD glyphs too close "
      "to the seen prototypes")

# the probability landscape - the single most important open-set figure
fig, ax = plt.subplots(figsize=(9, 4.5))
bins = np.linspace(0.2, 1.0, 60)
ax.hist(correct_probabilities, bins=bins, alpha=.6,
        label=f"seen validation, correct (n={len(correct_probabilities)})")
ax.hist(unseen_df["probability"], bins=bins, alpha=.85, color="black",
        label=f"unseen_eval crops (n={len(unseen_df)})")
ax.axvline(tau, color="purple", linestyle="--", label=f"tau = {tau:.3f}")
ax.set_xlabel("classifier top-1 probability"); ax.set_yscale("log")
ax.set_title("probability landscape: seen-correct vs unseen, and where tau cuts")
ax.legend(); plt.tight_layout()
fig.savefig(PART4 / "probability_landscape.png", dpi=110); plt.show()

# %%
# cluster the rejected unseen crops; true classes are known here, so purity is measurable
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN

rejected = unseen_df[unseen_df["rejected"]].reset_index(drop=True)
files = list(rejected["file"])
embeddings = classifier_penultimate_features(classifier, files)
reduced = PCA(n_components=min(PCA_DIMENSIONS, len(files) - 1),
              random_state=SEED).fit_transform(embeddings)
cluster_labels = HDBSCAN(min_cluster_size=CLUSTER_MIN_SIZE).fit_predict(reduced)

contingency = pd.crosstab(pd.Series(cluster_labels, name="cluster"),
                          pd.Series([names[t][:24] for t in rejected["true"]], name="true class"))
contingency.to_csv(PART4 / "cluster_contingency.csv")
clustered = cluster_labels != -1
purity = (contingency.loc[[c for c in contingency.index if c != -1]].max(axis=1).sum()
          / clustered.sum()) if clustered.any() else float("nan")
print(f"{len(set(cluster_labels)) - (-1 in cluster_labels)} clusters "
      f"+ {(cluster_labels == -1).sum()} noise; purity of clustered crops = {purity:.3f}")
print(contingency.to_string())

# the same table as a report-ready annotated heatmap (the console print is hard to
# paste into a document) - rows = clusters, columns = true classes, counts inside
fig, ax = plt.subplots(figsize=(1.15 * len(contingency.columns) + 3,
                                0.5 * len(contingency.index) + 2.5))
ax.imshow(contingency.values, cmap="Blues",
          vmax=max(1, contingency.values.max()))
for r in range(len(contingency.index)):
    for c in range(len(contingency.columns)):
        v = contingency.values[r, c]
        if v:
            ax.text(c, r, v, ha="center", va="center", fontsize=9,
                    color="white" if v > contingency.values.max() * .5 else "black")
ax.set_xticks(range(len(contingency.columns)), contingency.columns,
              rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(contingency.index)),
              ["NOISE" if i == -1 else f"cluster {i}" for i in contingency.index],
              fontsize=9)
ax.set_xlabel("true class (hidden from the clusterer)")
ax.set_title(f"rejected unseen crops: HDBSCAN cluster vs true class "
             f"(purity of clustered crops {purity:.3f})", fontsize=10)
plt.tight_layout()
fig.savefig(PART4 / "cluster_contingency_heatmap.png", dpi=110, bbox_inches="tight")
plt.show()

cluster_montage(files, cluster_labels, [names[t] for t in rejected["true"]],
                "rejected unseen crops, grouped (per-panel label = true class)",
                PART4 / "cluster_montage.png", SEED)

# %%
# 2D view of the clustering space: the first two PCA components of the classifier's
# penultimate features. These are the SAME axes HDBSCAN works in (it uses all 20
# components; these two carry the most variance, so clusters can only look CLOSER
# here than they really are, never more separated). Left panel: what HDBSCAN found
# (gray x = noise). Right panel: the hidden true classes. If the two panels show the
# same groups, the label-a-group workflow is justified.
fig, projection_axes = plt.subplots(1, 2, figsize=(15, 6.5))
true_names = [names[t] for t in rejected["true"]]
for ax, labels, title in [
        (projection_axes[0], list(cluster_labels),
         "colored by HDBSCAN cluster (x = noise)"),
        (projection_axes[1], true_names,
         "colored by TRUE class (hidden from the clusterer)")]:
    for value in sorted(set(labels), key=str):
        mask = np.array([l == value for l in labels])
        if value == -1:
            ax.scatter(reduced[mask, 0], reduced[mask, 1], marker="x", c="gray",
                       s=50, label="noise")
        else:
            ax.scatter(reduced[mask, 0], reduced[mask, 1], s=35, alpha=.8,
                       label=str(value)[:26])
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
fig.suptitle("rejected unseen crops in the clustering feature space "
             "(first 2 of the 20 PCA components)", fontsize=12)
plt.tight_layout()
fig.savefig(PART4 / "cluster_2d_projection.png", dpi=110)
plt.show()

print("\nclassifier + clustering development complete - the frozen values are in "
      f"{PIPELINE_CONFIG}; the one sanctioned test look is 12d")
