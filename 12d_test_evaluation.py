# %% [markdown]
# # 12d — TEST EVALUATION: the frozen pipeline on the untouched test split
#
# Last modified: 260824
#
# Last script of the decoupled reproduction series (12a data -> 12b detector ->
# 12c classifier + clustering -> 12d test). Content = part 5 of the monolithic 10b,
# unchanged. Every frozen value (tau, thresholds, crop rule, weight paths) is READ
# from models/pipeline_config.yaml - written by 12c - so this script cannot hold a
# diverging copy of the pipeline it claims to test.
#
#   5a0  what is actually in the test split (class distribution)
#   5a   stage 1: detector recall/precision, threshold sweep, corrected re-scoring
#        (dedup + loose IoU), QC overlay, missed / false-positive galleries
#   5b   stage 2: per-box outcomes, per-class table, seen-class confusion matrix,
#        probability landscape, over-rejection + unseen galleries
#   5c   stage 3: clustering of everything the pipeline called unknown
#   5d   per-drawing overlays (the output as a user would see it)
#   5e   summary.md - the numbers the report quotes
#
# Inputs : models/pipeline_config.yaml            (from 12c - the frozen values)
#          models/detector_singleclass_yolo26m.pt (from 12b)
#          models/classifier_crops_yolo26n.pt     (from 12c)
#          crops/context/train/                   (from 12a - training-crop counts only)
#          report/figures/part3+4 CSVs            (from 12c - validation-era numbers
#                                                  quoted in the summary)
#          Firefighting Device Detection.openset/test
# Outputs: report/figures/part5_test/             (all figures, CSVs, summary.md)
#
# PROTOCOL: the test split is sanctioned-once (first look 260824,
# results/260824_08b_test_evaluation/); this script only regenerates its report
# figures. Nothing may ever be tuned from what prints below.

# %% [markdown]
# ## 0. Configuration — read the frozen pipeline, define nothing that could diverge

# %%
import collections
import pathlib
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch
from ultralytics import YOLO
from helper import (load_split, context_crop, box_iou, run_detector_cached,
                    match_at_threshold, detection_metrics_curve, show_crop_gallery,
                    classifier_penultimate_features, cluster_montage)

BASE = pathlib.Path(__file__).resolve().parent

SPLIT_41CLASS   = BASE / "Firefighting Device Detection.openset"
CROPS           = BASE / "crops"
MODELS          = BASE / "models"
PIPELINE_CONFIG = MODELS / "pipeline_config.yaml"
PART3 = BASE / "report" / "figures" / "part3_classifier"
PART4 = BASE / "report" / "figures" / "part4_clustering"
PART5 = BASE / "report" / "figures" / "part5_test"
PART5.mkdir(parents=True, exist_ok=True)

if not PIPELINE_CONFIG.exists():
    raise FileNotFoundError(f"{PIPELINE_CONFIG} missing - run 12c first (it calibrates "
                            "tau and writes the frozen configuration)")
config = yaml.safe_load(open(PIPELINE_CONFIG))
print(yaml.safe_dump(config, sort_keys=False))

DETECTOR_WEIGHTS   = BASE / config["detector_weights"]
CLASSIFIER_WEIGHTS = BASE / config["classifier_weights"]
DETECTOR_CONF      = config["detector_confidence"]
CROP_GROW          = config["crop_grow"]
CROP_MIN_PAD       = config["crop_min_pad"]
ACCEPT             = config["accept_rate"]
tau                = config["tau"]
UNSEEN_CLASS_IDS   = config["unseen_class_ids"]
IOU_MATCH          = config["iou_match"]
CLUSTER_MIN_SIZE   = config["cluster_min_size"]
PCA_DIMENSIONS     = config["pca_dimensions"]

# evaluation-only constants (not part of the frozen pipeline, so not in the yaml)
SWEEP_MIN_CONF = 0.05   # detector runs once this low -> sweep curves for free
UNKNOWN        = -1     # label id for "rejected as unknown"
SEED           = 0

assert torch.cuda.is_available()
if not DETECTOR_WEIGHTS.exists():
    raise FileNotFoundError(f"{DETECTOR_WEIGHTS} missing - run 12b first")
if not CLASSIFIER_WEIGHTS.exists():
    raise FileNotFoundError(f"{CLASSIFIER_WEIGHTS} missing - run 12c first")
if not (CROPS / "context" / "train").exists():
    raise FileNotFoundError(f"{CROPS}/context missing - run 12a first "
                            "(training-crop counts contextualize the per-class results)")

names = yaml.safe_load(open(SPLIT_41CLASS / "data.yaml"))["names"]
detector = YOLO(str(DETECTOR_WEIGHTS))
classifier = YOLO(str(CLASSIFIER_WEIGHTS))
class_id_of_head = {i: int(n.split("_")[0]) for i, n in classifier.names.items()}
print(f"{len(names)} classes; unseen held-out ids: "
      f"{[(c, names[c]) for c in UNSEEN_CLASS_IDS]}")
print(f"frozen operating point: detector conf {DETECTOR_CONF}, tau {tau:.4f}")

# %% [markdown]
# # PART 5 — the untouched test split, staged
# The frozen pipeline (detector conf 0.25 -> context crop -> classifier -> tau) on the
# 18 test drawings. Evaluated stage by stage so each component's errors are visible
# where they happen. PROTOCOL: nothing may be tuned from what prints below.

# %%
test_images, test_ground_truth = load_split(SPLIT_41CLASS / "test")
n_test_gt = sum(len(g) for g in test_ground_truth.values())
test_detections = run_detector_cached(detector, test_images, SWEEP_MIN_CONF)
deployment = [d for d in test_detections if d["detector_conf"] >= DETECTOR_CONF]
for image_path in test_images:                       # classify once, batched per image
    image = Image.open(image_path).convert("RGB")
    rows = [d for d in deployment if d["image_path"] == image_path]
    if rows:
        for d, r in zip(rows, classifier.predict(
                [context_crop(image, d["box"], CROP_GROW, CROP_MIN_PAD) for d in rows],
                verbose=False)):
            d["probability"] = float(r.probs.top1conf)
            d["top1_class"] = class_id_of_head[int(r.probs.top1)]
            d["label"] = d["top1_class"] if d["probability"] >= tau else UNKNOWN
print(f"test: {len(test_images)} drawings, {n_test_gt} ground-truth boxes, "
      f"{len(deployment)} deployment detections")

# %% [markdown]
# ## 5a0. What is actually in the test split
# Class distribution of the 424 ground-truth boxes, with each class's training-crop
# count alongside — the context needed to read the per-class results later (the
# over-rejections concentrate exactly in the classes with few training crops).

# %%
train_crop_count = {int(p.name.split("_")[0]): len(list(p.glob("*.png")))
                    for p in (CROPS / "context" / "train").iterdir()}
test_class_counts = collections.Counter(cid for gts in test_ground_truth.values()
                                        for (cid, *_) in gts)
test_distribution = (pd.DataFrame(
    [{"class_id": c, "class_name": names[c], "boxes": n,
      "unseen": c in UNSEEN_CLASS_IDS, "training_crops": train_crop_count.get(c, 0)}
     for c, n in test_class_counts.items()])
    .sort_values("boxes").reset_index(drop=True))
n_unseen_boxes = test_distribution.loc[test_distribution["unseen"], "boxes"].sum()
top = test_distribution.iloc[-1]
print(f"test split: {n_test_gt} boxes, {len(test_distribution)} of {len(names)} "
      f"classes present ({len(test_distribution[test_distribution['unseen']])} unseen "
      f"classes, {n_unseen_boxes} boxes)")
print(f"largest class: {top['class_name']} = {top['boxes']} boxes "
      f"({top['boxes']/n_test_gt:.0%} of the split)")
print(f"classes with < 5 test boxes: "
      f"{(test_distribution['boxes'] < 5).sum()} (per-class rates on these are noise)")
test_distribution.to_csv(PART5 / "test_class_distribution.csv", index=False)

fig, ax = plt.subplots(figsize=(9, 0.34 * len(test_distribution) + 1.5))
bar_colors = ["black" if u else "tab:blue" for u in test_distribution["unseen"]]
ax.barh(range(len(test_distribution)), test_distribution["boxes"], color=bar_colors)
ax.set_yticks(range(len(test_distribution)),
              [f'{r.class_id:02d} {r.class_name[:36]}'
               for r in test_distribution.itertuples()], fontsize=7)
for k, r in enumerate(test_distribution.itertuples()):
    ax.text(r.boxes + 1, k, f'{r.boxes}  ({r.training_crops} train crops)',
            va="center", fontsize=7)
ax.set_xlim(0, test_distribution["boxes"].max() * 1.28)
ax.set_xlabel("ground-truth boxes in the test split")
ax.set_title(f"test split: {n_test_gt} boxes over {len(test_distribution)} classes "
             f"(black bars = unseen classes; per-bar note = training crops)", fontsize=10)
plt.tight_layout()
fig.savefig(PART5 / "test_class_distribution.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 5a. Stage 1 on test — the detector

# %%
test_matches, test_det_flags = match_at_threshold(test_images, test_ground_truth,
                                                  test_detections, DETECTOR_CONF, IOU_MATCH)
n_matched = sum(len(v) for v in test_matches.values())
n_false_positive = sum(1 for _, i in test_det_flags if i is None)
print(f"detection recall    = {n_matched}/{n_test_gt} = {n_matched/n_test_gt:.3f}")
print(f"detection precision = {n_matched}/{len(deployment)} = {n_matched/len(deployment):.3f} "
      f"({n_false_positive} false positives)")
detection_metrics_curve(test_images, test_ground_truth, test_detections, PART5, "test",
                        SWEEP_MIN_CONF, DETECTOR_CONF, IOU_MATCH)

# %%
# re-scoring, mirroring the part-2 audit in 12b. PROTOCOL NOTE: same frozen detections
# at the same operating point - only the SCORING changes, nothing is tuned from test.
#   dedup: drop any detection overlapping a higher-confidence detection at
#          IoU > DEDUP_IOU (the 2f rule; duplicates are extra boxes on real symbols)
#   loose matching: IoU >= LOOSE_IOU alongside the strict 0.5 - the part-2 audit
#          showed sub-0.5 "misses" on wire classes are annotation-extent artifacts
DEDUP_IOU, LOOSE_IOU = 0.5, 0.1
test_deduped = []
for image_path in test_images:
    kept = []
    for d in sorted([d for d in deployment if d["image_path"] == image_path],
                    key=lambda d: -d["detector_conf"]):
        if all(box_iou(d["box"], k["box"]) < DEDUP_IOU for k in kept):
            kept.append(d)
    test_deduped += kept
print(f"dedup (IoU > {DEDUP_IOU} vs a higher-confidence box): "
      f"{len(deployment)} -> {len(test_deduped)} detections "
      f"({len(deployment) - len(test_deduped)} duplicates removed)")
for iou_rule, label in [(IOU_MATCH, "strict"), (LOOSE_IOU, "loose ")]:
    matches_r, flags_r = match_at_threshold(test_images, test_ground_truth,
                                            test_deduped, DETECTOR_CONF, iou_rule)
    TP_r = sum(len(v) for v in matches_r.values())
    FN_r = n_test_gt - TP_r
    FP_r = len(flags_r) - TP_r
    print(f"{label} IoU >= {iou_rule}: TP = {TP_r}  FN = {FN_r}  FP = {FP_r}   "
          f"recall = {TP_r}/{n_test_gt} = {TP_r/n_test_gt:.3f}   "
          f"precision = {TP_r}/{len(flags_r)} = {TP_r/len(flags_r):.3f}")

# %%
# detection confusion matrix under the corrected scoring (dedup + loose IoU) - the
# 12b 2g format on the test split. Same frozen detections, only the scoring changes.
matches_cm, flags_cm = match_at_threshold(test_images, test_ground_truth,
                                          test_deduped, DETECTOR_CONF, LOOSE_IOU)
TP_cm = sum(len(v) for v in matches_cm.values())
FN_cm = n_test_gt - TP_cm
FP_cm = len(flags_cm) - TP_cm
fig, ax = plt.subplots(figsize=(5.5, 4.5))
cells = np.array([[TP_cm, FN_cm], [FP_cm, 0]], float)
ax.imshow(cells, cmap="Blues", vmax=cells.max())
cell_labels = [[f"TP\n{TP_cm}", f"FN (missed)\n{FN_cm}"],
               [f"FP\n{FP_cm}", "n/a"]]
for r in range(2):
    for col in range(2):
        ax.text(col, r, cell_labels[r][col], ha="center", va="center", fontsize=13,
                color="white" if cells[r, col] > cells.max() * .5 else "black")
ax.set_xticks([0, 1], ["symbol", "no box"])
ax.set_yticks([0, 1], ["symbol", "background"])
ax.set_xlabel("detector prediction")
ax.set_ylabel("ground truth")
ax.set_title(f"test: detection confusion, dedup + loose IoU >= {LOOSE_IOU}\n"
             f"recall {TP_cm/n_test_gt:.3f}, precision {TP_cm/len(flags_cm):.3f}",
             fontsize=10)
plt.tight_layout()
fig.savefig(PART5 / "test_detection_confusion_dedup_loose.png", dpi=110)
plt.show()

# %%
# the REMAINING false positives under exactly that scoring - after dedup and loose
# matching these are the only detector errors left on test (FN = 0), so this gallery
# IS the complete stage-1 failure list under corrected scoring. Stage-1 only by
# design (detector confidence in the title, no classifier verdict) so it stays
# comparable with 12b's remaining_false_positives_dedup_loose_* galleries.
remaining_fp_rows = [{"image_path": d["image_path"], "box": d["box"],
                      "title": f'detector confidence {d["detector_conf"]:.2f}'
                               f'\n[{d["image_path"].stem.split(".rf")[0]}]'}
                     for d, i in flags_cm if i is None]
show_crop_gallery(remaining_fp_rows,
                  f"test: all {len(remaining_fp_rows)} FALSE POSITIVES after dedup + "
                  f"loose IoU >= {LOOSE_IOU} (the only stage-1 errors that survive "
                  f"every correction)",
                  box_color="orange", ncol=5,
                  out_path=PART5 / "test_remaining_false_positives_dedup_loose.png")

# %%
# QC overlay on one full test sheet, CORRECTED scoring (deduped detections, loose
# IoU matching) - the 12b 2c format: left = every ground-truth box (green = found,
# red = missed), right = every deduped detection (green = matched, orange = FP).
# TEST_EXAMPLE_STEM = None picks the sheet with the most remaining errors;
# set a (partial) filename stem to hand-pick.
TEST_EXAMPLE_STEM = None

matches_loose, flags_loose = match_at_threshold(test_images, test_ground_truth,
                                                test_deduped, DETECTOR_CONF, LOOSE_IOU)
test_error_count = {}
for image_path in test_images:
    n_fn = len(test_ground_truth[image_path]) - len(matches_loose[image_path])
    n_fp = sum(1 for d, i in flags_loose if i is None and d["image_path"] == image_path)
    test_error_count[image_path] = (n_fn, n_fp)
if TEST_EXAMPLE_STEM is None:
    test_example = max(test_images, key=lambda p: (sum(test_error_count[p]), p.name))
else:
    test_example = next(p for p in test_images if TEST_EXAMPLE_STEM in p.stem)
n_fn, n_fp = test_error_count[test_example]
n_gt_here = len(test_ground_truth[test_example])
n_det_here = sum(1 for d, _ in flags_loose if d["image_path"] == test_example)
print(f"example sheet: {test_example.stem.split('.rf')[0]}  "
      f"({n_gt_here} ground-truth boxes, {n_fn} missed, {n_fp} false positives "
      f"after dedup + loose matching)")

example_image = Image.open(test_example).convert("RGB")
fig, qc_axes = plt.subplots(1, 2, figsize=(20, 10 * example_image.height / example_image.width))
for ax in qc_axes:
    ax.imshow(example_image)
    ax.axis("off")
for i, (cid, x1, y1, x2, y2) in enumerate(test_ground_truth[test_example]):
    color = "lime" if i in matches_loose[test_example] else "red"
    qc_axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           facecolor=color, edgecolor=color,
                                           alpha=.45, linewidth=1.5))
qc_axes[0].set_title(f"GROUND TRUTH ({n_gt_here} boxes): "
                     f"{n_gt_here - n_fn} matched (green), {n_fn} missed (red)", fontsize=11)
for d, i in flags_loose:
    if d["image_path"] != test_example:
        continue
    x1, y1, x2, y2 = d["box"]
    color = "lime" if i is not None else "orange"
    qc_axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                           facecolor=color, edgecolor=color,
                                           alpha=.45, linewidth=1.5))
qc_axes[1].set_title(f"DETECTOR, deduped, IoU >= {LOOSE_IOU} ({n_det_here} boxes): "
                     f"{n_det_here - n_fp} matched (green), {n_fp} false positives (orange)",
                     fontsize=11)
fig.legend(handles=[patches.Patch(facecolor="lime", alpha=.45, label="matched"),
                    patches.Patch(facecolor="red", alpha=.45, label="missed (FN)"),
                    patches.Patch(facecolor="orange", alpha=.45, label="false positive (FP)")],
           loc="lower center", ncol=3, frameon=False)
fig.suptitle(f"test detector QC, corrected scoring: {test_example.stem.split('.rf')[0]}",
             fontsize=12)
plt.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(PART5 / "test_example_gt_vs_detections_corrected.png", dpi=110,
            bbox_inches="tight")
plt.show()

test_missed_rows = []
for image_path in test_images:
    for i, (cid, *g) in enumerate(test_ground_truth[image_path]):
        if i not in test_matches[image_path]:
            side = float(np.sqrt((g[2]-g[0]) * (g[3]-g[1])))
            test_missed_rows.append({"image_path": image_path, "box": g, "class": cid,
                                     "title": f"{names[cid][:26]}  {side:.0f}px"
                                              f"\n[{image_path.stem.split('.rf')[0]}]"})
show_crop_gallery(test_missed_rows, f"test stage 1: all {len(test_missed_rows)} MISSED symbols",
                  box_color="red", out_path=PART5 / "stage1_missed_gallery.png")

test_false_positive_rows = []
for d, i in test_det_flags:
    if i is None and d["detector_conf"] >= DETECTOR_CONF:
        said = ("unknown" if d["label"] == UNKNOWN
                else f'{names[d["label"]][:20]}@{d["probability"]:.2f}')
        test_false_positive_rows.append(
            {"image_path": d["image_path"], "box": d["box"],
             "title": f'detector confidence {d["detector_conf"]:.2f}\nclassifier said: {said}'
                      f'\n[{d["image_path"].stem.split(".rf")[0]}]'})
show_crop_gallery(test_false_positive_rows,
                  f"test stage 1: all {len(test_false_positive_rows)} detector FALSE POSITIVES",
                  box_color="orange", ncol=6,
                  out_path=PART5 / "stage1_false_positive_gallery.png")

# %% [markdown]
# ## 5b. Stage 2 on test — the classifier on matched boxes
# Outcome per matched ground-truth box. For UNSEEN classes correct = called_unknown;
# named_as_seen would be the dangerous silent error.

# %%
outcome_rows = []
for image_path in test_images:
    for i, (cid, *g) in enumerate(test_ground_truth[image_path]):
        if i not in test_matches[image_path]:
            continue
        d = test_matches[image_path][i]
        is_unseen = cid in UNSEEN_CLASS_IDS
        if is_unseen:
            outcome = "called_unknown" if d["label"] == UNKNOWN else "named_as_seen"
        else:
            outcome = ("correct" if d["label"] == cid else
                       "called_unknown" if d["label"] == UNKNOWN else "wrong_class")
        outcome_rows.append({"image_path": image_path, "box": g, "true_class": cid,
                             "unseen": is_unseen, "outcome": outcome,
                             "top1_class": d["top1_class"], "probability": d["probability"]})
outcomes = pd.DataFrame(outcome_rows)
outcomes.assign(image=[r["image_path"].stem.split(".rf")[0] for r in outcome_rows]).drop(
    columns=["image_path"]).to_csv(PART5 / "stage2_per_box_outcomes.csv", index=False)
seen_outcomes = outcomes[~outcomes["unseen"]]
unseen_outcomes = outcomes[outcomes["unseen"]]
print("SEEN classes (matched boxes):  ", seen_outcomes["outcome"].value_counts().to_dict())
print(f"  naming accuracy on matched seen boxes: "
      f"{(seen_outcomes['outcome'] == 'correct').mean():.3f}")
print("UNSEEN classes (matched boxes):", unseen_outcomes["outcome"].value_counts().to_dict())

per_class = (outcomes.groupby(["true_class", "unseen"])["outcome"].value_counts()
             .unstack(fill_value=0).reset_index())
per_class["class_name"] = per_class["true_class"].map(lambda c: names[c])
per_class["training_crops"] = per_class["true_class"].map(lambda c: train_crop_count.get(c, 0))
per_class.sort_values("training_crops").to_csv(PART5 / "stage2_per_class.csv", index=False)
print(per_class.sort_values("training_crops").to_string(index=False))

# %%
# test confusion matrix, SEEN classes only: true class vs the pipeline's final
# output for every seen-class ground-truth box (named class / UNK / missed).
# Unseen classes and detector false positives are excluded - they are reported in
# the text above. The design claim to check visually: every off-diagonal count
# sits in the UNK or missed columns - a named-vs-named cell anywhere would be the
# dangerous silent error.
box_outcomes = []
for image_path in test_images:
    for i, (cid, *g) in enumerate(test_ground_truth[image_path]):
        if cid in UNSEEN_CLASS_IDS:
            continue
        if i not in test_matches[image_path]:
            box_outcomes.append((cid, "missed"))
        else:
            d = test_matches[image_path][i]
            box_outcomes.append((cid, "UNK" if d["label"] == UNKNOWN else d["label"]))

row_ids = sorted({t for t, _ in box_outcomes})
col_ids = sorted({p for _, p in box_outcomes if p not in ("UNK", "missed")}) + ["UNK", "missed"]
test_confusion = np.zeros((len(row_ids), len(col_ids)), int)
for t, p in box_outcomes:
    test_confusion[row_ids.index(t), col_ids.index(p)] += 1
pd.DataFrame(test_confusion, index=[str(r) for r in row_ids],
             columns=[str(c) for c in col_ids]).to_csv(PART5 / "test_confusion_matrix.csv")

col_labels = [c if isinstance(c, str) else f"{c:02d}" for c in col_ids]
fig, ax = plt.subplots(figsize=(0.34 * len(col_ids) + 2.5, 0.34 * len(row_ids) + 2.5))
ax.imshow(test_confusion, cmap="Blues",
          vmax=max(1, np.percentile(test_confusion[test_confusion > 0], 90)))
for r in range(len(row_ids)):
    for c in range(len(col_ids)):
        if test_confusion[r, c]:
            ax.text(c, r, test_confusion[r, c], ha="center", va="center", fontsize=7,
                    color="white" if test_confusion[r, c] > test_confusion.max() * .5
                    else "black")
ax.set_xticks(range(len(col_ids)), col_labels, fontsize=7)
ax.set_yticks(range(len(row_ids)), [f"{r:02d}" for r in row_ids], fontsize=7)
ax.set_xlabel("pipeline output (class id / UNK / missed)")
ax.set_ylabel("true class id")
ax.set_title("test set: seen-class confusion (counts)\n"
             "off-diagonal mass only in UNK and missed = no silent naming errors",
             fontsize=10)
plt.tight_layout()
fig.savefig(PART5 / "test_confusion_matrix.png", dpi=110, bbox_inches="tight")
plt.show()

# %%
# the same seen-class confusion matrix under the CORRECTED detection scoring -
# dedup + loose IoU (the matching behind test_detection_confusion_dedup_loose.png,
# reused via matches_cm from 5a). Under that rule every test ground-truth box is
# matched by a detection, so the "missed" column vanishes: every seen-class box is
# either named or UNK, and the matrix shows pure stage-2 behaviour. The special
# columns are built from the outcomes actually present - if a box were somehow
# still unmatched, the missed column would reappear rather than be silently dropped.
box_outcomes_loose = []
for image_path in test_images:
    for i, (cid, *g) in enumerate(test_ground_truth[image_path]):
        if cid in UNSEEN_CLASS_IDS:
            continue
        if i not in matches_cm[image_path]:
            box_outcomes_loose.append((cid, "missed"))
        else:
            d = matches_cm[image_path][i]
            box_outcomes_loose.append((cid, "UNK" if d["label"] == UNKNOWN else d["label"]))

row_ids = sorted({t for t, _ in box_outcomes_loose})
special_cols = [c for c in ["UNK", "missed"]
                if any(p == c for _, p in box_outcomes_loose)]
col_ids = sorted({p for _, p in box_outcomes_loose
                  if p not in ("UNK", "missed")}) + special_cols
confusion_loose = np.zeros((len(row_ids), len(col_ids)), int)
for t, p in box_outcomes_loose:
    confusion_loose[row_ids.index(t), col_ids.index(p)] += 1
pd.DataFrame(confusion_loose, index=[str(r) for r in row_ids],
             columns=[str(c) for c in col_ids]).to_csv(
    PART5 / "test_confusion_matrix_dedup_loose.csv")

col_labels = [c if isinstance(c, str) else f"{c:02d}" for c in col_ids]
fig, ax = plt.subplots(figsize=(0.34 * len(col_ids) + 2.5, 0.34 * len(row_ids) + 2.5))
ax.imshow(confusion_loose, cmap="Blues",
          vmax=max(1, np.percentile(confusion_loose[confusion_loose > 0], 90)))
for r in range(len(row_ids)):
    for c in range(len(col_ids)):
        if confusion_loose[r, c]:
            ax.text(c, r, confusion_loose[r, c], ha="center", va="center", fontsize=7,
                    color="white" if confusion_loose[r, c] > confusion_loose.max() * .5
                    else "black")
ax.set_xticks(range(len(col_ids)), col_labels, fontsize=7)
ax.set_yticks(range(len(row_ids)), [f"{r:02d}" for r in row_ids], fontsize=7)
ax.set_xlabel("pipeline output (class id / UNK)")
ax.set_ylabel("true class id")
ax.set_title(f"test seen-class confusion, corrected detection scoring "
             f"(dedup + loose IoU >= {LOOSE_IOU})\n"
             f"every box matched -> no missed column; tau = {tau:.4f}", fontsize=10)
plt.tight_layout()
fig.savefig(PART5 / "test_confusion_matrix_dedup_loose.png", dpi=110,
            bbox_inches="tight")
plt.show()

# %%
# probability landscape on test vs the frozen tau
fig, ax = plt.subplots(figsize=(9, 4.5))
bins = np.linspace(0.3, 1.0, 60)
ax.hist(seen_outcomes.loc[seen_outcomes["outcome"] == "correct", "probability"], bins=bins,
        alpha=.6, label=f"seen, correctly named (n={(seen_outcomes['outcome']=='correct').sum()})")
ax.hist(seen_outcomes.loc[seen_outcomes["outcome"] == "called_unknown", "probability"],
        bins=bins, alpha=.9, color="red",
        label=f"seen, over-rejected (n={(seen_outcomes['outcome']=='called_unknown').sum()})")
ax.hist(unseen_outcomes["probability"], bins=bins, alpha=.9, color="black",
        label=f"unseen classes (n={len(unseen_outcomes)})")
ax.axvline(tau, color="purple", linestyle="--", label=f"tau = {tau:.3f}")
ax.set_xlabel("classifier top-1 probability"); ax.set_yscale("log")
ax.set_title("test stage 2: probability by outcome (log count)")
ax.legend(); plt.tight_layout()
fig.savefig(PART5 / "stage2_probability_histogram.png", dpi=110); plt.show()

# %%
# every over-rejection - and whether the top-1 guess was already right (tau's cost)
over_rows = []
for _, r in seen_outcomes[seen_outcomes["outcome"] == "called_unknown"].iterrows():
    top1_note = ("top-1 WAS correct" if r["top1_class"] == r["true_class"]
                 else f'top-1 was {names[r["top1_class"]][:18]}')
    over_rows.append({"image_path": r["image_path"], "box": r["box"],
                      "title": f'{names[r["true_class"]][:24]} '
                               f'({train_crop_count.get(r["true_class"], 0)} training crops)'
                               f'\n{top1_note} @ {r["probability"]:.3f} < tau'
                               f'\n[{r["image_path"].stem.split(".rf")[0]}]'})
show_crop_gallery(over_rows, f"test stage 2: all {len(over_rows)} OVER-REJECTIONS "
                  f"(seen class called unknown)", box_color="red",
                  out_path=PART5 / "stage2_over_rejection_gallery.png")
n_top1_right = sum("WAS correct" in r["title"] for r in over_rows)
print(f"of {len(over_rows)} over-rejections, the top-1 guess was already correct in "
      f"{n_top1_right} - lowering tau (raising ACCEPT) recovers exactly those")

# every unseen-class box - correct behaviour = called_unknown
unseen_gallery_rows = [{"image_path": r["image_path"], "box": r["box"],
                        "title": f'UNSEEN {names[r["true_class"]][:24]}'
                                 f'\nwould have said {names[r["top1_class"]][:18]} '
                                 f'@ {r["probability"]:.3f}\n-> {r["outcome"]}'}
                       for _, r in unseen_outcomes.iterrows()]
show_crop_gallery(unseen_gallery_rows, f"test stage 2: all {len(unseen_gallery_rows)} "
                  f"UNSEEN-class boxes (correct behaviour = called_unknown)",
                  box_color="black", out_path=PART5 / "stage2_unseen_gallery.png")

# %% [markdown]
# ## 5c. Stage 3 on test — clustering everything the pipeline called unknown
# Origins are known (over-rejected seen / unseen class / false positive), so the
# contingency table shows whether the groups a human would label are coherent.

# %%
from sklearn.decomposition import PCA
from sklearn.cluster import HDBSCAN

unknown_records_test = []
for d in deployment:
    if d.get("label") == UNKNOWN:
        matched_here = next((r for r in outcome_rows
                             if r["image_path"] == d["image_path"]
                             and box_iou(r["box"], d["box"]) >= IOU_MATCH), None)
        origin = ("false_positive" if matched_here is None else
                  f'unseen: {names[matched_here["true_class"]][:20]}' if matched_here["unseen"]
                  else f'seen: {names[matched_here["true_class"]][:20]}')
        unknown_records_test.append({**d, "origin": origin})
print(f"{len(unknown_records_test)} unknown crops on test; origins:")
print(pd.Series([u["origin"] for u in unknown_records_test]).value_counts().to_string())

unknown_crop_dir = PART5 / "stage3_unknown_crops"
unknown_crop_dir.mkdir(exist_ok=True)
for stale in unknown_crop_dir.glob("*.png"):
    stale.unlink()                                   # rerun-safe
unknown_files = []
for k, u in enumerate(unknown_records_test):
    image = Image.open(u["image_path"]).convert("RGB")
    f = unknown_crop_dir / f"{k:03d}_{u['image_path'].stem.split('.rf')[0]}.png"
    context_crop(image, u["box"], CROP_GROW, CROP_MIN_PAD).save(f)
    unknown_files.append(f)

test_embeddings = classifier_penultimate_features(classifier, unknown_files)
test_reduced = PCA(n_components=min(PCA_DIMENSIONS, len(unknown_files) - 1),
                   random_state=SEED).fit_transform(test_embeddings)
test_cluster_labels = HDBSCAN(min_cluster_size=CLUSTER_MIN_SIZE).fit_predict(test_reduced)
test_origins = [u["origin"] for u in unknown_records_test]
test_contingency = pd.crosstab(pd.Series(test_cluster_labels, name="cluster"),
                               pd.Series(test_origins, name="origin"))
test_contingency.to_csv(PART5 / "stage3_cluster_contingency.csv")
print(f"\n{len(set(test_cluster_labels)) - (-1 in test_cluster_labels)} clusters "
      f"+ {(test_cluster_labels == -1).sum()} noise")
print(test_contingency.to_string())

# the same table as a report-ready annotated heatmap (the console print is hard to
# paste into a document) - rows = clusters, columns = crop origins, counts inside
fig, ax = plt.subplots(figsize=(1.15 * len(test_contingency.columns) + 3,
                                0.5 * len(test_contingency.index) + 2.5))
ax.imshow(test_contingency.values, cmap="Blues",
          vmax=max(1, test_contingency.values.max()))
for r in range(len(test_contingency.index)):
    for c in range(len(test_contingency.columns)):
        v = test_contingency.values[r, c]
        if v:
            ax.text(c, r, v, ha="center", va="center", fontsize=9,
                    color="white" if v > test_contingency.values.max() * .5 else "black")
ax.set_xticks(range(len(test_contingency.columns)), test_contingency.columns,
              rotation=30, ha="right", fontsize=8)
ax.set_yticks(range(len(test_contingency.index)),
              ["NOISE" if i == -1 else f"cluster {i}" for i in test_contingency.index],
              fontsize=9)
ax.set_xlabel("true origin of the unknown crop")
ax.set_title("test stage 3: HDBSCAN cluster vs true origin of the unknown crops",
             fontsize=10)
plt.tight_layout()
fig.savefig(PART5 / "stage3_cluster_contingency_heatmap.png", dpi=110,
            bbox_inches="tight")
plt.show()

cluster_montage(unknown_files, test_cluster_labels,
                [o.split(":")[-1].strip() for o in test_origins],
                "test stage 3: unknown crops grouped (per-panel label = true origin)",
                PART5 / "stage3_cluster_montage.png", SEED)

# %%
# 2D view of the test clustering space: the first two PCA components of the
# classifier's penultimate features for the unknown crops - the same axes HDBSCAN
# works in (it uses all the components; these two carry the most variance, so
# clusters can only look CLOSER here than they really are, never more separated).
# Left panel: what HDBSCAN found (gray x = noise). Right panel: the true origin of
# each unknown crop. If a cluster is origin-pure, labeling it wholesale is safe.
fig, projection_axes = plt.subplots(1, 2, figsize=(15, 6.5))
for ax, labels, title in [
        (projection_axes[0], list(test_cluster_labels),
         "colored by HDBSCAN cluster (x = noise)"),
        (projection_axes[1], test_origins,
         "colored by TRUE origin (hidden from the clusterer)")]:
    for value in sorted(set(labels), key=str):
        mask = np.array([l == value for l in labels])
        if value == -1:
            ax.scatter(test_reduced[mask, 0], test_reduced[mask, 1], marker="x",
                       c="gray", s=50, label="noise")
        else:
            ax.scatter(test_reduced[mask, 0], test_reduced[mask, 1], s=35, alpha=.8,
                       label=str(value)[:26])
    ax.set_xlabel("PCA component 1")
    ax.set_ylabel("PCA component 2")
    ax.set_title(title, fontsize=10)
    ax.legend(fontsize=8)
fig.suptitle("test stage 3: unknown crops in the clustering feature space "
             "(first 2 PCA components)", fontsize=12)
plt.tight_layout()
fig.savefig(PART5 / "stage3_cluster_2d_projection.png", dpi=110)
plt.show()

# %% [markdown]
# ## 5d. Per-drawing overlays — the pipeline output as a user would see it
# Green = named (class id @ probability), red = unknown, dashed red = missed ground
# truth. All 18 drawings saved to part5_test/overlays/; the first two shown inline.

# %%
overlay_dir = PART5 / "overlays"
overlay_dir.mkdir(exist_ok=True)
for k, image_path in enumerate(test_images):
    image = Image.open(image_path).convert("RGB")
    fig, ax = plt.subplots(figsize=(14, 14 * image.height / image.width))
    ax.imshow(image)
    for d in [d for d in deployment if d["image_path"] == image_path]:
        x1, y1, x2, y2 = d["box"]
        color = "red" if d["label"] == UNKNOWN else "lime"
        text = "UNK" if d["label"] == UNKNOWN else f'{d["label"]}@{d["probability"]:.2f}'
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                       edgecolor=color, linewidth=1.4))
        ax.text(x1, y1 - 2, text, fontsize=6, color="black",
                bbox=dict(facecolor=color, edgecolor="none", pad=0.4, alpha=.8))
    for i, (cid, *g) in enumerate(test_ground_truth[image_path]):
        if i not in test_matches[image_path]:
            ax.add_patch(patches.Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1], fill=False,
                                           edgecolor="red", linestyle="--", linewidth=2.0))
    n_here = sum(d["image_path"] == image_path for d in deployment)
    n_missed_here = len(test_ground_truth[image_path]) - len(test_matches[image_path])
    ax.set_title(f'{image_path.stem.split(".rf")[0]}: {n_here} detections, '
                 f'{n_missed_here} missed (dashed)', fontsize=10)
    ax.axis("off")
    plt.tight_layout()
    fig.savefig(overlay_dir / f'{image_path.stem.split(".rf")[0]}.png',
                dpi=110, bbox_inches="tight")
    if k < 2:
        plt.show()
    else:
        plt.close(fig)
print(f"all {len(test_images)} overlays -> {overlay_dir}")

# %% [markdown]
# ## 5e. Summary — the numbers the report quotes
# The validation-era numbers (classifier seen accuracy, unknown-recall, cluster
# purity) are read back from the CSVs 12c saved - recomputing them here would mean
# rerunning the classifier, and quoting them from memory would be a hidden copy.

# %%
validation_csv = PART3 / "validation_predictions.csv"
unseen_csv = PART4 / "unseen_predictions.csv"
contingency_csv = PART4 / "cluster_contingency.csv"
for f in [validation_csv, unseen_csv, contingency_csv]:
    if not f.exists():
        raise FileNotFoundError(f"{f} missing - run 12c first (it saves the "
                                "validation-era numbers this summary quotes)")
validation_seen_accuracy = pd.read_csv(validation_csv)["correct"].mean()
unknown_recall = pd.read_csv(unseen_csv)["rejected"].mean()
contingency_12c = pd.read_csv(contingency_csv, index_col=0)
clustered_rows = contingency_12c.loc[[c for c in contingency_12c.index if c != -1]]
purity = clustered_rows.max(axis=1).sum() / clustered_rows.values.sum()

n_seen_gt = sum(1 for gts in test_ground_truth.values()
                for (cid, *_) in gts if cid not in UNSEEN_CLASS_IDS)
n_correct = (seen_outcomes["outcome"] == "correct").sum()
summary = f"""# End-to-end pipeline — final numbers (script 12d, run {pd.Timestamp.now():%y%m%d})

## Frozen pipeline (models/pipeline_config.yaml, written by 12c)
detector  {DETECTOR_WEIGHTS.name}  (YOLO26m, single class, trained/evaluated in 12b)
          at confidence {DETECTOR_CONF}
crop      context rule: grow {CROP_GROW} per side, minimum {CROP_MIN_PAD} px pad
classifier {CLASSIFIER_WEIGHTS.name}  (yolo26n-cls, {len(class_id_of_head)} seen classes,
          trained/evaluated in 12c)
rejection tau = {tau:.4f}  (calibrated: keeps {ACCEPT:.1%} of correct seen-validation crops)
clustering classifier penultimate features -> PCA {PCA_DIMENSIONS} -> HDBSCAN (min size {CLUSTER_MIN_SIZE})

## Validation (model selection happened here; numbers read from 12c's CSVs)
classifier seen accuracy {validation_seen_accuracy:.4f}; unknown-recall {unknown_recall:.3f};
cluster purity {purity:.3f}

## Test (untouched, {len(test_images)} drawings, {n_test_gt} boxes)
stage 1  recall {n_matched}/{n_test_gt} = {n_matched/n_test_gt:.3f}, precision {n_matched/len(deployment):.3f}, {n_false_positive} false positives
stage 2  seen: {seen_outcomes['outcome'].value_counts().to_dict()}
         end-to-end correct = {n_correct}/{n_seen_gt} seen ground-truth boxes = {n_correct/n_seen_gt:.3f}
         unseen: {unseen_outcomes['outcome'].value_counts().to_dict()}
stage 3  {len(unknown_records_test)} unknowns -> {len(set(test_cluster_labels)) - (-1 in test_cluster_labels)} clusters + {(test_cluster_labels == -1).sum()} noise (contingency in stage3_cluster_contingency.csv)

All figures: report/figures/part1_dataset ... part5_test/
"""
(PART5 / "summary.md").write_text(summary)
print(summary)

# %%
