# %% [markdown]
# # 12b — DETECTOR: train + evaluate the class-agnostic stage-1 detector
#
# Last modified: 260824
#
# Second script of the decoupled reproduction series (12a data -> 12b detector ->
# 12c classifier + clustering -> 12d test). Content = part 2 of the monolithic 10b,
# unchanged; only the wiring is decoupled so the detector can be inspected without
# touching the classifier or the test split.
#
#   2a  training (guarded: skips while models/detector_singleclass_yolo26m.pt exists)
#       + training curves
#   2b  validation recall/precision on valid + val_unseen, threshold sweep,
#       size analysis, missed / false-positive galleries
#   2c  QC overlay: ground truth vs detector output on one full validation sheet
#   2d  FP/FN audit: how many "errors" are loose boxes / duplicates vs real errors
#   2e  every failure case saved one-by-one, two panels each
#   2f  detection confusion matrix after duplicate removal
#   2g  per-split confusion (valid / val_unseen) after dedup + loose IoU matching
#
# Inputs : Firefighting Device Detection.openset/         (41-class split, evaluation)
#          Firefighting Device Detection.openset-1class/  (same split, 1 class "symbol")
#          yolo26m.pt                                     (COCO-pretrained, training only)
# Outputs: models/detector_singleclass_yolo26m.pt         (copied from training run)
#          report/figures/part2_detector/                 (all figures + CSVs)
#
# Standalone: does NOT need crops/, the classifier, or 12a's outputs.
# How to retrain from scratch: delete models/detector_singleclass_yolo26m.pt and run
# 2a (~2 h on one A6000). With the weights present the script is inference + plotting.

# %% [markdown]
# ## 0. Configuration

# %%
import collections
import pathlib
import shutil
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch
from ultralytics import YOLO
from helper import (load_split, box_iou, run_detector_cached,
                    match_at_threshold, detection_metrics_curve, show_crop_gallery)

BASE = pathlib.Path(__file__).resolve().parent

# --- data ---------------------------------------------------------------------
SPLIT_41CLASS    = BASE / "Firefighting Device Detection.openset"          # names + eval
SPLIT_1CLASS     = BASE / "Firefighting Device Detection.openset-1class"   # detector training
UNSEEN_CLASS_IDS = [13, 14, 20, 36, 39]   # held out by 06b: never in train/valid sheets

# --- stage 1: class-agnostic detector -----------------------------------------
DETECTOR_PRETRAINED = BASE / "yolo26m.pt"     # COCO-pretrained starting point
DETECTOR_EPOCHS     = 200
DETECTOR_IMAGE_SIZE = 640                     # imgsz 160 gave mAP50 0.035 on 31 px symbols
DETECTOR_BATCH      = 16
DETECTOR_CONF       = 0.2                    # deployment confidence threshold
SWEEP_MIN_CONF      = 0.05                    # detector runs once this low -> sweep curves for free

# --- evaluation ----------------------------------------------------------------
IOU_MATCH = 0.5         # a detection "finds" a ground-truth box at IoU >= this
SEED      = 0

# --- output layout -------------------------------------------------------------
MODELS = BASE / "models"
PART2  = BASE / "report" / "figures" / "part2_detector"
for p in [MODELS, PART2]:
    p.mkdir(parents=True, exist_ok=True)

DETECTOR_WEIGHTS = MODELS / "detector_singleclass_yolo26m.pt"

assert torch.cuda.is_available()
for split_dir in [SPLIT_41CLASS, SPLIT_1CLASS]:
    if not split_dir.exists():
        raise FileNotFoundError(f"{split_dir} missing - regenerate with scripts/06b + 06d")
names = yaml.safe_load(open(SPLIT_41CLASS / "data.yaml"))["names"]
print(f"{len(names)} classes; unseen held-out ids: "
      f"{[(c, names[c]) for c in UNSEEN_CLASS_IDS]}")

# %% [markdown]
# # PART 2 — stage 1: the class-agnostic detector
# YOLO26m fine-tuned on the SAME sheets but with every box relabeled "symbol" (nc = 1).
# Design choice: localization is class-agnostic so the detector generalizes to symbol
# classes it has never seen - naming is stage 2's job.

# %% [markdown]
# ## 2a. Training (guarded — skips when models/ already holds the weights)
# To retrain from scratch: delete models/detector_singleclass_yolo26m.pt and run this
# cell (~2 h on one A6000). `project=` pins the output location regardless of the
# kernel's working directory.

# %%
if DETECTOR_WEIGHTS.exists():
    print(f"SKIP training - {DETECTOR_WEIGHTS} exists (delete it to retrain)")
else:
    detector_model = YOLO(str(DETECTOR_PRETRAINED))
    detector_model.train(data=str(SPLIT_1CLASS / "data.yaml"),
                            epochs=DETECTOR_EPOCHS, imgsz=DETECTOR_IMAGE_SIZE,
                            batch=DETECTOR_BATCH, seed=SEED,
                            project=str(BASE / "runs" / "detect"), name="end_to_end_detector")
    shutil.copy(BASE / "runs" / "detect" / "end_to_end_detector" / "weights" / "best.pt",
                DETECTOR_WEIGHTS)
    print(f"trained and copied best weights -> {DETECTOR_WEIGHTS}")

# %%
# training curves from the run that produced the current weights
detector_run = next((r for r in [BASE / "runs/detect/end_to_end_detector",
                                 BASE / "runs/detect/yolo26m_singleclass_v1"]
                     if (r / "results.csv").exists()), None)
if detector_run is None:
    raise FileNotFoundError("no detector training run with a results.csv found")
print(f"training curves from: {detector_run}")
history = pd.read_csv(detector_run / "results.csv")
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
axes[0].plot(history["epoch"], history["train/box_loss"], label="train box loss")
axes[0].plot(history["epoch"], history["val/box_loss"], label="validation box loss")
axes[0].set_title("box regression loss")
axes[1].plot(history["epoch"], history["train/cls_loss"], label="train")
axes[1].plot(history["epoch"], history["val/cls_loss"], label="validation")
axes[1].set_title("classification (objectness) loss")
axes[2].plot(history["epoch"], history["metrics/mAP50(B)"], label="mAP50")
axes[2].plot(history["epoch"], history["metrics/mAP50-95(B)"], label="mAP50-95")
axes[2].set_title("validation mAP")
for ax in axes:
    ax.set_xlabel("epoch"); ax.legend(); ax.grid(alpha=.3)
plt.tight_layout(); fig.savefig(PART2 / "training_curves.png", dpi=110); plt.show()

# %% [markdown]
# ## 2b. Validation evaluation (class-agnostic)
# Both validation splits: `valid` (seen-class sheets) and `val_unseen` (the held-out
# subsystem sheets). If recall holds on `val_unseen`, class-agnostic localization
# generalizes to never-seen symbol types - the core bet of the two-stage design.

# %%
detector = YOLO(str(DETECTOR_WEIGHTS))
validation_sets = {}
for split in ["valid", "val_unseen"]:
    images, ground_truth = load_split(SPLIT_41CLASS / split)
    detections = run_detector_cached(detector, images, SWEEP_MIN_CONF)
    validation_sets[split] = (images, ground_truth, detections)
    n_gt = sum(len(g) for g in ground_truth.values())
    matches, det_flags = match_at_threshold(images, ground_truth, detections,
                                            DETECTOR_CONF, IOU_MATCH)
    n_matched = sum(len(v) for v in matches.values())
    n_deployment = len(det_flags)
    print(f"{split:11s}: recall {n_matched}/{n_gt} = {n_matched/n_gt:.3f}   "
          f"precision {n_matched}/{n_deployment} = {n_matched/n_deployment:.3f}   "
          f"({n_deployment - n_matched} false positives)")

# combined sweep over both validation splits
all_images = validation_sets["valid"][0] + validation_sets["val_unseen"][0]
all_ground_truth = {**validation_sets["valid"][1], **validation_sets["val_unseen"][1]}
all_detections = validation_sets["valid"][2] + validation_sets["val_unseen"][2]
curve = detection_metrics_curve(all_images, all_ground_truth, all_detections,
                                PART2, "validation",
                                SWEEP_MIN_CONF, DETECTOR_CONF, IOU_MATCH)

# %%
# size analysis + every missed symbol - the detector's remaining failure mode
matches, det_flags = match_at_threshold(all_images, all_ground_truth, all_detections,
                                        DETECTOR_CONF, IOU_MATCH)
sizes_matched, missed_rows = [], []
for image_path in all_images:
    for i, (cid, *g) in enumerate(all_ground_truth[image_path]):
        side = float(np.sqrt((g[2]-g[0]) * (g[3]-g[1])))
        if i in matches[image_path]:
            sizes_matched.append(side)
        else:
            missed_rows.append({"image_path": image_path, "box": g,
                                "title": f"{names[cid][:26]}  {side:.0f}px"
                                         f"\n[{image_path.stem.split('.rf')[0]}]"})
missed_sides = [float(np.sqrt((r["box"][2]-r["box"][0]) * (r["box"][3]-r["box"][1])))
                for r in missed_rows]
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(sizes_matched, bins=30, alpha=.7, label=f"matched (n={len(sizes_matched)})")
ax.hist(missed_sides, bins=30, alpha=.9, color="red", label=f"missed (n={len(missed_rows)})")
ax.set_xlabel("symbol size sqrt(width*height) [px]")
ax.set_title("validation: symbol size, matched vs missed")
ax.legend(); plt.tight_layout()
fig.savefig(PART2 / "validation_size_histogram.png", dpi=110); plt.show()

show_crop_gallery(missed_rows, f"validation: all {len(missed_rows)} MISSED symbols",
                  box_color="red", out_path=PART2 / "validation_missed_gallery.png")

# %%
# every validation false positive: what does the detector fire on that is not a symbol?
false_positive_rows = [{"image_path": d["image_path"], "box": d["box"],
                        "title": f'detector confidence {d["detector_conf"]:.2f}'
                                 f'\n[{d["image_path"].stem.split(".rf")[0]}]'}
                       for d, i in det_flags if i is None]
show_crop_gallery(false_positive_rows,
                  f"validation: all {len(false_positive_rows)} detector FALSE POSITIVES",
                  box_color="orange", ncol=6,
                  out_path=PART2 / "validation_false_positive_gallery.png")

# %% [markdown]
# ## 2c. QC overlay — ground truth vs detector output on one full validation sheet
# Left panel: every ground-truth box (green = found by the detector, red = missed / FN).
# Right panel: every deployment detection (green = matches a ground-truth box,
# orange = false positive). Boxes are filled semi-transparently so the symbol stays
# visible underneath. The example sheet is chosen from the data, not hand-picked:
# the validation image with the most errors (FN + FP), so both failure colors are
# actually visible — a perfect sheet would be a useless QC image.

# %%
# self-contained on purpose: the 2b loop cell overwrites `matches`/`det_flags` with
# per-split versions, so depending on them here breaks if cells run out of order.
# Rebuilding from validation_sets is pure filtering - no extra model calls.
all_images = validation_sets["valid"][0] + validation_sets["val_unseen"][0]
all_ground_truth = {**validation_sets["valid"][1], **validation_sets["val_unseen"][1]}
all_detections = validation_sets["valid"][2] + validation_sets["val_unseen"][2]
matches, det_flags = match_at_threshold(all_images, all_ground_truth, all_detections,
                                        DETECTOR_CONF, IOU_MATCH)

error_count = {}
for image_path in all_images:
    n_fn = len(all_ground_truth[image_path]) - len(matches[image_path])
    n_fp = sum(1 for d, i in det_flags if i is None and d["image_path"] == image_path)
    error_count[image_path] = (n_fn, n_fp)
# EXAMPLE_STEM = None        -> auto-pick: the sheet with the most errors (FN + FP)
# EXAMPLE_STEM = "unseen"    -> auto-pick, but only among the val_unseen sheets
# EXAMPLE_STEM = "12-1-1b"   -> hand-pick: any (partial) filename stem, from either
#                               split; see the printed list of available stems
EXAMPLE_STEM = None

print("valid sheets:     ", [p.stem.split(".rf")[0] for p in validation_sets["valid"][0]])
print("val_unseen sheets:", [p.stem.split(".rf")[0] for p in validation_sets["val_unseen"][0]])
if EXAMPLE_STEM is None:
    example_path = max(all_images, key=lambda p: (sum(error_count[p]), p.name))
elif EXAMPLE_STEM == "unseen":
    example_path = max(validation_sets["val_unseen"][0],
                       key=lambda p: (sum(error_count[p]), p.name))
else:
    matching = [p for p in all_images if EXAMPLE_STEM in p.stem]
    if len(matching) != 1:
        raise ValueError(f"EXAMPLE_STEM {EXAMPLE_STEM!r} matches {len(matching)} sheets "
                         f"- use a stem from the printed lists")
    example_path = matching[0]
n_fn, n_fp = error_count[example_path]
n_gt_here = len(all_ground_truth[example_path])
print(f"example sheet: {example_path.stem.split('.rf')[0]}  "
      f"({n_gt_here} ground-truth boxes, {n_fn} missed, {n_fp} false positives)")

example_image = Image.open(example_path).convert("RGB")
panel_height = 10 * example_image.height / example_image.width
fig, axes = plt.subplots(1, 2, figsize=(20, panel_height))
for ax in axes:
    ax.imshow(example_image)
    ax.axis("off")

# left: ground truth — green = matched by the detector, red = missed (FN)
for i, (cid, x1, y1, x2, y2) in enumerate(all_ground_truth[example_path]):
    color = "lime" if i in matches[example_path] else "red"
    axes[0].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                        facecolor=color, edgecolor=color,
                                        alpha=.45, linewidth=1.5))
axes[0].set_title(f"GROUND TRUTH ({n_gt_here} boxes): "
                  f"{n_gt_here - n_fn} matched (green), {n_fn} missed (red)", fontsize=11)

# right: detector output — green = matches a ground-truth box, orange = FP
n_det_here = 0
for d, i in det_flags:
    if d["image_path"] != example_path:
        continue
    n_det_here += 1
    x1, y1, x2, y2 = d["box"]
    color = "lime" if i is not None else "orange"
    axes[1].add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1,
                                        facecolor=color, edgecolor=color,
                                        alpha=.45, linewidth=1.5))
axes[1].set_title(f"DETECTOR @ conf {DETECTOR_CONF} ({n_det_here} boxes): "
                  f"{n_det_here - n_fp} matched (green), {n_fp} false positives (orange)",
                  fontsize=11)

fig.legend(handles=[patches.Patch(facecolor="lime", alpha=.45, label="matched"),
                    patches.Patch(facecolor="red", alpha=.45, label="missed (FN)"),
                    patches.Patch(facecolor="orange", alpha=.45, label="false positive (FP)")],
           loc="lower center", ncol=3, frameon=False)
fig.suptitle(f"detector QC: {example_path.stem.split('.rf')[0]}", fontsize=12)
plt.tight_layout(rect=(0, 0.04, 1, 1))
fig.savefig(PART2 / "validation_example_gt_vs_detections.png", dpi=110,
            bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2d. FP/FN audit — how many "errors" are actually correct predictions?
# The 2c sheet showed that a "false positive" can sit right on a real symbol. This
# section audits EVERY validation FP and FN and splits them into:
#   FP: found_loose_box  - overlaps an UNMATCHED ground-truth box but IoU < 0.5:
#                          the symbol was found, the annotated extent just differs
#                          (each such case also counts as one FN - double-counted!)
#       duplicate        - overlaps a ground-truth box that another (higher-conf)
#                          detection already matched: an extra box on a real symbol
#       ghost            - no meaningful ground-truth overlap: the only REAL FPs
#   FN: found_loose_box  - some detection overlaps it (usually the FP above)
#       truly_missed     - no detection anywhere near it: the only REAL misses
# Output: corrected metrics, a stacked-bar summary, and a paired-box gallery
# (ground truth red, detection orange, same zoomed crop) for every recoverable
# case. Pure ghosts / true misses stay in the 2b galleries.

# %%
LOOSE_IOU = 0.1   # a detection "sits on" a ground-truth box above this overlap

# self-contained, same reason as 2c: rebuild the combined view + matching locally
all_images = validation_sets["valid"][0] + validation_sets["val_unseen"][0]
all_ground_truth = {**validation_sets["valid"][1], **validation_sets["val_unseen"][1]}
all_detections = validation_sets["valid"][2] + validation_sets["val_unseen"][2]
matches, det_flags = match_at_threshold(all_images, all_ground_truth, all_detections,
                                        DETECTOR_CONF, IOU_MATCH)

fp_audit = []
for d, i in det_flags:
    if i is not None:
        continue
    gts = all_ground_truth[d["image_path"]]
    best_iou, best_j = 0.0, None
    for j, (cid, *g) in enumerate(gts):
        if (iou := box_iou(d["box"], g)) > best_iou:
            best_iou, best_j = iou, j
    category = ("ghost" if best_j is None or best_iou < LOOSE_IOU else
                "duplicate" if best_j in matches[d["image_path"]] else
                "found_loose_box")
    fp_audit.append({"image_path": d["image_path"], "box": d["box"],
                     "conf": d["detector_conf"], "iou": best_iou,
                     "gt_index": best_j, "category": category})

fn_audit = []
for image_path in all_images:
    dets_here = [d for d, _ in det_flags if d["image_path"] == image_path]
    for j, (cid, *g) in enumerate(all_ground_truth[image_path]):
        if j in matches[image_path]:
            continue
        best_iou, best_d = 0.0, None
        for d in dets_here:
            if (iou := box_iou(d["box"], g)) > best_iou:
                best_iou, best_d = iou, d
        fn_audit.append({"image_path": image_path, "gt_box": g, "class": cid,
                         "iou": best_iou, "det": best_d,
                         "category": ("found_loose_box" if best_iou >= LOOSE_IOU
                                      else "truly_missed")})

fp_counts = collections.Counter(a["category"] for a in fp_audit)
fn_counts = collections.Counter(a["category"] for a in fn_audit)
n_gt = sum(len(g) for g in all_ground_truth.values())          # all ground-truth boxes
n_det = len(det_flags)                                         # all deployment detections
TP = sum(len(v) for v in matches.values())                     # GT found at IoU >= 0.5
FN = n_gt - TP
FP = n_det - TP
loose_fn = fn_counts["found_loose_box"]   # GT found but annotated extent mismatched
loose_fp = fp_counts["found_loose_box"]   # the detection side of those same cases
dup_fp   = fp_counts["duplicate"]         # second box on an already-matched symbol
print(f"FP breakdown ({FP}): {dict(fp_counts)}")
print(f"FN breakdown ({FN}): {dict(fn_counts)}")
print(f"\n--- STRICT (IoU >= {IOU_MATCH}) ---")
print(f"TP = {TP}   FN = {FN}   FP = {FP}")
print(f"recall    = TP/(TP+FN) = {TP}/{n_gt} = {TP/n_gt:.3f}")
print(f"precision = TP/(TP+FP) = {TP}/{n_det} = {TP/n_det:.3f}")
print(f"\n--- CORRECTED for annotation extent (loose boxes count as correct) ---")
print(f"recall:    TP = {TP}+{loose_fn} = {TP+loose_fn}   FN = {FN-loose_fn}"
      f"   -> {TP+loose_fn}/{n_gt} = {(TP+loose_fn)/n_gt:.3f}")
print(f"precision: TP = {TP}+{loose_fp} = {TP+loose_fp}   FP = {FP-loose_fp}"
      f"   -> {TP+loose_fp}/{n_det} = {(TP+loose_fp)/n_det:.3f}"
      f"   (duplicates + ghosts still count as FP)")
print(f"\n--- CORRECTED + duplicates removed (what an IoU dedup filter would give) ---")
print(f"precision: TP = {TP+loose_fp}   FP = {FP-loose_fp-dup_fp} (ghosts only)"
      f"   -> {TP+loose_fp}/{n_det-dup_fp} = {(TP+loose_fp)/(n_det-dup_fp):.3f}")
print(f"recall unchanged: {(TP+loose_fn)/n_gt:.3f}")
pd.DataFrame([{**a, "image": a["image_path"].stem.split(".rf")[0],
               "kind": "FP"} for a in fp_audit] +
             [{**a, "image": a["image_path"].stem.split(".rf")[0],
               "kind": "FN"} for a in fn_audit]).drop(
    columns=["image_path", "det"], errors="ignore").to_csv(
    PART2 / "fp_fn_audit.csv", index=False)

# %%
# summary figure: one stacked bar per error type, category counts inside
fig, ax = plt.subplots(figsize=(9, 2.8))
audit_colors = {"found_loose_box": "tab:green", "duplicate": "tab:olive",
                "ghost": "tab:orange", "truly_missed": "tab:red"}
for y, (label, counts, order) in enumerate([
        ("false positives", fp_counts, ["found_loose_box", "duplicate", "ghost"]),
        ("false negatives", fn_counts, ["found_loose_box", "truly_missed"])]):
    left = 0
    for category in order:
        n = counts.get(category, 0)
        if n:
            ax.barh(y, n, left=left, color=audit_colors[category], height=.55)
            ax.text(left + n / 2, y, f"{category}\n{n}", ha="center", va="center",
                    fontsize=8)
            left += n
ax.set_yticks([0, 1], ["false positives", "false negatives"])
ax.set_xlabel("count")
ax.set_title("validation FP/FN audit: green-ish = symbol actually found, "
             "orange/red = real error", fontsize=10)
plt.tight_layout()
fig.savefig(PART2 / "fp_fn_audit_summary.png", dpi=110)
plt.show()

# %%
# two-panel montage of EVERY audited failure case: left = ground truth, right =
# detector output, on the SAME crop. Every box inside the crop is drawn with the 2c
# colors (green = matched, red = unmatched GT, orange = FP detection), so a duplicate
# shows as TWO orange/green boxes on the right against ONE green box on the left, and
# a loose box shows as red-left vs orange-right with different extents.
montage_cases = []
for a in sorted(fp_audit, key=lambda a: a["category"]):
    focus = [a["box"]]
    if a["gt_index"] is not None and a["iou"] >= LOOSE_IOU:
        focus.append(all_ground_truth[a["image_path"]][a["gt_index"]][1:])
    montage_cases.append({"image_path": a["image_path"], "focus": focus,
                          "label": f'FP {a["category"]}\nIoU {a["iou"]:.2f} '
                                   f'conf {a["conf"]:.2f} '
                                   f'[{a["image_path"].stem.split(".rf")[0]}]'})
for a in sorted(fn_audit, key=lambda a: a["category"]):
    focus = [list(a["gt_box"])]
    if a["det"] is not None and a["iou"] >= LOOSE_IOU:
        focus.append(a["det"]["box"])
    montage_cases.append({"image_path": a["image_path"], "focus": focus,
                          "label": f'FN {a["category"]}\n{names[a["class"]][:20]} '
                                   f'IoU {a["iou"]:.2f} '
                                   f'[{a["image_path"].stem.split(".rf")[0]}]'})

pairs_per_row = 4
nrow = int(np.ceil(len(montage_cases) / pairs_per_row))
fig, axes = plt.subplots(nrow, 2 * pairs_per_row,
                         figsize=(3.2 * 2 * pairs_per_row, 3.9 * nrow))
axes = np.atleast_2d(axes)
image_cache = {}
for k, case in enumerate(montage_cases):
    row, col = divmod(k, pairs_per_row)
    ax_gt, ax_det = axes[row, 2 * col], axes[row, 2 * col + 1]
    img = case["image_path"]
    if img not in image_cache:
        image_cache[img] = Image.open(img).convert("RGB")
    image = image_cache[img]
    pad = 70
    cx1 = max(0, min(b[0] for b in case["focus"]) - pad)
    cy1 = max(0, min(b[1] for b in case["focus"]) - pad)
    cx2 = min(image.width, max(b[2] for b in case["focus"]) + pad)
    cy2 = min(image.height, max(b[3] for b in case["focus"]) + pad)
    in_crop = lambda b: b[0] < cx2 and b[2] > cx1 and b[1] < cy2 and b[3] > cy1
    for ax in (ax_gt, ax_det):
        ax.imshow(image.crop((cx1, cy1, cx2, cy2)), extent=[cx1, cx2, cy2, cy1])
        ax.axis("off")
    for j, (cid, *g) in enumerate(all_ground_truth[img]):        # left: all GT boxes
        if in_crop(g):
            color = "lime" if j in matches[img] else "red"
            ax_gt.add_patch(patches.Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1],
                                              fill=False, edgecolor=color,
                                              linestyle="--", linewidth=1.8))
    for d, i in det_flags:                                       # right: all detections
        if d["image_path"] == img and in_crop(d["box"]):
            b = d["box"]
            color = "lime" if i is not None else "orange"
            ax_det.add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1],
                                               fill=False, edgecolor=color,
                                               linewidth=1.8))
    ax_gt.set_title(case["label"], fontsize=7)
    ax_det.set_title("detector", fontsize=7)
for ax in axes.ravel()[2 * len(montage_cases):]:
    ax.axis("off")
fig.suptitle(f"all {len(montage_cases)} failure cases, ground truth (left panel) vs "
             f"detector (right panel); green = matched, red = unmatched GT, "
             f"orange = FP detection", fontsize=12)
plt.tight_layout(rect=(0, 0, 1, 0.975))
fig.savefig(PART2 / "fp_fn_audit_montage.png", dpi=110, bbox_inches="tight")
plt.show()

# %% [markdown]
# ## 2e. Failure cases saved one-by-one, two panels each (left = GT, right = detector)
# Two folders in part2_detector/:
#   failure_cases_detected_iou50/  - failures whose counterpart overlap is IoU > 0.5:
#                                    the DUPLICATE boxes (symbol genuinely detected;
#                                    the extra box is the error)
#   failure_cases_real_errors/     - failures with no overlap even at the lenient
#                                    IoU > 0.1 rule: GHOST FPs and TRULY-MISSED FNs -
#                                    the errors that survive every correction
# (Loose-box cases, IoU 0.1-0.5, are in neither folder - they are the pairs already
# shown in the montage above.)
# Each file is a two-panel figure on the SAME crop: left = all ground-truth boxes
# (dashed; green matched, red unmatched), right = all detections (solid; green
# matched, orange FP) - duplicates/overlaps are visible directly.

# %%
folder_detected = PART2 / "failure_cases_detected_iou50"
folder_real = PART2 / "failure_cases_real_errors"
for folder in [folder_detected, folder_real]:
    folder.mkdir(exist_ok=True)
    for stale in folder.glob("*.png"):
        stale.unlink()                               # rerun-safe

cases = []
for a in fp_audit:
    if a["category"] == "duplicate" and a["iou"] > IOU_MATCH:
        cid, *g = all_ground_truth[a["image_path"]][a["gt_index"]]
        cases.append({"folder": folder_detected, "name": "FP_duplicate",
                      "image_path": a["image_path"], "focus": [a["box"], g],
                      "label": f'FP duplicate: {names[cid][:24]}\n'
                               f'IoU {a["iou"]:.2f}, conf {a["conf"]:.2f}'})
    elif a["category"] == "ghost":
        cases.append({"folder": folder_real, "name": "FP_ghost",
                      "image_path": a["image_path"], "focus": [a["box"]],
                      "label": f'FP ghost: no GT overlap > {LOOSE_IOU}\n'
                               f'conf {a["conf"]:.2f}'})
for a in fn_audit:
    if a["category"] == "truly_missed":
        cases.append({"folder": folder_real, "name": "FN_truly_missed",
                      "image_path": a["image_path"], "focus": [list(a["gt_box"])],
                      "label": f'FN truly missed: {names[a["class"]][:24]}\n'
                               f'no deployment detection with IoU > {LOOSE_IOU}'})

case_counter = collections.Counter()
for c in cases:
    case_counter[c["name"]] += 1
    img = c["image_path"]
    image = Image.open(img).convert("RGB")
    pad = 90
    cx1 = max(0, min(b[0] for b in c["focus"]) - pad)
    cy1 = max(0, min(b[1] for b in c["focus"]) - pad)
    cx2 = min(image.width, max(b[2] for b in c["focus"]) + pad)
    cy2 = min(image.height, max(b[3] for b in c["focus"]) + pad)
    in_crop = lambda b: b[0] < cx2 and b[2] > cx1 and b[1] < cy2 and b[3] > cy1
    panel_h = 6 * (cy2 - cy1) / (cx2 - cx1)
    fig, (ax_gt, ax_det) = plt.subplots(1, 2, figsize=(12, panel_h + 1))
    for ax in (ax_gt, ax_det):
        ax.imshow(image.crop((cx1, cy1, cx2, cy2)), extent=[cx1, cx2, cy2, cy1])
        ax.axis("off")
    for j, (cid, *g) in enumerate(all_ground_truth[img]):        # left: all GT boxes
        if in_crop(g):
            color = "lime" if j in matches[img] else "red"
            ax_gt.add_patch(patches.Rectangle((g[0], g[1]), g[2]-g[0], g[3]-g[1],
                                              fill=False, edgecolor=color,
                                              linestyle="--", linewidth=2.0))
    for d, i in det_flags:                                       # right: all detections
        if d["image_path"] == img and in_crop(d["box"]):
            b = d["box"]
            color = "lime" if i is not None else "orange"
            ax_det.add_patch(patches.Rectangle((b[0], b[1]), b[2]-b[0], b[3]-b[1],
                                               fill=False, edgecolor=color,
                                               linewidth=2.0))
    sheet = img.stem.split(".rf")[0]
    ax_gt.set_title(f'GROUND TRUTH  [{sheet}]\n{c["label"]}', fontsize=9)
    ax_det.set_title("DETECTOR\n(green = matched, orange = FP)", fontsize=9)
    plt.tight_layout()
    fig.savefig(c["folder"] / f'{c["name"]}_{case_counter[c["name"]]:02d}_{sheet}.png',
                dpi=110, bbox_inches="tight")
    plt.close(fig)
print(f"{sum(1 for c in cases if c['folder'] == folder_detected)} cases -> {folder_detected}")
print(f"{sum(1 for c in cases if c['folder'] == folder_real)} cases -> {folder_real}")
for name, n in sorted(case_counter.items()):
    print(f"  {name}: {n}")

# %% [markdown]
# ## 2f. Detection confusion matrix after removing duplicate boxes
# Dedup rule: keep detections in confidence order; drop any detection whose IoU with
# an already-kept detection on the same image exceeds DEDUP_IOU. Then re-match and
# report the class-agnostic detection confusion matrix. There is no true-negative
# cell in detection ("background correctly not boxed" is uncountable) - it is n/a.

# %%
DEDUP_IOU = 0.5
deduped = []
for image_path in all_images:
    kept = []
    for d in sorted([d for d, _ in det_flags if d["image_path"] == image_path],
                    key=lambda d: -d["detector_conf"]):
        if all(box_iou(d["box"], k["box"]) < DEDUP_IOU for k in kept):
            kept.append(d)
    deduped += kept
print(f"dedup (IoU > {DEDUP_IOU} vs a higher-confidence box): "
      f"{len(det_flags)} -> {len(deduped)} detections "
      f"({len(det_flags) - len(deduped)} removed)")

matches_dd, det_flags_dd = match_at_threshold(all_images, all_ground_truth, deduped,
                                              DETECTOR_CONF, IOU_MATCH)
TP_dd = sum(len(v) for v in matches_dd.values())
FN_dd = n_gt - TP_dd
FP_dd = len(det_flags_dd) - TP_dd
print(f"after dedup: TP = {TP_dd}   FN = {FN_dd}   FP = {FP_dd}")
print(f"recall    = {TP_dd}/{n_gt} = {TP_dd/n_gt:.3f}   "
      f"precision = {TP_dd}/{len(det_flags_dd)} = {TP_dd/len(det_flags_dd):.3f}")

fig, ax = plt.subplots(figsize=(5.5, 4.5))
cells = np.array([[TP_dd, FN_dd], [FP_dd, 0]], float)
ax.imshow(cells, cmap="Blues", vmax=cells.max())
labels = [[f"TP\n{TP_dd}", f"FN (missed)\n{FN_dd}"],
          [f"FP\n{FP_dd}", "n/a"]]
for r in range(2):
    for col in range(2):
        ax.text(col, r, labels[r][col], ha="center", va="center", fontsize=13,
                color="white" if cells[r, col] > cells.max() * .5 else "black")
ax.set_xticks([0, 1], ["symbol", "no box"])
ax.set_yticks([0, 1], ["symbol", "background"])
ax.set_xlabel("detector prediction")
ax.set_ylabel("ground truth")
ax.set_title(f"detection confusion after dedup (IoU match >= {IOU_MATCH})\n"
             f"recall {TP_dd/n_gt:.3f}, precision {TP_dd/len(det_flags_dd):.3f}",
             fontsize=10)
plt.tight_layout()
fig.savefig(PART2 / "detection_confusion_after_dedup.png", dpi=110)
plt.show()

# %% [markdown]
# ## 2g. Per-split confusion after dedup + LOOSE IoU matching
# The 2f matrix pooled both validation splits at the strict IoU. Here the full
# corrected scoring of the 2d audit (dedup at DEDUP_IOU, then loose matching at
# IoU >= LOOSE_IOU, which counts annotation-extent mismatches as found) is applied
# SEPARATELY to `valid` (seen-class sheets) and `val_unseen` (the held-out subsystem
# sheets) - one confusion matrix each, so the corrected operating point can be
# quoted per split. Uses DEDUP_IOU from 2f and LOOSE_IOU from 2d (run those first).

# %%
for split in ["valid", "val_unseen"]:
    split_images, split_ground_truth, split_detections = validation_sets[split]
    split_deployment = [d for d in split_detections
                        if d["detector_conf"] >= DETECTOR_CONF]
    split_deduped = []
    for image_path in split_images:
        kept = []
        for d in sorted([d for d in split_deployment if d["image_path"] == image_path],
                        key=lambda d: -d["detector_conf"]):
            if all(box_iou(d["box"], k["box"]) < DEDUP_IOU for k in kept):
                kept.append(d)
        split_deduped += kept
    matches_s, flags_s = match_at_threshold(split_images, split_ground_truth,
                                            split_deduped, DETECTOR_CONF, LOOSE_IOU)
    n_gt_s = sum(len(g) for g in split_ground_truth.values())
    TP_s = sum(len(v) for v in matches_s.values())
    FN_s = n_gt_s - TP_s
    FP_s = len(flags_s) - TP_s
    print(f"{split:11s}: dedup {len(split_deployment)} -> {len(split_deduped)} detections; "
          f"loose IoU >= {LOOSE_IOU}: TP = {TP_s}  FN = {FN_s}  FP = {FP_s}   "
          f"recall = {TP_s}/{n_gt_s} = {TP_s/n_gt_s:.3f}   "
          f"precision = {TP_s}/{len(flags_s)} = {TP_s/len(flags_s):.3f}")

    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    cells = np.array([[TP_s, FN_s], [FP_s, 0]], float)
    ax.imshow(cells, cmap="Blues", vmax=cells.max())
    labels = [[f"TP\n{TP_s}", f"FN (missed)\n{FN_s}"],
              [f"FP\n{FP_s}", "n/a"]]
    for r in range(2):
        for col in range(2):
            ax.text(col, r, labels[r][col], ha="center", va="center", fontsize=13,
                    color="white" if cells[r, col] > cells.max() * .5 else "black")
    ax.set_xticks([0, 1], ["symbol", "no box"])
    ax.set_yticks([0, 1], ["symbol", "background"])
    ax.set_xlabel("detector prediction")
    ax.set_ylabel("ground truth")
    ax.set_title(f"{split}: detection confusion, dedup + loose IoU >= {LOOSE_IOU}\n"
                 f"recall {TP_s/n_gt_s:.3f}, precision {TP_s/len(flags_s):.3f}",
                 fontsize=10)
    plt.tight_layout()
    fig.savefig(PART2 / f"detection_confusion_dedup_loose_{split}.png", dpi=110)
    plt.show()

    # the REMAINING failure cases under exactly this scoring - galleries per split.
    # (2e's failure_cases_real_errors/ is close but not identical: it categorizes
    # via the 2d audit, which runs BEFORE dedup and pools both splits.)
    remaining_missed = []
    for image_path in split_images:
        for i, (cid, *g) in enumerate(split_ground_truth[image_path]):
            if i not in matches_s[image_path]:
                side = float(np.sqrt((g[2]-g[0]) * (g[3]-g[1])))
                remaining_missed.append({"image_path": image_path, "box": g,
                                         "title": f"{names[cid][:26]}  {side:.0f}px"
                                                  f"\n[{image_path.stem.split('.rf')[0]}]"})
    remaining_fp = [{"image_path": d["image_path"], "box": d["box"],
                     "title": f'detector confidence {d["detector_conf"]:.2f}'
                              f'\n[{d["image_path"].stem.split(".rf")[0]}]'}
                    for d, i in flags_s if i is None]
    show_crop_gallery(remaining_missed,
                      f"{split}: {len(remaining_missed)} MISSED after dedup + "
                      f"loose IoU >= {LOOSE_IOU} (the errors that survive every correction)",
                      box_color="red",
                      out_path=PART2 / f"remaining_missed_dedup_loose_{split}.png")
    show_crop_gallery(remaining_fp,
                      f"{split}: {len(remaining_fp)} FALSE POSITIVES after dedup + "
                      f"loose IoU >= {LOOSE_IOU} (the errors that survive every correction)",
                      box_color="orange", ncol=6,
                      out_path=PART2 / f"remaining_false_positives_dedup_loose_{split}.png")

print("\ndetector evaluation complete - classifier development lives in 12c, "
      "the frozen-pipeline test look in 12d")
