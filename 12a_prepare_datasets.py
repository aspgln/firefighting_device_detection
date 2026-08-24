# %% [markdown]
# # 12a — DATASET PREPARATION: open-set split statistics + the crop dataset
#
# Last modified: 260824
#
# First script of the decoupled reproduction series (12a data -> 12b detector ->
# 12c classifier + clustering -> 12d test). Same content as 10a; only the series
# wiring changed. This script only touches DATA - no model is loaded. It documents
# what the models are trained and judged on, and builds the crop dataset for the
# stage-2 classifier.
#
#   1. split statistics + hard cross-check (3785 boxes total)
#   2. class balance + leakage check (unseen classes must have 0 train/valid instances)
#   3. symbol-size histogram (why input resolution matters)
#   4. one annotated example sheet
#   5. build the context-crop dataset (guarded - reuses crops/ if already built)
#   6. crop QC montages
#
# Inputs : Firefighting Device Detection.openset/     (41-class open-set split, from 06b)
# Outputs: report/figures/part1_dataset/              (split/class tables + figures)
#          report/figures/part3_classifier/training_crop_montage.png
#          crops/context/{train,val,unseen_eval}/<id>_<name>/*.png   (built if missing)
#
# How to rebuild the crops from scratch: delete crops/ and run section 5.

# %% [markdown]
# ## 0. Configuration

# %%
import collections
import pathlib
import numpy as np
import pandas as pd
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image

BASE = pathlib.Path(__file__).resolve().parent

SPLIT_41CLASS    = BASE / "Firefighting Device Detection.openset"
UNSEEN_CLASS_IDS = [13, 14, 20, 36, 39]   # held out by 06b: never in train/valid sheets

# crop geometry (settled by the 07f tight-vs-context comparison): several classes differ
# ONLY by adjacent text, so the crop must include local context around the box
CROP_GROW    = 0.5    # each side grows by 50% of box size
CROP_MIN_PAD = 16     # minimum padding in pixels (small boxes still get context)

CROPS   = BASE / "crops"
FIGURES = BASE / "report" / "figures"
PART1   = FIGURES / "part1_dataset"
PART3   = FIGURES / "part3_classifier"
for p in [PART1, PART3]:
    p.mkdir(parents=True, exist_ok=True)

SEED = 0
names = yaml.safe_load(open(SPLIT_41CLASS / "data.yaml"))["names"]
print(f"{len(names)} classes; unseen held-out ids: "
      f"{[(c, names[c]) for c in UNSEEN_CLASS_IDS]}")

# %% [markdown]
# ### Helpers
# Shared with 12b/12c/12d via helper.py; config values are passed in from this script's
# config cell so helper.py holds no constants of its own.

# %%
from helper import load_split, context_crop

crop_class_dir = lambda cid: f"{cid:02d}_{names[cid]}"

# %% [markdown]
# ## 1. Split statistics
# The raw Roboflow export (148 images, 41 classes, 3785 boxes) was re-split by 06b so
# that 5 classes are UNSEEN in training: they live on dedicated subsystem sheets, so
# holding those sheets out costs zero seen-class instances.

# %%
split_stats = []
class_counts = {}          # split -> Counter(class_id -> n boxes)
box_sides = []             # sqrt(area) of every box, all splits
for split in ["train", "valid", "val_unseen", "test"]:
    images, ground_truth = load_split(SPLIT_41CLASS / split)
    counter = collections.Counter()
    for boxes in ground_truth.values():
        for (cid, x1, y1, x2, y2) in boxes:
            counter[cid] += 1
            box_sides.append(float(np.sqrt((x2 - x1) * (y2 - y1))))
    class_counts[split] = counter
    split_stats.append({"split": split, "images": len(images),
                        "boxes": sum(counter.values()), "classes": len(counter)})
split_table = pd.DataFrame(split_stats)
split_table.to_csv(PART1 / "split_statistics.csv", index=False)
print(split_table.to_string(index=False))

total_boxes = split_table["boxes"].sum()
if total_boxes != 3785:
    raise ValueError(f"expected 3785 boxes across all splits, found {total_boxes} - "
                     "the split on disk is not the one this report describes")
print(f"\ncross-check passed: {total_boxes} boxes == raw export total")

# %% [markdown]
# ## 2. Class balance + leakage check

# %%
rows = []
for cid in range(len(names)):
    rows.append({"class_id": cid, "class_name": names[cid],
                 "train": class_counts["train"][cid], "valid": class_counts["valid"][cid],
                 "val_unseen": class_counts["val_unseen"][cid], "test": class_counts["test"][cid],
                 "unseen": cid in UNSEEN_CLASS_IDS})
class_table = pd.DataFrame(rows)
class_table = class_table[class_table[["train", "valid", "val_unseen", "test"]].sum(axis=1) > 0]
class_table.to_csv(PART1 / "class_instance_counts.csv", index=False)

leak = class_table[class_table["unseen"] & ((class_table["train"] > 0) | (class_table["valid"] > 0))]
if len(leak):
    raise ValueError(f"unseen classes leak into train/valid:\n{leak}")
print("leakage check passed: unseen classes have 0 train and 0 valid instances")

fig, ax = plt.subplots(figsize=(13, 4.5))
colors = ["crimson" if u else "steelblue" for u in class_table["unseen"]]
ax.bar(class_table["class_id"].astype(str), class_table["train"], color=colors)
ax.set_xlabel("class id"); ax.set_ylabel("training instances")
ax.set_title("training instances per class (red = held-out unseen classes, must be 0)")
ax.tick_params(axis="x", labelsize=7)
plt.tight_layout(); fig.savefig(PART1 / "class_balance.png", dpi=110); plt.show()
print(f"imbalance: largest class {class_table['train'].max()} training boxes vs "
      f"median {class_table['train'].median():.0f}")

# %% [markdown]
# ## 3. Symbol sizes — why input resolution matters so much for this dataset

# %%
fig, ax = plt.subplots(figsize=(8, 4))
ax.hist(box_sides, bins=50)
ax.axvline(np.median(box_sides), color="red", linestyle="--",
           label=f"median {np.median(box_sides):.1f} px")
ax.set_xlabel("symbol size sqrt(width*height) [px]"); ax.set_ylabel("boxes")
ax.set_title(f"symbol sizes, all {len(box_sides)} boxes - most symbols are ~30 px")
ax.legend(); plt.tight_layout()
fig.savefig(PART1 / "symbol_size_histogram.png", dpi=110); plt.show()

# %% [markdown]
# ## 4. One annotated example sheet (ground truth)

# %%
example_images, example_ground_truth = load_split(SPLIT_41CLASS / "train")
example_path = example_images[0]
image = Image.open(example_path).convert("RGB")
fig, ax = plt.subplots(figsize=(14, 14 * image.height / image.width))
ax.imshow(image)
for (cid, x1, y1, x2, y2) in example_ground_truth[example_path]:
    ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                   edgecolor="lime", linewidth=1.2))
    ax.text(x1, y1 - 2, str(cid), fontsize=6, color="black",
            bbox=dict(facecolor="lime", edgecolor="none", pad=0.3, alpha=.8))
ax.set_title(f"example training sheet with ground-truth boxes "
             f"({len(example_ground_truth[example_path])} symbols) - numbers are class ids")
ax.axis("off")
plt.tight_layout(); fig.savefig(PART1 / "example_sheet_annotated.png", dpi=110); plt.show()

# %% [markdown]
# ## 5. Build the crop dataset for the stage-2 classifier (guarded)
# Every ground-truth box becomes a CONTEXT crop, filed by class in ImageFolder layout.
# The 5 unseen classes plus any class with zero training crops go to a separate
# unseen_eval pool that the classifier NEVER sees - the open-set rejection test pool.

# %%
if (CROPS / "context" / "train").exists():
    print(f"SKIP building - {CROPS}/context exists (delete crops/ to rebuild)")
else:
    # classes with zero training instances behave as unseen (nothing to learn from)
    zero_train = [c for c in range(len(names))
                  if class_counts["train"][c] == 0 and c not in UNSEEN_CLASS_IDS
                  and sum(class_counts[s][c] for s in class_counts) > 0]
    print("classes with 0 training instances -> routed to unseen_eval:",
          [(c, names[c]) for c in zero_train])
    unseen_like = set(UNSEEN_CLASS_IDS) | set(zero_train)
    destination_of = {"train": "train", "valid": "val", "val_unseen": "unseen_eval"}
    for source_split, destination in destination_of.items():
        images, ground_truth = load_split(SPLIT_41CLASS / source_split)
        for image_path in images:
            image = Image.open(image_path).convert("RGB")
            stem = image_path.stem.split(".rf")[0]
            for k, (cid, *box) in enumerate(ground_truth[image_path]):
                d = "unseen_eval" if (destination == "val" and cid in unseen_like) else destination
                out = CROPS / "context" / d / crop_class_dir(cid)
                out.mkdir(parents=True, exist_ok=True)
                context_crop(image, box, CROP_GROW, CROP_MIN_PAD).save(out / f"{stem}_{k:03d}.png")
    print("crop dataset built")

# integrity: crop counts must equal box counts of the three source splits (nothing lost)
n_crops = sum(1 for _ in (CROPS / "context").rglob("*.png"))
n_source_boxes = sum(class_counts[s].total() for s in ["train", "valid", "val_unseen"])
if n_crops != n_source_boxes:
    raise ValueError(f"{n_crops} crops on disk != {n_source_boxes} source boxes")
for pool in ["train", "val"]:
    leak = [p.name for p in (CROPS / "context" / pool).iterdir()
            if int(p.name.split("_")[0]) in UNSEEN_CLASS_IDS]
    if leak:
        raise ValueError(f"unseen classes leaked into crops/{pool}: {leak}")
print(f"integrity passed: {n_crops} crops == {n_source_boxes} boxes; no unseen leakage")
for pool in ["train", "val", "unseen_eval"]:
    n = sum(1 for _ in (CROPS / "context" / pool).rglob("*.png"))
    print(f"  {pool:12s} {n:>5} crops, {len(list((CROPS / 'context' / pool).iterdir()))} classes")

# %% [markdown]
# ## 6. Crop QC montages
# One random training crop per class: does the context view actually include the
# distinguishing text? And the full unseen_eval pool the rejection must catch.

# %%
rng = np.random.default_rng(SEED)
class_dirs = sorted((CROPS / "context" / "train").iterdir())
ncol = 8; nrow = int(np.ceil(len(class_dirs) / ncol))
fig, axes = plt.subplots(nrow, ncol, figsize=(2.1 * ncol, 2.4 * nrow))
for ax, class_dir in zip(axes.ravel(), class_dirs):
    f = rng.choice(sorted(class_dir.glob("*.png")))
    ax.imshow(Image.open(f)); ax.set_title(class_dir.name[:24], fontsize=6); ax.axis("off")
for ax in axes.ravel()[len(class_dirs):]:
    ax.axis("off")
fig.suptitle("one random training crop per seen class (context view)", fontsize=11)
plt.tight_layout(); fig.savefig(PART3 / "training_crop_montage.png", dpi=110); plt.show()

# %%
# every unseen_eval class, a few examples each - what open-set rejection must catch
class_dirs = sorted((CROPS / "context" / "unseen_eval").iterdir())
fig, axes = plt.subplots(len(class_dirs), 6, figsize=(2.1 * 6, 2.3 * len(class_dirs)))
for r, class_dir in enumerate(class_dirs):
    files = sorted(class_dir.glob("*.png"))
    for c in range(6):
        ax = axes[r, c]
        if c < len(files):
            ax.imshow(Image.open(files[c]))
        if c == 0:
            ax.set_ylabel(class_dir.name[:26], fontsize=7)
        ax.set_xticks([]); ax.set_yticks([])
fig.suptitle("unseen_eval classes (context view) - the open-set rejection pool", fontsize=11)
plt.tight_layout(); fig.savefig(PART1 / "unseen_pool_montage.png", dpi=110); plt.show()

print("\ndataset preparation complete - continue with 12b (detector) and 12c (classifier)")
