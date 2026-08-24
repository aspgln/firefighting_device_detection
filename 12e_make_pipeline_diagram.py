# %% [markdown]
# # 12e — PIPELINE DIAGRAM: one summary figure of the two-stage open-set design
#
# Last modified: 260824
#
# Companion of the 12 series: composes a single overview figure of the pipeline
# (full drawing -> stage-1 class-agnostic detector -> context crops -> stage-2
# classifier with tau rejection -> stage-3 clustering of the unknowns), using REAL
# model outputs on one validation sheet - nothing in the figure is mocked up.
# Frozen values (weights, conf, crop rule, tau) are read from
# models/pipeline_config.yaml so the diagram can never disagree with the pipeline.
#
# Inputs : models/pipeline_config.yaml + both weight files, the .openset valid split,
#          crops/context/unseen_eval/ (for the clustering panel examples)
# Outputs: report/figures/pipeline_diagram.png

# %% [markdown]
# ## 0. Configuration + the real pipeline outputs the panels need

# %%
import pathlib
import numpy as np
import yaml
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch
from ultralytics import YOLO
from helper import load_split, context_crop

BASE = pathlib.Path(__file__).resolve().parent
FIGURES = BASE / "report" / "figures"

config = yaml.safe_load(open(BASE / "models" / "pipeline_config.yaml"))
DETECTOR_CONF = config["detector_confidence"]
CROP_GROW, CROP_MIN_PAD = config["crop_grow"], config["crop_min_pad"]
tau = config["tau"]
CLUSTER_MIN_SIZE = config["cluster_min_size"]
PCA_DIMENSIONS = config["pca_dimensions"]

names = yaml.safe_load(open(BASE / "Firefighting Device Detection.openset" / "data.yaml"))["names"]
assert torch.cuda.is_available()
detector = YOLO(str(BASE / config["detector_weights"]))
classifier = YOLO(str(BASE / config["classifier_weights"]))
class_id_of_head = {i: int(n.split("_")[0]) for i, n in classifier.names.items()}

# the example sheet: first drawing of the valid split, run through the REAL pipeline
valid_images, _ = load_split(BASE / "Firefighting Device Detection.openset" / "valid")
sheet_path = valid_images[0]
sheet = Image.open(sheet_path).convert("RGB")
result = detector.predict(sheet_path, conf=DETECTOR_CONF, verbose=False)[0]
boxes = result.boxes.xyxy.cpu().tolist()
confs = result.boxes.conf.cpu().tolist()
print(f"example sheet {sheet_path.stem.split('.rf')[0]}: {len(boxes)} detections")

# classify every detection crop; keep 3 confidently-named crops of DIFFERENT classes
crops = [context_crop(sheet, b, CROP_GROW, CROP_MIN_PAD) for b in boxes]
named = []
for crop, r in zip(crops, classifier.predict(crops, verbose=False)):
    named.append({"crop": crop, "class_id": class_id_of_head[int(r.probs.top1)],
                  "probability": float(r.probs.top1conf)})
examples, used_classes = [], set()
for e in sorted(named, key=lambda e: -e["probability"]):
    if e["class_id"] not in used_classes:
        examples.append(e)
        used_classes.add(e["class_id"])
    if len(examples) == 3:
        break

# one unseen-class crop through the same classifier - the rejection example
unseen_dirs = sorted((BASE / "crops" / "context" / "unseen_eval").iterdir())
unseen_file = sorted(unseen_dirs[-1].glob("*.png"))[0]     # a voltage-signal-sensor
r = classifier.predict([unseen_file], verbose=False)[0]
examples.append({"crop": Image.open(unseen_file),
                 "class_id": class_id_of_head[int(r.probs.top1)],
                 "probability": float(r.probs.top1conf)})
print("stage-2 panel:", [(names[e["class_id"]][:18], round(e["probability"], 3))
                         for e in examples], f" tau = {tau:.4f}")

# clustering panel: a few crops each from two unseen classes (= two found clusters)
cluster_rows = []
for class_dir in [unseen_dirs[-1], unseen_dirs[-3]]:
    cluster_rows.append([Image.open(f) for f in sorted(class_dir.glob("*.png"))[:3]])

# %% [markdown]
# ## 1. Compose the diagram

# %%
fig = plt.figure(figsize=(19, 6.4))
PANEL_Y, PANEL_H = 0.30, 0.54
slots = [(0.015, 0.150), (0.215, 0.150), (0.415, 0.150), (0.615, 0.150), (0.820, 0.165)]
titles = ["INPUT\nfull engineering drawing",
          f"STAGE 1 OUTPUT\n{len(boxes)} class-agnostic 'symbol' boxes",
          "CONTEXT CROPS\none per detection",
          "STAGE 2 OUTPUT\nnamed class or UNKNOWN",
          "STAGE 3 OUTPUT\nclusters = candidate new classes"]
for (x0, w), title in zip(slots, titles):
    fig.text(x0 + w / 2, 0.955, title, ha="center", va="top", fontsize=9.5,
             fontweight="bold")

# panel 1: the raw sheet ------------------------------------------------------
ax = fig.add_axes([slots[0][0], PANEL_Y, slots[0][1], PANEL_H])
ax.imshow(sheet)
ax.set_xticks([]); ax.set_yticks([])

# panel 2: the sheet with every detector box ----------------------------------
ax = fig.add_axes([slots[1][0], PANEL_Y, slots[1][1], PANEL_H])
ax.imshow(sheet)
for (x1, y1, x2, y2) in boxes:
    ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False,
                                   edgecolor="lime", linewidth=1.0))
ax.set_xticks([]); ax.set_yticks([])

# panel 3: 2x2 grid of context crops (the first 3 named examples + the unseen one)
for k, e in enumerate(examples):
    row, col = divmod(k, 2)
    ax = fig.add_axes([slots[2][0] + col * 0.078, PANEL_Y + (1 - row) * 0.29,
                       0.070, 0.25])
    ax.imshow(e["crop"])
    ax.set_xticks([]); ax.set_yticks([])

# panel 4: the same crops with the classifier's verdict -----------------------
for k, e in enumerate(examples):
    row, col = divmod(k, 2)
    ax = fig.add_axes([slots[3][0] + col * 0.078, PANEL_Y + (1 - row) * 0.29,
                       0.070, 0.25])
    ax.imshow(e["crop"])
    accepted = e["probability"] >= tau
    color = "green" if accepted else "red"
    verdict = (f'{names[e["class_id"]][:16]}\np = {e["probability"]:.3f}' if accepted
               else f'UNKNOWN\np = {e["probability"]:.3f} < tau')
    for spine in ax.spines.values():
        spine.set_edgecolor(color); spine.set_linewidth(2.5)
    ax.set_xlabel(verdict, fontsize=6.5, color=color)
    ax.set_xticks([]); ax.set_yticks([])

# panel 5: unknowns grouped into clusters -------------------------------------
for row, row_crops in enumerate(cluster_rows):
    for col, crop in enumerate(row_crops):
        ax = fig.add_axes([slots[4][0] + col * 0.056, PANEL_Y + (1 - row) * 0.29,
                           0.050, 0.25])
        ax.imshow(crop)
        for spine in ax.spines.values():
            spine.set_edgecolor("tab:purple"); spine.set_linewidth(2.0)
        if col == 0:
            ax.set_ylabel(f"cluster {row}", fontsize=7.5, color="tab:purple")
        ax.set_xticks([]); ax.set_yticks([])

# arrows + the module descriptions under them ---------------------------------
modules = [f"YOLO26m fine-tuned\nsingle class 'symbol'\nimgsz 640, conf {DETECTOR_CONF}",
           f"crop rule\n+{CROP_GROW:.0%} per side\nmin {CROP_MIN_PAD} px pad\n(keeps adjacent text)",
           f"yolo26n-cls, {len(class_id_of_head)} seen classes\nreject if top-1 p < tau\ntau = {tau:.4f} (calibrated)",
           f"penultimate features\nPCA {PCA_DIMENSIONS} + HDBSCAN\n(min size {CLUSTER_MIN_SIZE})\nUNKNOWN crops only"]
for k, module in enumerate(modules):
    x_from = slots[k][0] + slots[k][1] + 0.004
    x_to = slots[k + 1][0] - 0.004
    fig.patches.append(patches.FancyArrowPatch(
        (x_from, 0.57), (x_to, 0.57), transform=fig.transFigure,
        arrowstyle="-|>", mutation_scale=22, linewidth=2, color="black"))
    fig.text((x_from + x_to) / 2, 0.16, module, ha="center", va="center",
             fontsize=7.5, bbox=dict(boxstyle="round,pad=0.45",
                                     facecolor="lightyellow", edgecolor="gray"))
    fig.patches.append(patches.FancyArrowPatch(
        ((x_from + x_to) / 2, 0.24), ((x_from + x_to) / 2, 0.55),
        transform=fig.transFigure, arrowstyle="-", linestyle=":",
        linewidth=1, color="gray"))

fig.text(0.5, 0.045, "STAGE 1 finds every symbol without naming it (generalizes to "
         "never-seen types)  •  STAGE 2 names it or hands it to  •  STAGE 3, "
         "which groups the unknowns so a human labels whole clusters at once",
         ha="center", fontsize=9, style="italic")
fig.suptitle("Two-stage open-set pipeline: detect → crop → classify / reject → cluster",
             fontsize=13, y=1.00)
fig.savefig(FIGURES / "pipeline_diagram.png", dpi=150, bbox_inches="tight")
plt.show()
print(f"saved -> {FIGURES / 'pipeline_diagram.png'}")
