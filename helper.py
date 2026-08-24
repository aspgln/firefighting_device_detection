# Shared helper functions for the 10a/10b reproduction scripts.
#
# Last modified: 260823
#
# Import with:  from helper import load_split, context_crop, ...
#
# Deliberately holds NO configuration values: crop geometry, thresholds and the seed
# live in the calling script's config cell (the single source of truth) and are passed
# in as arguments — so this module can never silently disagree with the script.

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from PIL import Image
import torch


def read_ground_truth(label_path, W, H):
    """YOLO label file -> [(class_id, x1, y1, x2, y2), ...] in pixels."""
    out = []
    for line in label_path.read_text().splitlines():
        if line.strip():
            v = line.split()
            c, xc, yc, w, h = int(v[0]), *map(float, v[1:5])
            out.append((c, (xc - w/2) * W, (yc - h/2) * H, (xc + w/2) * W, (yc + h/2) * H))
    return out

def load_split(split_dir):
    """One split -> (sorted image paths, {image_path: ground-truth boxes})."""
    images = sorted((split_dir / "images").glob("*.jpg"))
    gt = {}
    for image_path in images:
        W, H = Image.open(image_path).size
        gt[image_path] = read_ground_truth(split_dir / "labels" / (image_path.stem + ".txt"), W, H)
    return images, gt

def context_crop(image, box, grow, min_pad):
    """The frozen crop rule: grow each side by `grow` of box size, at least `min_pad` px."""
    x1, y1, x2, y2 = box
    pad_x = max(min_pad, grow * (x2 - x1))
    pad_y = max(min_pad, grow * (y2 - y1))
    return image.crop((max(0, x1 - pad_x), max(0, y1 - pad_y),
                       min(image.width, x2 + pad_x), min(image.height, y2 + pad_y)))

def box_iou(a, b):
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, ix2 - ix1) * max(0, iy2 - iy1)
    union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.0

def run_detector_cached(detector, images, sweep_min_conf):
    """Detector ONCE per image at the low sweep threshold; all later thresholding is
    just filtering these records - no repeated model calls."""
    detections = []
    for image_path in images:
        result = detector.predict(image_path, conf=sweep_min_conf, verbose=False)[0]
        for b, c in zip(result.boxes.xyxy.cpu().tolist(), result.boxes.conf):
            detections.append({"image_path": image_path, "box": b, "detector_conf": float(c)})
    return detections

def match_at_threshold(images, ground_truth, detections, conf_threshold, iou_match):
    """Greedy per-image IoU matching, highest detector confidence first.
    Returns ({image: {gt_index: detection}}, [(detection, matched_gt_index_or_None)])."""
    matches, det_flags = {}, []
    for image_path in images:
        gts = ground_truth[image_path]
        dets = sorted([d for d in detections
                       if d["image_path"] == image_path and d["detector_conf"] >= conf_threshold],
                      key=lambda d: -d["detector_conf"])
        taken = {}
        for d in dets:
            best_i, best_iou = None, iou_match
            for i, (_, *g) in enumerate(gts):
                if i not in taken and (iou := box_iou(d["box"], g)) >= best_iou:
                    best_i, best_iou = i, iou
            if best_i is not None:
                taken[best_i] = d
            det_flags.append((d, best_i))
        matches[image_path] = taken
    return matches, det_flags

def detection_metrics_curve(images, ground_truth, detections, out_dir, tag,
                            sweep_min_conf, deployment_conf, iou_match,
                            ylim=(0.8, 1.005)):
    """Recall/precision vs detector-confidence sweep -> CSV + figure; returns the table."""
    n_gt = sum(len(g) for g in ground_truth.values())
    thresholds = np.round(np.arange(sweep_min_conf, 0.9, 0.05), 2)
    rows = []
    for t in thresholds:
        matches, det_flags = match_at_threshold(images, ground_truth, detections, t, iou_match)
        n_matched = sum(len(v) for v in matches.values())
        n_kept = len(det_flags)
        rows.append({"threshold": t, "recall": n_matched / n_gt,
                     "precision": n_matched / n_kept if n_kept else 1.0})
    curve = pd.DataFrame(rows)
    curve.to_csv(out_dir / f"{tag}_threshold_sweep.csv", index=False)
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(curve["threshold"], curve["recall"], "o-", label="recall")
    ax.plot(curve["threshold"], curve["precision"], "s-", label="precision")
    ax.axvline(deployment_conf, color="red", linestyle="--", label=f"deployment ({deployment_conf})")
    ax.set_xlabel("detector confidence threshold"); ax.set_ylim(*ylim)
    ax.set_title(f"detection recall / precision vs threshold ({tag})")
    ax.legend(); ax.grid(alpha=.3)
    plt.tight_layout(); fig.savefig(out_dir / f"{tag}_threshold_sweep.png", dpi=110); plt.show()
    return curve

def show_crop_gallery(rows, title, box_color, out_path, ncol=5, pad=45):
    """One panel per row: the neighbourhood around a box, the box drawn dashed, a title.
    Each row needs: image_path, box, title."""
    if not len(rows):
        print(f"({title}: nothing to show)")
        return
    nrow = int(np.ceil(len(rows) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.5 * ncol, 4.0 * nrow))
    cache = {}
    for ax, row in zip(np.atleast_1d(axes).ravel(), rows):
        if row["image_path"] not in cache:
            cache[row["image_path"]] = Image.open(row["image_path"]).convert("RGB")
        image = cache[row["image_path"]]
        x1, y1, x2, y2 = row["box"]
        cx1, cy1 = max(0, x1 - pad), max(0, y1 - pad)
        cx2, cy2 = min(image.width, x2 + pad), min(image.height, y2 + pad)
        ax.imshow(image.crop((cx1, cy1, cx2, cy2)), extent=[cx1, cx2, cy2, cy1])
        ax.add_patch(patches.Rectangle((x1, y1), x2-x1, y2-y1, fill=False,
                                       edgecolor=box_color, linestyle="--", linewidth=1.8))
        ax.set_title(row["title"], fontsize=7)
        ax.axis("off")
    for ax in np.atleast_1d(axes).ravel()[len(rows):]:
        ax.axis("off")
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.show()

def classifier_penultimate_features(classifier, files):
    """Embeddings from the classifier's own penultimate layer (input of the Classify
    head's linear layer) - beat DINOv2 for clustering in the 07g comparison.
    Ultralytics forwards each batch twice through the head (warmup path), so consecutive
    byte-identical captures are dropped - verified by the length check, never assumed."""
    head = classifier.model.model[-1]
    captured = []
    hook = head.linear.register_forward_pre_hook(
        lambda module, args: captured.append(args[0].detach().float().cpu()))
    try:
        classifier.predict([str(f) for f in files], verbose=False)
    finally:
        hook.remove()
    unique = []
    for f in captured:
        if unique and f.shape == unique[-1].shape and torch.equal(f, unique[-1]):
            continue
        unique.append(f)
    embeddings = torch.nn.functional.normalize(torch.cat(unique), dim=1).numpy()
    if len(embeddings) != len(files):
        raise ValueError(f"feature hook: {len(embeddings)} vectors for {len(files)} crops "
                         f"(raw {len(captured)}) - Ultralytics batching changed, inspect")
    return embeddings

def cluster_montage(files, cluster_labels, panel_labels, title, out_path, seed, n_show=10):
    """One row per cluster (noise last), a few random members each, per-panel annotation."""
    order = [c for c in sorted(set(cluster_labels)) if c != -1] + ([-1] if -1 in cluster_labels else [])
    rng = np.random.default_rng(seed)
    fig, axes = plt.subplots(len(order), n_show,
                             figsize=(1.9 * n_show, 2.3 * len(order)), squeeze=False)
    for r, c in enumerate(order):
        idx = np.where(cluster_labels == c)[0]
        show = rng.permutation(idx)[:n_show]
        for k in range(n_show):
            ax = axes[r, k]
            if k < len(show):
                ax.imshow(Image.open(files[show[k]]))
                ax.set_xlabel(panel_labels[show[k]][:16], fontsize=5)
            if k == 0:
                ax.set_ylabel("NOISE" if c == -1 else f"cluster {c}\nn={len(idx)}", fontsize=8)
            ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(title, fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=110, bbox_inches="tight")
    plt.show()
