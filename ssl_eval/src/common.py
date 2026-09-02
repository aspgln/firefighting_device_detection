# Shared plumbing for the ssl_eval notebooks (SSL_EVAL_SPEC.md implementation).
#
# Last modified: 260902
#
# What lives here (and why): paths, the crop-index reader, the embedding cache
# (save/load npz per encoder), and the handful of evaluation primitives that every
# notebook repeats (leave-one-out recall@1, kNN naming, purity, effective rank).
# Everything configurable stays in the notebooks; this module only encodes the
# frozen conventions of the spec so no two notebooks can silently disagree:
#   - npz schema: Z, crop_id, image_id, class_id, split  (spec section 2)
#   - preprocessing: subtract TRAIN mean, then L2-normalise  (spec section 2)
#   - cosine similarity everywhere

from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from PIL import Image
import torch

ROOT = Path("/data2/qingdai/firefighting_device_detection")
DATASET = ROOT / "Firefighting Device Detection.openset"
BASE = ROOT / "ssl_eval"
CROPS_DIR = BASE / "crops"
EMB_DIR = BASE / "embeddings"
CKPT_DIR = BASE / "checkpoints"
FIG_DIR = BASE / "figures"
CFG_DIR = BASE / "config"

# our split names -> the dataset's folder names
SPLIT_DIRS = {"train": "train", "val_seen": "valid", "val_unseen": "val_unseen", "test": "test"}

# spec section 0 crop counts, used as a cross-check in 00_setup_crops
SPEC_GT_COUNTS = {"train": 2515, "val_seen": 709, "val_unseen": 136, "test": 424}


def class_names():
    """The 41 class names, from the dataset's own data.yaml (source of truth)."""
    return yaml.safe_load((DATASET / "data.yaml").read_text())["names"]


def unseen_ids():
    """Held-out class ids, from crops/info.yaml written by the original pipeline.
    [12, 13, 14, 20, 36, 39]; 12 (explosion-proof-smoke-detector) is the singleton."""
    ids = yaml.safe_load((ROOT / "crops" / "info.yaml").read_text())["unseen_ids"]
    if sorted(ids) != [12, 13, 14, 20, 36, 39]:
        raise ValueError(f"unseen_ids changed on disk: {ids} - spec assumed otherwise, inspect")
    return sorted(ids)


def load_crop_index():
    """The canonical crop table written by 00_setup_crops. One row per detector box
    that survived mini-NMS. matched=False rows are detector false positives."""
    path = CROPS_DIR / "crop_index.csv"
    if not path.exists():
        raise FileNotFoundError("run 00_setup_crops.ipynb first - no crop_index.csv yet")
    df = pd.read_csv(path)
    need = {"crop_id", "image_id", "split", "class_id", "class_name", "matched",
            "det_conf", "x1", "y1", "x2", "y2", "crop_file", "sx1", "sy1", "sx2", "sy2"}
    if not need.issubset(df.columns):
        raise ValueError(f"crop_index.csv missing columns: {need - set(df.columns)}")
    return df


def crop_image(row):
    return Image.open(CROPS_DIR / row["crop_file"]).convert("RGB")


# ------------------------------------------------------------------ embedding cache

def save_embeddings(encoder_id, Z, df, extra=None):
    """Cache raw (un-centered, un-normalised) embeddings + the crop schema (spec 2).
    `extra` = optional dict of additional aligned arrays (e.g. E1 softmax probs)."""
    Z = np.asarray(Z, dtype=np.float32)
    if len(Z) != len(df):
        raise ValueError(f"{len(Z)} embeddings for {len(df)} crops - alignment broken")
    EMB_DIR.mkdir(exist_ok=True)
    np.savez_compressed(
        EMB_DIR / f"{encoder_id}.npz",
        Z=Z,
        crop_id=df["crop_id"].to_numpy(str),
        image_id=df["image_id"].to_numpy(str),
        class_id=df["class_id"].to_numpy(int),
        split=df["split"].to_numpy(str),
        matched=df["matched"].to_numpy(bool),
        **(extra or {}),
    )
    print(f"saved embeddings/{encoder_id}.npz  Z{Z.shape}")


def load_embeddings(encoder_id, center=True, matched_only=True):
    """Read one encoder's cache and apply the frozen preprocessing:
    subtract the TRAIN-split mean (if center), then L2-normalise rows.
    Returns (Z, df) with df rows aligned to Z. matched_only drops FP crops."""
    with np.load(EMB_DIR / f"{encoder_id}.npz", allow_pickle=False) as f:
        Z = f["Z"].astype(np.float64)
        df = pd.DataFrame({k: f[k] for k in ("crop_id", "image_id", "class_id", "split", "matched")})
        if "probs" in f:                       # E1 carries its softmax for column C
            df = df.assign(max_softmax=f["probs"].max(axis=1))
    if center:
        Z = Z - Z[(df["split"] == "train") & df["matched"]].mean(axis=0, keepdims=True)
    Z = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    if matched_only:
        keep = df["matched"].to_numpy()
        Z, df = Z[keep], df[keep].reset_index(drop=True)
    return Z, df


def available_encoders():
    return sorted(p.stem for p in EMB_DIR.glob("E*.npz"))


# ------------------------------------------------------------------ eval primitives

def effective_rank(Z):
    """RankMe-style effective rank: exp(entropy of normalised singular values).
    Detects dimensional collapse in SSL encoders (spec column A)."""
    s = np.linalg.svd(Z - Z.mean(axis=0), compute_uv=False)
    p = s / s.sum()
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def loo_recall1(Z, labels, image_ids=None):
    """Leave-one-out 1-NN within a set: is each crop's nearest neighbour the same
    class? If image_ids is given, neighbours from the SAME sheet are excluded too
    (the near-duplicate caveat, spec column B). Returns per-crop correct flags and
    the index of each crop's nearest neighbour."""
    S = Z @ Z.T
    np.fill_diagonal(S, -np.inf)
    if image_ids is not None:
        ids = np.asarray(image_ids)
        S[ids[:, None] == ids[None, :]] = -np.inf
    nn = S.argmax(axis=1)
    ok = np.asarray(labels)[nn] == np.asarray(labels)
    return ok, nn


def macro_recall(y_true, correct):
    """Mean over classes of per-class recall, given per-sample correctness."""
    y_true = np.asarray(y_true)
    return float(np.mean([correct[y_true == c].mean() for c in np.unique(y_true)]))


def knn_predict(gallery_Z, gallery_y, query_Z, k=5):
    """Distance-weighted kNN vote on cosine similarity (spec column B: k=5).
    Returns (predicted labels, mean similarity of the k neighbours - the column C
    rejection score comes from the same call with the train gallery)."""
    S = query_Z @ gallery_Z.T
    k = min(k, gallery_Z.shape[0])
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
    sims = np.take_along_axis(S, idx, axis=1)
    labels = np.asarray(gallery_y)[idx]
    classes = np.unique(gallery_y)
    votes = np.zeros((len(query_Z), len(classes)))
    for j, c in enumerate(classes):
        votes[:, j] = np.where(labels == c, sims, 0).sum(axis=1)
    return classes[votes.argmax(axis=1)], sims.mean(axis=1)


def knn_scores(gallery_Z, query_Z, k=5):
    """Similarity of each query to its k nearest gallery vectors: (k-mean, 1-NN)."""
    S = query_Z @ gallery_Z.T
    k = min(k, gallery_Z.shape[0])
    top = -np.partition(-S, k - 1, axis=1)[:, :k]
    return top.mean(axis=1), top.max(axis=1)


def purity(cluster_labels, true_labels, ignore_noise=False):
    """Fraction of crops whose cluster's majority class is their own class.
    ignore_noise drops HDBSCAN's -1 points (they are 'sent to the singleton tray')."""
    cl, y = np.asarray(cluster_labels), np.asarray(true_labels)
    if ignore_noise:
        keep = cl != -1
        cl, y = cl[keep], y[keep]
    if len(cl) == 0:
        return float("nan")
    good = 0
    for c in np.unique(cl):
        _, counts = np.unique(y[cl == c], return_counts=True)
        good += counts.max()
    return good / len(cl)


# ------------------------------------------------------------------ generic embedder

def embed_files(files, forward, transform, device, batch_size=256):
    """Embed a list of crop image paths. `forward(batch)->features` and `transform`
    (PIL->tensor) define the encoder; everything else is shared."""
    out = []
    with torch.no_grad():
        for i in range(0, len(files), batch_size):
            imgs = [transform(Image.open(f).convert("RGB")) for f in files[i:i + batch_size]]
            feats = forward(torch.stack(imgs).to(device))
            out.append(feats.float().cpu().numpy())
    Z = np.concatenate(out)
    if len(Z) != len(files):
        raise ValueError(f"embedded {len(Z)} of {len(files)} files - batching bug")
    return Z
