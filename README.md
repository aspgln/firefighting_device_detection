# Firefighting Device Symbol Detection

Detection and classification of firefighting device symbols in fire-alarm engineering
drawings, with **open-set handling of never-seen symbol classes**.

**📄 Read the report:** [report/Report_final.md](report/Report_final.md) (renders on
GitHub) · [report/Report_final.html](report/Report_final.html) (self-contained, download
and open in a browser) · [report/Report_final.pdf](report/Report_final.pdf)

## The pipeline

```
drawing ──► single-class YOLO26m detector ──► context crop (+50%/side)
        ──► YOLO26n-cls classifier ──► UNKNOWN if top-1 < τ (calibrated)
        ──► HDBSCAN clustering of unknowns = candidate new classes
```

A standard multi-class detector looks excellent on the provided split (mAP50 0.92) but
scores zero on classes it never saw — silently. This pipeline detects *symbol-ness*
class-agnostically, names crops with a separate classifier, rejects low-confidence
crops as UNKNOWN, and clusters the rejected crops so a human labels ~6 groups instead
of hundreds of individual symbols.

**Results on the untouched test split** (18 drawings, 424 boxes): detection recall
1.000 / precision 0.966 (annotation-tolerant scoring); 94.6% of seen-class boxes
correctly named with **zero wrong-class errors**; 13/13 unseen-class symbols detected
and flagged UNKNOWN.

## Repository layout

| path | purpose |
|---|---|
| `12a_prepare_datasets.py` | data QC, open-set re-split, crop dataset (run first) |
| `12b_detector_train_and_evaluate.py` | Stage 1: single-class detector — training + audit |
| `12c_classifier_and_clustering.py` | Stages 2–3: crop classifier, τ calibration, clustering |
| `12d_test_evaluation.py` | the one sanctioned test-split evaluation |
| `12e_make_pipeline_diagram.py` | pipeline diagram figure |
| `helper.py` | shared: split loading, IoU matching, cached inference, galleries |
| `models/pipeline_config.yaml` | every frozen pipeline value (τ, thresholds, crop rule) |
| `report/` | the write-up (md / self-contained html / pdf) + figures |

Scripts are `# %%` cell scripts: run top-to-bottom as plain Python, or cell-by-cell in
VS Code / Jupyter. Training cells are guarded — they skip when the trained weights
already exist, so re-running a script is pure inference + plotting.

## Setup

```bash
conda create -n bobyard python=3.11
conda activate bobyard
pip install -r requirements.txt
# CUDA gotcha: plain `pip install ultralytics` pulls cu130 torch wheels, which a
# CUDA-12.3 driver cannot run — force torch/torchvision from the cu126 index:
pip install --force-reinstall torch torchvision --index-url https://download.pytorch.org/whl/cu126
```

Dataset: [Firefighting Device Detection (Roboflow)](https://universe.roboflow.com/yaid-pzikt/firefighting-device-detection/dataset/6)
— download the COCO export into the repository root, then run `12a_prepare_datasets.py`
to build the open-set splits. Datasets, `runs/`, crops, and trained weights are
gitignored (re-downloadable / regenerable); all frozen scalar values live in
`models/pipeline_config.yaml`.

## Reproducing

```bash
python 12a_prepare_datasets.py            # splits + crop dataset + part-1 figures
python 12b_detector_train_and_evaluate.py # ~2 h detector training on an A6000 (skipped if weights exist)
python 12c_classifier_and_clustering.py   # ~10 min classifier + τ calibration + clustering
python 12d_test_evaluation.py             # the single test-split look
```
